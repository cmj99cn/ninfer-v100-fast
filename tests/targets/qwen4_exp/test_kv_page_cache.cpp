// GPU behavior of the QSA host-tier page cache: cross-slot page-in, repeated spill/restore
// cycles, pin protection, unique ownership/table mapping, counters, stream binding, and
// host_mib validation.

#include "targets/qwen4_exp/impl/runtime/kv_page_cache.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::ops::QsaKvStorage;
using ninfer::targets::qwen4_exp::detail::KvPageState;
using ninfer::targets::qwen4_exp::detail::QsaPageCache;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void check_cuda(cudaError_t error, const char* message) {
    if (error == cudaSuccess) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << ": " << cudaGetErrorString(error) << '\n';
}

template <typename Exception, typename Fn>
void expect_throw(const char* message, Fn&& fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: " << message << " threw the wrong type: " << error.what() << '\n';
        return;
    }
    ++failures;
    std::cerr << "FAIL: " << message << " did not throw\n";
}

std::vector<std::uint8_t> make_pattern(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t index = 0; index < bytes; ++index) {
        out[index] = static_cast<std::uint8_t>(
            ((index * 131U) + (seed * 17U) + (index >> 8)) ^ 0x5aU);
    }
    return out;
}

void write_plane_page(const Tensor& plane, std::uint32_t slot, std::uint32_t seed,
                      cudaStream_t stream) {
    const auto leading = static_cast<std::size_t>(plane.ne[0]);
    const auto heads   = static_cast<std::size_t>(plane.ne[2]);
    const std::size_t run_bytes = leading *
                                  static_cast<std::size_t>(ninfer::kPagedKVPageSize) *
                                  ninfer::dtype_size(plane.dtype);
    const std::vector<std::uint8_t> bytes = make_pattern(run_bytes * heads, seed);
    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t run_index = head + heads * static_cast<std::size_t>(slot);
        check_cuda(cudaMemcpyAsync(static_cast<char*>(plane.data) + run_index * run_bytes,
                                   bytes.data() + head * run_bytes, run_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "plane page write");
    }
    check_cuda(cudaStreamSynchronize(stream), "plane page write sync");
}

std::vector<std::uint8_t> read_plane_page(const Tensor& plane, std::uint32_t slot,
                                          cudaStream_t stream) {
    const auto leading = static_cast<std::size_t>(plane.ne[0]);
    const auto heads   = static_cast<std::size_t>(plane.ne[2]);
    const std::size_t run_bytes = leading *
                                  static_cast<std::size_t>(ninfer::kPagedKVPageSize) *
                                  ninfer::dtype_size(plane.dtype);
    std::vector<std::uint8_t> out(run_bytes * heads);
    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t run_index = head + heads * static_cast<std::size_t>(slot);
        check_cuda(cudaMemcpyAsync(out.data() + head * run_bytes,
                                   static_cast<const char*>(plane.data) + run_index * run_bytes,
                                   run_bytes, cudaMemcpyDeviceToHost, stream),
                   "plane page read");
    }
    check_cuda(cudaStreamSynchronize(stream), "plane page read sync");
    return out;
}

void write_page(QsaPageCache& cache, std::uint32_t page, std::uint32_t seed,
                cudaStream_t stream) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    write_plane_page(cache.k_pages(), slot, seed * 2U + 1U, stream);
    write_plane_page(cache.v_pages(), slot, seed * 2U + 2U, stream);
}

std::vector<std::uint8_t> read_page(QsaPageCache& cache, std::uint32_t page,
                                    cudaStream_t stream) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    std::vector<std::uint8_t> out = read_plane_page(cache.k_pages(), slot, stream);
    const std::vector<std::uint8_t> v = read_plane_page(cache.v_pages(), slot, stream);
    out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::vector<std::int32_t> read_table(QsaPageCache& cache, cudaStream_t stream) {
    const Tensor table = cache.token_page_table();
    std::vector<std::int32_t> out(static_cast<std::size_t>(table.ne[0]) *
                                  static_cast<std::size_t>(table.ne[1]));
    check_cuda(cudaMemcpyAsync(out.data(), table.data, out.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream),
               "token page table read");
    check_cuda(cudaStreamSynchronize(stream), "token page table read sync");
    return out;
}

void ensure_write(QsaPageCache& cache, std::uint32_t page, cudaStream_t stream) {
    const std::uint32_t pages[] = {page};
    cache.ensure_write_pages(pages, stream);
}

void ensure_attention(QsaPageCache& cache, std::uint32_t page, cudaStream_t stream) {
    const std::uint32_t pages[] = {page};
    cache.ensure_attention_pages(pages, stream);
}

void check_unique_mapping(QsaPageCache& cache, const char* label, cudaStream_t stream) {
    const std::vector<std::int32_t> table = read_table(cache, stream);
    const std::size_t logical = cache.logical_pages();
    check(table.size() == logical, label);
    std::vector<bool> used(cache.device_pages(), false);
    for (std::size_t page = 0; page < table.size(); ++page) {
        const std::int32_t slot = table[page];
        if (cache.state(static_cast<std::uint32_t>(page)) == KvPageState::Device) {
            check(slot == cache.slot_of(static_cast<std::uint32_t>(page)), label);
            check(slot >= 0 && static_cast<std::uint32_t>(slot) < cache.device_pages(), label);
            if (slot >= 0 && static_cast<std::uint32_t>(slot) < cache.device_pages()) {
                check(!used[static_cast<std::size_t>(slot)], label);
                used[static_cast<std::size_t>(slot)] = true;
            }
        } else {
            check(slot == -1, label);
        }
    }
}

void write_page_int8(QsaPageCache& cache, std::uint32_t page, std::uint32_t seed,
                      cudaStream_t stream) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    write_plane_page(cache.k_pages(), slot, seed * 4U + 1U, stream);
    write_plane_page(cache.v_pages(), slot, seed * 4U + 2U, stream);
    write_plane_page(cache.k_scale_pages(), slot, seed * 4U + 3U, stream);
    write_plane_page(cache.v_scale_pages(), slot, seed * 4U + 4U, stream);
}

std::vector<std::uint8_t> read_page_int8(QsaPageCache& cache, std::uint32_t page,
                                         cudaStream_t stream) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    std::vector<std::uint8_t> out = read_plane_page(cache.k_pages(), slot, stream);
    const Tensor v = cache.v_pages();
    const Tensor ks = cache.k_scale_pages();
    const Tensor vs = cache.v_scale_pages();
    for (const Tensor* plane : {&v, &ks, &vs}) {
        const std::vector<std::uint8_t> part = read_plane_page(*plane, slot, stream);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

// INT8-G64: four planes (K/V I8 codes, K/V FP16 group-64 scales), verbatim spill/restore of every
// plane, and device/host byte accounting that reflects the code+scale payload.
void run_int8(cudaStream_t stream) {
    constexpr std::int32_t kHeadDim = 64;
    constexpr std::int32_t kHeads   = 2;
    QsaPageCache cache(kHeadDim, kHeads, 8, 3, 0, stream, QsaKvStorage::Int8Group64);
    check(cache.storage() == QsaKvStorage::Int8Group64, "INT8 page cache storage profile");
    check(cache.quant_group() == 64, "INT8 page cache quant group");

    const Tensor k = cache.k_pages();
    const Tensor v = cache.v_pages();
    const Tensor ks = cache.k_scale_pages();
    const Tensor vs = cache.v_scale_pages();
    check(k.dtype == DType::I8 && v.dtype == DType::I8, "INT8 code planes are I8");
    check(ks.dtype == DType::FP16 && vs.dtype == DType::FP16, "INT8 scale planes are FP16");
    check(k.ne[0] == kHeadDim && k.ne[1] == 64 && k.ne[2] == kHeads,
          "INT8 K code plane shape");
    check(ks.ne[0] == kHeadDim / 64 && ks.ne[1] == 64 && ks.ne[2] == kHeads,
          "INT8 scale plane groups the head dim by 64");
    check(k.ne[3] == 3 && ks.ne[3] == 3, "INT8 planes are sized to the device extent");

    const std::uint64_t nominal_token_page =
        static_cast<std::uint64_t>(2) *
        (static_cast<std::uint64_t>(kHeadDim) * 64 * kHeads +
         static_cast<std::uint64_t>(kHeadDim / 64) * 64 * kHeads * 2);
    check(cache.device_bytes() > nominal_token_page * cache.device_pages(),
          "INT8 device bytes omit the code+scale planes");
    check(cache.host_bytes() > 0, "INT8 host slab is empty");

    for (std::uint32_t page : {0U, 1U, 2U}) {
        ensure_write(cache, page, stream);
        write_page_int8(cache, page, page + 1U, stream);
    }
    const std::vector<std::uint8_t> saved0 = read_page_int8(cache, 0, stream);
    const std::vector<std::uint8_t> saved1 = read_page_int8(cache, 1, stream);
    const std::vector<std::uint8_t> saved2 = read_page_int8(cache, 2, stream);
    check(saved0.size() == nominal_token_page, "INT8 saved page covers every plane");

    cache.pin(0);
    cache.pin(1);
    ensure_write(cache, 3, stream);
    write_page_int8(cache, 3, 4U, stream);
    const std::vector<std::uint8_t> saved3 = read_page_int8(cache, 3, stream);
    check(cache.state(2) == KvPageState::Host, "INT8 unpinned LRU page spilled to host");
    check(cache.state(0) == KvPageState::Device && cache.state(1) == KvPageState::Device,
          "INT8 pinned pages survived eviction");

    cache.pin(3);
    cache.unpin(0);
    ensure_attention(cache, 2, stream);
    check(read_page_int8(cache, 2, stream) == saved2, "INT8 cross-slot restore is byte-identical");
    check(read_page_int8(cache, 1, stream) == saved1, "INT8 pinned page 1 is untouched");
    check(read_page_int8(cache, 3, stream) == saved3, "INT8 pinned page 3 is untouched");

    cache.unpin(1);
    cache.unpin(3);
    cache.spill_unpinned(stream);
    check(cache.device_page_count() == 0 && cache.host_page_count() == 4,
          "INT8 spill_unpinned drains every plane");
    ensure_attention(cache, 0, stream);
    check(read_page_int8(cache, 0, stream) == saved0, "INT8 full-cycle restore is byte-identical");
    cache.validate_invariants();
    check_unique_mapping(cache, "INT8 mapping after spill/restore", stream);

    cache.reset(stream);
    bool any_written = false;
    for (std::uint32_t page = 0; page < 8; ++page) {
        any_written = any_written || cache.state(page) != KvPageState::Unwritten;
    }
    check(!any_written, "INT8 reset left a written page state behind");

    // Multi-group geometry: head_dim=256 has four code groups and one KV head at TP2.
    QsaPageCache wide(256, 1, 4, 2, 0, stream, QsaKvStorage::Int8Group64);
    const Tensor wide_k = wide.k_pages();
    const Tensor wide_ks = wide.k_scale_pages();
    check(wide_k.ne[0] == 256 && wide_k.ne[2] == 1 && wide_k.ne[3] == 2,
          "INT8 multi-group code plane shape");
    check(wide_ks.ne[0] == 4 && wide_ks.ne[1] == 64 && wide_ks.ne[2] == 1 && wide_ks.ne[3] == 2,
          "INT8 multi-group scale plane shape");
    ensure_write(wide, 0, stream);
    write_page_int8(wide, 0, 7U, stream);
    const std::vector<std::uint8_t> wide_saved = read_page_int8(wide, 0, stream);
    wide.pin(1);
    ensure_write(wide, 1, stream);
    write_page_int8(wide, 1, 8U, stream);
    ensure_write(wide, 2, stream);
    check(wide.state(0) == KvPageState::Host,
          "INT8 multi-group spill did not evict the unpinned page");
    ensure_attention(wide, 0, stream);
    check(read_page_int8(wide, 0, stream) == wide_saved,
          "INT8 multi-group restore is byte-identical");
    wide.unpin(1);
}

int run(cudaStream_t stream) {
    QsaPageCache cache(8, 2, 8, 3, 0, stream);

    expect_throw<std::invalid_argument>("state out of range",
                                       [&] { (void)cache.state(8); });
    expect_throw<std::invalid_argument>("slot_of out of range",
                                       [&] { (void)cache.slot_of(8); });
    expect_throw<std::invalid_argument>("pin out of range", [&] { cache.pin(8); });
    expect_throw<std::logic_error>("unpin of a non-pinned page",
                                   [&] { cache.unpin(7); });
    expect_throw<std::logic_error>("operation on a foreign stream", [&] {
        const std::uint32_t pages[] = {5};
        cache.ensure_write_pages(pages, nullptr);
    });
    expect_throw<std::invalid_argument>("device_pages == 0", [&] {
        QsaPageCache zero(8, 2, 4, 0, 0, stream);
    });

    // A failed transition after the first page has already been attached poisons the cache; every
    // later page operation must say so until reset() discards the partial request.
    {
        const std::uint32_t pages[] = {0U, 8U};
        expect_throw<std::invalid_argument>("partial transition with an out-of-range page",
                                           [&] { cache.ensure_write_pages(pages, stream); });
        expect_throw<std::logic_error>("page operation after a poisoned transition", [&] {
            const std::uint32_t one[] = {1U};
            cache.ensure_write_pages(one, stream);
        });
        cache.reset(stream);
        ensure_write(cache, 1, stream);
        check(cache.state(1) == KvPageState::Device, "reset did not clear the poisoned state");
        cache.reset(stream);
    }

    check(cache.logical_pages() == 8, "logical page count");
    check(cache.device_pages() == 3, "device page count");

    for (std::uint32_t page : {0U, 1U, 2U}) {
        ensure_write(cache, page, stream);
        check(cache.state(page) == KvPageState::Device, "fresh page is device-resident");
        check(cache.slot_of(page) >= 0, "fresh page has a slot");
        write_page(cache, page, page + 1U, stream);
    }
    cache.validate_invariants();
    check(cache.device_page_count() == 3, "three device pages");
    check(cache.host_page_count() == 0, "no host pages yet");
    check_unique_mapping(cache, "initial token-table mapping", stream);

    check(cache.state(7) == KvPageState::Unwritten, "unwritten page state");
    check(cache.slot_of(7) == -1, "unwritten page has no slot");

    const auto original_slot2 = static_cast<std::uint32_t>(cache.slot_of(2));
    const std::vector<std::uint8_t> saved0 = read_page(cache, 0, stream);
    const std::vector<std::uint8_t> saved1 = read_page(cache, 1, stream);
    const std::vector<std::uint8_t> saved2 = read_page(cache, 2, stream);

    cache.pin(0);
    cache.pin(1);
    check(cache.pinned(0) && cache.pinned(1), "pinned state");

    ensure_write(cache, 3, stream);
    write_page(cache, 3, 4U, stream);
    const std::vector<std::uint8_t> saved3 = read_page(cache, 3, stream);
    check(cache.state(2) == KvPageState::Host, "unpinned LRU page spilled to host");
    check(cache.slot_of(2) == -1, "host page frees its slot");
    check(cache.state(3) == KvPageState::Device, "new page is device-resident");
    check(static_cast<std::uint32_t>(cache.slot_of(3)) == original_slot2,
          "reused slot is the victim's slot");
    check(cache.state(0) == KvPageState::Device, "pinned page survived eviction");
    check(cache.state(1) == KvPageState::Device, "second pinned page survived eviction");
    check(cache.host_page_count() == 1, "one host page after eviction");
    check(cache.spill_count() == 1, "spill counter after eviction");
    cache.validate_invariants();
    check_unique_mapping(cache, "mapping after eviction", stream);

    // Occupy the original slot with a pinned page, then free a *different* slot and restore the
    // host page. The page-in must land in the freed other slot, not its original one.
    cache.pin(3);
    cache.unpin(0);
    check(cache.state(0) == KvPageState::Device, "page 0 is still device-resident after unpin");
    ensure_attention(cache, 2, stream);
    const auto restored_slot2 = static_cast<std::uint32_t>(cache.slot_of(2));
    check(cache.state(2) == KvPageState::Device, "host page restored");
    check(restored_slot2 != original_slot2, "page-in reused a slot other than the original");
    check(cache.state(0) == KvPageState::Host, "page-in evicted the other unpinned page");
    check(read_page(cache, 2, stream) == saved2, "cross-slot page-in is byte-identical");
    check(read_page(cache, 1, stream) == saved1, "pinned page 1 is untouched");
    check(read_page(cache, 3, stream) == saved3, "pinned page 3 keeps the original slot");
    check(cache.restore_count() == 1, "restore counter after cross-slot page-in");
    cache.validate_invariants();
    check_unique_mapping(cache, "mapping after cross-slot page-in", stream);

    cache.pin(2);
    expect_throw<std::runtime_error>("write with every slot pinned", [&] {
        ensure_write(cache, 4, stream);
    });
    check(cache.state(4) == KvPageState::Unwritten, "failed write leaves the page unwritten");
    check(cache.device_page_count() == 3, "failed write does not overcommit");
    check(cache.spill_count() == 2, "failed write does not spill");
    cache.validate_invariants();

    cache.unpin(1);
    cache.unpin(2);
    cache.unpin(3);
    cache.spill_unpinned(stream);
    check(cache.device_page_count() == 0, "spill_unpinned drains device pages");
    check(cache.host_page_count() == 4, "spill_unpinned populated the host slab");
    check(cache.spill_count() == 5, "spill_unpinned spill counter");
    cache.validate_invariants();
    check_unique_mapping(cache, "mapping after spill_unpinned", stream);

    // Full spill -> restore -> spill -> restore cycle on one logical page.
    ensure_attention(cache, 0, stream);
    check(cache.state(0) == KvPageState::Device, "first cycle restore");
    check(read_page(cache, 0, stream) == saved0, "first cycle bytes");
    check(cache.restore_count() == 2, "first cycle restore counter");
    cache.spill_unpinned(stream);
    check(cache.state(0) == KvPageState::Host, "second cycle spill");
    check(cache.device_page_count() == 0, "second cycle drains device");
    check(cache.spill_count() == 6, "second cycle spill counter");
    ensure_attention(cache, 0, stream);
    check(cache.state(0) == KvPageState::Device, "second cycle restore");
    check(read_page(cache, 0, stream) == saved0, "second cycle bytes");
    check(cache.restore_count() == 3, "second cycle restore counter");
    cache.validate_invariants();
    check_unique_mapping(cache, "mapping after repeated cycles", stream);

    expect_throw<std::logic_error>("attention on an unwritten page", [&] {
        ensure_attention(cache, 7, stream);
    });

    check(cache.spill_count() == 6, "final spill counter");
    check(cache.restore_count() == 3, "final restore counter");
    check(cache.lifetime_spill_count() == cache.spill_count() &&
              cache.lifetime_restore_count() == cache.restore_count(),
          "lifetime page counters diverged from the since-reset counters");

    expect_throw<std::invalid_argument>("host_mib below the logical requirement", [stream] {
        QsaPageCache too_small(64, 1, 65, 2, 1, stream);
    });

    // Retained tail state: idempotent retain, switching releases the old tail, reset clears
    // everything, and retaining an unpinned page is rejected.
    {
        QsaPageCache tail_cache(8, 2, 8, 3, 0, stream);

        tail_cache.pin(4);
        tail_cache.retain_tail(4);
        check(tail_cache.pinned_tail() == 4 && tail_cache.pinned(4),
              "retain_tail did not track the pinned page");
        tail_cache.retain_tail(4);
        check(tail_cache.pinned_tail() == 4 && tail_cache.pinned(4),
              "retaining the same tail twice was not idempotent");

        tail_cache.pin(5);
        tail_cache.retain_tail(5);
        check(tail_cache.pinned_tail() == 5 && tail_cache.pinned(5),
              "retain_tail did not switch to the new tail");
        check(!tail_cache.pinned(4), "switching the tail did not release the old tail");

        tail_cache.release_tail();
        check(tail_cache.pinned_tail() == -1 && !tail_cache.pinned(5),
              "release_tail did not drop the tail pin");
        check(tail_cache.pinned_tail() == -1, "release_tail did not clear the tracked page");

        expect_throw<std::logic_error>("retain_tail of an unpinned page",
                                       [&] { tail_cache.retain_tail(6); });

        tail_cache.pin(6);
        tail_cache.retain_tail(6);
        tail_cache.reset(stream);
        check(tail_cache.pinned_tail() == -1, "reset did not clear the retained tail");
        bool any_pinned = false;
        bool any_written = false;
        for (std::uint32_t page = 0; page < 8; ++page) {
            any_pinned  = any_pinned || tail_cache.pinned(page);
            any_written = any_written || tail_cache.state(page) != KvPageState::Unwritten;
        }
        check(!any_pinned, "reset left a pinned page behind");
        check(!any_written, "reset left a written page state behind");
        check(tail_cache.spill_count() == 0 && tail_cache.restore_count() == 0,
              "reset did not clear the spill/restore counters");
    }

    return failures;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (count_err == cudaErrorNoDevice || count_err == cudaErrorInsufficientDriver ||
        (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    ninfer::DeviceContext context(0);
    (void)context;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::cerr << "cudaStreamCreateWithFlags failed\n";
        return 1;
    }

    int result = 0;
    try {
        (void)run(stream);
        run_int8(stream);
        result = failures;
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        result = 1;
    }

    (void)cudaStreamSynchronize(stream);
    (void)cudaStreamDestroy(stream);

    if (result == 0) {
        std::cout << "All QSA page cache tests passed.\n";
        return 0;
    }
    std::cerr << result << " QSA page cache check(s) failed.\n";
    return 1;
}
