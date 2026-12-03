// GPU behavior of the QSA host-tier page cache: slot assignment, forced eviction, verbatim
// page-in, pin protection, unique token-table mapping, counters, and host_mib validation.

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

void write_plane_page(const Tensor& plane, std::uint32_t slot, std::uint32_t seed) {
    const auto leading = static_cast<std::size_t>(plane.ne[0]);
    const auto heads   = static_cast<std::size_t>(plane.ne[2]);
    const std::size_t run_bytes =
        leading * static_cast<std::size_t>(ninfer::kPagedKVPageSize) * ninfer::dtype_size(plane.dtype);
    const std::vector<std::uint8_t> bytes = make_pattern(run_bytes * heads, seed);
    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t run_index = head + heads * static_cast<std::size_t>(slot);
        check_cuda(cudaMemcpy(static_cast<char*>(plane.data) + run_index * run_bytes,
                              bytes.data() + head * run_bytes, run_bytes,
                              cudaMemcpyHostToDevice),
                   "plane page write");
    }
}

std::vector<std::uint8_t> read_plane_page(const Tensor& plane, std::uint32_t slot) {
    const auto leading = static_cast<std::size_t>(plane.ne[0]);
    const auto heads   = static_cast<std::size_t>(plane.ne[2]);
    const std::size_t run_bytes =
        leading * static_cast<std::size_t>(ninfer::kPagedKVPageSize) * ninfer::dtype_size(plane.dtype);
    std::vector<std::uint8_t> out(run_bytes * heads);
    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t run_index = head + heads * static_cast<std::size_t>(slot);
        check_cuda(cudaMemcpy(out.data() + head * run_bytes,
                              static_cast<const char*>(plane.data) + run_index * run_bytes,
                              run_bytes, cudaMemcpyDeviceToHost),
                   "plane page read");
    }
    return out;
}

void write_page(QsaPageCache& cache, std::uint32_t page, std::uint32_t seed) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    write_plane_page(cache.k_pages(), slot, seed * 2U + 1U);
    write_plane_page(cache.v_pages(), slot, seed * 2U + 2U);
}

std::vector<std::uint8_t> read_page(QsaPageCache& cache, std::uint32_t page) {
    const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
    std::vector<std::uint8_t> out = read_plane_page(cache.k_pages(), slot);
    const std::vector<std::uint8_t> v = read_plane_page(cache.v_pages(), slot);
    out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::vector<std::int32_t> read_table(QsaPageCache& cache) {
    const Tensor table = cache.token_page_table();
    std::vector<std::int32_t> out(static_cast<std::size_t>(table.ne[0]) *
                                  static_cast<std::size_t>(table.ne[1]));
    check_cuda(cudaMemcpy(out.data(), table.data, out.size() * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost),
               "token page table read");
    return out;
}

void ensure_write(QsaPageCache& cache, std::uint32_t page) {
    const std::uint32_t pages[] = {page};
    cache.ensure_write_pages(pages, nullptr);
}

void ensure_attention(QsaPageCache& cache, std::uint32_t page) {
    const std::uint32_t pages[] = {page};
    cache.ensure_attention_pages(pages, nullptr);
}

void check_unique_mapping(QsaPageCache& cache, const char* label) {
    const std::vector<std::int32_t> table = read_table(cache);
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

int run() {
    QsaPageCache cache(8, 2, 8, 3, 0, nullptr);

    check(cache.logical_pages() == 8, "logical page count");
    check(cache.device_pages() == 3, "device page count");

    for (std::uint32_t page : {0U, 1U, 2U}) {
        ensure_write(cache, page);
        check(cache.state(page) == KvPageState::Device, "fresh page is device-resident");
        check(cache.slot_of(page) >= 0, "fresh page has a slot");
        write_page(cache, page, page + 1U);
    }
    check(cache.device_page_count() == 3, "three device pages");
    check(cache.host_page_count() == 0, "no host pages yet");
    check_unique_mapping(cache, "initial token-table mapping");

    check(cache.state(7) == KvPageState::Unwritten, "unwritten page state");
    check(cache.slot_of(7) == -1, "unwritten page has no slot");

    const std::vector<std::uint8_t> saved0 = read_page(cache, 0);
    const std::vector<std::uint8_t> saved2 = read_page(cache, 2);

    cache.pin(0);
    cache.pin(1);
    check(cache.pinned(0) && cache.pinned(1), "pinned state");

    ensure_write(cache, 3);
    write_page(cache, 3, 4U);
    check(cache.state(2) == KvPageState::Host, "unpinned LRU page spilled to host");
    check(cache.slot_of(2) == -1, "host page frees its slot");
    check(cache.state(3) == KvPageState::Device, "new page is device-resident");
    check(cache.state(0) == KvPageState::Device, "pinned page survived eviction");
    check(cache.state(1) == KvPageState::Device, "second pinned page survived eviction");
    check(cache.host_page_count() == 1, "one host page after eviction");
    check(cache.spill_count() >= 1, "spill counter advanced");
    check_unique_mapping(cache, "mapping after eviction");

    ensure_attention(cache, 2);
    check(cache.state(2) == KvPageState::Device, "host page restored");
    check(cache.restore_count() >= 1, "restore counter advanced");
    check(cache.state(3) == KvPageState::Host, "page-in evicted the unpinned page");
    check(cache.host_page_count() == 1, "host page count after restore");
    check(read_page(cache, 2) == saved2, "restored page is byte-identical");
    check(read_page(cache, 0) == saved0, "pinned page bytes are untouched");
    check_unique_mapping(cache, "mapping after restore");

    cache.pin(2);
    expect_throw<std::runtime_error>("write with every slot pinned", [&] { ensure_write(cache, 4); });
    check(cache.state(4) == KvPageState::Unwritten, "failed write leaves the page unwritten");
    check(cache.device_page_count() == 3, "failed write does not overcommit");

    cache.unpin(0);
    cache.unpin(1);
    cache.unpin(2);
    const std::uint64_t spills_before = cache.spill_count();
    cache.spill_unpinned(nullptr);
    check(cache.device_page_count() == 0, "spill_unpinned drains device pages");
    check(cache.host_page_count() == 4, "spill_unpinned populated the host slab");
    check(cache.spill_count() == spills_before + 3, "spill_unpinned spill counter");
    check_unique_mapping(cache, "mapping after spill_unpinned");

    ensure_attention(cache, 0);
    check(cache.state(0) == KvPageState::Device, "spill_unpinned page restores");
    check(read_page(cache, 0) == saved0, "spill_unpinned page is byte-identical");

    expect_throw<std::logic_error>("attention on an unwritten page",
                                   [&] { ensure_attention(cache, 7); });

    expect_throw<std::invalid_argument>("host_mib below the logical requirement", [] {
        QsaPageCache too_small(64, 1, 65, 2, 1, nullptr);
    });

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

    int result = 0;
    try {
        result = run();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }

    if (result == 0) {
        std::cout << "All QSA page cache tests passed.\n";
        return 0;
    }
    std::cerr << result << " QSA page cache check(s) failed.\n";
    return 1;
}
