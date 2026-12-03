// GPU op-level forced-spill test for the QSA host-tier KV paging path.
//
// It builds a tiny QSA cache (8 logical pages, 4 device slots), fills every logical page so the
// cache spills the oldest four to the pinned host slab, then runs grouped `qsa_sparse_gqa` launches
// whose selected blocks and tails address pages that were spilled and must be restored. The output
// is compared byte-for-byte with the same data addressed through an identity page table with every
// page device-resident.
//
// The host grouping is driven by the production `plan_qsa_attention_groups`, so a multi-group split
// and the per-group page union are exercised as well.

#include "targets/qwen4_exp/impl/runtime/kv_page_cache.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/qsa.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::DeviceArena;
using ninfer::DeviceBuffer;
using ninfer::DeviceContext;
using ninfer::Tensor;
using ninfer::ops::QsaBatchView;
using ninfer::ops::QsaBlockSelection;
using ninfer::ops::QsaCacheView;
using ninfer::ops::kQsaSelectionCapacity;
using ninfer::targets::qwen4_exp::detail::KvPageState;
using ninfer::targets::qwen4_exp::detail::plan_qsa_attention_groups;
using ninfer::targets::qwen4_exp::detail::QsaAttentionGroup;
using ninfer::targets::qwen4_exp::detail::QsaPageCache;

constexpr std::int32_t kHeadDim   = 256;
constexpr std::int32_t kKvHeads   = 1;
constexpr std::int32_t kQHeads    = 1;
constexpr std::uint32_t kLogical  = 8;
constexpr std::uint32_t kDevice   = 4;
constexpr std::uint32_t kPageBytes =
    static_cast<std::uint32_t>(kHeadDim) * ninfer::kPagedKVPageSize * kKvHeads * 2U;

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

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    return value;
}

std::vector<std::uint16_t> make_page(std::uint32_t page, std::uint32_t plane, bool fp16,
                                     std::size_t count) {
    std::vector<std::uint16_t> out(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint32_t hash =
            mix(page * 2654435761U + plane * 40503U + static_cast<std::uint32_t>(index) * 2246822519U);
        const std::uint16_t sign = static_cast<std::uint16_t>((hash >> 31) & 1U);
        if (fp16) {
            const std::uint16_t exponent = static_cast<std::uint16_t>(8U + ((hash >> 23) % 23U));
            const std::uint16_t mantissa = static_cast<std::uint16_t>((hash >> 9) & 0x3FFU);
            out[index] = static_cast<std::uint16_t>((sign << 15U) | (exponent << 10U) | mantissa);
        } else {
            const std::uint16_t exponent = static_cast<std::uint16_t>(100U + ((hash >> 23) % 40U));
            const std::uint16_t mantissa = static_cast<std::uint16_t>((hash >> 9) & 0x7FU);
            out[index] = static_cast<std::uint16_t>((sign << 15U) | (exponent << 7U) | mantissa);
        }
    }
    return out;
}

std::vector<std::uint16_t> make_activation(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> out(count);
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint32_t hash = mix(seed * 977U + static_cast<std::uint32_t>(index) * 2654435761U);
        const std::uint16_t sign = static_cast<std::uint16_t>((hash >> 31) & 1U);
        const std::uint16_t exponent = static_cast<std::uint16_t>(120U + ((hash >> 23) % 10U));
        const std::uint16_t mantissa = static_cast<std::uint16_t>((hash >> 9) & 0x7FU);
        out[index] = static_cast<std::uint16_t>((sign << 15U) | (exponent << 7U) | mantissa);
    }
    return out;
}

void upload(Tensor& tensor, const std::vector<std::uint16_t>& words, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(tensor.data, words.data(), words.size() * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, stream),
               "upload");
}

std::vector<std::uint8_t> read_bytes(Tensor& tensor, cudaStream_t stream) {
    std::vector<std::uint8_t> out(tensor.bytes());
    check_cuda(cudaMemcpyAsync(out.data(), tensor.data, out.size(), cudaMemcpyDeviceToHost, stream),
               "read");
    check_cuda(cudaStreamSynchronize(stream), "read sync");
    return out;
}

Tensor bf16_plane(DeviceBuffer& buffer, std::uint32_t pages) {
    return Tensor(buffer.p, DType::BF16,
                  {kHeadDim, ninfer::kPagedKVPageSize, kKvHeads, static_cast<std::int32_t>(pages)});
}

Tensor fp16_plane(DeviceBuffer& buffer, std::uint32_t pages) {
    return Tensor(buffer.p, DType::FP16,
                  {kHeadDim, ninfer::kPagedKVPageSize, kKvHeads, static_cast<std::int32_t>(pages)});
}

QsaCacheView make_view(Tensor k_pages, Tensor v_pages, Tensor token_table, Tensor page_table) {
    return QsaCacheView{
        .k_pages          = k_pages,
        .v_pages          = v_pages,
        .index_k_pages    = Tensor{},
        .token_page_table = token_table,
        .page_table       = page_table,
    };
}

int run(cudaStream_t stream) {
    DeviceBuffer reference_k(static_cast<std::size_t>(kPageBytes) * kLogical);
    DeviceBuffer reference_v(static_cast<std::size_t>(kPageBytes) * kLogical);
    Tensor ref_k = bf16_plane(reference_k, kLogical);
    Tensor ref_v = fp16_plane(reference_v, kLogical);

    std::vector<std::int32_t> identity(kLogical);
    std::iota(identity.begin(), identity.end(), 0);
    DeviceBuffer identity_table(identity.size() * sizeof(std::int32_t));
    identity_table.copy_from_host(identity.data(), identity.size() * sizeof(std::int32_t));
    Tensor identity_table_tensor(identity_table.p, DType::I32,
                                 {static_cast<std::int32_t>(kLogical), 1});

    constexpr std::size_t kPageWords = static_cast<std::size_t>(kPageBytes) / sizeof(std::uint16_t);
    for (std::uint32_t page = 0; page < kLogical; ++page) {
        const std::vector<std::uint16_t> k_page = make_page(page, 0, false, kPageWords);
        const std::vector<std::uint16_t> v_page = make_page(page, 1, true, kPageWords);
        check_cuda(cudaMemcpyAsync(static_cast<char*>(ref_k.data) + page * kPageBytes,
                                   k_page.data(), kPageBytes, cudaMemcpyHostToDevice, stream),
                   "reference K page");
        check_cuda(cudaMemcpyAsync(static_cast<char*>(ref_v.data) + page * kPageBytes,
                                   v_page.data(), kPageBytes, cudaMemcpyHostToDevice, stream),
                   "reference V page");
    }

    QsaPageCache cache(kHeadDim, kKvHeads, kLogical, kDevice, 0, stream);
    for (std::uint32_t page = 0; page < kLogical; ++page) {
        const std::uint32_t one[] = {page};
        cache.pin(page);
        cache.ensure_write_pages(one, stream);
        cache.unpin(page);
        const auto slot = static_cast<std::uint32_t>(cache.slot_of(page));
        const std::vector<std::uint16_t> k_page = make_page(page, 0, false, kPageWords);
        const std::vector<std::uint16_t> v_page = make_page(page, 1, true, kPageWords);
        Tensor k_plane = cache.k_pages();
        Tensor v_plane = cache.v_pages();
        check_cuda(cudaMemcpyAsync(static_cast<char*>(k_plane.data) + slot * kPageBytes,
                                   k_page.data(), kPageBytes, cudaMemcpyHostToDevice, stream),
                   "cache K page");
        check_cuda(cudaMemcpyAsync(static_cast<char*>(v_plane.data) + slot * kPageBytes,
                                   v_page.data(), kPageBytes, cudaMemcpyHostToDevice, stream),
                   "cache V page");
    }
    check_cuda(cudaStreamSynchronize(stream), "fill sync");
    check(cache.host_page_count() == 4 && cache.device_page_count() == 4,
          "filling eight logical pages over four slots did not spill four to host");
    check(cache.state(0) == KvPageState::Host, "page 0 should be host-resident before attention");

    constexpr std::int32_t kRows = 3;
    const std::int32_t positions_host[kRows] = {389, 199, 326};
    const std::int32_t counts_host[kRows]    = {3, 3, 3};
    const std::int32_t selected_blocks[kRows][3] = {
        {0, 33, 82},  // pages 0, 2, 5, tail page 6
        {16, 48, 3},  // pages 1, 3, 0, tail page 3
        {5, 21, 64},  // pages 0, 1, 4, tail page 5
    };

    std::vector<std::int32_t> selection_host(
        static_cast<std::size_t>(kQsaSelectionCapacity) * kRows, 0);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t index = 0; index < counts_host[row]; ++index) {
            selection_host[static_cast<std::size_t>(kQsaSelectionCapacity) * row + index] =
                selected_blocks[row][index];
        }
    }

    DeviceBuffer positions_buffer(kRows * sizeof(std::int32_t));
    DeviceBuffer counts_buffer(kRows * sizeof(std::int32_t));
    DeviceBuffer selection_buffer(selection_host.size() * sizeof(std::int32_t));
    DeviceBuffer valid_columns_buffer(sizeof(std::int32_t));
    DeviceBuffer table_rows_buffer(sizeof(std::int32_t));
    positions_buffer.copy_from_host(positions_host, kRows * sizeof(std::int32_t));
    counts_buffer.copy_from_host(counts_host, kRows * sizeof(std::int32_t));
    selection_buffer.copy_from_host(selection_host.data(), selection_host.size() * sizeof(std::int32_t));
    const std::int32_t live = kRows;
    const std::int32_t row  = 0;
    valid_columns_buffer.copy_from_host(&live, sizeof(live));
    table_rows_buffer.copy_from_host(&row, sizeof(row));

    Tensor positions_tensor(positions_buffer.p, DType::I32, {kRows, 1, 1});
    Tensor counts_tensor(counts_buffer.p, DType::I32, {kRows, 1});
    Tensor selection_tensor(selection_buffer.p, DType::I32, {kQsaSelectionCapacity, kRows, 1});
    Tensor valid_columns_tensor(valid_columns_buffer.p, DType::I32, {1});
    Tensor table_rows_tensor(table_rows_buffer.p, DType::I32, {1});

    constexpr std::int32_t kQueryWidth = kHeadDim * kQHeads * kRows;
    std::vector<std::uint16_t> query_words = make_activation(kQueryWidth, 3);
    std::vector<std::uint16_t> gate_words  = make_activation(kQueryWidth, 7);
    DeviceBuffer query_buffer(query_words.size() * sizeof(std::uint16_t));
    DeviceBuffer gate_buffer(gate_words.size() * sizeof(std::uint16_t));
    DeviceBuffer reference_out(kQueryWidth * sizeof(std::uint16_t));
    DeviceBuffer grouped_out(kQueryWidth * sizeof(std::uint16_t));
    Tensor query_flat(query_buffer.p, DType::BF16, {kQueryWidth, 1});
    Tensor gate_flat(gate_buffer.p, DType::BF16, {kQueryWidth, 1});
    Tensor query = query_flat.view({kHeadDim, kQHeads, kRows, 1});
    Tensor gate  = gate_flat.view({kHeadDim, kQHeads, kRows, 1});
    upload(query, query_words, stream);
    upload(gate, gate_words, stream);

    DeviceArena workspace(1024);
    const QsaBatchView batch{.positions = positions_tensor,
                             .valid_columns = valid_columns_tensor,
                             .table_rows = table_rows_tensor};
    const QsaBlockSelection selected{.selection = selection_tensor, .counts = counts_tensor};

    Tensor ref_out_tensor(reference_out.p, DType::BF16, {kHeadDim, kQHeads, kRows, 1});
    const QsaCacheView reference_view =
        make_view(ref_k, ref_v, identity_table_tensor, identity_table_tensor);
    ninfer::ops::qsa_sparse_gqa(query, gate, reference_view, batch, selected,
                                static_cast<std::uint32_t>(kRows), workspace, ref_out_tensor,
                                stream);
    const std::vector<std::uint8_t> reference_bytes = read_bytes(ref_out_tensor, stream);

    // Host-tier grouping over the same host metadata.
    const std::vector<std::uint32_t> no_write_pages;
    const std::vector<QsaAttentionGroup> groups = plan_qsa_attention_groups(
        no_write_pages, std::span<const std::int32_t>(counts_host, kRows),
        std::span<const std::int32_t>(selection_host.data(), selection_host.size()),
        std::span<const std::int32_t>(positions_host, kRows), kRows, kQsaSelectionCapacity,
        kLogical, kDevice);
    check(groups.size() >= 2, "the forced-spill scenario did not split into multiple groups");
    for (const QsaAttentionGroup& group : groups) {
        check(group.pages.size() <= kDevice, "a group union exceeded the device slot budget");
    }
    {
        const std::uint32_t one_write[] = {0};
        const std::vector<QsaAttentionGroup> seeded = plan_qsa_attention_groups(
            one_write, std::span<const std::int32_t>(counts_host, kRows),
            std::span<const std::int32_t>(selection_host.data(), selection_host.size()),
            std::span<const std::int32_t>(positions_host, kRows), kRows, kQsaSelectionCapacity,
            kLogical, kDevice);
        for (const QsaAttentionGroup& group : seeded) {
            check(std::find(group.pages.begin(), group.pages.end(), 0U) != group.pages.end(),
                  "the write-page seed was dropped from a group union");
        }
    }

    Tensor grouped_out_tensor(grouped_out.p, DType::BF16, {kHeadDim, kQHeads, kRows, 1});
    const QsaCacheView cache_view =
        make_view(cache.k_pages(), cache.v_pages(), cache.token_page_table(),
                  identity_table_tensor);
    const std::uint64_t restores_before = cache.restore_count();
    for (const QsaAttentionGroup& group : groups) {
        for (const std::uint32_t page : group.pages) { cache.pin(page); }
        cache.ensure_attention_pages(group.pages, stream);
        const std::int32_t begin = static_cast<std::int32_t>(group.begin);
        const std::int32_t count = static_cast<std::int32_t>(group.end - group.begin);
        const QsaBatchView group_batch{.positions = positions_tensor.slice(0, begin, count),
                                       .valid_columns = valid_columns_tensor,
                                       .table_rows = table_rows_tensor};
        const QsaBlockSelection group_selected{
            .selection = selection_tensor.slice(1, begin, count),
            .counts    = counts_tensor.slice(0, begin, count),
        };
        Tensor group_query = query.slice(2, begin, count);
        Tensor group_gate  = gate.slice(2, begin, count);
        Tensor group_out   = grouped_out_tensor.slice(2, begin, count);
        ninfer::ops::qsa_sparse_gqa(group_query, group_gate, cache_view, group_batch,
                                    group_selected, static_cast<std::uint32_t>(count), workspace,
                                    group_out, stream);
        for (const std::uint32_t page : group.pages) { cache.unpin(page); }
    }
    const std::vector<std::uint8_t> grouped_bytes = read_bytes(grouped_out_tensor, stream);

    check(cache.restore_count() > restores_before,
          "the selected host pages were not paged back in");
    check(cache.spill_count() >= 4, "the forced-spill scenario did not spill pages");

    check(grouped_bytes.size() == reference_bytes.size(), "grouped output size mismatch");
    check(std::memcmp(grouped_bytes.data(), reference_bytes.data(), reference_bytes.size()) == 0,
          "grouped host-tier attention output is not byte-identical to the all-resident oracle");
    for (std::uint32_t page = 0; page < kLogical; ++page) {
        if (cache.state(page) == KvPageState::Unwritten) {
            check(false, "a written logical page reverted to unwritten");
        }
    }
    cache.validate_invariants();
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

    DeviceContext context(0);
    (void)context;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::cerr << "cudaStreamCreateWithFlags failed\n";
        return 1;
    }

    int result = 0;
    try {
        result = run(stream);
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        result = 1;
    }

    (void)cudaStreamSynchronize(stream);
    (void)cudaStreamDestroy(stream);
    return result == 0 ? 0 : 1;
}
