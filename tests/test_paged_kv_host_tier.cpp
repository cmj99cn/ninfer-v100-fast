// Verbatim KV page spill/restore. Every plane's bytes must survive D2H then H2D unchanged, and
// the host slab must hold exactly the original device page bytes.

#include "core/device.h"
#include "core/paged_kv_cache.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

struct PlannedPagedCache {
    ninfer::PagedKVPoolLayout layout;
    std::size_t bytes = 0;
};

PlannedPagedCache
plan_paged_cache(std::uint32_t pages, std::uint32_t logical_pages, std::int32_t rows,
                 std::vector<ninfer::PagedKVPlaneSpec> planes,
                 ninfer::PagedKVPlaneOrder order = ninfer::PagedKVPlaneOrder::PageMajor) {
    ninfer::LayoutBuilder builder;
    auto layout = ninfer::plan_paged_kv_pool(builder, {.page_group_count      = pages,
                                                       .logical_page_capacity = logical_pages,
                                                       .table_rows            = rows,
                                                       .plane_order           = order,
                                                       .planes                = std::move(planes)});
    return PlannedPagedCache{std::move(layout), builder.finish(256)};
}

unsigned char pattern_byte(std::size_t index, std::uint32_t seed) {
    return static_cast<unsigned char>(((index * 131u) + (seed * 17u) + (index >> 8)) ^ 0x5au);
}

void fill_pattern(std::vector<unsigned char>& bytes, std::uint32_t seed) {
    for (std::size_t i = 0; i < bytes.size(); ++i) { bytes[i] = pattern_byte(i, seed); }
}

int fill_device_planes(ninfer::PagedKVPool& pool, cudaStream_t stream) {
    for (std::size_t i = 0; i < pool.plane_count(); ++i) {
        const ninfer::Tensor& plane = pool.plane(i);
        std::vector<unsigned char> bytes(plane.bytes());
        fill_pattern(bytes, static_cast<std::uint32_t>(i + 1));
        const cudaError_t err =
            cudaMemcpyAsync(plane.data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            std::cerr << "plane fill copy failed: " << cudaGetErrorString(err) << '\n';
            return 1;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            std::cerr << "plane fill sync failed\n";
            return 1;
        }
    }
    return 0;
}

int snapshot_planes(const ninfer::PagedKVPool& pool, cudaStream_t stream,
                    std::vector<std::vector<unsigned char>>& image) {
    image.clear();
    image.reserve(pool.plane_count());
    for (std::size_t i = 0; i < pool.plane_count(); ++i) {
        const ninfer::Tensor& plane = pool.plane(i);
        std::vector<unsigned char> bytes(plane.bytes());
        const cudaError_t err =
            cudaMemcpyAsync(bytes.data(), plane.data, bytes.size(), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
            std::cerr << "plane snapshot copy failed: " << cudaGetErrorString(err) << '\n';
            return 1;
        }
        image.push_back(std::move(bytes));
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::cerr << "plane snapshot sync failed\n";
        return 1;
    }
    return 0;
}

int expect_equal(const void* actual, const void* expected, std::size_t bytes, const char* label) {
    if (std::memcmp(actual, expected, bytes) == 0) { return 0; }
    std::cerr << label << " is not byte-identical\n";
    return 1;
}

// Extracts one page's expected host-slab image from a full-plane device snapshot using only the
// published plane order/extents, independent of the production copy layout.
std::vector<unsigned char>
expected_host_page(const std::vector<ninfer::PagedKVPlaneSpec>& planes,
                   ninfer::PagedKVPlaneOrder order, std::uint32_t physical_pages,
                   const std::vector<std::vector<unsigned char>>& image, std::int32_t page_id) {
    std::vector<unsigned char> out;
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const ninfer::PagedKVPlaneSpec& spec = planes[i];
        const std::size_t leading  = static_cast<std::size_t>(spec.leading_extent);
        const std::size_t heads    = static_cast<std::size_t>(spec.head_extent);
        const std::size_t run_bytes =
            leading * static_cast<std::size_t>(ninfer::kPagedKVPageSize) *
            static_cast<std::size_t>(ninfer::dtype_size(spec.dtype));
        const std::size_t page = static_cast<std::size_t>(page_id);
        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t run_index = order == ninfer::PagedKVPlaneOrder::PageMajor
                                              ? h + heads * page
                                              : page + static_cast<std::size_t>(physical_pages) * h;
            const auto* begin = image[i].data() + run_bytes * run_index;
            out.insert(out.end(), begin, begin + run_bytes);
        }
    }
    return out;
}

int run_case(const char* label, ninfer::PagedKVPlaneOrder order,
             std::vector<ninfer::PagedKVPlaneSpec> planes) {
    auto planned = plan_paged_cache(4, 4, 1, std::move(planes), order);
    ninfer::DeviceArena arena(planned.bytes);
    ninfer::PagedKVPool pool({arena.base(), arena.capacity()}, planned.layout);
    ninfer::PagedKVHostTier tier(pool, 3);

    int failures = fill_device_planes(pool, nullptr);
    std::vector<std::vector<unsigned char>> before;
    failures += snapshot_planes(pool, nullptr, before);

    const std::int32_t pages[]     = {1, 3};
    const std::uint32_t slots[]    = {2, 0};
    constexpr std::size_t kPages   = 2;
    const std::size_t page_bytes   = pool.per_page_bytes();
    std::vector<std::vector<unsigned char>> expected(kPages);
    for (std::size_t k = 0; k < kPages; ++k) {
        expected[k] = expected_host_page(planned.layout.spec.planes, order,
                                         pool.page_group_count(), before, pages[k]);
    }

    for (std::size_t k = 0; k < kPages; ++k) {
        if (!tier.spill_page_to_host(pages[k], slots[k], nullptr)) {
            std::cerr << label << ": spill failed\n";
            return failures + 1;
        }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        std::cerr << label << ": spill sync failed\n";
        return failures + 1;
    }

    for (std::size_t k = 0; k < kPages; ++k) {
        failures += expect_equal(tier.host_page_data(slots[k]), expected[k].data(), page_bytes,
                                 label);
        if (tier.residency(pages[k]) != ninfer::PagedKVResidency::Host) {
            ++failures;
            std::cerr << label << ": spilled page did not become host-resident\n";
        }
    }

    for (std::size_t k = 0; k < kPages; ++k) {
        std::vector<unsigned char> mutation(page_bytes);
        fill_pattern(mutation, static_cast<std::uint32_t>(100 + k));
        if (!pool.copy_page_h2d(mutation.data(), pages[k], nullptr)) {
            std::cerr << label << ": mutation failed\n";
            return failures + 1;
        }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        std::cerr << label << ": mutation sync failed\n";
        return failures + 1;
    }
    std::vector<std::vector<unsigned char>> mutated;
    failures += snapshot_planes(pool, nullptr, mutated);
    bool changed = false;
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (std::memcmp(before[i].data(), mutated[i].data(), before[i].size()) != 0) {
            changed = true;
        }
    }
    if (!changed) {
        ++failures;
        std::cerr << label << ": mutation did not alter device bytes\n";
    }

    for (std::size_t k = kPages; k-- > 0;) {
        if (!tier.restore_page_from_host(pages[k], slots[k], nullptr)) {
            std::cerr << label << ": restore failed\n";
            return failures + 1;
        }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        std::cerr << label << ": restore sync failed\n";
        return failures + 1;
    }
    std::vector<std::vector<unsigned char>> after;
    failures += snapshot_planes(pool, nullptr, after);

    if (after.size() != before.size()) {
        ++failures;
        std::cerr << label << ": plane image size changed\n";
    } else {
        for (std::size_t i = 0; i < before.size(); ++i) {
            failures += expect_equal(after[i].data(), before[i].data(), before[i].size(), label);
        }
    }
    for (std::size_t k = 0; k < kPages; ++k) {
        failures += expect_equal(tier.host_page_data(slots[k]), expected[k].data(), page_bytes,
                                 label);
        if (tier.residency(pages[k]) != ninfer::PagedKVResidency::Device) {
            ++failures;
            std::cerr << label << ": restored page did not become device-resident\n";
        }
    }
    if (tier.spill_count() != kPages || tier.restore_count() != kPages) {
        ++failures;
        std::cerr << label << ": spill/restore counters are wrong\n";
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

    ninfer::DeviceContext ctx(0);
    (void)ctx;

    int failures = 0;
    failures += run_case("int8 page-major",
                         ninfer::PagedKVPlaneOrder::PageMajor,
                         {{ninfer::DType::I8, 64, 2},
                          {ninfer::DType::I8, 64, 2},
                          {ninfer::DType::FP16, 1, 2},
                          {ninfer::DType::FP16, 1, 2}});
    failures += run_case("bf16 page-major",
                         ninfer::PagedKVPlaneOrder::PageMajor,
                         {{ninfer::DType::BF16, 64, 2}, {ninfer::DType::BF16, 64, 2}});
    failures += run_case("bf16 head-major",
                         ninfer::PagedKVPlaneOrder::HeadMajor,
                         {{ninfer::DType::BF16, 32, 4}, {ninfer::DType::BF16, 32, 4}});

    if (failures == 0) {
        std::cout << "All paged KV host tier tests passed.\n";
        return 0;
    }
    std::cerr << failures << " paged KV host tier check(s) failed.\n";
    return 1;
}
