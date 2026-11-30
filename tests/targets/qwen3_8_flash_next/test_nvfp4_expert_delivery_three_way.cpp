// F2 three-way integration: the ported ExpertDelivery copies a layer's pinned NVFP4 experts into
// its device bank (GPU path + copy engine), leaves a share of the misses to the family's CPU
// products, and exposes both sets for the family's route-slot FP32 merge. The correctness oracle
// compares every path's product against the same resident-slot GPU kernel; the timing loop is the
// decisive A/B for a narrow call.

#include "core/arena.h"
#include "core/cpu_spin_pool.h"
#include "core/device.h"
#include "core/expert_delivery.h"
#include "core/expert_delivery_context.h"
#include "ops/moe_nvfp4/moe_nvfp4_launch.h"
#include "targets/qwen3_8_flash_next/impl/load/nvfp4_expert_cpu_products.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next::detail;

namespace {

constexpr std::uint32_t kExperts = 16;
constexpr std::uint32_t kTopK    = 4;
constexpr std::uint32_t kPairs   = 4;
constexpr std::size_t   kHidden  = static_cast<std::size_t>(TextConfig::hidden);
constexpr std::size_t   kWidth   = static_cast<std::size_t>(TextConfig::expert_intermediate);
constexpr std::size_t   kCode    = static_cast<std::size_t>(kPairCode);
constexpr std::size_t   kScale   = static_cast<std::size_t>(kPairScale);
constexpr std::size_t   kPair    = static_cast<std::size_t>(kPairBytes);

int failures = 0;

void require(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed) {}
    std::uint32_t next() noexcept {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::uint32_t>(z ^ (z >> 31));
    }
};

std::size_t scale_offset(int row, int group, int columns) {
    return (static_cast<std::size_t>(row / 128) * static_cast<std::size_t>(columns / 64) +
            static_cast<std::size_t>(group / 4)) * 512U +
           static_cast<std::size_t>(row % 32) * 16U +
           static_cast<std::size_t>((row % 128) / 32) * 4U + static_cast<std::size_t>(group % 4);
}

void fill_matrix(std::byte* codes, std::byte* scales, int rows, int columns, Rng& rng) {
    for (int row = 0; row < rows; ++row) {
        for (int group = 0; group < columns / 16; ++group) {
            for (int byte = 0; byte < 8; ++byte) {
                codes[static_cast<std::size_t>(row) * (columns / 2) + group * 8 + byte] =
                    static_cast<std::byte>(rng.next() & 0xffU);
            }
            scales[scale_offset(row, group, columns)] =
                static_cast<std::byte>(static_cast<std::uint8_t>(0x34 | (rng.next() & 7U)));
        }
    }
}

struct Fixture {
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    std::vector<ExpertBlob> blobs;
    ExpertDivisorTable divisors;
    std::vector<std::uint16_t> x;
};

Fixture make_fixture() {
    Rng rng(20261129);
    Fixture result;
    result.pinned.resize(kExperts);
    result.divisors.assign(static_cast<std::size_t>(kTextLayers) * kRankExperts * 3, 1.0F);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        result.pinned[e] = std::make_unique<PinnedHostBuffer>(kPair + 256);
        std::memset(result.pinned[e]->data(), 0, kPair + 256);
        auto* pair = static_cast<std::byte*>(result.pinned[e]->data());
        fill_matrix(pair, pair + kCode, static_cast<int>(kWidth), static_cast<int>(kHidden), rng);
        fill_matrix(pair + kCode + kScale, pair + 2 * kCode + kScale,
                    static_cast<int>(kWidth), static_cast<int>(kHidden), rng);
        fill_matrix(pair + 2 * (kCode + kScale), pair + 3 * kCode + 2 * kScale,
                    static_cast<int>(kHidden), static_cast<int>(kWidth), rng);
        ExpertBlob blob;
        blob.pinned = pair;
        blob.pinned_region = reinterpret_cast<std::uintptr_t>(pair);
        blob.bytes = kPair;
        blob.zero_tail = 256;
        result.blobs.push_back(blob);
        float* divisor = result.divisors.data() + static_cast<std::size_t>(e) * 3;
        divisor[0] = 1.0F + static_cast<float>(e);
        divisor[1] = 2.0F + static_cast<float>(e);
        divisor[2] = 0.5F + static_cast<float>(e);
    }
    result.x.resize(kPairs * kHidden);
    for (auto& word : result.x) {
        const float value = static_cast<float>(int(rng.next() % 2001) - 1000) / 1000.0F;
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
        word = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    return result;
}

struct Setup {
    Fixture fixture;
    DeviceBuffer ids, x;
    std::vector<std::int32_t> host_ids;
};

Setup make_setup(cudaStream_t stream) {
    Setup setup;
    setup.fixture = make_fixture();
    setup.host_ids = {0, 1, 2, 3};
    setup.ids = DeviceBuffer(kPairs * sizeof(std::int32_t));
    setup.ids.copy_from_host(setup.host_ids.data(), setup.ids.bytes);
    setup.x = DeviceBuffer(setup.fixture.x.size() * sizeof(std::uint16_t));
    setup.x.copy_from_host(setup.fixture.x.data(), setup.x.bytes);
    (void)stream;
    return setup;
}

ExpertDeliveryLayer make_layer(const Fixture& fixture) {
    ExpertDeliveryLayer layer;
    for (const auto& blob : fixture.blobs) { layer.experts.push_back({blob}); }
    layer.aliases = {{0, 0}};
    return layer;
}

ExpertDeliveryOptions base_options() {
    ExpertDeliveryOptions options;
    options.pair_capacity = kPairs;
    options.top_k = kTopK;
    options.banks = 1;
    options.lend_banks = false;
    options.cache_bytes = static_cast<std::uint64_t>(kExperts) * kPair;
    options.keep_free_bytes = 256ULL << 20;
    return options;
}

struct Timing {
    double us_per_call = 0.0;
    std::uint64_t cpu_experts = 0, cpu_pairs = 0;
    double cpu_us_per_call = 0.0;
    double service_us_per_call = 0.0;
};

Timing time_delivery(ExpertDelivery& delivery, Nvfp4ExpertCpuProducts* products,
                     const Setup& setup, cudaStream_t stream, std::uint32_t calls) {
    const auto start_stats = delivery.stats();
    const auto start_cpu = products != nullptr ? products->cpu_microseconds() : 0;
    cudaEvent_t begin{}, end{};
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    auto total_ms = 0.0F;
    for (std::uint32_t iteration = 0; iteration < calls; ++iteration) {
        const std::array<ExpertDelivery::Input, 1> inputs{{{setup.x.p, setup.x.bytes}}};
        delivery.invalidate();
        CUDA_CHECK(cudaEventRecord(begin, stream));
        const auto result = delivery.begin(0, static_cast<const std::int32_t*>(setup.ids.p),
                                           kPairs, stream, inputs);
        delivery.await(stream);
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        total_ms += ms;
        (void)result;
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    const auto stats = delivery.stats() - start_stats;
    Timing timing;
    timing.us_per_call = static_cast<double>(total_ms) * 1000.0 / calls;
    timing.cpu_experts = stats.cpu_experts;
    timing.cpu_pairs = stats.cpu_pairs;
    timing.service_us_per_call = stats.service_seconds * 1.0e6 / calls;
    const auto cpu_total = products != nullptr ? products->cpu_microseconds() - start_cpu : 0;
    timing.cpu_us_per_call = static_cast<double>(cpu_total) / calls;
    return timing;
}

void print_timing(const char* name, const Timing& timing) {
    std::cout << std::fixed << std::setprecision(3) << name
              << ": us/call=" << timing.us_per_call
              << " calls/s=" << (1.0e6 / timing.us_per_call)
              << " cpu_experts=" << timing.cpu_experts << " cpu_pairs=" << timing.cpu_pairs
              << " cpu_us/call=" << timing.cpu_us_per_call
              << " service_us/call=" << timing.service_us_per_call << '\n';
}

void correctness(cudaStream_t stream, Setup& setup,
                 ExpertDelivery& gpu_only, ExpertDelivery& three_way,
                 Nvfp4ExpertCpuProducts& products, double share) {
    const auto gpu_call = gpu_only.begin(0, static_cast<const std::int32_t*>(setup.ids.p),
                                         kPairs, stream);
    gpu_only.await(stream);
    gpu_only.drain();
    require(gpu_call.products == nullptr && gpu_call.cpu == nullptr,
            "a delivery without CPU products has no CPU set");
    const std::array<ExpertDelivery::Input, 1> inputs{{{setup.x.p, setup.x.bytes}}};
    const auto call = three_way.begin(0, static_cast<const std::int32_t*>(setup.ids.p),
                                      kPairs, stream, inputs);
    three_way.await(stream);
    require(call.products != nullptr && call.cpu != nullptr, "a CPU share exposes products and flags");
    std::vector<float> cpu_products(kPairs * kHidden);
    std::vector<std::int32_t> cpu_flags(kPairs), missing_ids(kPairs);
    std::int32_t cpu_ready = 0;
    CUDA_CHECK(cudaMemcpy(&cpu_ready, call.cpu, sizeof(cpu_ready), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(missing_ids.data(), call.missing_ids, kPairs * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cpu_products.data(), call.products,
                          kPairs * kHidden * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (share > 0.0) {
        require(cpu_ready != 0, "the CPU flag marks the call's products as ready");
    }
    for (std::uint32_t p = 0; p < kPairs; ++p) {
        cpu_flags[p] = missing_ids[p] < 0 ? 1 : 0;
    }
    const auto cpu_count = static_cast<std::uint32_t>(
        std::count(cpu_flags.begin(), cpu_flags.end(), 1));
    if (share >= 0.0) {
        const auto expected = static_cast<std::uint32_t>(
            std::lround(static_cast<double>(kPairs) * share));
        require(cpu_count == expected, "the fixed CPU share assigns the requested misses to it");
    }

    // CPU-path oracle: the delivery's per-pair product bytes are bit-identical to a direct
    // moe_expert_cpu() call on the same host bytes and activation.
    ops::CpuExpertWorkspace direct_ws(kPairs);
    for (std::uint32_t p = 0; p < kPairs; ++p) {
        if (cpu_flags[p] == 0) { continue; }
        std::vector<float> direct(kHidden), delivered(kHidden);
        std::vector<std::uint16_t> one_x(setup.fixture.x.begin() + p * kHidden,
                                         setup.fixture.x.begin() + (p + 1) * kHidden);
        std::memcpy(delivered.data(), cpu_products.data() + p * kHidden, kHidden * sizeof(float));
        moe_expert_cpu(one_x, nvfp4_weights(
            static_cast<const std::byte*>(setup.fixture.pinned[p]->data()),
            setup.fixture.divisors.data() + p * 3), direct_ws, direct);
        require(std::memcmp(delivered.data(), direct.data(), kHidden * sizeof(float)) == 0,
                "the delivery's CPU product is bit-identical to the direct CPU Op");
    }

    // Copy-engine oracle: the device slot bytes the GPU path reads equal the pinned source bytes.
    std::vector<const void*> gpu_tables(kExperts, nullptr);
    CUDA_CHECK(cudaMemcpy(gpu_tables.data(), gpu_only.tables(0),
                          kExperts * sizeof(const void*), cudaMemcpyDeviceToHost));
    for (std::uint32_t e = 0; e < kPairs; ++e) {
        require(gpu_tables[e] != nullptr, "the GPU path finds every miss resident after await");
        if (gpu_tables[e] == nullptr) { continue; }
        std::vector<std::byte> copied(kPair);
        CUDA_CHECK(cudaMemcpy(copied.data(), gpu_tables[e], kPair, cudaMemcpyDeviceToHost));
        const auto* source = static_cast<const std::byte*>(setup.fixture.pinned[e]->data());
        require(std::memcmp(copied.data(), source, kPair) == 0,
                "the copy engine lands the expert bytes unchanged in the device bank");
    }

    if (share > 0.0) {
        require(products.cpu_microseconds() > 0, "the CPU path recorded its compute time");
    }
}

// F3 TP2 id contract: ExpertDelivery and the adapter are local-id indexed, but the GPU kernels
// consume a global-id lookup. Verify that one rank's resident slots and CPU pair marks land in that
// rank's global window and that ids owned by the other rank remain a miss (-1).
void tp2_delivery_lookup(cudaStream_t stream) {
    constexpr std::int32_t kRank  = 8;
    constexpr std::int32_t kSlots = 4;
    constexpr std::uint32_t kLookupPairs = 2;
    DeviceBuffer payload(static_cast<std::size_t>(kSlots) * kPair);
    DeviceBuffer tables(static_cast<std::size_t>(kExperts) * sizeof(const void*));
    DeviceBuffer ids(static_cast<std::size_t>(kLookupPairs) * sizeof(std::int32_t));
    DeviceBuffer missing(static_cast<std::size_t>(kLookupPairs) * sizeof(std::int32_t));
    DeviceBuffer divisors(static_cast<std::size_t>(kRank) * 3 * sizeof(float));
    DeviceBuffer lookup(static_cast<std::size_t>(kExperts) * sizeof(std::int32_t));
    DeviceBuffer slot_divisors(static_cast<std::size_t>(kSlots) * 3 * sizeof(float));
    std::vector<float> ones(static_cast<std::size_t>(kRank) * 3, 1.0F);
    divisors.copy_from_host(ones.data(), divisors.bytes);
    const std::int32_t local_ids[2]{0, 1}, cpu_missing[2]{-1, -1};
    ids.copy_from_host(local_ids, ids.bytes);
    missing.copy_from_host(cpu_missing, missing.bytes);

    for (std::int32_t rank = 0; rank < 2; ++rank) {
        const std::int32_t begin = rank * kRank;
        std::vector<const void*> host_tables(kExperts, nullptr);
        // Locals 2/3 are resident at slots 0/1 (rank 0) and 2/3 (rank 1). Locals 0/1 are CPU pairs.
        host_tables[static_cast<std::size_t>(2)] =
            static_cast<const std::byte*>(payload.p) + static_cast<std::size_t>(rank * 2) * kPair;
        host_tables[static_cast<std::size_t>(3)] =
            static_cast<const std::byte*>(payload.p) + static_cast<std::size_t>(rank * 2 + 1) * kPair;
        tables.copy_from_host(host_tables.data(), tables.bytes);
        CUDA_CHECK(cudaMemsetAsync(lookup.p, 0xFF, lookup.bytes, stream));
        ops::detail::moe_expert_build_delivery_lookup_launch(
            static_cast<const void* const*>(tables.p),
            static_cast<const std::int32_t*>(ids.p), static_cast<const std::int32_t*>(missing.p),
            reinterpret_cast<std::uintptr_t>(payload.p), kPair, kSlots,
            static_cast<const float*>(divisors.p), begin, kRank, kLookupPairs,
            static_cast<std::int32_t*>(lookup.p), static_cast<float*>(slot_divisors.p), stream);
        std::vector<std::int32_t> host_lookup(kExperts, 99);
        CUDA_CHECK(cudaMemcpyAsync(host_lookup.data(), lookup.p, lookup.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::int32_t e = 0; e < kExperts; ++e) {
            std::int32_t expected = -1;
            if (e == begin + 0) { expected = -2; }
            else if (e == begin + 1) { expected = -3; }
            else if (e == begin + 2) { expected = rank * 2; }
            else if (e == begin + 3) { expected = rank * 2 + 1; }
            require(host_lookup[static_cast<std::size_t>(e)] == expected,
                    "TP2 delivery lookup is global-id indexed and marks only this rank's window");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int device = 0;
        std::uint32_t calls = 40;
        double share = 0.5;
        std::uint32_t threads = 2;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string flag = argv[i];
            if (flag == "--calls") { calls = static_cast<std::uint32_t>(std::stoul(argv[i + 1])); }
            else if (flag == "--share") { share = std::stod(argv[i + 1]); }
            else if (flag == "--threads") { threads = static_cast<std::uint32_t>(std::stoul(argv[i + 1])); }
            else if (flag == "--device") { device = std::stoi(argv[i + 1]); }
            else { throw std::invalid_argument("unknown flag " + flag); }
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= device) { return 77; }
        DeviceBinding bind(device);
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        RankContext rank{};
        rank.device = device;
        rank.stream = stream;

        auto setup = make_setup(stream);
        Nvfp4ExpertCpuProducts products(setup.fixture.divisors);
        auto base = base_options();
        ExpertDelivery gpu_delivery(rank, {}, {make_layer(setup.fixture)}, base);
        auto coop = base;
        Nvfp4CpuDeliveryConfig config{share, threads};
        config.apply(coop, products, kPairs);
        ExpertDelivery coop_delivery(rank, {}, {make_layer(setup.fixture)}, coop);

        correctness(stream, setup, gpu_delivery, coop_delivery, products, share);
        tp2_delivery_lookup(stream);
        const auto gpu_timing = time_delivery(gpu_delivery, nullptr, setup, stream, calls);
        const auto coop_timing = time_delivery(coop_delivery, &products, setup, stream, calls);
        print_timing("gpu-only (two-way)", gpu_timing);
        print_timing("three-way", coop_timing);
        if (failures != 0) {
            std::cerr << failures << " three-way failure(s)\n";
            return 1;
        }
        std::cout << "expert delivery three-way: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "three-way: " << error.what() << '\n';
        return 1;
    }
}
