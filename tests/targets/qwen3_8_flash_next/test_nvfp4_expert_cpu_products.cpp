// F2 oracle: the family's NVFP4 ExpertCpuProducts adapter must reproduce the committed CPU Op's
// per-expert output bit for bit, scatter it by route slot, and merge it in FP32 slot order.

#include "core/cpu_spin_pool.h"
#include "ninfer/ops/moe_expert_cpu.h"
#include "targets/qwen3_8_flash_next/impl/load/nvfp4_expert_cpu_products.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next::detail;

namespace {

constexpr std::size_t kHidden  = static_cast<std::size_t>(TextConfig::hidden);
constexpr std::size_t kWidth   = static_cast<std::size_t>(TextConfig::expert_intermediate);
constexpr std::size_t kCode    = static_cast<std::size_t>(kPairCode);
constexpr std::size_t kScale   = static_cast<std::size_t>(kPairScale);
constexpr std::size_t kPair    = static_cast<std::size_t>(kPairBytes);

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
    const std::size_t groups = static_cast<std::size_t>(columns / 16);
    for (int row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < groups; ++group) {
            for (int byte = 0; byte < 8; ++byte) {
                codes[static_cast<std::size_t>(row) * (columns / 2) + group * 8 + byte] =
                    static_cast<std::byte>(rng.next() & 0xffU);
            }
            const float value = 0.5F + static_cast<float>(rng.next() % 64) / 64.0F;
            const std::uint8_t exponent = static_cast<std::uint8_t>(value >= 1.0F ? 0x38 : 0x34);
            scales[scale_offset(row, static_cast<int>(group), columns)] =
                static_cast<std::byte>(static_cast<std::uint8_t>(exponent | (rng.next() & 7U)));
        }
    }
}

struct Fixture {
    std::vector<std::vector<std::byte>> blobs;
    std::vector<std::array<float, 3>> divisors;
};

Fixture make_fixture(std::uint32_t layers, std::uint32_t experts, std::uint64_t seed) {
    Rng rng(seed);
    Fixture result;
    result.blobs.resize(static_cast<std::size_t>(layers) * experts,
                        std::vector<std::byte>(kPair, std::byte{0}));
    result.divisors.resize(static_cast<std::size_t>(layers) * experts);
    for (std::size_t index = 0; index < result.blobs.size(); ++index) {
        auto& pair = result.blobs[index];
        fill_matrix(pair.data(), pair.data() + kCode, static_cast<int>(kWidth),
                    static_cast<int>(kHidden), rng);
        fill_matrix(pair.data() + kCode + kScale, pair.data() + 2 * kCode + kScale,
                    static_cast<int>(kWidth), static_cast<int>(kHidden), rng);
        fill_matrix(pair.data() + 2 * (kCode + kScale),
                    pair.data() + 3 * kCode + 2 * kScale, static_cast<int>(kHidden),
                    static_cast<int>(kWidth), rng);
        float* divisor = result.divisors[index].data();
        divisor[0] = 1.0F + static_cast<float>(index % 3);
        divisor[1] = 2.0F + static_cast<float>(index % 5);
        divisor[2] = 0.5F + static_cast<float>(index % 7);
    }
    return result;
}

ExpertDivisorTable divisor_table(const Fixture& fixture) {
    ExpertDivisorTable table(static_cast<std::size_t>(kTextLayers) * kRankExperts * 3, 1.0F);
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        for (std::size_t expert = 0; expert < kRankExperts; ++expert) {
            const std::size_t source = layer * 2 + expert;
            if (source >= fixture.divisors.size()) { continue; }
            std::memcpy(table.data() + (layer * kRankExperts + expert) * 3,
                        fixture.divisors[source].data(), 3 * sizeof(float));
        }
    }
    return table;
}

std::vector<std::uint16_t> make_input(std::size_t pairs, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<std::uint16_t> x(pairs * kHidden);
    for (auto& word : x) {
        const float value = static_cast<float>(int(rng.next() % 2001) - 1000) / 1000.0F;
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
        word = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    return x;
}

void adapter_matches_op() {
    const auto fixture = make_fixture(2, 2, 91);
    Nvfp4ExpertCpuProducts products(divisor_table(fixture));

    const std::vector<std::int32_t> ids{0, 1, 0, 1, 0, 1};
    const std::vector<std::int32_t> experts{0, 1};
    const auto x = make_input(ids.size(), 517);
    std::vector<float> actual(ids.size() * kHidden, -1.0F);
    std::vector<std::vector<const std::byte*>> blobs{
        {fixture.blobs[0].data()}, {fixture.blobs[1].data()}};

    ExpertCpuProducts::Work work;
    work.layer = 0;
    work.experts = experts;
    work.blobs = blobs;
    work.ids = ids;
    work.inputs = reinterpret_cast<const std::byte*>(x.data());
    work.products = reinterpret_cast<std::byte*>(actual.data());
    work.pool = nullptr;

    const auto done = products.compute(work);
    require(done.bytes == actual.size() * sizeof(float), "compute reports the pairs' product bytes");
    require(done.microseconds > 0.0, "compute reports a positive product time");

    ops::CpuExpertWorkspace workspace(static_cast<std::uint32_t>(ids.size()));
    std::vector<float> reference(ids.size() * kHidden, -1.0F);
    for (const std::int32_t expert : experts) {
        std::vector<std::uint32_t> slots;
        for (std::size_t p = 0; p < ids.size(); ++p) {
            if (ids[p] == expert) { slots.push_back(static_cast<std::uint32_t>(p)); }
        }
        std::vector<std::uint16_t> expert_input(slots.size() * kHidden);
        for (std::size_t s = 0; s < slots.size(); ++s) {
            std::memcpy(expert_input.data() + s * kHidden, x.data() + slots[s] * kHidden,
                        kHidden * sizeof(std::uint16_t));
        }
        std::vector<float> output(slots.size() * kHidden);
        moe_expert_cpu(expert_input, nvfp4_weights(fixture.blobs[expert].data(),
                       fixture.divisors[expert].data()), workspace, output);
        for (std::size_t s = 0; s < slots.size(); ++s) {
            std::memcpy(reference.data() + slots[s] * kHidden, output.data() + s * kHidden,
                        kHidden * sizeof(float));
        }
    }
    require(std::memcmp(actual.data(), reference.data(), actual.size() * sizeof(float)) == 0,
            "adapter products are bit-identical to the direct CPU Op with slot scattering");

    // The pool path must be equally exact: workers claim jobs by index, not by modulo thread id.
    CpuSpinPool pool(3, false);
    std::fill(actual.begin(), actual.end(), -1.0F);
    work.pool = &pool;
    (void)products.compute(work);
    require(std::memcmp(actual.data(), reference.data(), actual.size() * sizeof(float)) == 0,
            "pooled adapter products are bit-identical to the direct CPU Op");
}

void merge_matches_slot_order() {
    constexpr std::uint32_t tokens = 3, top_k = 2;
    const std::size_t entries = tokens * top_k;
    std::vector<float> products(entries * kHidden);
    std::vector<float> coefficients(entries);
    std::vector<std::int32_t> cpu(entries, 0);
    std::vector<float> total(tokens * kHidden, 0.25F), reference = total;
    Rng rng(29);
    for (std::size_t p = 0; p < entries; ++p) {
        coefficients[p] = static_cast<float>(rng.next() % 100) / 100.0F;
        for (std::size_t h = 0; h < kHidden; ++h) {
            products[p * kHidden + h] = static_cast<float>(int(rng.next() % 2001) - 1000) / 100.0F;
        }
    }
    for (const std::size_t p : {std::size_t{1}, std::size_t{2}, std::size_t{5}}) { cpu[p] = 1; }
    merge_cpu_products(products, cpu, coefficients, total, tokens, top_k);
    for (std::size_t p = 0; p < entries; ++p) {
        if (cpu[p] == 0) { continue; }
        for (std::size_t h = 0; h < kHidden; ++h) {
            reference[(p / top_k) * kHidden + h] += products[p * kHidden + h] * coefficients[p];
        }
    }
    require(std::memcmp(total.data(), reference.data(), total.size() * sizeof(float)) == 0,
            "CPU products merge in route-slot order into one FP32 accumulator");
}

void config_wiring() {
    const auto fixture = make_fixture(1, 1, 7);
    Nvfp4ExpertCpuProducts products(divisor_table(fixture));
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) { require(products.supports(layer), "all routed layers are supported"); }
    require(!products.supports(kTextLayers), "a layer past the text layers is not supported");

    ExpertDeliveryOptions options;
    Nvfp4CpuDeliveryConfig config;
    require(!config.balance() && config.fixed_share() == 0.0, "default share is all-GPU");
    config.apply(options, products, 8);
    require(options.cpu.products == &products, "the adapter is the delivery's CPU products");
    require(options.cpu.share == 0.0 && !options.cpu.balance, "a zero share keeps GPU-only behavior");
    require(options.cpu.threads == 0, "zero threads selects the pool default");
    require(options.cpu.input_bytes == 8 * kHidden * 2 && options.cpu.product_bytes == 8 * kHidden * 4,
            "CPU buffers are sized per pair capacity");

    config.share = -1.0;
    config.apply(options, products, 8);
    require(config.balance() && options.cpu.balance && options.cpu.share == 0.0,
            "auto selects the fitted share");
    config.share = 0.5;
    config.threads = 4;
    config.apply(options, products, 8);
    require(options.cpu.share == 0.5 && options.cpu.threads == 4 && !options.cpu.balance,
            "a fixed share and thread count reach the options");
}

// TP2 id contract: the family's divisor table and adapter are local-id indexed. A rank-1 global
// id (256..511) must be converted to a local id before it reaches the adapter; passing the global
// id selects no expert and produces no product. Each rank's product must use that rank's divisors.
void tp2_local_id_contract() {
    const auto fixture = make_fixture(1, 4, 20261129);
    const auto x = make_input(2, 733);
    std::vector<float> rank_product[2] = {
        std::vector<float>(2 * kHidden, -1.0F), std::vector<float>(2 * kHidden, -1.0F)};
    for (std::uint32_t rank = 0; rank < 2; ++rank) {
        ExpertDivisorTable table(static_cast<std::size_t>(kTextLayers) * kRankExperts * 3, 1.0F);
        for (std::uint32_t local = 0; local < 2; ++local) {
            std::memcpy(table.data() + static_cast<std::size_t>(local) * 3,
                        fixture.divisors[rank * 2 + local].data(), 3 * sizeof(float));
        }
        Nvfp4ExpertCpuProducts products(std::move(table), ops::CpuExpertBackend::Automatic,
                                        rank * kRankExperts);
        const std::vector<std::int32_t> experts{0, 1};
        const std::vector<std::vector<const std::byte*>> blobs{
            {fixture.blobs[rank * 2].data()}, {fixture.blobs[rank * 2 + 1].data()}};

        // A rank-1 global id (expert_begin + local) never matches a local expert: the adapter
        // computes nothing. F3's global-to-local kernel must run before begin().
        const std::vector<std::int32_t> global_ids{
            static_cast<std::int32_t>(rank * kRankExperts),
            static_cast<std::int32_t>(rank * kRankExperts + 1)};
        ExpertCpuProducts::Work wrong;
        wrong.layer = 0;
        wrong.experts = experts;
        wrong.blobs = blobs;
        wrong.ids = global_ids;
        wrong.inputs = reinterpret_cast<const std::byte*>(x.data());
        wrong.products = reinterpret_cast<std::byte*>(rank_product[rank].data());
        if (rank == 1) {
            const auto done = products.compute(wrong);
            require(done.bytes == 0, "a rank-1 global id selects no local expert in the adapter");
        }

        const std::vector<std::int32_t> local_ids{0, 1};
        std::fill(rank_product[rank].begin(), rank_product[rank].end(), -1.0F);
        ExpertCpuProducts::Work right = wrong;
        right.ids = local_ids;
        const auto done = products.compute(right);
        require(done.bytes == 2 * kHidden * sizeof(float), "local ids produce both experts' products");

        ops::CpuExpertWorkspace workspace(1);
        for (std::uint32_t local = 0; local < 2; ++local) {
            std::vector<float> direct(kHidden);
            moe_expert_cpu(std::vector<std::uint16_t>(
                               x.begin() + static_cast<std::size_t>(local) * kHidden,
                               x.begin() + static_cast<std::size_t>(local + 1) * kHidden),
                           nvfp4_weights(fixture.blobs[rank * 2 + local].data(),
                                         fixture.divisors[rank * 2 + local].data()),
                           workspace, direct);
        require(std::memcmp(rank_product[rank].data() + local * kHidden, direct.data(),
                                 kHidden * sizeof(float)) == 0,
                     "each TP2 rank uses its own divisors for its local expert");
        }

        // F3: divisors_for accepts this rank's global ids as well as local ids. Passing rank 1's
        // 256..511 as work.experts must not throw and must select the same divisor row, so the two
        // representations of one expert produce the same product.
        std::vector<std::int32_t> global_experts(2);
        for (std::uint32_t local = 0; local < 2; ++local) {
            global_experts[local] = static_cast<std::int32_t>(rank * kRankExperts + local);
        }
        ExpertCpuProducts::Work global_work = right;
        global_work.experts = global_experts;
        global_work.ids = global_experts;
        std::vector<float> global_product(2 * kHidden, -1.0F);
        global_work.products = reinterpret_cast<std::byte*>(global_product.data());
        const auto global_done = products.compute(global_work);
        require(global_done.bytes == 2 * kHidden * sizeof(float),
                "a rank's global ids resolve to its local divisor rows without throwing");
        require(std::memcmp(global_product.data(), rank_product[rank].data(),
                            global_product.size() * sizeof(float)) == 0,
                "global and local ids select the same expert product on both ranks");
    }
    require(std::memcmp(rank_product[0].data(), rank_product[1].data(),
                        2 * kHidden * sizeof(float)) != 0,
            "the two ranks' products differ with their divisors");
}

} // namespace

int main() {
    adapter_matches_op();
    merge_matches_slot_order();
    config_wiring();
    tp2_local_id_contract();
    if (failures != 0) {
        std::cerr << failures << " NVFP4 CPU-product failure(s)\n";
        return 1;
    }
    std::cout << "nvfp4 expert CPU products: PASS\n";
    return 0;
}
