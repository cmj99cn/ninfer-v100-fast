// Upstream ExpertTier cases (verbatim policy under test) plus this fork's artifact byte oracle.
// The byte oracle proves a tier swap changes only residency: the pair the tier swaps in is read
// from the artifact byte-for-byte against an independent storage-layout reconstruction.

#include "artifact/reader.h"
#include "core/expert_tier.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace artifact = ninfer::artifact;
namespace cache = ninfer::targets::qwen3_8_flash_next::detail;
using ninfer::ExpertTier;
using ninfer::ExpertTierOptions;
using State = ExpertTier::State;

namespace {

int g_failures = 0;

void require(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++g_failures;
}

void close(float left, float right, const std::string& message) {
    require(std::fabs(left - right) <= 1e-3F,
            message + ": " + std::to_string(left) + " vs " + std::to_string(right));
}

// ---------------------------------------------------------------------------
// Upstream cases: the documented round, admission, settle and selection rules.
// ---------------------------------------------------------------------------

void tier_rounds() {
    ExpertTier tier({8}, {0}, ExpertTierOptions{.every = 2,
                                                .swaps = 1,
                                                .decay = 0.5F,
                                                .min_gain = 1.0F,
                                                .min_count = 1.0F,
                                                .gain_ratio = 1.0F});
    tier.set(0, 0, State::Held);
    tier.set_free(0, 0);
    tier.route(0, 7, 10.0F);

    require(tier.end_pass().empty(), "the first pass of a two-pass round swaps nothing");
    close(tier.count(0, 7), 10.0F, "the count survives a pass without a round");

    const auto swaps = tier.end_pass();
    require(swaps.size() == 1, "the round yields exactly one capped swap");
    require(swaps[0].layer == 0 && swaps[0].in == 7 && swaps[0].out == 0,
            "the round swaps the hottest routed expert into the coldest held slot");
    close(swaps[0].gain, 10.0F, "the swap reports the candidate's gain");
    close(tier.count(0, 7), 5.0F, "the round decays every count");

    ExpertTier free_tier({8}, {0}, ExpertTierOptions{.every = 1,
                                                     .swaps = 1,
                                                     .decay = 1.0F,
                                                     .min_gain = 1.0F,
                                                     .min_count = 1.0F,
                                                     .gain_ratio = 1.0F});
    free_tier.set(0, 0, State::Held);
    free_tier.set_free(0, 1);
    free_tier.route(0, 3, 4.0F);
    const auto free_swaps = free_tier.end_pass();
    require(free_swaps.size() == 1 && free_swaps[0].out == -1,
            "a free slot admits the hottest candidate without a victim");
}

void tier_admission() {
    ExpertTier tier({8}, {0});
    tier.set(0, 0, State::Held);
    tier.set(0, 1, State::Held);
    tier.set(0, 2, State::Held);
    tier.route(0, 0, 100.0F);
    tier.prompt(0, std::vector<std::uint32_t>(8, 0), 8.0F);
    tier.set_free(0, 0);

    const std::array<unsigned char, 8> none{};
    auto victim = tier.admission_victim(0, 7, 10.0F, none);
    require(victim.expert == 1, "admission picks the coldest held expert its call does not route");

    std::array<unsigned char, 8> busy{};
    busy[1] = 1;
    victim = tier.admission_victim(0, 7, 10.0F, busy);
    require(victim.expert == 2, "admission skips a held expert the call routes");

    busy[2] = 1;
    victim = tier.admission_victim(0, 7, 10.0F, busy);
    require(victim.expert == -1, "admission finds no victim whose gain rule is satisfied");
}

void tier_settle() {
    ExpertTier tier({8}, {0}, ExpertTierOptions{.every = 0,
                                                .swaps = 64,
                                                .decay = 0.95F,
                                                .min_gain = 2.0F,
                                                .min_count = 2.0F,
                                                .gain_ratio = 1.5F});
    tier.set(0, 0, State::Held);
    tier.set_free(0, 0);
    std::vector<std::uint32_t> prompt(8, 0);
    prompt[7] = 10;
    tier.prompt(0, prompt, 8.0F);

    const auto swaps = tier.settle();
    require(swaps.size() == 1, "settle produces the one swap the prompt's routes call for");
    require(swaps[0].layer == 0 && swaps[0].in == 7 && swaps[0].out == 0,
            "settle swaps the prompt's hottest expert into the held victim");
    close(swaps[0].gain, 10.0F, "settle reports the uncapped gain");
    close(tier.count(0, 7), 10.0F, "settle never decays counts");
}

// Independent oracle: enumerate candidate/victim pairs from the documented rule with exhaustive
// sorts, rather than the production selection, then take the best disjoint swaps first.
struct RefSwap {
    std::int32_t in;
    std::int32_t out;
    float gain;
};

std::vector<RefSwap> ref_round(const std::vector<float>& counts, const std::vector<State>& states,
                               std::uint32_t free, float gain_ratio, float min_gain,
                               float min_count, std::size_t cap) {
    struct Entry {
        std::int32_t expert;
        float count;
    };
    std::vector<Entry> candidates, victims;
    for (std::size_t e = 0; e < counts.size(); ++e) {
        if (states[e] == State::Held) {
            victims.push_back({static_cast<std::int32_t>(e), counts[e]});
        } else if (states[e] == State::Out && counts[e] >= min_count) {
            candidates.push_back({static_cast<std::int32_t>(e), -counts[e]});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Entry& a, const Entry& b) {
        return a.count < b.count || (a.count == b.count && a.expert < b.expert);
    });
    std::stable_sort(victims.begin(), victims.end(), [](const Entry& a, const Entry& b) {
        return a.count < b.count || (a.count == b.count && a.expert < b.expert);
    });

    std::vector<RefSwap> result;
    std::vector<bool> used(victims.size(), false);
    for (const Entry& candidate : candidates) {
        if (result.size() >= cap) { break; }
        const float count = -candidate.count;
        if (result.size() < free) {
            result.push_back({candidate.expert, -1, count});
            continue;
        }
        std::size_t best = victims.size();
        for (std::size_t v = 0; v < victims.size(); ++v) {
            if (used[v]) { continue; }
            if (count - gain_ratio * victims[v].count >= min_gain) { best = v; break; }
        }
        if (best == victims.size()) { break; }
        used[best] = true;
        result.push_back({candidate.expert, victims[best].expert,
                          count - gain_ratio * victims[best].count});
    }
    std::stable_sort(result.begin(), result.end(),
                     [](const RefSwap& a, const RefSwap& b) { return a.gain > b.gain; });
    if (result.size() > cap) { result.resize(cap); }
    return result;
}

void tier_matches_whole_sort(float gain_ratio, std::size_t cap) {
    constexpr std::size_t kExperts = 16;
    const std::vector<float> counts = {12, 0, 7, 3, 19, 1, 0, 5,
                                       22, 0, 4, 9, 0, 6, 11, 2};
    std::vector<State> states(kExperts, State::Out);
    for (const std::size_t held : {0U, 2U, 8U, 10U, 13U}) { states[held] = State::Held; }

    ExpertTier tier({static_cast<std::uint32_t>(kExperts)}, {0},
                    ExpertTierOptions{.every = 1,
                                      .swaps = static_cast<std::uint32_t>(cap),
                                      .decay = 1.0F,
                                      .min_gain = 2.0F,
                                      .min_count = 2.0F,
                                      .gain_ratio = gain_ratio});
    for (std::size_t e = 0; e < kExperts; ++e) {
        tier.set(0, static_cast<std::int32_t>(e), states[e]);
        if (counts[e] != 0.0F) { tier.route(0, static_cast<std::int32_t>(e), counts[e]); }
    }
    tier.set_free(0, 1);

    const auto expected = ref_round(counts, states, 1, gain_ratio, 2.0F, 2.0F, cap);
    const auto swaps = tier.end_pass();
    require(swaps.size() == expected.size(),
            "the tier selected " + std::to_string(swaps.size()) + " swaps; the whole-sort oracle "
                "selected " + std::to_string(expected.size()));
    for (std::size_t i = 0; i < std::min(swaps.size(), expected.size()); ++i) {
        require(swaps[i].layer == 0 && swaps[i].in == expected[i].in &&
                    swaps[i].out == expected[i].out,
                "swap " + std::to_string(i) + " differs from the whole-sort oracle");
    }
}

// ---------------------------------------------------------------------------
// Fork artifact byte oracle: a tier swap must not change any expert byte.
// ---------------------------------------------------------------------------

constexpr std::uint64_t kAlign      = 256;
constexpr std::uint64_t kRowTile    = 128;
constexpr std::uint64_t kTileColumn = 64;
constexpr std::uint64_t kTileBytes  = 512;
constexpr std::uint64_t kGroup      = 16;

std::uint64_t align_up(std::uint64_t value, std::uint64_t unit) {
    return (value + unit - 1) / unit * unit;
}

std::uint64_t hash_of(std::span<const std::byte> bytes) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto byte : bytes) {
        hash = (hash ^ static_cast<std::uint64_t>(byte)) * 1099511628211ULL;
    }
    return hash;
}

struct Segment {
    std::string object;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

std::vector<Segment> oracle_pair(const artifact::Reader& reader, std::uint32_t layer,
                                 std::uint32_t expert) {
    static const char* kRoles[3] = {"gate", "up", "down"};
    std::vector<Segment> out;
    for (const char* role : kRoles) {
        const std::string name = "text/layers/" + std::to_string(layer) + "/moe/experts/" + role;
        const auto& parts = reader.v3_directory().part_bindings.at(name);
        const auto& part  = parts[expert];
        const auto* object = reader.find(part.object);
        if (object == nullptr) { throw std::runtime_error("no object " + part.object); }
        const auto& tensor = std::get<artifact::TensorDescriptor>(*object);
        const auto shape = tensor.shape;
        const std::uint64_t matrices = shape[0];
        const std::uint64_t rows     = shape[1];
        const std::uint64_t columns  = shape[2];
        const std::uint64_t elements = matrices * rows * columns;
        if (part.begin >= elements || part.end > elements) {
            throw std::runtime_error("the part of " + part.object + " is outside the tensor");
        }
        const std::uint64_t matrix    = part.begin / (rows * columns);
        const std::uint64_t row_begin = (part.begin % (rows * columns)) / columns;
        const std::uint64_t row_count = (part.end - part.begin) / columns;
        const std::uint64_t code_bytes  = rows * columns / 2;
        const std::uint64_t scale_bytes = rows * columns / kGroup;
        const std::uint64_t plane       = align_up(matrices * code_bytes, kAlign);
        const std::uint64_t base        = artifact::object_offset(*object);
        out.push_back({part.object, base + matrix * code_bytes + row_begin * (columns / 2),
                       row_count * (columns / 2)});
        const std::uint64_t tiles = columns / kTileColumn;
        out.push_back({part.object,
                       base + plane + matrix * scale_bytes + (row_begin / kRowTile) * tiles * kTileBytes,
                       (row_count / kRowTile) * tiles * kTileBytes});
    }
    return out;
}

std::vector<std::byte> direct_pair(const artifact::Reader& reader, std::uint32_t layer,
                                   std::uint32_t expert) {
    std::vector<std::byte> direct(static_cast<std::size_t>(cache::kPairBytes));
    std::size_t cursor = 0;
    for (const auto& segment : oracle_pair(reader, layer, expert)) {
        if (reader.find(segment.object) == nullptr) {
            throw std::runtime_error("no object " + segment.object);
        }
        for (const auto& view : reader.payload_views(
                 reader.payload_offset() + segment.offset, segment.bytes)) {
            std::copy(view.data.begin(), view.data.end(),
                      direct.begin() + static_cast<std::ptrdiff_t>(cursor));
            cursor += view.data.size();
        }
    }
    require(cursor == cache::kPairBytes, "the artifact pair at layer " + std::to_string(layer) +
        " expert " + std::to_string(expert) + " sums to " + std::to_string(cursor) + " bytes");
    return direct;
}

int test_artifact_bytes(const char* path) {
    const artifact::Reader reader(path);
    cache::HostPairSource source(path, cache::kPairBytes);
    constexpr std::uint32_t kSlots = 6;
    cache::ExpertCacheOptions options;
    options.capacity_bytes = static_cast<std::uint64_t>(kSlots) * cache::kPairBytes;
    cache::ExpertCache expert(options, cache::kPairBytes,
                              static_cast<std::uint64_t>(kSlots) * cache::kPairBytes, source);

    ExpertTier tier(std::vector<std::uint32_t>(cache::kTextLayers, cache::kRankExperts),
                    std::vector<std::uint32_t>(cache::kTextLayers, 0));
    for (std::uint32_t layer = 0; layer < kSlots; ++layer) {
        (void)expert.install(layer, 0);
        tier.set(layer, 0, State::Held);
        std::vector<std::uint32_t> zero(cache::kRankExperts, 0);
        tier.prompt(layer, zero, 8.0F);
    }
    tier.set_free(0, 0);

    const std::uint32_t incoming = kSlots;
    std::vector<std::uint32_t> counts(cache::kRankExperts, 0);
    counts[0] = 20;
    tier.prompt(incoming, counts, 8.0F);
    const auto swaps = tier.settle();
    require(!swaps.empty(), "the prompt's routes call for a tier swap");
    if (swaps.empty()) { return g_failures == 0 ? 0 : 1; }

    const auto swap = swaps.front();
    require(expert.evict(swap.out_layer, static_cast<std::uint32_t>(swap.out)),
            "the tier's victim slot is released by evict");
    tier.set(swap.out_layer, swap.out, State::Out);
    (void)expert.install(swap.layer, static_cast<std::uint32_t>(swap.in));
    tier.set(swap.layer, swap.in, State::Held);

    std::vector<std::byte> staged(static_cast<std::size_t>(cache::kPairBytes));
    source.read(swap.layer, static_cast<std::uint32_t>(swap.in), staged);
    require(hash_of(staged) == hash_of(direct_pair(reader, swap.layer,
                                                    static_cast<std::uint32_t>(swap.in))),
            "the tier's swapped-in pair differs from the artifact byte for byte");
    require(expert.resident_slot(swap.layer, static_cast<std::uint32_t>(swap.in)) >= 0,
            "the swapped-in pair is resident after the tier swap");
    require(expert.resident_slot(swap.out_layer, static_cast<std::uint32_t>(swap.out)) < 0,
            "the tier's victim is no longer resident");

    if (g_failures == 0) {
        std::cout << "expert tier: swap-in pair (" << swap.layer << ',' << swap.in
                  << ") matches the artifact's " << cache::kPairBytes << " bytes exactly\n";
    }
    return g_failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        tier_rounds();
        tier_admission();
        tier_settle();
        tier_matches_whole_sort(1.0F, 64);
        tier_matches_whole_sort(1.5F, 64);
        tier_matches_whole_sort(1.5F, 3);

        if (argc > 1 && std::string_view(argv[1]) == "artifact") {
            const char* artifact = std::getenv("NINFER_FLASH_NEXT_ARTIFACT");
            if (artifact == nullptr || *artifact == '\0') {
                std::cout << "skip: NINFER_FLASH_NEXT_ARTIFACT is not set\n";
                return 77;
            }
            return test_artifact_bytes(artifact);
        }
        if (g_failures != 0) { return 1; }
        std::cout << "All expert tier unit tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "expert tier: " << error.what() << '\n';
        return 1;
    }
}
