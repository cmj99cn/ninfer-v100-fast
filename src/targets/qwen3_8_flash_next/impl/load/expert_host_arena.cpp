#include "targets/qwen3_8_flash_next/impl/load/expert_host_arena.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer::targets::qwen3_8_flash_next::detail {
namespace {

struct Pair {
    std::uint32_t layer;
    std::uint32_t expert;
};

} // namespace

HostExpertArena::HostExpertArena(HostPairSource& source, std::uint32_t expert_begin,
                                 std::uint64_t budget_bytes,
                                 const std::vector<std::vector<std::uint64_t>>* profile_counts)
    : index_(static_cast<std::size_t>(kRankPairs), -1) {
    const std::uint64_t budget_pairs = budget_bytes / kPairBytes;
    if (budget_pairs == 0) {
        throw std::invalid_argument("the pinned expert host arena budget holds no pair");
    }
    pairs_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget_pairs, kRankPairs));

    const auto count_of = [&](const Pair& pair) -> std::uint64_t {
        if (profile_counts == nullptr || pair.layer >= profile_counts->size() ||
            (*profile_counts)[pair.layer].size() <= pair.expert) {
            return 0;
        }
        return (*profile_counts)[pair.layer][pair.expert];
    };

    std::vector<Pair> order;
    order.reserve(static_cast<std::size_t>(kRankPairs));
    for (std::uint32_t layer = 0; layer < kTextLayers; ++layer) {
        for (std::uint32_t expert = 0; expert < kRankExperts; ++expert) {
            order.push_back({layer, expert});
        }
    }
    // Stable so ties keep the natural (layer, expert) order and the resident set is reproducible.
    std::stable_sort(order.begin(), order.end(), [&](const Pair& left, const Pair& right) {
        return count_of(left) > count_of(right);
    });

    buffer_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(pairs_) * kPairBytes);
    for (std::uint32_t slot = 0; slot < pairs_; ++slot) {
        const Pair& pair = order[slot];
        auto* destination =
            static_cast<std::byte*>(buffer_->data()) + static_cast<std::size_t>(slot) * kPairBytes;
        source.read(pair.layer, expert_begin + pair.expert,
                    std::span<std::byte>(destination, static_cast<std::size_t>(kPairBytes)));
        index_[static_cast<std::size_t>(pair.layer) * kRankExperts + pair.expert] =
            static_cast<std::int32_t>(slot);
    }
}

bool HostExpertArena::contains(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (layer >= kTextLayers || expert >= kRankExperts) { return false; }
    return index_[static_cast<std::size_t>(layer) * kRankExperts + expert] >= 0;
}

const std::byte* HostExpertArena::data(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (layer >= kTextLayers || expert >= kRankExperts) { return nullptr; }
    const auto slot = index_[static_cast<std::size_t>(layer) * kRankExperts + expert];
    if (slot < 0) { return nullptr; }
    return static_cast<const std::byte*>(buffer_->data()) +
           static_cast<std::size_t>(slot) * kPairBytes;
}

void read_expert_pair(HostPairSource& source, const HostExpertArena* arena,
                      std::uint32_t expert_begin, std::uint32_t layer, std::uint32_t global_expert,
                      std::span<std::byte> destination) {
    if (destination.size() != static_cast<std::size_t>(kPairBytes)) {
        throw std::invalid_argument("an expert pair pull needs exactly kPairBytes of destination");
    }
    if (global_expert >= expert_begin && global_expert - expert_begin < kRankExperts &&
        arena != nullptr) {
        const auto local = global_expert - expert_begin;
        if (const std::byte* resident = arena->data(layer, local); resident != nullptr) {
            std::memcpy(destination.data(), resident, static_cast<std::size_t>(kPairBytes));
            return;
        }
    }
    source.read(layer, global_expert, destination);
}

} // namespace ninfer::targets::qwen3_8_flash_next::detail
