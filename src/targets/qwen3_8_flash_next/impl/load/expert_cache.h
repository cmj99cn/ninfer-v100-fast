#pragma once

#include "artifact/reader.h"
#include "targets/qwen3_8_flash_next/impl/config.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next::detail {
inline constexpr std::uint64_t kPairCode  = static_cast<std::uint64_t>(TextConfig::expert_intermediate) *
                                            static_cast<std::uint64_t>(TextConfig::hidden) / 2;
inline constexpr std::uint64_t kPairScale = static_cast<std::uint64_t>(TextConfig::expert_intermediate) *
                                            static_cast<std::uint64_t>(TextConfig::hidden) / 16;
inline constexpr std::uint64_t kPairBytes = 3 * (kPairCode + kPairScale);
static_assert(kPairBytes == 2764800);

inline constexpr std::uint32_t kTextLayers  = static_cast<std::uint32_t>(TextConfig::layers);
inline constexpr std::uint32_t kTp          = 2;
inline constexpr std::uint32_t kRankExperts = static_cast<std::uint32_t>(TextConfig::experts) / kTp;
inline constexpr std::uint64_t kRankPairs   = static_cast<std::uint64_t>(kTextLayers) * kRankExperts;
struct CoveragePoint {
    std::uint64_t pairs;
    double mass;
};

[[nodiscard]] double curve_coverage(std::uint64_t pairs) noexcept;
[[nodiscard]] std::uint64_t pairs_for_coverage(double mass) noexcept;

inline constexpr double kCoverageTarget = 0.995;

struct ExpertCachePlan {
    std::uint64_t pairs      = 0; // resident pairs on this rank
    std::uint64_t bytes      = 0; // pairs * pair_bytes
    std::uint64_t budget_pairs = 0;
    std::uint64_t target_pairs = 0;
    double coverage_mass       = 0.0;
    bool budget_exhausted      = false;
    bool coverage_target_met   = false;
    [[nodiscard]] static ExpertCachePlan auto_sized(std::uint64_t available_bytes,
                                                     std::uint64_t pair_bytes);
};

struct ExpertCacheOptions {
    std::optional<std::uint64_t> capacity_bytes;   // nullopt selects the auto plan
    std::uint64_t vram_reserve_bytes               = 0;
    std::optional<std::filesystem::path> profile;
    std::uint32_t expert_begin = 0;   // first global expert id owned by this rank
};

struct CacheStats {
    std::uint64_t lookups         = 0;
    std::uint64_t hits            = 0;
    std::uint64_t miss_count      = 0;
    std::uint64_t insertions      = 0;
    std::uint64_t evictions       = 0;
    std::uint64_t prefetch_pairs  = 0;
    std::uint64_t prefetch_hits   = 0;
    std::uint64_t prefetch_waste  = 0;
    std::uint32_t residency       = 0;
};
class HostPairSource {
public:
    HostPairSource(const std::filesystem::path& path, std::uint64_t pair_bytes);

    void read(std::uint32_t layer, std::uint32_t expert, std::span<std::byte> destination) const;
    void read_divisors(std::uint32_t layer, std::uint32_t expert, float (&out)[3]) const;

    [[nodiscard]] std::uint64_t pair_bytes() const noexcept { return pair_bytes_; }
    [[nodiscard]] std::uint64_t reads_started() const noexcept { return reads_started_; }
    [[nodiscard]] std::uint64_t reads_finished() const noexcept { return reads_finished_; }

private:
    struct PairGeometry {
        std::uint64_t base         = 0;
        std::uint64_t matrix_code  = 0;
        std::uint64_t matrix_scale = 0;
        std::uint64_t scale_plane  = 0;
        std::uint64_t row_begin    = 0;
        std::uint64_t row_count    = 0;
        std::uint64_t row_bytes    = 0;
        std::uint64_t tile_bytes   = 0;
        std::uint64_t divisor      = 0;
    };

    artifact::Reader reader_;
    std::uint64_t pair_bytes_;
    std::vector<std::array<PairGeometry, 3>> geometry_;
    mutable std::atomic<std::uint64_t> reads_started_{0};
    mutable std::atomic<std::uint64_t> reads_finished_{0};
};
class ExpertCache {
public:
    ExpertCache(const ExpertCacheOptions& options, std::uint64_t pair_bytes,
                std::uint64_t available_bytes, HostPairSource& source);

    [[nodiscard]] std::optional<std::uint32_t> find(std::uint32_t layer, std::uint32_t expert) noexcept;
    [[nodiscard]] std::int32_t resident_slot(std::uint32_t layer, std::uint32_t expert) const noexcept;
    [[nodiscard]] std::int32_t ready_slot(std::uint32_t layer, std::uint32_t expert) const noexcept;
    void record_resident_lookups(std::uint64_t count) noexcept;
    void reserve(std::uint32_t count,
                 const std::vector<std::pair<std::uint32_t, std::uint32_t>>& protected_pairs);
    [[nodiscard]] std::uint32_t load(std::uint32_t layer, std::uint32_t expert);
    // Tier-only slot operations. `install` places a routed-in pair without counting it as a miss;
    // `evict` returns its slot to the free set so the miss path or a swap can reuse it immediately.
    [[nodiscard]] std::uint32_t install(std::uint32_t layer, std::uint32_t expert);
    [[nodiscard]] bool evict(std::uint32_t layer, std::uint32_t expert) noexcept;
    [[nodiscard]] std::uint32_t free_slots() const noexcept;
    // Static profile counts, per local expert of one layer. Empty/zero when no profile was loaded.
    [[nodiscard]] std::span<const std::uint64_t> profile_counts(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint32_t prefetch_place(std::uint32_t layer, std::uint32_t expert);
    void release_prefetch(std::uint32_t slot) noexcept;
    void note_prefetch_result(bool used) noexcept;

    void seed_profile(const std::filesystem::path& profile) { seed(profile); }
    void dump_profile(const std::filesystem::path& profile);
    void freeze() noexcept { frozen_ = true; }
    [[nodiscard]] bool frozen() const noexcept { return frozen_; }
    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> resident_pair(std::uint32_t slot) const noexcept {
        return resident_[slot];
    }
    [[nodiscard]] std::uint32_t residency() const noexcept { return stats_.residency; }
    [[nodiscard]] std::uint64_t slot_offset(std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint32_t slots() const noexcept;
    [[nodiscard]] const ExpertCachePlan& plan() const noexcept { return plan_; }
    [[nodiscard]] HostPairSource& source() noexcept { return source_; }
    [[nodiscard]] const HostPairSource& source() const noexcept { return source_; }
    [[nodiscard]] CacheStats stats() const noexcept { return stats_; }

private:
    std::uint64_t key(std::uint32_t layer, std::uint32_t expert) const noexcept;
    // `demand_admission` admits a routed miss even while frozen: freezing disables active/tier
    // swaps but never the correctness-mandatory placement of a routed expert.
    std::uint32_t place(std::uint32_t layer, std::uint32_t expert, bool demand_admission = false);
    void assign(std::uint32_t slot, std::uint32_t layer, std::uint32_t expert);
    void seed(const std::filesystem::path& profile);

    std::uint64_t pair_bytes_;
    std::uint32_t expert_begin_ = 0;
    ExpertCachePlan plan_;
    HostPairSource& source_;
    std::vector<std::uint64_t> access_counts_;
    std::vector<std::uint64_t> profile_counts_;
    std::vector<std::int32_t> slot_of_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> resident_;
    std::vector<std::uint8_t> reference_;
    std::vector<std::uint8_t> prefetch_hold_;
    std::vector<std::uint32_t> spare_;
    std::vector<std::uint8_t> spare_mark_;
    std::uint32_t hand_      = 0;
    std::uint32_t next_free_ = 0;
    bool frozen_             = false;
    CacheStats stats_;
};

} // namespace ninfer::targets::qwen3_8_flash_next::detail
