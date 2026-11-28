#pragma once

#include "core/arena.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next::detail {

// Pinned host arena for Flash-Next expert code/scale pairs. A pair is a fixed kPairBytes block of
// the three NVFP4 matrices in their stored order. The arena holds a budgeted subset of this rank's
// pairs: with a static profile the hottest pairs are chosen first, otherwise pairs are taken in
// (layer, expert) order. Reads from the arena and reads from the artifact through HostPairSource
// return the same stored bytes; the arena only changes where those bytes are copied from.
class HostExpertArena {
public:
    HostExpertArena(HostPairSource& source, std::uint32_t expert_begin, std::uint64_t budget_bytes,
                    const std::vector<std::vector<std::uint64_t>>* profile_counts);

    HostExpertArena(const HostExpertArena&)            = delete;
    HostExpertArena& operator=(const HostExpertArena&) = delete;

    [[nodiscard]] bool contains(std::uint32_t layer, std::uint32_t expert) const noexcept;
    [[nodiscard]] const std::byte* data(std::uint32_t layer, std::uint32_t expert) const noexcept;
    [[nodiscard]] std::uint32_t pairs() const noexcept { return pairs_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept {
        return static_cast<std::uint64_t>(pairs_) * kPairBytes;
    }

private:
    std::vector<std::int32_t> index_;
    std::unique_ptr<PinnedHostBuffer> buffer_;
    std::uint32_t pairs_ = 0;
};

// The byte source used by a pair pull: the pinned arena when it holds the pair, the artifact
// otherwise. `arena == nullptr` is the device/disk path. Both branches land kPairBytes of stored
// expert code/scale, byte for byte.
void read_expert_pair(HostPairSource& source, const HostExpertArena* arena,
                      std::uint32_t expert_begin, std::uint32_t layer, std::uint32_t global_expert,
                      std::span<std::byte> destination);

} // namespace ninfer::targets::qwen3_8_flash_next::detail
