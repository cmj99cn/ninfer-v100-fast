#include "runtime/prefix_cache/host_tier_disk.h"

#include <array>
#include <bit>
#include <cstring>
#include <string>
#include <system_error>
#include <type_traits>

namespace ninfer::prefix_cache::disk {

std::uint32_t crc32(std::uint32_t crc, const void* data, std::size_t bytes) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t index = 0; index < values.size(); ++index) {
            std::uint32_t value = index;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value & 1U) != 0 ? 0xEDB88320U ^ (value >> 1U) : value >> 1U;
            }
            values[index] = value;
        }
        return values;
    }();

    const auto* bytes_in = static_cast<const std::uint8_t*>(data);
    crc = ~crc;
    for (std::size_t index = 0; index < bytes; ++index) {
        crc = table[(crc ^ bytes_in[index]) & 0xFFU] ^ (crc >> 8U);
    }
    return ~crc;
}

namespace {

class KeyBuilder {
public:
    void mix(const void* data, std::size_t bytes) noexcept {
        const auto* bytes_in = static_cast<const std::uint8_t*>(data);
        for (std::size_t index = 0; index < bytes; ++index) {
            value_ ^= bytes_in[index];
            value_ *= 1099511628211ULL;
        }
    }
    template <typename T>
    void mix_scalar(const T& value) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        mix(&value, sizeof value);
    }
    [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
    std::uint64_t value_ = 1469598103934665603ULL;
};

} // namespace

std::uint64_t compute_cache_key(const std::filesystem::path& artifact,
                                std::uint32_t tp,
                                std::uint32_t kv_dtype,
                                std::uint32_t kv_group,
                                std::uint32_t rope_mode,
                                double yarn_factor,
                                std::uint32_t yarn_origin,
                                std::uint64_t block_slab_bytes,
                                std::uint64_t snapshot_slab_bytes,
                                std::uint32_t block_tokens) {
    KeyBuilder key;
    static constexpr char kDomain[] = "ninfer.host-tier.disk.v1";
    key.mix(kDomain, sizeof kDomain);

    std::error_code size_error;
    const std::uint64_t artifact_bytes =
        static_cast<std::uint64_t>(std::filesystem::file_size(artifact, size_error));
    if (size_error) {
        key.mix_scalar<std::uint64_t>(0);
    } else {
        key.mix_scalar(artifact_bytes);
    }
    std::error_code time_error;
    const auto write_time = std::filesystem::last_write_time(artifact, time_error);
    if (time_error) {
        key.mix_scalar<std::uint64_t>(0);
    } else {
        key.mix_scalar<std::int64_t>(
            static_cast<std::int64_t>(write_time.time_since_epoch().count()));
    }
    const std::string path = artifact.string();
    key.mix_scalar<std::uint64_t>(path.size());
    key.mix(path.data(), path.size());

    key.mix_scalar(tp);
    key.mix_scalar(kv_dtype);
    key.mix_scalar(kv_group);
    key.mix_scalar(rope_mode);
    key.mix_scalar<std::uint64_t>(std::bit_cast<std::uint64_t>(yarn_factor));
    key.mix_scalar(yarn_origin);
    key.mix_scalar(block_slab_bytes);
    key.mix_scalar(snapshot_slab_bytes);
    key.mix_scalar(block_tokens);
    return key.value();
}

} // namespace ninfer::prefix_cache::disk
