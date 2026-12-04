#pragma once

// On-disk image format for the shared host prefix tier.
//
// The image is a point-in-time copy of the tier's *slabs* plus a table that maps each manifest to
// the pages it references. KV and snapshot bytes are copied verbatim: there is no KV codec and no
// per-manifest duplication, so the image is naturally deduplicated exactly like the live tier.
// Page identifiers are process-local; restore allocates fresh pages and remaps the references.

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace ninfer::prefix_cache::disk {

inline constexpr char kMagic[8] = {'N', 'I', 'N', 'F', 'K', 'V', '0', '1'};
inline constexpr std::uint32_t kVersion = 1;

enum class PageKind : std::uint32_t {
    Block    = 0,
    Snapshot = 1,
};

struct Header {
    char magic[8];
    std::uint32_t version;
    std::uint32_t header_bytes;
    std::uint64_t cache_key;
    std::uint32_t tp;
    std::uint32_t block_tokens;
    std::uint64_t block_slab_bytes;
    std::uint64_t snapshot_slab_bytes;
    std::uint32_t block_page_count;
    std::uint32_t snapshot_page_count;
    std::uint64_t manifest_count;
    std::uint64_t payload_bytes;
    std::uint32_t page_table_crc;
    std::uint32_t manifest_crc;
    std::uint64_t total_bytes;
    std::uint8_t reserved[40];
};
static_assert(sizeof(Header) == 128);

struct PageRecord {
    std::uint32_t kind;
    std::uint32_t reserved;
    std::uint64_t bytes;
    std::uint32_t crc;
    std::uint32_t reserved2;
};
static_assert(sizeof(PageRecord) == 24);

// Followed by block_count * uint32 block page indices, then block_count * uint64 hashes.
struct ManifestRecord {
    std::uint32_t frontier;
    std::uint32_t block_count;
    std::uint32_t state_page;
    std::uint32_t reserved;
    std::uint32_t crc;
    std::uint32_t reserved2;
};
static_assert(sizeof(ManifestRecord) == 24);

// Standard IEEE CRC-32 (same polynomial as zlib). Chaining crc32(crc32(0, a), b) is valid.
std::uint32_t crc32(std::uint32_t crc, const void* data, std::size_t bytes);

// Identity binding for an image. Includes the artifact path/size/mtime plus every geometry and
// KV-format input that changes the meaning of the stored bytes.
std::uint64_t compute_cache_key(const std::filesystem::path& artifact,
                                std::uint32_t tp,
                                std::uint32_t kv_dtype,
                                std::uint32_t kv_group,
                                std::uint32_t rope_mode,
                                double yarn_factor,
                                std::uint32_t yarn_origin,
                                std::uint64_t block_slab_bytes,
                                std::uint64_t snapshot_slab_bytes,
                                std::uint32_t block_tokens);

} // namespace ninfer::prefix_cache::disk
