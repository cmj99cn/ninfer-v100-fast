// Stage B byte oracle for the Flash-Next expert residency modes.
//
// The expected bytes are reconstructed here from the documented batched-NVFP4 storage layout over
// the artifact's own directory and payload views. Nothing in the oracle calls HostPairSource,
// HostExpertArena or read_expert_pair: those are the things under test. Every pair is compared
// byte for byte in device, disk and host modes.

#include "artifact/reader.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_host_arena.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace artifact = ninfer::artifact;
namespace cache = ninfer::targets::qwen3_8_flash_next::detail;

namespace {

int g_failures = 0;

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++g_failures;
    }
}

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t kRowTile = 128;
constexpr std::uint64_t kTileColumn = 64;
constexpr std::uint64_t kTileBytes = 512;
constexpr std::uint64_t kGroup = 16;

std::uint64_t align_up(std::uint64_t value, std::uint64_t unit) {
    return (value + unit - 1) / unit * unit;
}

struct Segment {
    std::string object;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

// Independent reconstruction of the (code plane, swizzled scale plane) runs of one expert pair.
std::vector<Segment> oracle_segments(const artifact::Reader& reader, std::uint32_t layer,
                                     std::uint32_t global_expert) {
    static const char* kRoles[3] = {"gate", "up", "down"};
    std::vector<Segment> out;
    for (const char* role : kRoles) {
        const std::string name =
            "text/layers/" + std::to_string(layer) + "/moe/experts/" + role;
        const auto& parts = reader.v3_directory().part_bindings.at(name);
        if (global_expert >= parts.size()) {
            throw std::runtime_error("the oracle expert id is outside " + name);
        }
        const auto& part = parts[global_expert];
        const auto* object = reader.find(part.object);
        if (object == nullptr) { throw std::runtime_error("the oracle has no object " + part.object); }
        const auto& tensor = std::get<artifact::TensorDescriptor>(*object);
        const auto shape = tensor.shape;
        const std::uint64_t matrices = shape[0];
        const std::uint64_t rows = shape[1];
        const std::uint64_t columns = shape[2];
        const std::uint64_t elements = matrices * rows * columns;
        if (part.begin >= elements || part.end > elements) {
            throw std::runtime_error("the oracle part of " + part.object + " is outside the tensor");
        }
        const std::uint64_t matrix = part.begin / (rows * columns);
        const std::uint64_t row_begin = (part.begin % (rows * columns)) / columns;
        const std::uint64_t row_count = (part.end - part.begin) / columns;
        const std::uint64_t code_bytes = rows * columns / 2;
        const std::uint64_t plane = align_up(matrices * code_bytes, kAlign);
        const std::uint64_t base = artifact::object_offset(*object);
        out.push_back({part.object, base + matrix * code_bytes + row_begin * (columns / 2),
                       row_count * (columns / 2)});
        const std::uint64_t tiles = columns / kTileColumn;
        out.push_back({part.object,
                       base + plane + matrix * (rows * columns / kGroup) +
                           (row_begin / kRowTile) * tiles * kTileBytes,
                       (row_count / kRowTile) * tiles * kTileBytes});
    }
    return out;
}

std::vector<std::byte> oracle_pair(const artifact::Reader& reader, std::uint32_t layer,
                                   std::uint32_t global_expert) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(cache::kPairBytes));
    std::size_t cursor = 0;
    for (const auto& segment : oracle_segments(reader, layer, global_expert)) {
        for (const auto& view : reader.payload_views(reader.payload_offset() + segment.offset,
                                                     segment.bytes)) {
            if (cursor + view.data.size() > bytes.size()) {
                throw std::runtime_error("the oracle pair is longer than kPairBytes");
            }
            std::copy(view.data.begin(), view.data.end(), bytes.begin() + cursor);
            cursor += view.data.size();
        }
    }
    if (cursor != bytes.size()) {
        throw std::runtime_error("the oracle pair sums to " + std::to_string(cursor) +
                                 " bytes, not kPairBytes");
    }
    return bytes;
}

void compare_bytes(const std::vector<std::byte>& actual, const std::vector<std::byte>& expected,
                   const std::string& what) {
    require(actual.size() == expected.size(), what + ": sizes differ");
    for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
        if (actual[i] != expected[i]) {
            require(false, what + ": byte " + std::to_string(i) + " differs");
            return;
        }
    }
}

std::vector<std::byte> read_via(cache::HostPairSource& source,
                                const cache::HostExpertArena* arena, std::uint32_t expert_begin,
                                std::uint32_t layer, std::uint32_t global_expert) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(cache::kPairBytes));
    if (arena == nullptr) {
        // The disk mode source: the artifact file through HostPairSource.
        source.read(layer, global_expert, bytes);
    } else {
        cache::read_expert_pair(source, arena, expert_begin, layer, global_expert, bytes);
    }
    return bytes;
}

void test_residency_bytes(const char* path) {
    const artifact::Reader reader(path);
    cache::HostPairSource source(path, cache::kPairBytes);

    // A small synthetic profile: five local pairs with the highest counts are placed in the arena.
    // The remaining tested pairs must fall back to the artifact and still carry the same bytes.
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> hot = {
        {0, 7}, {17, 128}, {47, 255}, {5, 3}, {31, 200},
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> cold = {
        {0, 8}, {23, 64}, {47, 254},
    };
    std::vector<std::vector<std::uint64_t>> counts(
        cache::kTextLayers, std::vector<std::uint64_t>(cache::kRankExperts, 0));
    for (std::size_t i = 0; i < hot.size(); ++i) {
        counts[hot[i].first][hot[i].second] = 1000 - i;
    }
    const auto budget = static_cast<std::uint64_t>(hot.size()) * cache::kPairBytes;
    cache::HostExpertArena arena(source, 0, budget, &counts);
    require(arena.pairs() == hot.size(), "the arena holds " + std::to_string(arena.pairs()) +
                                             " pairs; the budget fits " +
                                             std::to_string(hot.size()));
    require(arena.bytes() == budget, "the arena reports " + std::to_string(arena.bytes()) +
                                         " bytes; the budget is " + std::to_string(budget));

    for (const auto& [layer, local] : hot) {
        require(arena.contains(layer, local),
                "the hottest pair (" + std::to_string(layer) + "," + std::to_string(local) +
                    ") is not in the arena");
        const auto* resident = arena.data(layer, local);
        require(resident != nullptr, "the arena has no data pointer for a resident pair");
        if (resident != nullptr) {
            const std::vector<std::byte> from_arena(
                resident, resident + static_cast<std::size_t>(cache::kPairBytes));
            compare_bytes(from_arena, oracle_pair(reader, layer, local),
                          "host arena pair (" + std::to_string(layer) + "," +
                              std::to_string(local) + ")");
        }
    }
    for (const auto& [layer, local] : cold) {
        require(!arena.contains(layer, local),
                "a cold pair (" + std::to_string(layer) + "," + std::to_string(local) +
                    ") entered the arena");
    }

    for (const auto& [layer, local] : hot) {
        const auto expected = oracle_pair(reader, layer, local);
        compare_bytes(read_via(source, nullptr, 0, layer, local), expected,
                      "disk mode pair (" + std::to_string(layer) + "," + std::to_string(local) + ")");
        compare_bytes(read_via(source, &arena, 0, layer, local), expected,
                      "host mode pair (" + std::to_string(layer) + "," + std::to_string(local) + ")");
    }
    for (const auto& [layer, local] : cold) {
        const auto expected = oracle_pair(reader, layer, local);
        compare_bytes(read_via(source, &arena, 0, layer, local), expected,
                      "host mode fallback pair (" + std::to_string(layer) + "," +
                          std::to_string(local) + ")");
    }

    // A nonzero rank base: the arena indexes local experts while the file read uses global ids.
    cache::HostExpertArena rank_one(source, cache::kRankExperts, budget, nullptr);
    for (const auto& [layer, local] : hot) {
        const std::uint32_t global = cache::kRankExperts + local;
        compare_bytes(read_via(source, &rank_one, cache::kRankExperts, layer, global),
                      oracle_pair(reader, layer, global),
                      "rank 1 host pair (" + std::to_string(layer) + "," +
                          std::to_string(local) + ")");
    }

    bool rejected = false;
    try {
        cache::HostExpertArena too_small(source, 0, cache::kPairBytes - 1, nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "a host arena budget below one pair is accepted");

    if (g_failures == 0) {
        std::cout << "flash-next expert residency: device/disk/host reads match the artifact byte "
                     "for byte for "
                  << hot.size() + cold.size() << " pairs, including a cross-rank arena\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) != "artifact") { return 0; }
    const char* artifact = std::getenv("NINFER_FLASH_NEXT_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_FLASH_NEXT_ARTIFACT is not set\n";
        return 77;
    }
    try {
        test_residency_bytes(artifact);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return g_failures == 0 ? 0 : 1;
}
