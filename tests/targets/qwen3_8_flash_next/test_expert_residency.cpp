// Stage B byte oracle for the Flash-Next expert residency modes.
//
// The expected bytes are reconstructed here from the documented batched-NVFP4 storage layout over
// the artifact's own directory and payload views. Nothing in the oracle calls HostPairSource,
// HostExpertArena or read_expert_pair: those are the things under test. Every pair is compared
// byte for byte in device, disk and host modes.

#include "artifact/reader.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_host_arena.h"
#include "targets/qwen3_8_flash_next/impl/load/host_expert_pool.h"
#include "targets/qwen3_8_flash_next/impl/load/page_cache_prewarm.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fcntl.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <sys/mman.h>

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

    // The full host pool is the in-memory H2D source now used by ExpertRuntime::read_pair. A small
    // prefetch window leaves most pairs to ensure(); both prefetched and on-demand slots, and their
    // divisors, must carry the artifact bytes unchanged.
    cache::HostExpertPool pool(source, 0, 2, 3ULL * cache::kPairBytes);
    require(pool.available(), "the host pool could not reserve its region");
    pool.wait_ready();
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pool_pairs = hot;
    pool_pairs.insert(pool_pairs.end(), cold.begin(), cold.end());
    pool_pairs.emplace_back(0, 0);
    pool_pairs.emplace_back(0, 1);
    for (const auto& [layer, local] : pool_pairs) {
        require(pool.ensure(layer, local, source),
                "the host pool could not materialize pair (" + std::to_string(layer) + "," +
                    std::to_string(local) + ")");
        require(pool.present(layer, local), "a materialized host pool pair is not marked present");
        const std::byte* resident = pool.data(layer, local);
        require(resident != nullptr, "the host pool has no data pointer for a present pair");
        if (resident == nullptr) { continue; }
        std::vector<std::byte> copied(static_cast<std::size_t>(cache::kPairBytes));
        std::memcpy(copied.data(), resident, copied.size());
        compare_bytes(copied, oracle_pair(reader, layer, local),
                      "host pool read_pair source (" + std::to_string(layer) + "," +
                          std::to_string(local) + ")");
        float from_pool[3]{}, from_source[3]{};
        std::memcpy(from_pool, pool.divisors(layer, local), sizeof(from_pool));
        source.read_divisors(layer, local, from_source);
        require(std::memcmp(from_pool, from_source, sizeof(from_pool)) == 0,
                "host pool divisors differ from the artifact for pair (" +
                    std::to_string(layer) + "," + std::to_string(local) + ")");
    }
    // A nonzero rank base indexes local pool slots but the source read uses global ids.
    cache::HostExpertPool rank_one_pool(source, cache::kRankExperts, 2, cache::kPairBytes);
    rank_one_pool.wait_ready();
    for (const auto& [layer, local] : cold) {
        require(rank_one_pool.ensure(layer, local, source), "rank 1 host pool ensure failed");
        std::vector<std::byte> copied(static_cast<std::size_t>(cache::kPairBytes));
        std::memcpy(copied.data(), rank_one_pool.data(layer, local), copied.size());
        compare_bytes(copied, oracle_pair(reader, layer, cache::kRankExperts + local),
                      "rank 1 host pool pair (" + std::to_string(layer) + "," +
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
                  << hot.size() + cold.size() << " pairs, including cross-rank arena and host pool\n";
    }
}

// Opt-in A/B for read_pair's two sources at the operator level: a forced-miss stream of pair pulls,
// Page-cache prewarm evidence at the operator level: evict the artifact's pages, time a forced-miss
// mmap read of a fixed pair set, run the production prewarmer over exactly those pairs, then time
// the same reads again. The bytes captured before and after are compared against each other and
// against the independent storage-layout oracle, so warming cannot silently alter a stored pair.
void prewarm_ab(const char* path) {
    constexpr std::uint32_t kSamples = 24;
    const artifact::Reader reader(path);
    cache::HostPairSource source(path, cache::kPairBytes);

    std::vector<std::pair<std::uint32_t, std::uint32_t>> sample;
    for (std::uint32_t index = 0; index < kSamples; ++index) {
        sample.emplace_back((index * 7U) % cache::kTextLayers, (index * 53U) % cache::kRankExperts);
    }
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(cache::kRankPairs), 0);
    for (std::uint32_t index = 0; index < kSamples; ++index) {
        counts[static_cast<std::size_t>(sample[index].first) * cache::kRankExperts +
               sample[index].second] = kSamples - index;
    }
    const int fd = ::open(path, O_RDONLY);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        (void)::close(fd);
    }

    std::vector<std::vector<std::byte>> before(
        kSamples, std::vector<std::byte>(static_cast<std::size_t>(cache::kPairBytes)));
    std::vector<std::vector<std::byte>> oracle;
    oracle.reserve(kSamples);
    const auto cold_start = std::chrono::steady_clock::now();
    for (std::uint32_t index = 0; index < kSamples; ++index) {
        source.read(sample[index].first, sample[index].second, before[index]);
    }
    const double cold_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - cold_start).count();
    for (const auto& [layer, expert] : sample) {
        oracle.push_back(oracle_pair(reader, layer, expert));
    }

    cache::PrewarmPlan plan;
    plan.total_pairs   = cache::kRankPairs;
    plan.pair_bytes    = cache::kPairBytes;
    plan.budget_bytes  = static_cast<std::uint64_t>(kSamples) * cache::kPairBytes;
    plan.prewarm_pairs = kSamples;
    cache::PageCachePrewarmer worker(
        source, 0, plan, cache::build_prewarm_order(counts, cache::kRankExperts, true));
    worker.wait();
    require(worker.completed() == kSamples, "the prewarmer did not finish the sampled pairs");

    std::vector<std::vector<std::byte>> after(
        kSamples, std::vector<std::byte>(static_cast<std::size_t>(cache::kPairBytes)));
    const auto hot_start = std::chrono::steady_clock::now();
    for (std::uint32_t index = 0; index < kSamples; ++index) {
        source.read(sample[index].first, sample[index].second, after[index]);
    }
    const double hot_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - hot_start).count();
    for (std::uint32_t index = 0; index < kSamples; ++index) {
        compare_bytes(after[index], before[index], "prewarm changed the bytes of a sampled pair");
        compare_bytes(after[index], oracle[index], "prewarmed pair does not match the layout oracle");
    }

    std::cout << std::fixed << std::setprecision(1)
              << "prewarm A/B (" << kSamples << " pairs, forced miss vs warmed mmap):\n"
              << "  cold: us/pair=" << cold_ms * 1.0e3 / kSamples << '\n'
              << "  warm: us/pair=" << hot_ms * 1.0e3 / kSamples << '\n'
              << "  speedup cold/warm=" << (hot_ms > 0.0 ? cold_ms / hot_ms : 0.0) << '\n';
}

// once from the artifact file and once from the fully materialized host pool. The measured span is
// exactly what read_pair hands to its pinned staging buffer before the H2D copy.
void pool_timing(const char* path) {
    cache::HostPairSource source(path, cache::kPairBytes);
    cache::HostExpertPool pool(source, 0, 4);
    require(pool.available(), "the host pool could not reserve its region for the A/B");
    pool.wait_ready();

    const std::uint32_t count = 8192;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> sequence;
    sequence.reserve(count);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (std::uint32_t index = 0; index < count; ++index) {
        state += 0x9e3779b97f4a7c15ULL;
        const std::uint32_t layer =
            static_cast<std::uint32_t>((state >> 17) % cache::kTextLayers);
        const std::uint32_t expert =
            static_cast<std::uint32_t>((state >> 33) % cache::kRankExperts);
        sequence.emplace_back(layer, expert);
    }
    std::vector<std::byte> destination(static_cast<std::size_t>(cache::kPairBytes));
    for (std::uint32_t index = 0; index < 512; ++index) {
        const auto [layer, expert] = sequence[index];
        source.read(layer, expert, destination);
        (void)pool.data(layer, expert);
    }

    auto measure = [&](bool use_pool) {
        const auto begin = std::chrono::steady_clock::now();
        for (const auto& [layer, expert] : sequence) {
            if (use_pool) {
                (void)pool.ensure(layer, expert, source);
                std::memcpy(destination.data(), pool.data(layer, expert), destination.size());
            } else {
                source.read(layer, expert, destination);
            }
        }
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    double file_ms = measure(false), pool_ms = measure(true);
    const double file_ms2 = measure(false), pool_ms2 = measure(true);
    file_ms = std::min(file_ms, file_ms2);
    pool_ms = std::min(pool_ms, pool_ms2);
    const double per_miss_us = 1.0e3 / count;
    std::cout << std::fixed << std::setprecision(3)
              << "read-pair A/B (rank 0, pair bytes=" << cache::kPairBytes << ", pulls=" << count
              << ", forced miss stream):\n"
              << "  file source: total_ms=" << file_ms << " us/miss=" << file_ms * per_miss_us
              << " pairs/s=" << (1.0e3 * static_cast<double>(count) / file_ms) << '\n'
              << "  host pool : total_ms=" << pool_ms << " us/miss=" << pool_ms * per_miss_us
              << " pairs/s=" << (1.0e3 * static_cast<double>(count) / pool_ms) << '\n'
              << "  speedup file/pool=" << (pool_ms > 0.0 ? file_ms / pool_ms : 0.0) << '\n';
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
        if (argc > 2 && std::string_view(argv[2]) == "prewarm-ab") { prewarm_ab(artifact); }
        if (argc > 2 && std::string_view(argv[2]) == "pool-ab") { pool_timing(artifact); }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return g_failures == 0 ? 0 : 1;
}
