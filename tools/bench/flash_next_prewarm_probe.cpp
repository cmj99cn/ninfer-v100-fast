// Startup page-cache prewarm evidence. Runs the production planner and worker against the real
// Flash-Next artifact at a chosen reserve, then samples mincore over the whole file. A small reserve
// heats more pairs and raises residency; a large reserve leaves most of the file cold. No inference
// or GPU state is involved, and no byte value is changed by the prewarm.

#include "artifact/reader.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"
#include "targets/qwen3_8_flash_next/impl/load/page_cache_prewarm.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>

namespace cache = ninfer::targets::qwen3_8_flash_next::detail;

namespace {

std::uint64_t meminfo_value(const char* label) {
    std::ifstream input("/proc/meminfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind(label, 0) != 0) { continue; }
        std::istringstream fields(line.substr(std::strlen(label)));
        std::uint64_t kilobytes = 0;
        if (fields >> kilobytes) { return kilobytes * 1024ULL; }
    }
    return 0;
}

void drop_cache(const char* path) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { return; }
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    (void)::close(fd);
}

std::vector<std::uint64_t> profile_counts(const char* path) {
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(cache::kRankPairs), 0);
    if (path == nullptr) { return counts; }
    std::ifstream input(path);
    if (!input) { throw std::runtime_error(std::string("cannot read profile ") + path); }
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::uint64_t layer = 0, expert = 0, count = 0;
        if (!(fields >> layer >> expert >> count)) { continue; }
        if (layer >= cache::kTextLayers || expert >= static_cast<std::uint64_t>(cache::kRankExperts)) {
            continue;
        }
        counts[static_cast<std::size_t>(layer) * cache::kRankExperts + expert] = count;
    }
    return counts;
}

struct Residency {
    std::uint64_t pages = 0;
    std::uint64_t resident = 0;
};

Residency sample_residency(const char* path) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { throw std::runtime_error(std::string("cannot open artifact ") + path); }
    struct stat status {};
    if (::fstat(fd, &status) != 0) {
        (void)::close(fd);
        throw std::runtime_error("cannot stat artifact");
    }
    const std::size_t bytes = static_cast<std::size_t>(status.st_size);
    void* mapping = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    (void)::close(fd);
    if (mapping == MAP_FAILED) { throw std::runtime_error("cannot map artifact"); }
    std::vector<unsigned char> vec(static_cast<std::size_t>(bytes) / 4096);
    Residency result;
    if (::mincore(mapping, vec.size() * 4096, vec.data()) == 0) {
        result.pages = vec.size();
        for (unsigned char byte : vec) { result.resident += (byte & 1U) != 0; }
    }
    (void)::munmap(mapping, bytes);
    return result;
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = nullptr;
    const char* profile = nullptr;
    double reserve_gib = 12.0;
    bool drop = false;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        auto next = [&]() -> const char* {
            if (index + 1 >= argc) { throw std::invalid_argument("missing value for " + arg); }
            return argv[++index];
        };
        if (arg == "--artifact") { artifact = next(); }
        else if (arg == "--profile") { profile = next(); }
        else if (arg == "--reserve-gib") { reserve_gib = std::strtod(next(), nullptr); }
        else if (arg == "--drop") { drop = true; }
        else { throw std::invalid_argument("unknown argument " + arg); }
    }
    if (artifact == nullptr || reserve_gib < 0.0) {
        std::cerr << "usage: flash_next_prewarm_probe --artifact PATH [--profile PATH] "
                     "[--reserve-gib N] [--drop]\n";
        return 2;
    }
    try {
        if (drop) { drop_cache(artifact); }
        const auto available = meminfo_value("MemAvailable:");
        const auto swap_used = meminfo_value("SwapTotal:") - meminfo_value("SwapFree:");
        cache::HostPairSource source(artifact, cache::kPairBytes);
        const auto counts = profile_counts(profile);
        const std::uint64_t reserve = static_cast<std::uint64_t>(reserve_gib * 1024.0 * 1024.0 * 1024.0);
        auto plan = cache::make_prewarm_plan(reserve, cache::kRankPairs, cache::kPairBytes);
        auto order = cache::build_prewarm_order(counts, cache::kRankExperts, profile != nullptr);
        cache::PageCachePrewarmer worker(source, 0, plan, std::move(order));
        worker.wait();
        const auto residency = sample_residency(artifact);
        const auto available_after = meminfo_value("MemAvailable:");
        const auto swap_used_after = meminfo_value("SwapTotal:") - meminfo_value("SwapFree:");
        std::printf(
            "{\"reserve_gib\":%.3f,\"mem_available_bytes\":%llu,\"budget_bytes\":%llu,"
            "\"prewarm_pairs\":%u,\"completed\":%u,\"elapsed_ms\":%.1f,"
            "\"swap_used_before_bytes\":%llu,\"swap_used_after_bytes\":%llu,"
            "\"mem_available_after_bytes\":%llu,"
            "\"pages\":%llu,\"resident_pages\":%llu,\"resident_ratio\":%.6f}\n",
            reserve_gib, static_cast<unsigned long long>(available),
            static_cast<unsigned long long>(plan.budget_bytes), plan.prewarm_pairs,
            worker.completed(), worker.elapsed_ms(),
            static_cast<unsigned long long>(swap_used),
            static_cast<unsigned long long>(swap_used_after),
            static_cast<unsigned long long>(available_after),
            static_cast<unsigned long long>(residency.pages),
            static_cast<unsigned long long>(residency.resident),
            residency.pages == 0 ? 0.0
                                 : static_cast<double>(residency.resident) /
                                       static_cast<double>(residency.pages));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
