// Host-only oracle for the F1 ExpertDelivery framework port: the upstream CpuSpinPool dispatch
// contract, ExpertSplit's fitted share, and ExpertDelivery's blob/alias admission checks. The
// device paths (banks, lending, doorbell, three-way delivery) are exercised by the upstream GPU
// suite, not by this host-only test.

#include "core/cpu_spin_pool.h"
#include "core/expert_delivery.h"
#include "core/expert_delivery_context.h"
#include "core/expert_split.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

int failures = 0;

void require(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

void expect_invalid(const std::vector<ExpertDeliveryLayer>& layers, ExpertDeliveryOptions options,
                    const std::string& message) {
    const RankContext rank{};
    try {
        ExpertDelivery delivery(rank, {}, layers, options);
        require(false, message + ": malformed input was accepted");
    } catch (const std::invalid_argument&) {
        // The only host-only contract: invalid blobs and aliases are rejected before any device
        // allocation. A CUDA error from constructing a valid delivery would be a different type.
    }
}

ExpertDeliveryLayer one_layer(std::size_t experts = 2) {
    ExpertDeliveryLayer layer;
    for (std::size_t e = 0; e < experts; ++e) {
        ExpertBlob blob;
        blob.bytes = 256;
        blob.pinned = reinterpret_cast<const void*>(std::uintptr_t(0x1000 + e * 256));
        layer.experts.push_back({blob});
    }
    layer.aliases = {{0, 0}, {0, 128}};
    return layer;
}

ExpertDeliveryOptions options() {
    ExpertDeliveryOptions result;
    result.pair_capacity = 8;
    return result;
}

void spin_pool_dispatch() {
    CpuSpinPool pool(3, false);
    require(pool.threads() == 3, "the calling thread is one of the pool's threads");
    pool.spin(true);

    std::vector<std::atomic<int>> seen(64);
    for (auto& entry : seen) { entry.store(0); }
    std::atomic<int> side_runs{0};
    const auto begin = std::chrono::steady_clock::now();
    pool.run(seen.size(),
             [&](std::size_t index) {
                 seen[index].fetch_add(1, std::memory_order_relaxed);
             },
             [&] { side_runs.fetch_add(1, std::memory_order_relaxed); },
             /*pin=*/false);
    const auto end = pool.finished();
    require(end >= begin, "finished() is stamped no earlier than the run's start");
    require(side_runs.load() == 1, "run() calls side() exactly once");
    int total = 0;
    bool once = true;
    for (const auto& entry : seen) {
        const int count = entry.load();
        total += count;
        once &= count == 1;
    }
    require(once && total == int(seen.size()), "every job index is claimed exactly once");

    std::atomic<int> empty_side{0};
    pool.run(0, [](std::size_t) { require(false, "an empty run must not run a job"); },
             [&] { empty_side.fetch_add(1); }, false);
    require(empty_side.load() == 1, "an empty run still calls side()");

    try {
        pool.run(4, [](std::size_t index) {
            if (index == 2) { throw std::runtime_error("job failure"); }
        }, [] {}, false);
        require(false, "run() rethrows a worker failure");
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "job failure", "the original failure reaches run()");
    }
    // After a failure the pool must still be usable; a second run barriers normally.
    std::atomic<int> recovered{0};
    pool.run(8, [&](std::size_t) { recovered.fetch_add(1); }, [] {}, false);
    require(recovered.load() == 8, "a failed run does not poison the pool");
    pool.spin(false);
}

void spin_pool_row_tasks() {
    const std::vector<RowPart> parts{{640, 1.0}, {320, 2.0}};
    const auto tasks = row_tasks(parts, 4, 64);
    require(!tasks.empty(), "a positive part yields tasks");
    for (const auto& task : tasks) {
        require(task.part < parts.size(), "a task stays in its part");
        require(task.begin < task.end && task.end <= parts[task.part].rows,
                "a task names a nonempty in-range row span");
        require(task.begin % 64 == 0, "a task starts on its quantum");
    }
    require(row_tasks({}, 4, 64).empty(), "no parts yield no tasks");
    require(usable_cpus() >= 1 && physical_core_cpus().size() >= 1 && pool_cpu_count() >= 1,
            "CPU budgets are at least one");
}

void split_share() {
    require(ExpertSplit::cpu_work(2.0, 1) == 2.0, "one pair's work is the stored megabytes");
    require(std::abs(ExpertSplit::cpu_work(2.0, 3) - 3.0) < 1e-12,
            "each extra pair adds a quarter of the stored megabytes");

    ExpertSplit split;
    const std::vector<int> pairs{4, 2, 1};
    require(split.cpu_count(pairs, 1.0) == 1, "the CPU takes the expert with one pair");
    require(split.cpu_count(pairs, 1.0, 2) == 1, "gpu_least keeps the first two experts on the GPU");
    require(split.cpu_count(pairs, 1.0, 3) == 0, "a full GPU reserve leaves nothing to the CPU");

    // With all copies assigned to the GPU the split probes one CPU expert after eight calls,
    // so both fitted lines keep following the machine.
    ExpertSplit probing;
    const std::vector<int> tiny{1, 1};
    for (int call = 0; call < 8; ++call) {
        require(probing.cpu_count(tiny, 8.0) == 0, "the first eight calls copy every miss");
    }
    require(probing.cpu_count(tiny, 8.0) == 1, "an idle CPU side is probed once");
    probing.computed(1.0, 1.0);
    probing.copied(16.0, 1000.0);
    require(probing.cpu_count(tiny, 8.0) <= 1, "a fitted share stays within the call's experts");
}

void delivery_admission() {
    ExpertDeliveryOptions opts = options();
    expect_invalid({}, opts, "a delivery needs layers");

    auto layer = one_layer();
    opts.pair_capacity = 0;
    expect_invalid({layer}, opts, "a delivery needs a pair capacity");
    opts = options();
    opts.banks = 0;
    expect_invalid({layer}, opts, "zero banks are rejected");
    opts.banks = 3;
    expect_invalid({layer}, opts, "more than two banks are rejected");

    ExpertDeliveryLayer empty;
    expect_invalid({empty}, options(), "a layer needs experts and aliases");

    auto no_bytes = one_layer(1);
    no_bytes.experts[0][0].bytes = 0;
    expect_invalid({no_bytes}, options(), "an empty blob is rejected");

    auto both_sources = one_layer(1);
    both_sources.experts[0][0].extents = {{0, 0, 256}};
    expect_invalid({both_sources}, options(), "pinned bytes and file extents are exclusive");

    auto partial_extents = one_layer(1);
    partial_extents.experts[0][0].pinned = nullptr;
    partial_extents.experts[0][0].extents = {{0, 0, 128}};
    expect_invalid({partial_extents}, options(), "file extents must cover the blob");

    auto blob_mismatch = one_layer(2);
    blob_mismatch.experts[1].clear();
    expect_invalid({blob_mismatch}, options(), "every expert of a layer needs its blobs");

    auto bad_alias = one_layer(1);
    bad_alias.aliases = {{0, 256}};
    expect_invalid({bad_alias}, options(), "an alias must lie inside its blob");
}

} // namespace

int main() {
    spin_pool_dispatch();
    spin_pool_row_tasks();
    split_share();
    delivery_admission();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "expert delivery framework: PASS\n";
    return 0;
}
