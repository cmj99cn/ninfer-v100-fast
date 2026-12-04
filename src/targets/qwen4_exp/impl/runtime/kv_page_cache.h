#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/qsa.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::qwen4_exp::detail {

enum class KvPageState : std::uint8_t { Unwritten, Device, Host };

// Host-tier page cache for one QSA layer's token K/V planes.
//
// It owns a local PageMajor PagedKVPool (BF16 K, FP16 V) sized for `device_pages` physical
// slots, a pinned host slab addressed by logical page, and an I32 logical->slot token table.
// Every byte movement goes through PagedKVPool's verbatim plane copy (no decode/scale/repack).
//
// PagedKVHostTier is used only as the pinned host slab plus the verbatim D2H mover. The cache
// is the ownership authority: a host slot is exactly its logical page (so it is unique by
// construction), and a logical page owns at most one device slot. Because the tier binds a
// spilled physical page to a fixed host slot, the cache releases that binding right after each
// spill and performs the page-in itself through `PagedKVPool::copy_page_h2d` into the chosen
// slot. `validate_invariants()` checks both ownership directions and the token table.
//
// One stream is fixed at construction; every ensure/spill call must name that same stream. All
// transfers and table uploads are therefore ordered, so a slot or host slot may be reused
// immediately after a spill/restore is enqueued.
class QsaPageCache {
public:
    QsaPageCache(std::int32_t head_dim, std::int32_t kv_heads, std::uint32_t logical_pages,
                 std::uint32_t device_pages, std::uint32_t host_mib, cudaStream_t stream,
                 ops::QsaKvStorage storage = ops::QsaKvStorage::Bf16Fp16)
        : plan_(make_pool_plan(head_dim, kv_heads, logical_pages, device_pages, storage)),
          backing_(plan_.bytes),
          pool_({backing_.p, backing_.bytes}, plan_.layout),
          tier_(pool_, resolve_host_pages(pool_, logical_pages, host_mib)),
          token_table_device_(sizeof(std::int32_t) * static_cast<std::size_t>(logical_pages)),
          token_table_host_(static_cast<std::size_t>(logical_pages), -1),
          state_(static_cast<std::size_t>(logical_pages), KvPageState::Unwritten),
          slot_of_(static_cast<std::size_t>(logical_pages), -1),
          logical_of_slot_(static_cast<std::size_t>(device_pages), -1),
          slot_last_used_(static_cast<std::size_t>(device_pages), 0),
          pin_count_(static_cast<std::size_t>(logical_pages), 0),
          logical_pages_(logical_pages),
          device_pages_(device_pages),
          stream_(stream),
          storage_(storage),
          quant_group_(storage == ops::QsaKvStorage::Int8Group64 ? 64 : 0) {
        upload_table(stream);
        validate_invariants();
    }

    QsaPageCache(const QsaPageCache&)            = delete;
    QsaPageCache& operator=(const QsaPageCache&) = delete;
    QsaPageCache(QsaPageCache&&)                 = delete;
    QsaPageCache& operator=(QsaPageCache&&)      = delete;

    [[nodiscard]] Tensor k_pages() const { return pool_.plane(0); }
    [[nodiscard]] Tensor v_pages() const { return pool_.plane(1); }
    [[nodiscard]] Tensor k_scale_pages() const {
        return storage_ == ops::QsaKvStorage::Int8Group64 ? pool_.plane(2) : Tensor{};
    }
    [[nodiscard]] Tensor v_scale_pages() const {
        return storage_ == ops::QsaKvStorage::Int8Group64 ? pool_.plane(3) : Tensor{};
    }
    [[nodiscard]] ops::QsaKvStorage storage() const noexcept { return storage_; }
    [[nodiscard]] std::int32_t quant_group() const noexcept { return quant_group_; }

    [[nodiscard]] Tensor token_page_table() const {
        return Tensor(token_table_device_.p, DType::I32,
                      {static_cast<std::int32_t>(logical_pages_), 1});
    }

    [[nodiscard]] std::uint32_t device_pages() const noexcept { return device_pages_; }
    [[nodiscard]] std::uint32_t logical_pages() const noexcept { return logical_pages_; }

    // Device residency this cache owns: both plane backings plus the logical->slot token table.
    [[nodiscard]] std::uint64_t device_bytes() const noexcept {
        return static_cast<std::uint64_t>(plan_.bytes) + token_table_device_.bytes;
    }
    // Pinned host slab backing the spilled logical pages.
    [[nodiscard]] std::uint64_t host_bytes() const noexcept {
        return static_cast<std::uint64_t>(tier_.host_bytes());
    }

    void pin(std::uint32_t logical_page) {
        require_logical(logical_page);
        ++pin_count_[logical_page];
    }

    void unpin(std::uint32_t logical_page) {
        require_logical(logical_page);
        if (pin_count_[logical_page] == 0) {
            throw std::logic_error("QSA page cache unpin of a non-pinned page");
        }
        --pin_count_[logical_page];
    }

    [[nodiscard]] bool pinned(std::uint32_t logical_page) const {
        require_logical(logical_page);
        return pin_count_[logical_page] != 0;
    }

    void ensure_write_pages(std::span<const std::uint32_t> pages, cudaStream_t stream) {
        require_usable();
        require_stream(stream);
        bool mutated = false;
        try {
            for (const std::uint32_t page : pages) {
                require_logical(page);
                switch (state_[page]) {
                    case KvPageState::Unwritten: {
                        const std::uint32_t slot = acquire_slot(stream);
                        tier_.mark_device_resident(static_cast<std::int32_t>(slot));
                        attach(slot, page);
                        break;
                    }
                    case KvPageState::Device: {
                        token_table_host_[page] = slot_of_[page];
                        touch(static_cast<std::uint32_t>(slot_of_[page]));
                        break;
                    }
                    case KvPageState::Host: {
                        const std::uint32_t slot = acquire_slot(stream);
                        restore_into(slot, page, stream);
                        break;
                    }
                }
                mutated = true;
            }
            upload_table(stream);
            validate_invariants();
        } catch (...) {
            // A failure before any page transition leaves the cache consistent; a failure after
            // one can leave a half-applied span, so refuse later operations until reset().
            poisoned_ = poisoned_ || mutated;
            throw;
        }
    }

    void ensure_attention_pages(std::span<const std::uint32_t> pages, cudaStream_t stream) {
        require_usable();
        require_stream(stream);
        bool mutated = false;
        try {
            for (const std::uint32_t page : pages) {
                require_logical(page);
                switch (state_[page]) {
                    case KvPageState::Unwritten: {
                        throw std::logic_error("QSA page cache attention requested an unwritten page");
                    }
                    case KvPageState::Device: {
                        token_table_host_[page] = slot_of_[page];
                        touch(static_cast<std::uint32_t>(slot_of_[page]));
                        break;
                    }
                    case KvPageState::Host: {
                        const std::uint32_t slot = acquire_slot(stream);
                        restore_into(slot, page, stream);
                        break;
                    }
                }
                mutated = true;
            }
            upload_table(stream);
            validate_invariants();
        } catch (...) {
            poisoned_ = poisoned_ || mutated;
            throw;
        }
    }

    // Test-only drain helper. Production paging evicts through `acquire_slot`; this keeps the
    // page-cache unit tests able to exercise the host slab without reaching into the slot policy.
    void spill_unpinned(cudaStream_t stream) {
        require_usable();
        require_stream(stream);
        bool changed = false;
        for (std::uint32_t slot = 0; slot < device_pages_; ++slot) {
            const std::int32_t page = logical_of_slot_[slot];
            if (page < 0) { continue; }
            const auto logical = static_cast<std::uint32_t>(page);
            if (state_[logical] != KvPageState::Device || pinned(logical)) { continue; }
            spill_slot(slot, stream);
            changed = true;
        }
        if (changed) { upload_table(stream); }
        validate_invariants();
    }

    // The partial tail page carried between calls. It stays pinned so the next call can append to
    // it without a spill/restore. `retain_tail` assumes the caller already holds exactly one pin on
    // the page; `release_tail` drops that pin.
    [[nodiscard]] std::int32_t pinned_tail() const noexcept { return pinned_tail_; }

    void retain_tail(std::uint32_t logical_page) {
        require_logical(logical_page);
        if (pin_count_[logical_page] != 1) {
            throw std::logic_error("QSA page cache retained a tail without exactly one pin");
        }
        if (pinned_tail_ >= 0 && static_cast<std::uint32_t>(pinned_tail_) != logical_page) {
            unpin(static_cast<std::uint32_t>(pinned_tail_));
        }
        pinned_tail_ = static_cast<std::int32_t>(logical_page);
    }

    void release_tail() {
        if (pinned_tail_ < 0) { return; }
        unpin(static_cast<std::uint32_t>(pinned_tail_));
        pinned_tail_ = -1;
    }

    // Drops every device slot, host binding, pin and mapping. The logical pages become Unwritten;
    // the pinned host slab is kept but no page references it. Same stream as every other call.
    void reset(cudaStream_t stream) {
        require_stream(stream);
        // Release any stale host-slot ownership recorded on the device slots before the slots are
        // reused by a fresh request.
        for (std::uint32_t slot = 0; slot < device_pages_; ++slot) {
            tier_.mark_device_resident(static_cast<std::int32_t>(slot));
            logical_of_slot_[slot] = -1;
            slot_last_used_[slot]  = 0;
        }
        for (std::uint32_t page = 0; page < logical_pages_; ++page) {
            state_[page]            = KvPageState::Unwritten;
            slot_of_[page]          = -1;
            token_table_host_[page] = -1;
            pin_count_[page]        = 0;
        }
        clock_        = 0;
        pinned_tail_  = -1;
        spill_count_  = 0;
        restore_count_ = 0;
        upload_table(stream);
        validate_invariants();
        poisoned_ = false;
    }

    [[nodiscard]] KvPageState state(std::uint32_t logical_page) const {
        require_logical(logical_page);
        return state_[logical_page];
    }

    [[nodiscard]] std::int32_t slot_of(std::uint32_t logical_page) const {
        require_logical(logical_page);
        return slot_of_[logical_page];
    }

    [[nodiscard]] std::uint64_t spill_count() const noexcept { return spill_count_; }
    [[nodiscard]] std::uint64_t restore_count() const noexcept { return restore_count_; }
    // Process-lifetime totals. `reset()` clears the since-reset counters above but not these, so a
    // caller can derive per-request page traffic from two snapshots without relying on reset order.
    [[nodiscard]] std::uint64_t lifetime_spill_count() const noexcept {
        return lifetime_spill_count_;
    }
    [[nodiscard]] std::uint64_t lifetime_restore_count() const noexcept {
        return lifetime_restore_count_;
    }

    [[nodiscard]] std::uint64_t host_page_count() const {
        return static_cast<std::uint64_t>(
            std::count(state_.begin(), state_.end(), KvPageState::Host));
    }

    [[nodiscard]] std::uint64_t device_page_count() const {
        return static_cast<std::uint64_t>(
            std::count(state_.begin(), state_.end(), KvPageState::Device));
    }

    // Throws std::logic_error if the logical page, device slot, and token table disagree.
    // Every Device page owns exactly one slot, every slot owns exactly one Device page, and a
    // Host or Unwritten page owns no slot. Called after every state transition.
    void validate_invariants() const {
        for (std::uint32_t page = 0; page < logical_pages_; ++page) {
            const KvPageState page_state = state_[page];
            if (page_state == KvPageState::Device) {
                const std::int32_t slot = slot_of_[page];
                if (slot < 0 || static_cast<std::uint32_t>(slot) >= device_pages_) {
                    throw std::logic_error("QSA page cache device page has no slot");
                }
                if (logical_of_slot_[static_cast<std::size_t>(slot)] !=
                    static_cast<std::int32_t>(page)) {
                    throw std::logic_error("QSA page cache slot does not point back to its page");
                }
                if (token_table_host_[page] != slot) {
                    throw std::logic_error("QSA page cache token table disagrees with the slot");
                }
            } else {
                if (slot_of_[page] != -1) {
                    throw std::logic_error("QSA page cache non-device page owns a slot");
                }
                if (token_table_host_[page] != -1) {
                    throw std::logic_error("QSA page cache non-device page has a table slot");
                }
            }
        }
        for (std::uint32_t slot = 0; slot < device_pages_; ++slot) {
            const std::int32_t page = logical_of_slot_[slot];
            if (page < 0) { continue; }
            if (static_cast<std::uint32_t>(page) >= logical_pages_) {
                throw std::logic_error("QSA page cache slot points outside the logical pages");
            }
            if (state_[static_cast<std::size_t>(page)] != KvPageState::Device) {
                throw std::logic_error("QSA page cache slot points to a non-device page");
            }
            if (slot_of_[static_cast<std::size_t>(page)] != static_cast<std::int32_t>(slot)) {
                throw std::logic_error("QSA page cache page does not point back to its slot");
            }
        }
    }

private:
    struct PoolPlan {
        PagedKVPoolLayout layout;
        std::size_t bytes = 0;
    };

    static PoolPlan make_pool_plan(std::int32_t head_dim, std::int32_t kv_heads,
                                   std::uint32_t logical_pages, std::uint32_t device_pages,
                                   ops::QsaKvStorage storage) {
        if (logical_pages == 0 || device_pages == 0 || device_pages > logical_pages) {
            throw std::invalid_argument("QSA page cache geometry must be positive");
        }
        PagedKVPoolSpec spec;
        spec.page_group_count      = device_pages;
        // The cache owns the logical->slot token table, so the pool's own block table is unused.
        // Size it to the device extent instead of duplicating the logical-page table.
        spec.logical_page_capacity = device_pages;
        spec.table_rows            = 1;
        spec.plane_order           = PagedKVPlaneOrder::PageMajor;
        if (storage == ops::QsaKvStorage::Int8Group64) {
            if (head_dim % 64 != 0) {
                throw std::invalid_argument(
                    "QSA INT8-G64 page cache requires head_dim divisible by 64");
            }
            spec.planes.push_back(PagedKVPlaneSpec{DType::I8, head_dim, kv_heads, 256});
            spec.planes.push_back(PagedKVPlaneSpec{DType::I8, head_dim, kv_heads, 256});
            spec.planes.push_back(
                PagedKVPlaneSpec{DType::FP16, head_dim / 64, kv_heads, 256});
            spec.planes.push_back(
                PagedKVPlaneSpec{DType::FP16, head_dim / 64, kv_heads, 256});
        } else if (storage == ops::QsaKvStorage::Bf16Fp16) {
            spec.planes.push_back(PagedKVPlaneSpec{DType::BF16, head_dim, kv_heads, 256});
            spec.planes.push_back(PagedKVPlaneSpec{DType::FP16, head_dim, kv_heads, 256});
        } else {
            throw std::invalid_argument("QSA page cache storage profile is not supported");
        }

        LayoutBuilder builder;
        PoolPlan plan;
        plan.layout = plan_paged_kv_pool(builder, spec);
        plan.bytes  = builder.finish(256);
        return plan;
    }

    static std::uint32_t resolve_host_pages(const PagedKVPool& pool,
                                            std::uint32_t logical_pages,
                                            std::uint32_t host_mib) {
        const std::size_t page_bytes = pool.per_page_bytes();
        if (page_bytes == 0 || logical_pages == 0) {
            throw std::invalid_argument("QSA page cache geometry must be positive");
        }
        if (page_bytes > std::numeric_limits<std::size_t>::max() / logical_pages) {
            throw std::invalid_argument("QSA page cache host slab size overflows");
        }
        const std::size_t required = page_bytes * logical_pages;
        if (host_mib == 0) { return logical_pages; }
        constexpr std::size_t kMib = 1024U * 1024U;
        if (host_mib > std::numeric_limits<std::size_t>::max() / kMib) {
            throw std::invalid_argument("QSA page cache host_mib overflows");
        }
        const std::size_t requested = static_cast<std::size_t>(host_mib) * kMib;
        if (requested < required) {
            throw std::invalid_argument("QSA page cache host_mib is too small for its logical pages");
        }
        const std::size_t capacity = requested / page_bytes;
        if (capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("QSA page cache host page count overflows");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    void require_logical(std::uint32_t logical_page) const {
        if (logical_page >= logical_pages_) {
            throw std::invalid_argument("QSA page cache logical page is out of range");
        }
    }

    void require_stream(cudaStream_t stream) const {
        if (stream != stream_) {
            throw std::logic_error("QSA page cache operation used a different stream");
        }
    }

    // A failed page transition can leave the slot/table state half-updated. Refuse every later
    // page operation until the owner discards the request with reset().
    void require_usable() const {
        if (poisoned_) {
            throw std::logic_error(
                "QSA page cache is poisoned by a failed page transition; reset() is required");
        }
    }

    void touch(std::uint32_t slot) { slot_last_used_[slot] = ++clock_; }

    void attach(std::uint32_t slot, std::uint32_t page) {
        if (state_[page] == KvPageState::Device) {
            throw std::logic_error("QSA page cache attached an already device-resident page");
        }
        if (logical_of_slot_[slot] >= 0) {
            throw std::logic_error("QSA page cache attached an occupied device slot");
        }
        state_[page]            = KvPageState::Device;
        slot_of_[page]          = static_cast<std::int32_t>(slot);
        logical_of_slot_[slot]  = static_cast<std::int32_t>(page);
        token_table_host_[page] = static_cast<std::int32_t>(slot);
        touch(slot);
    }

    void spill_slot(std::uint32_t slot, cudaStream_t stream) {
        const std::int32_t page = logical_of_slot_[slot];
        if (page < 0) { return; }
        const auto logical = static_cast<std::uint32_t>(page);
        if (state_[logical] != KvPageState::Device ||
            slot_of_[logical] != static_cast<std::int32_t>(slot)) {
            throw std::logic_error("QSA page cache spilled a page that is not device-resident");
        }
        (void)tier_.spill_page_to_host(static_cast<std::int32_t>(slot), logical, stream);
        tier_.mark_device_resident(static_cast<std::int32_t>(slot));
        state_[logical]            = KvPageState::Host;
        slot_of_[logical]          = -1;
        logical_of_slot_[slot]     = -1;
        token_table_host_[logical] = -1;
        ++spill_count_;
        ++lifetime_spill_count_;
    }

    std::uint32_t acquire_slot(cudaStream_t stream) {
        for (std::uint32_t slot = 0; slot < device_pages_; ++slot) {
            if (logical_of_slot_[slot] < 0) { return slot; }
        }

        std::int32_t victim     = -1;
        std::uint64_t victim_at = 0;
        for (std::uint32_t slot = 0; slot < device_pages_; ++slot) {
            const std::int32_t page = logical_of_slot_[slot];
            if (page < 0) { continue; }
            const auto logical = static_cast<std::uint32_t>(page);
            if (state_[logical] != KvPageState::Device || pinned(logical)) { continue; }
            if (victim < 0 || slot_last_used_[slot] < victim_at) {
                victim    = static_cast<std::int32_t>(slot);
                victim_at = slot_last_used_[slot];
            }
        }
        if (victim < 0) {
            throw std::runtime_error(
                "QSA page cache has no free or evictable device slot");
        }
        const auto slot = static_cast<std::uint32_t>(victim);
        spill_slot(slot, stream);
        return slot;
    }

    void restore_into(std::uint32_t slot, std::uint32_t page, cudaStream_t stream) {
        if (state_[page] != KvPageState::Host) {
            throw std::logic_error("QSA page cache restored a non-host page");
        }
        if (!pool_.copy_page_h2d(tier_.host_page_data(page), static_cast<std::int32_t>(slot),
                                 stream)) {
            (void)cudaGetLastError();
            throw std::runtime_error("QSA page cache restore copy failed");
        }
        tier_.mark_device_resident(static_cast<std::int32_t>(slot));
        attach(slot, page);
        ++restore_count_;
        ++lifetime_restore_count_;
    }

    void upload_table(cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(token_table_device_.p, token_table_host_.data(),
                                   token_table_host_.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    PoolPlan plan_;
    DeviceBuffer backing_;
    PagedKVPool pool_;
    PagedKVHostTier tier_;
    DeviceBuffer token_table_device_;
    std::vector<std::int32_t> token_table_host_;
    std::vector<KvPageState> state_;
    std::vector<std::int32_t> slot_of_;
    std::vector<std::int32_t> logical_of_slot_;
    std::vector<std::uint64_t> slot_last_used_;
    std::vector<std::uint32_t> pin_count_;
    std::uint64_t clock_          = 0;
    std::uint32_t logical_pages_  = 0;
    std::uint32_t device_pages_   = 0;
    cudaStream_t stream_          = nullptr;
    ops::QsaKvStorage storage_    = ops::QsaKvStorage::Bf16Fp16;
    std::int32_t quant_group_     = 0;
    bool poisoned_                = false;
    std::int32_t pinned_tail_     = -1;
    std::uint64_t spill_count_    = 0;
    std::uint64_t restore_count_  = 0;
    std::uint64_t lifetime_spill_count_   = 0;
    std::uint64_t lifetime_restore_count_ = 0;
};

// One consecutive run of attention rows whose requested logical pages, together with the pinned
// write span, fit in the device slot budget.
struct QsaAttentionGroup {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    std::vector<std::uint32_t> pages;
};

// Splits `rows` into consecutive groups whose K/V page union (seeded with `write_pages`) fits in
// `device_pages`. A single row must fit; a row union touching more pages than the device budget
// throws std::logic_error. `counts` is [rows], `selection` is [selection_capacity, rows] (row-major
// by row), and `positions` is [rows]. The returned `pages` are unique but not sorted; every group
// includes the write pages.
[[nodiscard]] inline std::vector<QsaAttentionGroup> plan_qsa_attention_groups(
    std::span<const std::uint32_t> write_pages, std::span<const std::int32_t> counts,
    std::span<const std::int32_t> selection, std::span<const std::int32_t> positions,
    std::uint32_t rows, std::uint32_t selection_capacity, std::uint32_t logical_pages,
    std::uint32_t device_pages) {
    if (device_pages == 0) {
        throw std::invalid_argument("QSA attention grouping requires a positive device page budget");
    }
    if (counts.size() < rows || positions.size() < rows ||
        selection.size() < static_cast<std::size_t>(selection_capacity) * rows) {
        throw std::invalid_argument("QSA attention grouping host metadata is too short");
    }
    for (const std::uint32_t page : write_pages) {
        if (page >= logical_pages) {
            throw std::invalid_argument("QSA attention grouping write page is out of range");
        }
    }

    std::vector<std::uint32_t> mark(static_cast<std::size_t>(logical_pages), 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> union_pages;
    std::vector<std::uint32_t> row_pages;
    std::vector<QsaAttentionGroup> groups;

    const auto begin_group = [&] {
        ++stamp;
        union_pages.clear();
        for (const std::uint32_t page : write_pages) {
            if (mark[page] != stamp) {
                mark[page] = stamp;
                union_pages.push_back(page);
            }
        }
    };

    std::uint32_t group_begin = 0;
    begin_group();
    for (std::uint32_t t = 0; t < rows; ++t) {
        const std::int32_t count = counts[t];
        if (count < 0 || count > static_cast<std::int32_t>(selection_capacity)) {
            throw std::invalid_argument("QSA attention grouping count is out of range");
        }
        row_pages.clear();
        const std::size_t base = static_cast<std::size_t>(selection_capacity) * t;
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int32_t block = selection[base + static_cast<std::size_t>(i)];
            if (block < 0) {
                throw std::invalid_argument("QSA attention grouping selection is negative");
            }
            const std::uint32_t page =
                static_cast<std::uint32_t>(block) / static_cast<std::uint32_t>(ops::kQsaIndexBlockPageSize);
            if (page >= logical_pages) {
                throw std::invalid_argument("QSA attention grouping selection page is out of range");
            }
            row_pages.push_back(page);
        }
        const std::int32_t position = positions[t];
        if (position < 0) {
            throw std::invalid_argument("QSA attention grouping position is negative");
        }
        const std::uint32_t tail_page =
            static_cast<std::uint32_t>(position) / static_cast<std::uint32_t>(ops::kQsaTokenPageSize);
        if (tail_page >= logical_pages) {
            throw std::invalid_argument("QSA attention grouping tail page is out of range");
        }
        row_pages.push_back(tail_page);
        std::sort(row_pages.begin(), row_pages.end());
        row_pages.erase(std::unique(row_pages.begin(), row_pages.end()), row_pages.end());

        std::size_t new_pages = 0;
        for (const std::uint32_t page : row_pages) {
            if (mark[page] != stamp) { ++new_pages; }
        }
        if (t > group_begin && union_pages.size() + new_pages > device_pages) {
            groups.push_back(QsaAttentionGroup{group_begin, t, union_pages});
            group_begin = t;
            begin_group();
            new_pages = 0;
            for (const std::uint32_t page : row_pages) {
                if (mark[page] != stamp) { ++new_pages; }
            }
        }
        for (const std::uint32_t page : row_pages) {
            if (mark[page] != stamp) {
                mark[page] = stamp;
                union_pages.push_back(page);
            }
        }
        if (union_pages.size() > device_pages) {
            throw std::logic_error(
                "a QSA attention row exceeds the device page budget; the resident floor is too small");
        }
    }
    if (rows > group_begin) { groups.push_back(QsaAttentionGroup{group_begin, rows, union_pages}); }
    return groups;
}

} // namespace ninfer::targets::qwen4_exp::detail
