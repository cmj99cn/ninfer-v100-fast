#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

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
// The host tier binds a spilled physical page to the host slot it was spilled into. A slot is
// therefore reused only after the cache detaches the spill bookkeeping; the cache keeps the
// spill bytes in the pinned slab and performs the page-in itself with the same pool copy path.
// All transfers and table uploads run on the caller's single stream, so a slot or host slot may
// be reused immediately after a spill/restore is enqueued.
class QsaPageCache {
public:
    QsaPageCache(std::int32_t head_dim, std::int32_t kv_heads, std::uint32_t logical_pages,
                 std::uint32_t device_pages, std::uint32_t host_mib, cudaStream_t stream)
        : plan_(make_pool_plan(head_dim, kv_heads, logical_pages, device_pages)),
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
          device_pages_(device_pages) {
        upload_table(stream);
    }

    QsaPageCache(const QsaPageCache&)            = delete;
    QsaPageCache& operator=(const QsaPageCache&) = delete;
    QsaPageCache(QsaPageCache&&)                 = delete;
    QsaPageCache& operator=(QsaPageCache&&)      = delete;

    [[nodiscard]] Tensor k_pages() const { return pool_.plane(0); }
    [[nodiscard]] Tensor v_pages() const { return pool_.plane(1); }

    [[nodiscard]] Tensor token_page_table() const {
        return Tensor(token_table_device_.p, DType::I32,
                      {static_cast<std::int32_t>(logical_pages_), 1});
    }

    [[nodiscard]] std::uint32_t device_pages() const noexcept { return device_pages_; }
    [[nodiscard]] std::uint32_t logical_pages() const noexcept { return logical_pages_; }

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
        }
        upload_table(stream);
    }

    void ensure_attention_pages(std::span<const std::uint32_t> pages, cudaStream_t stream) {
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
        }
        upload_table(stream);
    }

    void spill_unpinned(cudaStream_t stream) {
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

    [[nodiscard]] std::uint64_t host_page_count() const {
        return static_cast<std::uint64_t>(
            std::count(state_.begin(), state_.end(), KvPageState::Host));
    }

    [[nodiscard]] std::uint64_t device_page_count() const {
        return static_cast<std::uint64_t>(
            std::count(state_.begin(), state_.end(), KvPageState::Device));
    }

private:
    struct PoolPlan {
        PagedKVPoolLayout layout;
        std::size_t bytes = 0;
    };

    static PoolPlan make_pool_plan(std::int32_t head_dim, std::int32_t kv_heads,
                                   std::uint32_t logical_pages, std::uint32_t device_pages) {
        PagedKVPoolSpec spec;
        spec.page_group_count      = device_pages;
        spec.logical_page_capacity = logical_pages;
        spec.table_rows            = 1;
        spec.plane_order           = PagedKVPlaneOrder::PageMajor;
        spec.planes.push_back(
            PagedKVPlaneSpec{DType::BF16, head_dim, kv_heads, 256});
        spec.planes.push_back(
            PagedKVPlaneSpec{DType::FP16, head_dim, kv_heads, 256});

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

    void touch(std::uint32_t slot) { slot_last_used_[slot] = ++clock_; }

    void attach(std::uint32_t slot, std::uint32_t page) {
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
        (void)tier_.spill_page_to_host(static_cast<std::int32_t>(slot), logical, stream);
        tier_.mark_device_resident(static_cast<std::int32_t>(slot));
        state_[logical]            = KvPageState::Host;
        slot_of_[logical]          = -1;
        logical_of_slot_[slot]     = -1;
        token_table_host_[logical] = -1;
        ++spill_count_;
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
        if (!pool_.copy_page_h2d(tier_.host_page_data(page), static_cast<std::int32_t>(slot),
                                 stream)) {
            (void)cudaGetLastError();
            throw std::runtime_error("QSA page cache restore copy failed");
        }
        tier_.mark_device_resident(static_cast<std::int32_t>(slot));
        attach(slot, page);
        ++restore_count_;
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
    std::uint64_t spill_count_    = 0;
    std::uint64_t restore_count_  = 0;
};

} // namespace ninfer::targets::qwen4_exp::detail
