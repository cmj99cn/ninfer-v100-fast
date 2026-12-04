#include "runtime/prefix_cache/shared_host_tier.h"

#include "runtime/prefix_cache/host_tier_disk.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace ninfer {

namespace disk = prefix_cache::disk;

namespace {

bool valid_page(const prefix_cache::HostSlabPool& pool,
                prefix_cache::HostPageId page) noexcept {
    const prefix_cache::HostSlab* slab = pool.slab(page);
    return slab != nullptr && slab->occupied;
}

bool write_all(int fd, const void* data, std::size_t bytes) noexcept {
    const auto* cursor = static_cast<const std::uint8_t*>(data);
    while (bytes != 0) {
        const ssize_t written = ::write(fd, cursor, bytes);
        if (written < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (written == 0) { return false; }
        cursor += written;
        bytes -= static_cast<std::size_t>(written);
    }
    return true;
}

bool read_all(int fd, void* data, std::size_t bytes) noexcept {
    auto* cursor = static_cast<std::uint8_t*>(data);
    while (bytes != 0) {
        const ssize_t got = ::read(fd, cursor, bytes);
        if (got < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (got == 0) { return false; }
        cursor += got;
        bytes -= static_cast<std::size_t>(got);
    }
    return true;
}

bool prepare_parent_directory(const std::filesystem::path& path, std::string* error) {
    const std::filesystem::path parent = path.parent_path();
    if (parent.empty()) { return true; }
    std::error_code ec;
    const bool created = std::filesystem::create_directories(parent, ec);
    if (ec) {
        *error = "cannot create " + parent.string() + ": " + ec.message();
        return false;
    }
    if (created) {
        std::filesystem::permissions(parent, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, ec);
        if (ec) {
            *error = "cannot restrict " + parent.string() + ": " + ec.message();
            return false;
        }
    }
    return true;
}

void sync_parent_directory(const std::filesystem::path& path) noexcept {
    const std::filesystem::path parent = path.parent_path();
    const int fd = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) { return; }
    (void)::fsync(fd);
    ::close(fd);
}

} // namespace

SharedHostTier::SharedHostTier(Config config)
    : config_(std::move(config)),
      pool_({.total_bytes          = config_.host_bytes,
             .block_slab_bytes     = config_.block_slab_bytes,
             .snapshot_slab_bytes  = config_.snapshot_slab_bytes,
             .block_slab_count     = config_.block_slabs,
             .snapshot_slab_count  = config_.snapshot_slabs,
             .evict_on_exhaustion  = false,
             .count_allocation_failures = false}) {
    if (!config_.disk_path.empty() && config_.disk_capacity_bytes == 0) {
        config_.disk_capacity_bytes = static_cast<std::uint64_t>(config_.host_bytes);
    }
}

std::shared_ptr<SharedHostTier> SharedHostTier::create(Config config) {
    if (config.host_bytes == 0) {
        throw std::invalid_argument("SharedHostTier requires host_bytes > 0");
    }
    return std::shared_ptr<SharedHostTier>(new SharedHostTier(std::move(config)));
}

SharedHostTier::~SharedHostTier() { stop_disk_thread(); }

void SharedHostTier::stop_disk_thread() {
    if (!disk_thread_.joinable()) { return; }
    {
        std::lock_guard<std::mutex> lock(disk_wait_mutex_);
        disk_stop_ = true;
    }
    disk_cv_.notify_all();
    disk_thread_.join();
}

void SharedHostTier::ensure_disk_thread_started() {
    if (config_.disk_path.empty()) { return; }
    bool expected = false;
    if (!disk_thread_started_.compare_exchange_strong(expected, true)) { return; }
    disk_thread_ = std::thread([this] { disk_loop(); });
}

void SharedHostTier::disk_loop() {
    const auto interval = std::chrono::milliseconds(config_.disk_interval_ms);
    std::unique_lock<std::mutex> lock(disk_wait_mutex_);
    while (!disk_stop_) {
        if (interval.count() <= 0) {
            disk_cv_.wait(lock, [this] { return disk_stop_; });
        } else {
            disk_cv_.wait_for(lock, interval, [this] { return disk_stop_; });
        }
        if (disk_stop_) { break; }
        if (!disk_dirty_.exchange(false, std::memory_order_acq_rel)) { continue; }
        lock.unlock();
        (void)save_disk_image();
        lock.lock();
    }
}

std::uint64_t SharedHostTier::allocate_owner() {
    std::lock_guard<std::mutex> lock(mutex_);
    return next_owner_++;
}

void SharedHostTier::release_pages_locked(const Entry& entry) noexcept {
    for (const prefix_cache::HostPageId page : entry.block_pages) {
        pool_.release(page);
    }
    pool_.release(entry.state_page);
}

SharedHostTier::ManifestMap::iterator SharedHostTier::erase_locked(
    ManifestMap::iterator it) noexcept {
    const Entry& entry = it->second;
    for (const prefix_cache::HostPageId page : entry.block_pages) {
        pool_.unpin(page);
    }
    pool_.unpin(entry.state_page);
    return manifests_.erase(it);
}

std::uint64_t SharedHostTier::publish(std::uint64_t owner, PublishData data) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (data.tp != config_.tp) {
        return 0;
    }
    if (data.block_pages.size() != data.hashes.size()) {
        return 0;
    }
    if (!valid_page(pool_, data.state_page)) {
        return 0;
    }
    for (const prefix_cache::HostPageId page : data.block_pages) {
        if (!valid_page(pool_, page)) {
            return 0;
        }
    }

    Entry entry;
    entry.id           = next_manifest_id_++;
    entry.owner        = owner;
    entry.tp           = data.tp;
    entry.block_tokens = config_.block_tokens;
    entry.frontier     = data.frontier;
    entry.hashes       = std::move(data.hashes);
    entry.block_pages  = std::move(data.block_pages);
    entry.state_page   = data.state_page;
    entry.refs         = 1;
    entry.expires_at   = std::chrono::steady_clock::now() + config_.manifest_ttl;
    entry.freq         = 1;
    entry.last_hit     = ++access_tick_;

    // Register first: emplace may allocate and throw. Pinning after a successful insertion keeps
    // the failure path free of leaked pins because pin() itself is noexcept and every page was
    // validated above.
    const std::uint64_t id = entry.id;
    const auto inserted = manifests_.emplace(id, std::move(entry));
    if (!inserted.second) {
        return 0;
    }
    Entry& stored = inserted.first->second;
    for (const prefix_cache::HostPageId page : stored.block_pages) {
        pool_.pin(page);
    }
    pool_.pin(stored.state_page);
    if (!config_.disk_path.empty()) {
        disk_dirty_.store(true, std::memory_order_relaxed);
    }
    return id;
}

bool SharedHostTier::retain_manifest(std::uint64_t manifest_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = manifests_.find(manifest_id);
    if (it == manifests_.end()) {
        return false;
    }
    ++it->second.refs;
    return true;
}

bool SharedHostTier::release_manifest(std::uint64_t manifest_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = manifests_.find(manifest_id);
    if (it == manifests_.end() || it->second.refs == 0) {
        return false;
    }
    Entry& entry = it->second;
    --entry.refs;
    if (entry.refs == 0) {
        // The manifest is now evictable, but its pages stay pinned until it is actually erased.
        release_pages_locked(entry);
        return false;
    }
    return true;
}

bool SharedHostTier::erase_manifest(std::uint64_t manifest_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = manifests_.find(manifest_id);
    if (it == manifests_.end() || it->second.refs != 0) {
        return false;
    }
    erase_locked(it);
    return true;
}

void SharedHostTier::retire_owner(std::uint64_t owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = manifests_.begin(); it != manifests_.end();) {
        if (it->second.owner == owner && it->second.refs == 0) {
            it = erase_locked(it);
        } else {
            ++it;
        }
    }
}

std::optional<SharedHostTier::ManifestView> SharedHostTier::match(
    std::uint32_t tp, std::span<const std::uint64_t> hashes, std::uint32_t max_frontier) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry* best = nullptr;
    for (auto& [id, entry] : manifests_) {
        (void)id;
        if (entry.tp != tp || entry.frontier > max_frontier) {
            continue;
        }
        if (entry.hashes.size() > hashes.size()) {
            continue;
        }
        if (!std::equal(entry.hashes.begin(), entry.hashes.end(), hashes.begin())) {
            continue;
        }
        if (best == nullptr || entry.frontier > best->frontier ||
            (entry.frontier == best->frontier &&
             (entry.freq > best->freq ||
              (entry.freq == best->freq && entry.last_hit > best->last_hit)))) {
            best = &entry;
        }
    }
    if (best == nullptr) {
        return std::nullopt;
    }

    ++best->freq;
    best->last_hit = ++access_tick_;

    ManifestView view;
    view.id           = best->id;
    view.tp           = best->tp;
    view.block_tokens = best->block_tokens;
    view.frontier     = best->frontier;
    view.hashes       = best->hashes;
    view.block_pages  = best->block_pages;
    view.state_page   = best->state_page;
    return view;
}

std::size_t SharedHostTier::manifest_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return manifests_.size();
}

std::size_t SharedHostTier::evict_one_locked() noexcept {
    const auto now = std::chrono::steady_clock::now();

    auto expired = manifests_.end();
    auto best    = manifests_.end();
    for (auto it = manifests_.begin(); it != manifests_.end(); ++it) {
        Entry& entry = it->second;
        if (entry.refs != 0) {
            continue;
        }
        if (entry.expires_at <= now) {
            if (expired == manifests_.end() ||
                entry.expires_at < expired->second.expires_at) {
                expired = it;
            }
            continue;
        }
        if (best == manifests_.end() || entry.freq < best->second.freq ||
            (entry.freq == best->second.freq && entry.last_hit < best->second.last_hit)) {
            best = it;
        }
    }

    const auto victim = expired != manifests_.end() ? expired : best;
    if (victim == manifests_.end()) {
        return 0;
    }
    erase_locked(victim);
    return 1;
}

std::size_t SharedHostTier::evict_one() {
    std::lock_guard<std::mutex> lock(mutex_);
    return evict_one_locked();
}

SharedHostTier::DiskSaveResult SharedHostTier::save_disk_image() {
    DiskSaveResult result;
    if (config_.disk_path.empty()) { return result; }

    std::lock_guard<std::mutex> save_lock(disk_save_mutex_);

    struct PickedManifest {
        std::uint64_t id = 0;
        std::uint32_t frontier = 0;
        std::vector<std::uint64_t> hashes;
        std::vector<prefix_cache::HostPageId> block_pages;
        prefix_cache::HostPageId state_page = prefix_cache::kInvalidHostPage;
    };

    std::vector<PickedManifest> picked;
    std::vector<prefix_cache::HostPageId> pages;
    std::unordered_map<prefix_cache::HostPageId, std::uint32_t> page_index;
    std::size_t candidate_count = 0;
    std::size_t block_page_count = 0;
    std::size_t snapshot_page_count = 0;
    const std::uint64_t cap = config_.disk_capacity_bytes;
    std::uint64_t used = sizeof(disk::Header);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<Entry*> order;
        order.reserve(manifests_.size());
        for (auto& [id, entry] : manifests_) {
            (void)id;
            if (entry.tp == config_.tp) { order.push_back(&entry); }
        }
        std::sort(order.begin(), order.end(), [](const Entry* a, const Entry* b) {
            if (a->last_hit != b->last_hit) { return a->last_hit > b->last_hit; }
            return a->frontier > b->frontier;
        });
        for (Entry* entry : order) {
            if (entry->state_page == prefix_cache::kInvalidHostPage ||
                entry->block_pages.empty() || !valid_page(pool_, entry->state_page)) {
                continue;
            }
            bool valid = true;
            std::uint64_t add = sizeof(disk::ManifestRecord) +
                                entry->block_pages.size() *
                                    (sizeof(std::uint32_t) + sizeof(std::uint64_t));
            for (const prefix_cache::HostPageId page : entry->block_pages) {
                if (!valid_page(pool_, page)) {
                    valid = false;
                    break;
                }
                if (!page_index.contains(page)) {
                    add += sizeof(disk::PageRecord) + pool_.bytes(page);
                }
            }
            if (!valid) { continue; }
            if (!page_index.contains(entry->state_page)) {
                add += sizeof(disk::PageRecord) + pool_.bytes(entry->state_page);
            }
            ++candidate_count;
            if (cap != 0 && used + add > cap) { continue; }

            for (const prefix_cache::HostPageId page : entry->block_pages) {
                const auto [it, inserted] =
                    page_index.emplace(page, static_cast<std::uint32_t>(pages.size()));
                (void)it;
                if (inserted) {
                    pages.push_back(page);
                    ++block_page_count;
                }
            }
            {
                const auto [it, inserted] = page_index.emplace(
                    entry->state_page, static_cast<std::uint32_t>(pages.size()));
                (void)it;
                if (inserted) {
                    pages.push_back(entry->state_page);
                    ++snapshot_page_count;
                }
            }
            ++entry->refs;
            PickedManifest value;
            value.id = entry->id;
            value.frontier = entry->frontier;
            value.hashes = entry->hashes;
            value.block_pages = entry->block_pages;
            value.state_page = entry->state_page;
            picked.push_back(std::move(value));
            used += add;
        }
    }

    auto release_picked = [&] {
        for (const PickedManifest& value : picked) {
            (void)release_manifest(value.id);
        }
    };

    if (picked.empty() && candidate_count == 0) {
        release_picked();
        result.error = "no manifests to persist";
        return result;
    }
    if (picked.empty()) {
        release_picked();
        result.error = "disk cache capacity cannot hold any manifest";
        return result;
    }

    std::string error;
    if (!prepare_parent_directory(config_.disk_path, &error)) {
        release_picked();
        result.error = std::move(error);
        return result;
    }

    const std::filesystem::path temporary = config_.disk_path + ".tmp";
    const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        release_picked();
        result.error = "cannot open " + temporary.string() + ": " + std::strerror(errno);
        return result;
    }

    bool ok = true;
    std::uint32_t page_table_crc = 0;
    std::uint32_t manifest_crc = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t total_bytes = sizeof(disk::Header);

    disk::Header header{};
    std::memcpy(header.magic, disk::kMagic, sizeof header.magic);
    header.version = disk::kVersion;
    header.header_bytes = sizeof(disk::Header);
    header.cache_key = config_.disk_cache_key;
    header.tp = config_.tp;
    header.block_tokens = config_.block_tokens;
    header.block_slab_bytes = config_.block_slab_bytes;
    header.snapshot_slab_bytes = config_.snapshot_slab_bytes;
    header.block_page_count = static_cast<std::uint32_t>(block_page_count);
    header.snapshot_page_count = static_cast<std::uint32_t>(snapshot_page_count);
    header.manifest_count = static_cast<std::uint64_t>(picked.size());

    if (!write_all(fd, &header, sizeof header)) { ok = false; }

    const std::size_t block_slab_count = pool_.block_slab_count();
    std::vector<std::uint8_t> buffer(std::max(config_.block_slab_bytes,
                                              config_.snapshot_slab_bytes));
    for (std::size_t index = 0; ok && index < pages.size(); ++index) {
        const prefix_cache::HostPageId page = pages[index];
        std::size_t bytes = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const prefix_cache::HostSlab* slab = pool_.slab(page);
            if (slab == nullptr || !slab->occupied) {
                ok = false;
                break;
            }
            bytes = slab->bytes;
            if (bytes > buffer.size()) {
                ok = false;
                break;
            }
            std::memcpy(buffer.data(), slab->data, bytes);
        }
        const auto kind = page < static_cast<prefix_cache::HostPageId>(block_slab_count)
                              ? disk::PageKind::Block
                              : disk::PageKind::Snapshot;
        disk::PageRecord record{};
        record.kind = static_cast<std::uint32_t>(kind);
        record.bytes = bytes;
        record.crc = disk::crc32(0, buffer.data(), bytes);
        page_table_crc = disk::crc32(page_table_crc, &record, sizeof record);
        if (!write_all(fd, &record, sizeof record) ||
            !write_all(fd, buffer.data(), bytes)) {
            ok = false;
            break;
        }
        payload_bytes += bytes;
        total_bytes += sizeof record + bytes;
        ++result.pages;
    }

    for (std::size_t index = 0; ok && index < picked.size(); ++index) {
        const PickedManifest& value = picked[index];
        disk::ManifestRecord record{};
        record.frontier = value.frontier;
        record.block_count = static_cast<std::uint32_t>(value.block_pages.size());
        record.state_page = page_index.at(value.state_page);

        std::vector<std::uint8_t> body(value.block_pages.size() *
                                       (sizeof(std::uint32_t) + sizeof(std::uint64_t)));
        std::size_t offset = 0;
        for (const prefix_cache::HostPageId page : value.block_pages) {
            const std::uint32_t page_index_value = page_index.at(page);
            std::memcpy(body.data() + offset, &page_index_value, sizeof page_index_value);
            offset += sizeof page_index_value;
        }
        for (const std::uint64_t hash : value.hashes) {
            std::memcpy(body.data() + offset, &hash, sizeof hash);
            offset += sizeof hash;
        }
        disk::ManifestRecord zero = record;
        zero.crc = 0;
        record.crc = disk::crc32(disk::crc32(0, &zero, sizeof zero), body.data(), body.size());

        manifest_crc = disk::crc32(manifest_crc, &record, sizeof record);
        manifest_crc = disk::crc32(manifest_crc, body.data(), body.size());
        if (!write_all(fd, &record, sizeof record) ||
            !write_all(fd, body.data(), body.size())) {
            ok = false;
            break;
        }
        total_bytes += sizeof record + body.size();
        ++result.manifests;
    }

    if (ok) {
        header.page_table_crc = page_table_crc;
        header.manifest_crc = manifest_crc;
        header.payload_bytes = payload_bytes;
        header.total_bytes = total_bytes;
        if (::lseek(fd, 0, SEEK_SET) < 0 ||
            !write_all(fd, &header, sizeof header)) {
            ok = false;
        }
    }
    if (ok && ::fsync(fd) != 0) { ok = false; }
    if (::close(fd) != 0 && ok) { ok = false; }

    release_picked();

    if (!ok) {
        ::unlink(temporary.c_str());
        result.error = "failed to write " + temporary.string() + ": " + std::strerror(errno);
        result.manifests = 0;
        result.pages = 0;
        result.bytes = 0;
        return result;
    }
    if (::rename(temporary.c_str(), config_.disk_path.c_str()) != 0) {
        ::unlink(temporary.c_str());
        result.error = "cannot replace " + config_.disk_path + ": " + std::strerror(errno);
        result.manifests = 0;
        result.pages = 0;
        result.bytes = 0;
        return result;
    }
    sync_parent_directory(config_.disk_path);
    result.written = true;
    result.bytes = payload_bytes;
    return result;
}

SharedHostTier::DiskLoadResult SharedHostTier::load_disk_image() {
    DiskLoadResult result;
    if (config_.disk_path.empty()) { return result; }

    std::lock_guard<std::mutex> save_lock(disk_save_mutex_);
    ensure_disk_thread_started();

    const int fd = ::open(config_.disk_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        result.error = errno == ENOENT ? "no image" : std::strerror(errno);
        return result;
    }

    auto close_and_release = [&](std::vector<prefix_cache::HostPageId>& page_map,
                                 const std::vector<std::uint8_t>& used) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::size_t index = 0; index < page_map.size(); ++index) {
                if (page_map[index] != prefix_cache::kInvalidHostPage && !used[index]) {
                    pool_.release(page_map[index]);
                    page_map[index] = prefix_cache::kInvalidHostPage;
                }
            }
        }
        ::close(fd);
    };

    disk::Header header{};
    if (!read_all(fd, &header, sizeof header)) {
        ::close(fd);
        result.error = "truncated header";
        return result;
    }

    auto geometry_error = [&](const char* message) {
        ::close(fd);
        result.error = message;
        return result;
    };
    if (std::memcmp(header.magic, disk::kMagic, sizeof header.magic) != 0) {
        return geometry_error("bad magic");
    }
    if (header.version != disk::kVersion || header.header_bytes != sizeof(disk::Header)) {
        return geometry_error("unsupported image version");
    }
    if (header.cache_key != config_.disk_cache_key) {
        return geometry_error("cache key mismatch");
    }
    if (header.tp != config_.tp || header.block_tokens != config_.block_tokens ||
        header.block_slab_bytes != config_.block_slab_bytes ||
        header.snapshot_slab_bytes != config_.snapshot_slab_bytes) {
        return geometry_error("geometry mismatch");
    }
    if (header.block_page_count > pool_.block_slab_count() ||
        header.snapshot_page_count > pool_.snapshot_slab_count()) {
        return geometry_error("image needs more slabs than the configured host tier");
    }
    std::error_code size_error;
    const std::uint64_t file_bytes =
        static_cast<std::uint64_t>(std::filesystem::file_size(config_.disk_path, size_error));
    if (!size_error && file_bytes != header.total_bytes) {
        return geometry_error("image size mismatch");
    }

    const std::size_t total_pages =
        static_cast<std::size_t>(header.block_page_count) + header.snapshot_page_count;
    std::vector<prefix_cache::HostPageId> page_map(total_pages, prefix_cache::kInvalidHostPage);
    std::vector<std::uint8_t> page_is_snapshot(total_pages, 0);
    std::vector<std::uint8_t> used(total_pages, 0);
    std::vector<std::uint8_t> buffer(std::max(config_.block_slab_bytes,
                                              config_.snapshot_slab_bytes));
    std::uint32_t page_table_crc = 0;
    std::size_t block_records = 0;
    std::size_t snapshot_records = 0;
    bool ok = true;

    for (std::size_t index = 0; ok && index < total_pages; ++index) {
        disk::PageRecord record{};
        if (!read_all(fd, &record, sizeof record)) {
            ok = false;
            break;
        }
        page_table_crc = disk::crc32(page_table_crc, &record, sizeof record);
        if (record.bytes > buffer.size()) {
            ok = false;
            break;
        }
        if (!read_all(fd, buffer.data(), record.bytes)) {
            ok = false;
            break;
        }
        if (record.kind == static_cast<std::uint32_t>(disk::PageKind::Block)) {
            page_is_snapshot[index] = 0;
            ++block_records;
        } else if (record.kind == static_cast<std::uint32_t>(disk::PageKind::Snapshot)) {
            page_is_snapshot[index] = 1;
            ++snapshot_records;
        } else {
            ok = false;
            break;
        }
        if (disk::crc32(0, buffer.data(), record.bytes) != record.crc) {
            continue; // corrupt page: keep the index invalid and skip its manifests
        }
        prefix_cache::SlabAllocation allocation;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            allocation = page_is_snapshot[index] != 0 ? pool_.allocate_snapshot()
                                                      : pool_.allocate_block();
            if (allocation.page != prefix_cache::kInvalidHostPage) {
                if (pool_.bytes(allocation.page) != record.bytes) {
                    pool_.release(allocation.page);
                    allocation.page = prefix_cache::kInvalidHostPage;
                } else {
                    std::memcpy(pool_.data(allocation.page), buffer.data(), record.bytes);
                }
            }
        }
        if (allocation.page != prefix_cache::kInvalidHostPage) {
            page_map[index] = allocation.page;
        }
    }

    if (!ok || page_table_crc != header.page_table_crc ||
        block_records != header.block_page_count ||
        snapshot_records != header.snapshot_page_count) {
        close_and_release(page_map, used);
        result.pages = 0;
        result.error = ok ? "page table checksum or count mismatch" : "truncated page table";
        return result;
    }

    // The image is written newest-first. Collect parsed manifests in file order, then publish
    // them oldest-first so the restored `last_hit` ordering matches the saved recency.
    struct LoadedManifest {
        PublishData data;
        std::vector<std::uint32_t> block_indices;
        std::uint32_t state_index = 0;
    };
    std::vector<LoadedManifest> parsed;
    std::uint32_t manifest_crc = 0;
    for (std::size_t index = 0; ok && index < header.manifest_count; ++index) {
        disk::ManifestRecord record{};
        if (!read_all(fd, &record, sizeof record)) {
            ok = false;
            break;
        }
        manifest_crc = disk::crc32(manifest_crc, &record, sizeof record);
        const std::size_t body_bytes =
            static_cast<std::size_t>(record.block_count) *
            (sizeof(std::uint32_t) + sizeof(std::uint64_t));
        if (body_bytes > header.total_bytes) {
            ok = false;
            break;
        }
        std::vector<std::uint8_t> body(body_bytes);
        if (!read_all(fd, body.data(), body_bytes)) {
            ok = false;
            break;
        }
        manifest_crc = disk::crc32(manifest_crc, body.data(), body_bytes);

        disk::ManifestRecord zero = record;
        zero.crc = 0;
        const std::uint32_t expected =
            disk::crc32(disk::crc32(0, &zero, sizeof zero), body.data(), body_bytes);
        // A published manifest always describes one block per `frontier / block_tokens`; enforcing
        // it here keeps the downstream `frontier`-driven lookup from indexing past `hashes`.
        const bool frontier_matches =
            config_.block_tokens != 0 && record.frontier != 0 &&
            record.frontier % config_.block_tokens == 0 &&
            record.frontier / config_.block_tokens == record.block_count;
        if (record.crc != expected || !frontier_matches ||
            record.block_count > total_pages || record.state_page >= total_pages) {
            ++result.skipped_manifests;
            continue;
        }

        LoadedManifest item;
        item.state_index = record.state_page;
        item.block_indices.resize(record.block_count, 0);
        item.data.tp = config_.tp;
        item.data.frontier = record.frontier;
        item.data.hashes.resize(record.block_count);
        item.data.block_pages.resize(record.block_count);
        bool valid = true;
        std::size_t offset = 0;
        for (std::size_t block = 0; block < record.block_count; ++block) {
            std::uint32_t page_index_value = 0;
            std::memcpy(&page_index_value, body.data() + offset, sizeof page_index_value);
            offset += sizeof page_index_value;
            if (page_index_value >= total_pages || page_is_snapshot[page_index_value] != 0) {
                valid = false;
                break;
            }
            const prefix_cache::HostPageId page = page_map[page_index_value];
            if (page == prefix_cache::kInvalidHostPage) {
                valid = false;
                break;
            }
            item.block_indices[block] = page_index_value;
            item.data.block_pages[block] = page;
        }
        if (!valid) {
            ++result.skipped_manifests;
            continue;
        }
        for (std::size_t block = 0; block < record.block_count; ++block) {
            std::uint64_t hash = 0;
            std::memcpy(&hash, body.data() + offset, sizeof hash);
            offset += sizeof hash;
            item.data.hashes[block] = hash;
        }
        if (page_is_snapshot[record.state_page] == 0) {
            ++result.skipped_manifests;
            continue;
        }
        const prefix_cache::HostPageId state_page = page_map[record.state_page];
        if (state_page == prefix_cache::kInvalidHostPage) {
            ++result.skipped_manifests;
            continue;
        }
        item.data.state_page = state_page;
        parsed.push_back(std::move(item));
    }

    for (auto it = parsed.rbegin(); it != parsed.rend(); ++it) {
        const std::uint64_t id = publish(0, std::move(it->data));
        if (id == 0) {
            ++result.skipped_manifests;
            continue;
        }
        (void)release_manifest(id);
        for (const std::uint32_t page_index_value : it->block_indices) {
            used[page_index_value] = 1;
        }
        used[it->state_index] = 1;
        ++result.manifests;
    }

    ::close(fd);
    if (!ok) { result.error = "truncated manifest table"; }
    if (ok && manifest_crc != header.manifest_crc) {
        result.error = "manifest table checksum mismatch";
    }

    // Release pages that no successfully published manifest references. Pages owned by a
    // published manifest are pinned, so this only frees leftovers from skipped manifests.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t index = 0; index < page_map.size(); ++index) {
            if (page_map[index] != prefix_cache::kInvalidHostPage && used[index] == 0) {
                pool_.release(page_map[index]);
                page_map[index] = prefix_cache::kInvalidHostPage;
            }
        }
    }
    result.pages =
        static_cast<std::size_t>(std::count(used.begin(), used.end(), std::uint8_t{1}));
    result.loaded = result.manifests != 0;
    return result;
}

bool SharedHostTier::enabled() const noexcept { return pool_.enabled(); }

std::uint32_t SharedHostTier::tp() const noexcept { return config_.tp; }

std::size_t SharedHostTier::block_slab_bytes() const noexcept {
    return config_.block_slab_bytes;
}

std::size_t SharedHostTier::snapshot_slab_bytes() const noexcept {
    return config_.snapshot_slab_bytes;
}

prefix_cache::SlabAllocation SharedHostTier::allocate_block() {
    std::lock_guard<std::mutex> lock(mutex_);
    prefix_cache::SlabAllocation alloc = pool_.allocate_block();
    if (alloc.page == prefix_cache::kInvalidHostPage) {
        if (evict_one_locked() != 0) {
            alloc = pool_.allocate_block();
        }
        if (alloc.page == prefix_cache::kInvalidHostPage) { ++block_alloc_failures_; }
    }
    return alloc;
}

prefix_cache::SlabAllocation SharedHostTier::allocate_snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    prefix_cache::SlabAllocation alloc = pool_.allocate_snapshot();
    if (alloc.page == prefix_cache::kInvalidHostPage) {
        if (evict_one_locked() != 0) {
            alloc = pool_.allocate_snapshot();
        }
        if (alloc.page == prefix_cache::kInvalidHostPage) { ++snapshot_alloc_failures_; }
    }
    return alloc;
}

void SharedHostTier::release(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.release(page);
}

void SharedHostTier::pin(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.pin(page);
}

void SharedHostTier::unpin(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.unpin(page);
}

void SharedHostTier::mark_dead(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.mark_dead(page);
}

void SharedHostTier::mark_alive(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.mark_alive(page);
}

void SharedHostTier::supersede(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.supersede(page);
}

void SharedHostTier::clear_superseded(prefix_cache::HostPageId page) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.clear_superseded(page);
}

void SharedHostTier::hit(prefix_cache::HostPageId page, std::uint64_t tick) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pool_.hit(page, tick);
}

const prefix_cache::HostSlab* SharedHostTier::slab(
    prefix_cache::HostPageId page) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_.slab(page);
}

void* SharedHostTier::data(prefix_cache::HostPageId page) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_.data(page);
}

std::size_t SharedHostTier::bytes(prefix_cache::HostPageId page) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_.bytes(page);
}

std::size_t SharedHostTier::used_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_.used_bytes();
}

std::size_t SharedHostTier::pinned_bytes() const noexcept { return pool_.pinned_bytes(); }

std::size_t SharedHostTier::block_slab_count() const noexcept {
    return pool_.block_slab_count();
}

std::size_t SharedHostTier::snapshot_slab_count() const noexcept {
    return pool_.snapshot_slab_count();
}

std::uint64_t SharedHostTier::block_alloc_failures() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return block_alloc_failures_;
}

std::uint64_t SharedHostTier::snapshot_alloc_failures() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_alloc_failures_;
}

} // namespace ninfer
