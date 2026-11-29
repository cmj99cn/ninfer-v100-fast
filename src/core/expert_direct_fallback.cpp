// Copyright 2026 The NInfer Authors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Fork-local adaptation for the ExpertDelivery port (iamwavecut/ninfer-all@9ba1276,
// Apache-2.0). `direct_device_runs` is the upstream extent arithmetic verbatim.
// The NVMe-to-BAR1 DMA window needs the `kernel/ninfer-direct` modules, which are
// not part of this fork; upstream's `ExpertDirect::Auto` falls back to pinned host
// staging when the modules are absent, which is what this implementation does.
// `ExpertDirect::On` fails explicitly instead of silently taking the host path.

#include "core/expert_direct.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer {

std::vector<FileExtent> direct_device_runs(std::span<const FileExtent> extents,
                                           std::uint64_t offset, std::uint64_t bytes) {
    std::vector<FileExtent> runs;
    if (bytes == 0) { return runs; }
    auto extent = std::upper_bound(
        extents.begin(), extents.end(), offset,
        [](std::uint64_t at, const FileExtent& candidate) { return at < candidate.logical; });
    if (extent != extents.begin()) { --extent; }
    const std::uint64_t end = offset + bytes;
    for (std::uint64_t at = offset; at < end; ++extent) {
        if (extent == extents.end() || at < extent->logical ||
            at - extent->logical >= extent->bytes) {
            throw std::runtime_error("direct reads: the file's extents do not hold byte " +
                                     std::to_string(at));
        }
        const std::uint64_t within   = at - extent->logical;
        const std::uint64_t count    = std::min(end - at, extent->bytes - within);
        const std::uint64_t physical = extent->physical + within;
        if (!runs.empty() && runs.back().physical + runs.back().bytes == physical) {
            runs.back().bytes += count;
        } else {
            runs.push_back({at, physical, count});
        }
        at += count;
    }
    return runs;
}

std::unique_ptr<DirectExpertWindow> open_direct_window(const ExpertDiskReads& disk, int,
                                                       std::span<const std::filesystem::path>,
                                                       std::uint64_t, const char* owner) {
    if (disk.direct == ExpertDirect::Off) { return nullptr; }
    if (disk.direct == ExpertDirect::On) {
        throw std::runtime_error(std::string(owner) +
                                 ": direct expert reads need the ninfer-direct kernel modules, "
                                 "which this build does not port");
    }
    return nullptr;
}

} // namespace ninfer
