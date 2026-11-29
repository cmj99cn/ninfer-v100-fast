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
// Port of upstream `src/core/file_read_queue.h` from iamwavecut/ninfer-all (Apache-2.0), commit
// 9ba1276 (2026-11-28). Only this provenance header was added; the source is unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer {

struct QueuedFileRead {
    std::size_t file = 0;
    std::uint64_t offset = 0;
    std::span<std::uint8_t> destination;
};

// A bounded OS queue for positioned reads into host memory. Call read() from the owning
// worker to overlap a batch with device execution. Output ranges must not overlap and stay
// alive until read() returns. Even a failed read drains every submitted operation first.
// The owner serializes calls; successive batches may run on different threads (startup priming,
// then a service worker) while the earlier caller keeps running.
class FileReadQueue {
public:
    // Linux: io_uring; Windows: overlapped reads and IOCP. Returns null when the OS or its
    // sandbox disables the backend. File/open/allocation failures throw. Direct mode accepts
    // unaligned logical ranges; the queue owns at most depth aligned bounce buffers.
    [[nodiscard]] static std::unique_ptr<FileReadQueue>
    open(std::span<const std::filesystem::path> paths, bool direct, std::size_t depth);
    ~FileReadQueue();
    FileReadQueue(const FileReadQueue&) = delete;
    FileReadQueue& operator=(const FileReadQueue&) = delete;

    void read(std::span<const QueuedFileRead> reads);
    [[nodiscard]] const char* backend() const noexcept;

private:
    struct Impl;
    explicit FileReadQueue(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
