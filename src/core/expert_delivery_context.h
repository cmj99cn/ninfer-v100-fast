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
// Apache-2.0). The upstream `RankContext` and `DeviceBinding` live in that tree's
// `core/device.h`, which owns a multi-rank DeviceContext this fork does not have.
// The two shapes below keep the fields and behavior the ported core files use;
// no target or runtime code constructs them yet (F1 framework-only scope).

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer {

// Makes a CUDA device the calling thread's current device for a scope, and restores the previous
// binding. A thread with no current context keeps the bound device, as upstream does.
class DeviceBinding {
public:
    explicit DeviceBinding(int device) {
        int current = 0;
        if (cudaGetDevice(&current) == cudaSuccess) {
            previous_ = current;
            restore_  = true;
        }
        (void)cudaSetDevice(device);
    }
    ~DeviceBinding() noexcept {
        if (restore_) { (void)cudaSetDevice(previous_); }
    }

    DeviceBinding(const DeviceBinding&)            = delete;
    DeviceBinding& operator=(const DeviceBinding&) = delete;

private:
    int previous_ = 0;
    bool restore_ = false;
};

// One device's execution resources as seen by the ported core delivery framework. Only `device`
// and `stream` are read by the port; the other fields keep upstream's layout for family wiring.
struct RankContext {
    std::size_t index = 0;
    int device        = 0;
    cudaStream_t stream          = nullptr;
    cudaStream_t transfer_stream = nullptr;
    cudaStream_t vision_stream   = nullptr;
    cudaEvent_t fence            = nullptr;
    cudaDeviceProp props{};
};

} // namespace ninfer
