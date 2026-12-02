#pragma once

#include "core/device.h"

#include <cuda_runtime.h>
#include <nccl.h>

#include <array>
#include <cstddef>

namespace ninfer::ops::detail {

bool cuda_peer_accessible(int device, int peer) noexcept;

template <typename CanAccessPeer>
std::size_t staging_pool_access_descriptors(int rank, int tp,
                                            const std::array<int, kMaximumDevices>& devices,
                                            CanAccessPeer&& can_access_peer,
                                            cudaMemAccessDesc* descriptors) {
    std::size_t count = 0;
    for (int peer = 0; peer < tp; ++peer) {
        if (peer == rank) { continue; }
        if (!can_access_peer(devices[rank], devices[peer]) ||
            !can_access_peer(devices[peer], devices[rank])) {
            continue;
        }
        cudaMemAccessDesc& desc = descriptors[count++];
        desc.location.type      = cudaMemLocationTypeDevice;
        desc.location.id        = devices[peer];
        desc.flags              = cudaMemAccessFlagsProtReadWrite;
    }
    return count;
}

class NcclCommGuard {
public:
    using Destroy = void (*)(ncclComm_t);

    static void destroy_comm(ncclComm_t comm) noexcept { (void)ncclCommDestroy(comm); }

    NcclCommGuard(std::array<ncclComm_t, kMaximumDevices>& comms, int tp,
                  Destroy destroy = &destroy_comm) noexcept
        : comms_(&comms), tp_(tp), destroy_(destroy) {}

    ~NcclCommGuard() {
        if (!armed_) { return; }
        for (int rank = 0; rank < tp_; ++rank) {
            const ncclComm_t comm = (*comms_)[static_cast<std::size_t>(rank)];
            if (comm != nullptr) {
                destroy_(comm);
                (*comms_)[static_cast<std::size_t>(rank)] = nullptr;
            }
        }
    }

    void release() noexcept { armed_ = false; }

    NcclCommGuard(const NcclCommGuard&)            = delete;
    NcclCommGuard& operator=(const NcclCommGuard&) = delete;

private:
    std::array<ncclComm_t, kMaximumDevices>* comms_;
    int tp_;
    Destroy destroy_;
    bool armed_ = true;
};

}
