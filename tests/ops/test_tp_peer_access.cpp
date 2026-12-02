#include "ops/common/tp_peer_access.h"

#include "core/device.h"

#include <cuda_runtime.h>
#include <nccl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>

using namespace ninfer;
using namespace ninfer::ops::detail;

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cout << "FAIL " << message << '\n';
        ++failures;
    }
}

bool capable_both(int, int) { return true; }
bool capable_none(int, int) { return false; }
bool capable_forward_only(int device, int peer) { return device < peer; }

bool capable_except_0_2(int device, int peer) {
    return !((device == 0 && peer == 2) || (device == 2 && peer == 0));
}

bool descriptor_is(const cudaMemAccessDesc& desc, int device) {
    return desc.location.type == cudaMemLocationTypeDevice && desc.location.id == device &&
           desc.flags == cudaMemAccessFlagsProtReadWrite;
}

void test_descriptor_gating() {
    std::array<int, kMaximumDevices> devices{};
    std::array<cudaMemAccessDesc, kMaximumDevices> descriptors{};

    devices = {0, 1, -1, -1};
    expect(staging_pool_access_descriptors(0, 2, devices, capable_both, descriptors.data()) == 1,
           "capable pair grants its peer");
    expect(descriptor_is(descriptors[0], 1), "capable pair descriptor targets the peer device");
    expect(staging_pool_access_descriptors(1, 2, devices, capable_both, descriptors.data()) == 1,
           "capable pair grants both ranks");
    expect(descriptor_is(descriptors[0], 0), "rank 1 descriptor targets rank 0");

    expect(staging_pool_access_descriptors(0, 2, devices, capable_forward_only, descriptors.data()) == 0,
           "one-way capability skips the reverse pool access");
    expect(staging_pool_access_descriptors(1, 2, devices, capable_forward_only, descriptors.data()) == 0,
           "one-way capability skips the forward pool access");
    expect(staging_pool_access_descriptors(0, 2, devices, capable_none, descriptors.data()) == 0,
           "incapable or errored query grants no access");

    devices = {0, 1, 2, -1};
    expect(staging_pool_access_descriptors(0, 3, devices, capable_except_0_2, descriptors.data()) == 1,
           "mixed capability grants only the capable peer of rank 0");
    expect(descriptor_is(descriptors[0], 1), "rank 0 mixed descriptor targets rank 1");
    expect(staging_pool_access_descriptors(1, 3, devices, capable_except_0_2, descriptors.data()) == 2,
           "mixed capability grants both capable peers of rank 1");
    expect(descriptor_is(descriptors[0], 0) && descriptor_is(descriptors[1], 2),
           "rank 1 mixed descriptors target ranks 0 and 2");
    expect(staging_pool_access_descriptors(2, 3, devices, capable_except_0_2, descriptors.data()) == 1,
           "mixed capability grants only the capable peer of rank 2");
}

int destroyed = 0;
std::array<ncclComm_t, kMaximumDevices> destroyed_handles{};

void fake_destroy(ncclComm_t comm) {
    destroyed_handles[static_cast<std::size_t>(destroyed++)] = comm;
}

void test_comm_cleanup() {
    std::array<ncclComm_t, kMaximumDevices> comms{};
    comms[0] = reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x1000));
    comms[1] = reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x2000));
    destroyed = 0;
    destroyed_handles.fill(nullptr);

    try {
        NcclCommGuard guard(comms, 2, fake_destroy);
        throw std::runtime_error("post-init failure");
    } catch (const std::runtime_error&) {
    }
    expect(destroyed == 2, "exception after init destroys every initialized communicator");
    expect(destroyed_handles[0] == reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x1000)) &&
               destroyed_handles[1] == reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x2000)),
           "exception path destroys the original handles");
    expect(comms[0] == nullptr && comms[1] == nullptr, "exception path clears the handles");

    comms[0] = reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x3000));
    destroyed = 0;
    {
        NcclCommGuard guard(comms, 2, fake_destroy);
        guard.release();
    }
    expect(destroyed == 0, "successful construction releases the cleanup guard");
    expect(comms[0] == reinterpret_cast<ncclComm_t>(static_cast<std::uintptr_t>(0x3000)),
           "successful construction keeps the initialized handles");
    comms[0] = nullptr;
}

}

int main() {
    test_descriptor_gating();
    test_comm_cleanup();
    std::cout << (failures ? "FAIL" : "OK") << " tp peer access\n";
    return failures ? 1 : 0;
}
