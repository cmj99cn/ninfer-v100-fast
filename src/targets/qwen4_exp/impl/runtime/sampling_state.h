#pragma once

#include "core/arena.h"
#include "ninfer/ops/sampling.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

// Owns the device-resident sampling inputs of one active lane: the SamplingConfig record the text
// trunk reads at its last stage and the vocabulary occurrence counters its penalties update. The
// record's `token_counts` field is a device pointer, so the published struct always names this
// object's own counter array (or null when no penalty is configured). The addresses are stable for
// the lifetime of the Program, which lets a captured decode graph keep reading them across replay.
class DeviceSamplingState {
public:
    explicit DeviceSamplingState(std::int32_t token_domain);
    ~DeviceSamplingState() noexcept = default;

    DeviceSamplingState(const DeviceSamplingState&)            = delete;
    DeviceSamplingState& operator=(const DeviceSamplingState&) = delete;

    // Clears the occurrence counters for a new request.
    void reset(cudaStream_t stream);

    // Copies `config` to the device record, pointing its counters at this object's array exactly
    // when a penalty needs them, and returns the stable device pointer the sampler consumes.
    [[nodiscard]] const ops::SamplingConfig* publish(const ops::SamplingConfig& config,
                                                     cudaStream_t stream);

    [[nodiscard]] const ops::SamplingConfig* device_config() const noexcept {
        return static_cast<const ops::SamplingConfig*>(config_.p);
    }
    [[nodiscard]] const std::int32_t* device_counts() const noexcept {
        return static_cast<const std::int32_t*>(counts_.p);
    }
    [[nodiscard]] std::int32_t* device_counts() noexcept {
        return static_cast<std::int32_t*>(counts_.p);
    }

private:
    DeviceBuffer config_{sizeof(ops::SamplingConfig)};
    DeviceBuffer counts_;
};

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS
