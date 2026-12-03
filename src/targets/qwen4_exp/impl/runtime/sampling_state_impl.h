#pragma once

#include "targets/qwen4_exp/impl/runtime/sampling_state.h"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

inline DeviceSamplingState::DeviceSamplingState(std::int32_t token_domain) {
    if (token_domain <= 0) {
        throw std::invalid_argument("device sampling state requires a positive token domain");
    }
    counts_ = DeviceBuffer(static_cast<std::size_t>(token_domain) * sizeof(std::int32_t));
}

inline void DeviceSamplingState::reset(cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(counts_.p, 0, counts_.bytes, stream));
}

inline const ops::SamplingConfig*
DeviceSamplingState::publish(const ops::SamplingConfig& config, cudaStream_t stream) {
    ops::SamplingConfig record = config;
    const bool penalties =
        record.presence_penalty != 0.0F || record.frequency_penalty != 0.0F;
    record.token_counts = penalties ? device_counts() : nullptr;
    CUDA_CHECK(cudaMemcpyAsync(config_.p, &record, sizeof(record), cudaMemcpyHostToDevice,
                               stream));
    return static_cast<const ops::SamplingConfig*>(config_.p);
}

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS
