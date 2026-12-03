// Device sampling hand-off for the qwen4_exp ordinary text route.
//
// The sampler itself is qualified by tests/ops/test_sampling.cpp. This test protects the target's
// owning device state: publish() must name the object's own penalty counters exactly when a
// penalty is configured, reset() must clear them, and a greedy record must reproduce an
// independent argmax after the record has round-tripped through the device buffer.
#define NINFER_QWEN4EXP_RUNTIME_NS qwen4_exp_sampling_test_runtime
#include "targets/qwen4_exp/impl/runtime/sampling_state_impl.h"

#include "ops/op_tester.h"

#include <ninfer/ops/sampling.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::WorkspaceArena;
using ninfer::ops::SamplingConfig;
namespace Runtime = ninfer::targets::qwen4_exp::detail::qwen4_exp_sampling_test_runtime;
using ninfer::DeviceBuffer;

constexpr std::int32_t kTokenDomain = 1024;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

int greedy_argmax(const std::vector<float>& column) {
    int best = 0;
    for (std::int32_t token = 1; token < kTokenDomain; ++token) {
        if (column[static_cast<std::size_t>(token)] >
            column[static_cast<std::size_t>(best)]) {
            best = token;
        }
    }
    return best;
}

int run_sample(Runtime::DeviceSamplingState& state, const DeviceBuffer& logits,
               WorkspaceArena& workspace, std::int32_t position,
               const SamplingConfig* config) {
    DeviceBuffer out(sizeof(std::int32_t));
    DeviceBuffer positions = ninfer::test::to_device(std::vector<std::int32_t>{position});
    Tensor logits_tensor(logits.p, DType::BF16, {kTokenDomain, 1});
    Tensor out_tensor(out.p, DType::I32, {1});
    Tensor positions_tensor(positions.p, DType::I32, {1});
    ninfer::ops::sample(logits_tensor, out_tensor, kTokenDomain, config, positions_tensor,
                        ninfer::ops::kSamplePurposeDecode, workspace, nullptr);
    ninfer::test::cuda_synchronize();
    return ninfer::test::from_device<std::int32_t>(out.p, 1)[0];
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "skip: no CUDA device is available\n";
        return 77;
    }
    try {
        std::vector<float> column(static_cast<std::size_t>(kTokenDomain), -4.0F);
        column[3] = 5.0F;
        column[7] = 4.0F;
        std::vector<std::uint16_t> bits(column.size());
        for (std::size_t index = 0; index < column.size(); ++index) {
            bits[index] = ninfer::test::f32_to_bf16(column[index]);
        }
        DeviceBuffer logits = ninfer::test::to_device(bits);

        const std::size_t workspace_bytes =
            ninfer::ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, 1);
        WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));

        Runtime::DeviceSamplingState state(kTokenDomain);
        state.reset(nullptr);
        ninfer::test::cuda_synchronize();

        SamplingConfig greedy{};
        greedy.temperature = 0.0F;
        greedy.seed        = 0x123456789ULL;
        const SamplingConfig* greedy_device = state.publish(greedy, nullptr);
        require(greedy_device != nullptr, "publish returned no device record");
        const SamplingConfig greedy_readback =
            ninfer::test::from_device<SamplingConfig>(greedy_device, 1)[0];
        require(greedy_readback.temperature == 0.0F, "greedy temperature was not published");
        require(greedy_readback.token_counts == nullptr,
                "greedy record unexpectedly names a penalty counter array");

        const int greedy_token =
            run_sample(state, logits, workspace, 11, greedy_device);
        require(greedy_token == greedy_argmax(column),
                "greedy sampling diverged from the independent argmax");

        SamplingConfig stochastic{};
        stochastic.temperature       = 1.0F;
        stochastic.top_k             = 1;
        stochastic.seed              = 0xABCDEFULL;
        stochastic.presence_penalty  = 100.0F;
        stochastic.frequency_penalty = 0.0F;
        const SamplingConfig* stochastic_device = state.publish(stochastic, nullptr);
        const SamplingConfig stochastic_readback =
            ninfer::test::from_device<SamplingConfig>(stochastic_device, 1)[0];
        require(stochastic_readback.token_counts == state.device_counts(),
                "penalized record does not name its own counter array");

        const int first = run_sample(state, logits, workspace, 12, stochastic_device);
        const int second = run_sample(state, logits, workspace, 13, stochastic_device);
        require(first == 3, "top_k=1 did not select the unpenalized best token");
        require(second == 7, "presence penalty did not read the accumulated counter");
        const std::vector<std::int32_t> counts =
            ninfer::test::from_device<std::int32_t>(state.device_counts(),
                                                    static_cast<std::size_t>(kTokenDomain));
        require(counts[3] == 1 && counts[7] == 1,
                "sampling did not update the published occurrence counters");
        require(std::count(counts.begin(), counts.end(), 0) == kTokenDomain - 2,
                "sampling touched an unrelated occurrence counter");

        state.reset(nullptr);
        ninfer::test::cuda_synchronize();
        const std::vector<std::int32_t> cleared =
            ninfer::test::from_device<std::int32_t>(state.device_counts(),
                                                    static_cast<std::size_t>(kTokenDomain));
        require(std::all_of(cleared.begin(), cleared.end(),
                            [](std::int32_t value) { return value == 0; }),
                "reset did not clear the occurrence counters");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }

    std::cout << "qwen4_exp device sampling state: PASS\n";
    return 0;
}
