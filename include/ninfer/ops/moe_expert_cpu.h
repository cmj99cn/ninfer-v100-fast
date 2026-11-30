#pragma once

// Ported and adapted from iamwavecut/ninfer-all, commit 9ba1276
// (https://github.com/iamwavecut/ninfer-all), Apache License, Version 2.0.
// Adapted to the qwen3_8_flash_next NVFP4 expert pair layout.

#include "core/tensor.h"

#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::ops {

struct CpuExpertCancelled final : std::runtime_error {
    CpuExpertCancelled() : std::runtime_error("CPU expert execution cancelled") {}
};

// Execution resource, selected once by the caller. Automatic picks the fastest backend the host
// supports; explicit requests for an unavailable backend throw std::invalid_argument.
enum class CpuExpertBackend { Automatic, Scalar, Avx2, Avx512Vnni };
[[nodiscard]] bool cpu_expert_backend_available(CpuExpertBackend backend) noexcept;
[[nodiscard]] const char* cpu_expert_backend_name(CpuExpertBackend backend) noexcept;

/**
 * One host-readable NVFP4 expert. Each projection is one matrix of the Flash-Next expert pair:
 * gate [640,2560], up [640,2560], down [2560,640]. Every matrix carries its own E2M1 code plane,
 * swizzled E4M3 K16 scale plane and FP32 weight divisor, as `BatchedNvfp4Weight` describes.
 */
struct CpuExpertWeights {
    BatchedNvfp4Weight gate, up, down;
};

class CpuExpertWorkspace {
public:
    explicit CpuExpertWorkspace(std::uint32_t token_capacity);
    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }

private:
    friend void moe_expert_cpu(std::span<const std::uint16_t>, const CpuExpertWeights&,
                               CpuExpertWorkspace&, std::span<float>, CpuExpertBackend,
                               const std::atomic<bool>*);
    std::uint32_t capacity_;
    std::vector<float> input_, gate_, middle_;
};

/**
 * Op: one host-resident NVFP4 SwiGLU expert
 *
 *   y[t, d] = sum_r down[r, d] * (silu(gate_out[t, r]) * up_out[t, r])
 *   gate_out[t, r] = sum_c gate[r, c] * x[t, c]
 *   up_out[t, r]   = sum_c up[r, c] * x[t, c]
 *
 * Math / indexing:
 *   x holds T contiguous BF16 rows of 2560 stored words; y receives T FP32 rows of 2560.
 *   A represented weight is the E2M1 code times the E4M3 scale of its K16 group divided by that
 *   matrix's FP32 divisor. Codes and scales use the batched block-scale plane layout: two codes
 *   per byte, and one scale byte per 16 columns at `BatchedNvfp4Weight::scale_offset`.
 *
 * Logical shapes:
 *   T is 1..65535 and cannot exceed the caller-owned workspace capacity. gate/up are [640,2560],
 *   down is [2560,640]. Every matrix view has `matrices == 1`, `qtype == NVFP4`, and the batched
 *   block-scale layout.
 *
 * Numeric:
 *   The independent oracle decodes the stored code, swizzled scale and divisor and evaluates the
 *   complete formula in FP64 from the BF16 activation. Private activation representation,
 *   reduction association and the FMA profile are execution choices, not oracle boundaries.
 *   Output is FP32 and is compared against the oracle with a relative L2 criterion.
 *
 * Effects:
 *   Writes all of y. x, the weight planes and the workspace are read-only or private during the
 *   call and do not alias y. No allocation or worker creation occurs during successful execution.
 *   Fixed operands and backend repeat exactly.
 *
 * Workspace:
 *   The caller owns a CpuExpertWorkspace with capacity at least T; its buffers hold the BF16
 *   activation promoted to FP32 and the two FP32 intermediate projections.
 *
 * Execution:
 *   Synchronous host execution without CUDA. A borrowed cancellation flag is checked between
 *   weight rows. Cancellation throws CpuExpertCancelled, leaves y incomplete, and retains no
 *   reference to the flag. Automatic selects Scalar on this fork; explicit Avx2 or Avx512Vnni
 *   requests are unavailable and throw std::invalid_argument.
 */
void moe_expert_cpu(std::span<const std::uint16_t> x, const CpuExpertWeights& weights,
                    CpuExpertWorkspace& workspace, std::span<float> y,
                    CpuExpertBackend backend = CpuExpertBackend::Automatic,
                    const std::atomic<bool>* cancelled = nullptr);

} // namespace ninfer::ops
