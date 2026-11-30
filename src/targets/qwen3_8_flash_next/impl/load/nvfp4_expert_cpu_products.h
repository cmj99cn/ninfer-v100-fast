#pragma once

// Copyright 2026 The NInfer Authors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// F2: the qwen3.8-flash-next family implementation of ExpertCpuProducts. It computes the host
// share of a narrow call's missing experts from the same stored NVFP4 bytes the GPU copies into
// its slot bank. The routed expert set is independent of the split; the per-product FP32 values are
// checked against the independent FP64 oracle, not against the GPU kernel. The two routes use
// different reduction profiles and are not bit-identical (observed ~1e-6 relative L2 on real
// artifact pairs, ~1.4 on a synthetic bank); this is an implementation-profile difference, not a
// semantic requirement. The family merges both paths into one FP32 accumulator before its single
// output store, so the acceptance criterion is greedy-token consistency, not bit equality.

#include "core/expert_delivery.h"
#include "ninfer/ops/moe_expert_cpu.h"
#include "targets/qwen3_8_flash_next/impl/config.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next::detail {

// Three FP32 weight divisors per (layer, local expert), gate/up/down order, laid out as
// [layer][local expert][3]. The artifact's divisors are not part of the code/scale pair blob.
using ExpertDivisorTable = std::vector<float>;

[[nodiscard]] ExpertDivisorTable read_expert_divisors(HostPairSource& source,
                                                      std::uint32_t expert_begin);

// Three NVFP4 views over one stored expert pair, in the GPU slot-bank order
// gate/up/down; each matrix's codes, swizzled E4M3 scales and divisor are taken from the pair's
// own bytes and the family's divisor table. No plane is repacked or converted.
[[nodiscard]] ops::CpuExpertWeights nvfp4_weights(const std::byte* pair,
                                                  const float* divisors) noexcept;

class Nvfp4ExpertCpuProducts final : public ExpertCpuProducts {
public:
    // `expert_begin` is this rank's first global id. The adapter is local-id indexed, but
    // divisors_for also accepts a global id so a rank-1 global id (expert_begin..+kRankExperts)
    // resolves to the same divisor row instead of throwing.
    explicit Nvfp4ExpertCpuProducts(ExpertDivisorTable divisors,
                                     ops::CpuExpertBackend backend = ops::CpuExpertBackend::Automatic,
                                     std::uint32_t expert_begin = 0);

    // Every Flash-Next text layer is routed through the family's MoE leaf.
    [[nodiscard]] bool supports(std::size_t layer) const override { return layer < kTextLayers; }

    [[nodiscard]] Done compute(const Work& work) override;

    // A decode call has one token: all route slots read the same hidden row. Prefill-style callers
    // keep the default pair-major inputs.
    void set_single_input(bool enabled) noexcept { single_input_ = enabled; }
    [[nodiscard]] ops::CpuExpertBackend backend() const noexcept { return backend_; }
    [[nodiscard]] const ExpertDivisorTable& divisors() const noexcept { return divisors_; }
    // Cumulative time spent in compute(), for the three-way overlap trace.
    [[nodiscard]] std::uint64_t cpu_microseconds() const noexcept {
        return cpu_microseconds_.load(std::memory_order_relaxed);
    }

private:
    [[nodiscard]] const float* divisors_for(std::size_t layer, std::int32_t expert) const;

    ExpertDivisorTable divisors_;
    ops::CpuExpertBackend backend_;
    std::uint32_t expert_begin_ = 0;
    bool single_input_ = false;
    std::atomic<std::uint64_t> cpu_microseconds_{0};
};

// Accumulates the CPU's per-route-slot products into a token's hidden row, in slot order, with the
// route coefficient applied in FP32. This is the family's second stage after await(): the GPU's
// slots and the CPU's products enter the same FP32 accumulator before the single BF16/FP16 store.
void merge_cpu_products(std::span<const float> products, std::span<const std::int32_t> cpu,
                        std::span<const float> coefficients, std::span<float> total,
                        std::uint32_t tokens, std::uint32_t top_k) noexcept;

// The F2 wiring point: maps the product-facing CLI settings onto ExpertDeliveryOptions::cpu.
// `share` is 0 for all-GPU, (0, 1] for a fixed CPU share, and -1 for the fitted (auto) share.
struct Nvfp4CpuDeliveryConfig {
    double share       = 0.0;
    std::uint32_t threads = 0; // 0: pool_cpu_count()

    [[nodiscard]] bool balance() const noexcept { return share < 0.0; }
    [[nodiscard]] double fixed_share() const noexcept { return balance() ? 0.0 : share; }

    void apply(ExpertDeliveryOptions& options, Nvfp4ExpertCpuProducts& products,
               std::uint32_t pair_capacity) const noexcept;
};

} // namespace ninfer::targets::qwen3_8_flash_next::detail
