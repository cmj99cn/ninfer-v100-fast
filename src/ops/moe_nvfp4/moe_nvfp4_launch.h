#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct MoeNvfp4RouteOutputs {
    std::int32_t* ids          = nullptr;
    float* coefficients        = nullptr;
    float* shared_gate         = nullptr;
};

struct MoeNvfp4BatchedPlanes {
    const std::uint8_t* codes    = nullptr;
    const std::uint8_t* scales   = nullptr;
    const float* divisors        = nullptr;
};

struct MoeNvfp4Scratch {
    float* activation = nullptr;
};

inline constexpr std::int32_t kMoeMaxSmallT = 8;

// Grouped multi-column routed path (DFlash2 T>1 verify, env gated). Top-k selection is without
// replacement within one token, so one resident expert can be selected at most once per column;
// the member capacity is the verify width, not kTopK * width.
inline constexpr std::int32_t kMoeGroupMaxMembers     = kMoeMaxSmallT;
inline constexpr std::int32_t kMoeGroupMaxGroups      = 80;
inline constexpr std::int32_t kMoeGroupBucketStride   = 1 + kMoeGroupMaxMembers;
inline constexpr std::int32_t kMoeGroupPrepareThreads = 256;

struct MoeNvfp4GroupedScratch {
    std::int32_t* buckets = nullptr;
    std::int32_t* meta    = nullptr;
    float* partial        = nullptr;
};

struct MoeNvfp4Probe {
    std::int32_t* active_ids   = nullptr;
    std::int32_t* miss_ids     = nullptr;
    std::int32_t* active_count = nullptr;
    std::int32_t* miss_count   = nullptr;
    std::int32_t* doorbell     = nullptr;
    std::int32_t generation    = 0;
    std::int32_t expert_begin  = 0;
    std::int32_t expert_end    = 0;
};

void moe_nvfp4_route_launch(const Tensor& x, const void* control, MoeNvfp4RouteOutputs outputs,
                            float* logits, std::int32_t* counter, cudaStream_t stream);

void moe_nvfp4_grouped_launch(const Tensor& x, MoeNvfp4BatchedPlanes gate_up,
                              MoeNvfp4BatchedPlanes down, const MoeNvfp4RouteOutputs& route,
                              std::int32_t expert_begin, std::int32_t experts,
                              Tensor& destination, cudaStream_t stream);

void moe_nvfp4_cached_launch(const Tensor& x, const std::uint8_t* slots,
                             std::uint64_t slot_bytes, std::int32_t slot_count,
                             const std::int32_t* lookup, const float* divisors,
                             MoeNvfp4Scratch scratch, const MoeNvfp4RouteOutputs& route,
                             Tensor& destination, cudaStream_t stream);

// Delivery-backed decode kernels. ExpertDelivery may place a call's experts in its cache slots or
// in a layer bank, so the GPU reads a global-id indexed pointer table instead of deriving an address
// from a slot base. `cpu_slot[global] >= 0` marks a pair computed on the host; its value indexes
// `cpu_contrib` in hidden-width rows. `expert_divisors[global*3..]` carries that expert's divisors.
void moe_expert_build_delivery_table_launch(const void* const* tables,
                                              const std::int32_t* local_ids,
                                              const std::int32_t* missing,
                                              const float* rank_divisors,
                                              std::int32_t expert_begin, std::int32_t rank_experts,
                                              std::int32_t pairs, const std::uint8_t** pointers,
                                              float* expert_divisors, std::int32_t* cpu_slot,
                                              cudaStream_t stream);
void moe_nvfp4_delivery_gate_up_launch(const Tensor& x, const std::uint8_t* const* pointers,
                                        const float* expert_divisors, const std::int32_t* cpu_slot,
                                        MoeNvfp4Scratch scratch, const MoeNvfp4RouteOutputs& route,
                                        cudaStream_t stream);
void moe_nvfp4_delivery_down_merged_launch(const std::uint8_t* const* pointers,
                                            const float* expert_divisors,
                                            const std::int32_t* cpu_slot, MoeNvfp4Scratch scratch,
                                            const MoeNvfp4RouteOutputs& route,
                                            const float* cpu_contrib, Tensor& destination,
                                            cudaStream_t stream);

void moe_nvfp4_cached_gate_up_launch(const Tensor& x, const std::uint8_t* slots,
                                     std::uint64_t slot_bytes, const std::int32_t* lookup,
                                     const float* divisors, MoeNvfp4Scratch scratch,
                                     const MoeNvfp4RouteOutputs& route,
                                     const MoeNvfp4Probe* probe, cudaStream_t stream);

void moe_nvfp4_cached_down_launch(const std::uint8_t* slots, std::uint64_t slot_bytes,
                                   const std::int32_t* lookup, const float* divisors,
                                   MoeNvfp4Scratch scratch, const MoeNvfp4RouteOutputs& route,
                                   Tensor& destination, cudaStream_t stream);

// Converts a call's global route ids to this rank's local expert ids (`-1` when out of range).
// ExpertDelivery and the family's slot bank are local-id indexed.
void moe_expert_global_to_local_launch(const std::int32_t* ids, std::int32_t* local,
                                       std::int32_t entries, std::int32_t expert_begin,
                                       std::int32_t expert_end, cudaStream_t stream);

// Builds the slot lookup and per-slot divisors for a delivery-backed decode call. ExpertDelivery
// and the adapter are local-id indexed, but the GPU kernels consume a *global-id* lookup (the same
// convention as the resident bank's lookup_ table). `lookup` must be cleared to -1 by the caller
// before this launch so ids owned by the other rank stay a miss. Resident local experts take their
// slot from the delivery's device pointer table; a pair whose `missing` entry is -1 and whose local
// expert is valid is a CPU product, marked `-pair - 2` at its global id so the merged down kernel
// reads that pair's slot from the CPU contribution buffer.
void moe_expert_build_delivery_lookup_launch(const void* const* tables,
                                              const std::int32_t* local_ids,
                                              const std::int32_t* missing,
                                              std::uintptr_t payload, std::uint64_t slot_bytes,
                                              std::int32_t slot_count, const float* rank_divisors,
                                              std::int32_t expert_begin, std::int32_t rank_experts,
                                              std::int32_t pairs,
                                              std::int32_t* lookup, float* slot_divisors,
                                              cudaStream_t stream);

void moe_nvfp4_grouped_prepare_launch(const std::int32_t* ids, std::int32_t entries,
                                       const std::int32_t* lookup, std::int32_t slot_count,
                                       MoeNvfp4GroupedScratch grouped, cudaStream_t stream);

void moe_nvfp4_grouped_cached_launch(const Tensor& x, const std::uint8_t* slots,
                                     std::uint64_t slot_bytes, std::int32_t slot_count,
                                     const std::int32_t* lookup, const float* divisors,
                                     MoeNvfp4Scratch scratch, MoeNvfp4GroupedScratch grouped,
                                     const MoeNvfp4RouteOutputs& route, Tensor& destination,
                                     cudaStream_t stream);

void moe_nvfp4_route_probe_launch(const std::int32_t* ids, std::int32_t entries,
                                   const std::int32_t* lookup, std::int32_t expert_begin,
                                   std::int32_t expert_end, std::int32_t* active_ids,
                                   std::int32_t* miss_ids, std::int32_t* active_count,
                                   std::int32_t* miss_count, cudaStream_t stream);

void moe_nvfp4_route_probe_doorbell_launch(const std::int32_t* ids, std::int32_t entries,
                                            const std::int32_t* lookup, std::int32_t expert_begin,
                                            std::int32_t expert_end, std::int32_t* active_ids,
                                            std::int32_t* miss_ids, std::int32_t* active_count,
                                            std::int32_t* miss_count, std::int32_t* doorbell,
                                            std::int32_t generation, cudaStream_t stream);

void moe_nvfp4_shared_launch(const Tensor& x, const void* control, const void* shared_down,
                             MoeNvfp4Scratch scratch, const MoeNvfp4RouteOutputs& route,
                             Tensor& destination, cudaStream_t stream);

} // namespace ninfer::ops::detail
