#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "targets/qwen3_8_flash_next/impl/config.h"
#include "targets/qwen3_8_flash_next/impl/leaves.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_runtime.h"
#include <ninfer/targets/qwen3_8_flash_next/package.h>

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen3_8_flash_next::detail {

struct MtpConfig {
    static constexpr std::uint32_t layers                 = 1;
    static constexpr std::uint32_t draft_window           = 3;
    static constexpr std::uint32_t maximum_draft_window   = 7;

    static_assert(draft_window <= maximum_draft_window);
    static_assert(layers == 1);
};

struct Variant {
    using WeightsProfile        = detail::WeightsProfile;
    using TextConfig            = detail::TextConfig;
    using ModelView             = qwen4_exp::TextModelView<AttentionProjectionWeights,
                                                            GdnProjectionWeights, MoeWeights,
                                                            TextConfig::layers>;
    using GraphExecutionProfile = qwen4_exp::GraphExecutionProfile;

    static constexpr float attention_scale             = 1.0F;
    static constexpr float gdn_scale                   = 0.08838834764831845F;
    static constexpr std::uint32_t prefill_chunk_alignment = 64;
    static constexpr std::uint32_t maximum_context     = TextConfig::max_position_embeddings;

    static constexpr std::uint32_t kv_page_tokens = 64;
    static constexpr std::uint32_t qsa_layers = TextConfig::layers / 4;
    // Per-layer page cost split: the token K/V planes can move to the host tier, while index-K is
    // scanned by every indexer call and always stays device-resident. Every byte figure is the
    // per-rank page for a given tensor-parallel width; the named constants below are the TP2
    // values used by the acceptance profile and by the existing full-model static assertions.
    static constexpr std::size_t per_rank_kv_heads(std::uint32_t tp) {
        return static_cast<std::size_t>(TextConfig::kv_heads) / tp;
    }
    static constexpr std::size_t bytes_per_qsa_layer_token_page_for_tp(std::uint32_t tp) {
        return 2 * static_cast<std::size_t>(kv_page_tokens) * per_rank_kv_heads(tp) *
               TextConfig::head_dim * 2;
    }
    static constexpr std::size_t bytes_per_qsa_layer_index_page =
        static_cast<std::size_t>(TextConfig::index_head_dim) * 16 *
        TextConfig::index_kv_heads * 2;
    static constexpr std::size_t bytes_per_qsa_layer_page_for_tp(std::uint32_t tp) {
        return bytes_per_qsa_layer_token_page_for_tp(tp) + bytes_per_qsa_layer_index_page;
    }
    static constexpr std::size_t bytes_per_main_page_group_for_tp(std::uint32_t tp) {
        return qsa_layers * bytes_per_qsa_layer_page_for_tp(tp);
    }
    static constexpr std::size_t main_page_token_bytes_for_tp(std::uint32_t tp) {
        return qsa_layers * bytes_per_qsa_layer_token_page_for_tp(tp);
    }
    static constexpr std::size_t main_page_resident_bytes_for_tp(std::uint32_t /*tp*/) {
        return qsa_layers * bytes_per_qsa_layer_index_page;
    }

    static constexpr std::size_t bytes_per_qsa_layer_token_page =
        static_cast<std::size_t>(kv_page_tokens) * TextConfig::kv_width * 2;
    static constexpr std::size_t bytes_per_qsa_layer_page =
        bytes_per_qsa_layer_token_page + bytes_per_qsa_layer_index_page;
    static constexpr std::size_t bytes_per_main_page_group =
        qsa_layers * bytes_per_qsa_layer_page;
    static constexpr std::size_t main_page_token_bytes =
        qsa_layers * bytes_per_qsa_layer_token_page;
    static constexpr std::size_t main_page_resident_bytes =
        qsa_layers * bytes_per_qsa_layer_index_page;
    static constexpr std::size_t minimum_device_reservation_bytes =
        bytes_per_main_page_group;
    static constexpr std::size_t bytes_per_additional_main_page_group =
        bytes_per_main_page_group;

    // INT8-G64 QSA main cache. One token page of one layer is two I8 code planes (K, V) plus two
    // FP16 group-64 scale planes; the index-K page stays BF16 and therefore contributes exactly the
    // same bytes under either profile and either tensor-parallel width.
    static constexpr std::size_t int8_head_groups = TextConfig::head_dim / 64;
    static constexpr std::size_t bytes_per_qsa_layer_token_page_int8_for_tp(std::uint32_t tp) {
        const std::size_t heads = per_rank_kv_heads(tp);
        return 2 * (static_cast<std::size_t>(kv_page_tokens) * TextConfig::head_dim * heads +
                    int8_head_groups * static_cast<std::size_t>(kv_page_tokens) * heads * 2);
    }
    static constexpr std::size_t bytes_per_qsa_layer_page_int8_for_tp(std::uint32_t tp) {
        return bytes_per_qsa_layer_token_page_int8_for_tp(tp) +
               bytes_per_qsa_layer_index_page;
    }
    static constexpr std::size_t bytes_per_main_page_group_int8_for_tp(std::uint32_t tp) {
        return qsa_layers * bytes_per_qsa_layer_page_int8_for_tp(tp);
    }
    static constexpr std::size_t main_page_token_bytes_int8_for_tp(std::uint32_t tp) {
        return qsa_layers * bytes_per_qsa_layer_token_page_int8_for_tp(tp);
    }
    static constexpr std::size_t main_page_resident_bytes_int8_for_tp(std::uint32_t /*tp*/) {
        return qsa_layers * bytes_per_qsa_layer_index_page;
    }

    static constexpr std::size_t int8_kv_heads_per_rank_tp2 = TextConfig::kv_heads / 2;
    static constexpr std::size_t bytes_per_qsa_layer_token_page_int8 =
        2 * (static_cast<std::size_t>(kv_page_tokens) * TextConfig::head_dim *
                 int8_kv_heads_per_rank_tp2 +
             int8_head_groups * static_cast<std::size_t>(kv_page_tokens) *
                 int8_kv_heads_per_rank_tp2 * 2);
    static constexpr std::size_t bytes_per_qsa_layer_page_int8 =
        bytes_per_qsa_layer_token_page_int8 + bytes_per_qsa_layer_index_page;
    static constexpr std::size_t bytes_per_main_page_group_int8 =
        qsa_layers * bytes_per_qsa_layer_page_int8;
    static constexpr std::size_t main_page_token_bytes_int8 =
        qsa_layers * bytes_per_qsa_layer_token_page_int8;
    static constexpr std::size_t main_page_resident_bytes_int8 =
        qsa_layers * bytes_per_qsa_layer_index_page;
    static constexpr std::size_t minimum_device_reservation_bytes_int8 =
        bytes_per_main_page_group_int8;
    static constexpr std::size_t bytes_per_additional_main_page_group_int8 =
        bytes_per_main_page_group_int8;

    static_assert(bytes_per_qsa_layer_token_page_int8 == 33792);
    static_assert(bytes_per_qsa_layer_page_int8 == 37888);
    static_assert(bytes_per_main_page_group_int8 == 454656);
    static_assert(main_page_token_bytes_int8 == 405504);
    static_assert(main_page_resident_bytes_int8 == 49152);
    static_assert(bytes_per_qsa_layer_token_page == 65536);
    static_assert(bytes_per_main_page_group == 835584);

    static void attention_projection(const Tensor& hidden, const AttentionProjectionWeights& weights,
                                     Tensor& query, Tensor& output_gate, Tensor& key, Tensor& value,
                                     Tensor& index_query, Tensor& index_key,
                                     WorkspaceArena& workspace, cudaStream_t stream) {
        AttentionProjectionLeaf::project(hidden, weights, query, output_gate, key, value, index_query,
                                         index_key, workspace, stream);
    }

    static void gdn_projection_control(const Tensor& hidden, const GdnProjectionWeights& weights,
                                       Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                       Tensor& g, Tensor& beta, WorkspaceArena& workspace,
                                       cudaStream_t stream) {
        GdnProjectionLeaf::project(hidden, weights, query, key, value, z, g, beta, workspace,
                                   stream);
    }

    static void post_mixer_routed(const Tensor& hidden, const MoeWeights& weights,
                                  const ops::MoeNvfp4RouteView& route, Tensor& destination,
                                  cudaStream_t stream) {
        PostMixerLeaf::routed(hidden, weights, route, destination, stream);
    }

    static void post_mixer_routed_finish(const MoeWeights& weights, cudaStream_t stream) {
        PostMixerLeaf::routed_finish(weights, stream);
    }

    static void post_mixer_shared(const Tensor& hidden, const MoeWeights& weights,
                                  const ops::MoeNvfp4RouteView& route, Tensor& destination,
                                  cudaStream_t stream) {
        PostMixerLeaf::shared(hidden, weights, route, destination, stream);
    }

    static void post_mixer_prefetch(const MoeWeights& weights, cudaStream_t stream) {
        PostMixerLeaf::prefetch(weights, stream);
    }

    static void freeze_expert_residency(const MoeWeights& weights) {
        if (weights.cache != nullptr) { weights.cache->freeze_current_residency(); }
    }

    static void set_expert_graph_mode(const MoeWeights& weights, bool enabled) {
        if (weights.cache != nullptr) { weights.cache->set_graph_mode(enabled); }
    }
};

} // namespace ninfer::targets::qwen3_8_flash_next::detail
