#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::cli {

struct Options {
    bool help_requested = false;

    std::filesystem::path artifact_path;
    std::string prompt;
    std::filesystem::path messages_path;

    std::uint32_t max_new        = 128;
    std::uint32_t max_context    = 2048;
    // Rotary regime. `--rope yarn` raises the ceiling `--max-context` is checked against from the
    // artifact's registered native capacity to `--yarn-origin x --yarn-factor`; Engine performs
    // that check, since only it knows the loaded variant's native capacity.
    RopeMode rope_mode           = RopeMode::Native;
    double yarn_factor           = 4.0;
    std::uint32_t yarn_origin    = 262144;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t prefill_chunk  = 1024;
    int device                   = 0;
    int tp                       = 1;
    // Resolved device ids, one per tp rank. Always populated by parse_options() (from --devices,
    // or synthesized as {device} when --devices is omitted) so it is safe to forward directly to
    // EngineOptions::devices.
    std::vector<int> devices;

    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    SpeculativeOptions speculative;
    // Companion artifact for --spec dflash2; required by that backend.
    std::filesystem::path draft_model;
    bool enable_vision  = false;
    bool use_cuda_graph = true;
    // Hybrid content-addressed prefix cache. `prefix_cache` enables it explicitly; a positive
    // `host_cache_mib` implies it as well.
    bool prefix_cache  = false;
    // M2: pinned host RAM for the hybrid prefix cache (MiB). 0 = device-only (M1).
    std::uint32_t host_cache_mib = 0;
    // Per-rank expert residency cache for the qwen3.8-flash-next package (MiB). 0 = auto.
    std::uint32_t expert_cache_mib = 0;
    // --expert-cache-profile: static residency seed, also selects hot-to-cold prewarm under auto.
    std::filesystem::path expert_cache_profile;
    // --expert-mode resident|layered; layered degrades to resident with a static profile.
    ExpertMode expert_mode = ExpertMode::Resident;
    // --expert-residency device|host|disk and the host mode's pinned arena budget.
    ExpertResidency expert_residency = ExpertResidency::Device;
    std::uint32_t expert_host_mib = 4096;
    // --expert-dma-share F|auto (0 = all GPU, -1 = auto) and --expert-cpu-threads N.
    double expert_dma_share = 0.0;
    std::uint32_t expert_cpu_threads = 0;
    // --expert-prewarm 0|1|auto and --prewarm-reserve-gib N.
    ExpertPrewarm expert_prewarm = ExpertPrewarm::Auto;
    std::uint32_t prewarm_reserve_gib = 12;

    bool raw_output      = false;
    bool print_token_ids = false;
    bool print_prompt_token_ids = false;
    std::uint32_t top_logits    = 0;
    bool enable_thinking = true;
    bool preserve_thinking = false;
    // Drops the checkpoint's own `eos_token_id` set from the request stop policy, so decode runs
    // to the output-token budget or the remaining context capacity instead of terminating on the
    // model's end-of-turn token. Explicit --stop-token-id / --stop conditions still apply.
    bool ignore_eos      = false;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // Omitted fields are resolved from the loaded model and rendered prompt mode by Engine.
    SamplingOverrides sampling;
    bool greedy = false;
};

[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace ninfer::cli
