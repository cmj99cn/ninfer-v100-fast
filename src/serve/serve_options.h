#pragma once

#include "serve/request.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Protocol default when the client omits max_tokens. Engine independently
// clamps the request to its effective context capacity.
inline constexpr int kDefaultMaxTokens                    = 65536;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

enum class ExitOnEngineFailure {
    Auto,   // single Engine exits (crash-only); a multi-instance pool stays up
    Always, // exit the process after any instance fails, for a supervisor to restart
    Never,  // keep serving: failed instances leave routing and /health reports them
};

struct ServeOptions {
    bool help_requested = false;
    std::string artifact_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;                          // empty => no auth
    std::optional<std::string> model_id_override; // unset => artifact identity.model_id
    std::string request_log_jsonl;                // empty => structured request logging disabled
    std::uint32_t max_context              = 8192;
    // Rotary regime, mirroring the CLI. `--rope yarn` raises the ceiling `--max-context` is
    // checked against to `--yarn-origin x --yarn-factor`; Engine performs that check.
    RopeMode rope_mode                     = RopeMode::Native;
    double yarn_factor                     = 4.0;
    std::uint32_t yarn_origin              = 262144;
    KvCapacityPolicy kv_capacity           = KvCapacityPolicy::explicit_capacity(8192);
    std::uint32_t max_concurrency          = 1;
    std::uint32_t max_pending_requests     = 16;
    std::uint32_t pending_timeout_ms       = 30000;
    std::uint32_t prefill_chunk            = 1024;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    int tp                                 = 1;
    // Multi-instance pooling. `groups == 1` keeps the single-Engine serving path. For `groups > 1`,
    // `devices` and `group_devices` both name every rank of every group in group order; an empty
    // `group_devices` means `devices` was split into equal per-group blocks.
    std::uint32_t groups                   = 1;
    std::vector<int> group_devices;
    std::uint32_t global_pending_requests  = 16;
    // 0 selects the existing default worker count. Positive values are an explicit worker count.
    std::uint32_t http_threads             = 0;
    std::uint32_t affinity_slack_tokens    = 2048;
    std::uint32_t fairness_aging_ms        = 1000;
    // Resolved device ids, one per tp rank (single group) or groups * tp entries (multi group).
    // Always populated by parse_serve_options().
    std::vector<int> devices;
    KvCacheStorage kv_cache                = KvCacheStorage::BFloat16;
    SpeculativeOptions speculative;
    bool enable_vision      = false;
    bool use_cuda_graph     = true;
    bool allow_prefix_reuse = true;
    bool prefix_cache_enabled = false; // --prefix-cache: enable hybrid content-addressed prefix cache
    std::uint32_t host_cache_mib = 0;  // --host-cache-mib: pinned host RAM for the prefix pool
    // --kv-disk-cache: persist the shared host tier to a disk image. Requires a multi-instance
    // pool (--groups >= 2) because the single-Engine path has no manifest table to persist.
    std::string kv_disk_cache_path;
    std::uint32_t kv_disk_cache_mib = 8192;        // 0 = same budget as the host tier
    std::uint32_t kv_disk_cache_interval_ms = 300000; // 0 = save on graceful shutdown only
    // --exit-on-engine-failure / --no-exit-on-engine-failure. Auto exits a single-Engine server
    // (crash-only recovery under a supervisor) and keeps a multi-instance pool up so only the
    // failed instance leaves routing.
    ExitOnEngineFailure exit_on_engine_failure = ExitOnEngineFailure::Auto;
    bool enable_thinking =
        true; // default thinking mode for the generation prompt (--no-thinking opts out)
    bool preserve_thinking = false;
    // Server-level reasoning-effort default from --chat-template-kwargs. When a request omits
    // reasoning_effort this value is resolved exactly like a per-request field (capability and
    // enable_thinking checks included). Unset => the loaded template's own default applies.
    std::optional<RequestedReasoningEffort> reasoning_effort_default;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    bool greedy = false; // --greedy: force temperature 0 (exact argmax)

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
// Auto: exit only when the process owns one Engine. Always/Never override that.
[[nodiscard]] bool resolve_exit_on_engine_failure(const ServeOptions& options) noexcept;
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id);
std::string serve_usage_text(const char* argv0);

} // namespace ninfer::serve
