#include "serve/serve_options.h"
#include "product/speculative_options.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

double parse_dma_share(const char* text) {
    if (std::string_view(text) == "auto") { return -1.0; }
    const float value = parse_float_in(text, "expert-dma-share", 0.0F, 1.0F);
    return static_cast<double>(value);
}

RopeMode parse_rope_mode(const char* text) {
    const std::string value(text);
    if (value == "native") { return RopeMode::Native; }
    if (value == "yarn") { return RopeMode::Yarn; }
    throw std::invalid_argument("invalid rope: " + value + " (expected native|yarn)");
}

// Mirrors apps/cli/options.cpp's parser, ERANGE check included: the two front ends must accept and
// reject exactly the same strings, or a command line that works against the CLI fails against the
// server for reasons that have nothing to do with the engine.
double parse_yarn_factor(const char* text) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !(value >= 1.0) || !(value <= 64.0)) {
        throw std::invalid_argument(std::string("invalid yarn-factor: ") + text);
    }
    return value;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "iq4nl") { return KvCacheStorage::Int4NLGroup32; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

int parse_tp(const char* text) {
    const int value = parse_nonnegative_int(text, "tp");
    if (value != 1 && value != 2 && value != 4) {
        throw std::invalid_argument(std::string("invalid tp: ") + text +
                                    " (must be 1, 2, or 4)");
    }
    return value;
}

std::vector<int> parse_devices(const char* text) {
    std::vector<int> result;
    const std::string_view view(text);
    std::size_t start = 0;
    while (start <= view.size()) {
        const std::size_t comma = view.find(',', start);
        const std::string_view token =
            comma == std::string_view::npos ? view.substr(start) : view.substr(start, comma - start);
        if (token.empty()) { throw std::invalid_argument(std::string("invalid devices: ") + text); }
        result.push_back(parse_nonnegative_int(std::string(token).c_str(), "devices"));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (result.empty()) {
        throw std::invalid_argument("--devices must list at least one device id");
    }
    return result;
}

// Semicolon-separated groups of comma-separated device ids, e.g. "0,1;2,3".
std::vector<std::vector<int>> parse_group_devices(const char* text) {
    std::vector<std::vector<int>> groups;
    const std::string_view view(text);
    std::size_t start = 0;
    while (start <= view.size()) {
        const std::size_t semicolon = view.find(';', start);
        const std::string_view group_text =
            semicolon == std::string_view::npos ? view.substr(start)
                                                : view.substr(start, semicolon - start);
        if (group_text.empty()) {
            throw std::invalid_argument(std::string("invalid group-devices: ") + text);
        }
        groups.push_back(parse_devices(std::string(group_text).c_str()));
        if (semicolon == std::string_view::npos) { break; }
        start = semicolon + 1;
    }
    if (groups.empty()) {
        throw std::invalid_argument("--group-devices must list at least one group");
    }
    return groups;
}

std::uint32_t align64(std::uint64_t value) {
    const std::uint64_t aligned = (value + 63ULL) & ~63ULL;
    if (aligned > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("multi-group --kv-capacity default is out of range");
    }
    return static_cast<std::uint32_t>(aligned);
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

// Applies a --chat-template-kwargs JSON object as server-level chat-template defaults. Only the
// closed set of options the loaded templates expose is accepted; unknown keys are rejected, mirroring
// the request-body chat_template_kwargs contract. For the keys it names the JSON value overrides the
// individual flags (a flag/JSON disagreement is a startup error).
void apply_chat_template_kwargs(const std::string& text, ServeOptions& options,
                                bool preserve_thinking_explicit, bool enable_thinking_explicit) {
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(text);
    } catch (const std::exception&) {
        throw std::invalid_argument("--chat-template-kwargs is not valid JSON: " + text);
    }
    if (!parsed.is_object()) {
        throw std::invalid_argument("--chat-template-kwargs must be a JSON object");
    }
    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
        const std::string key = it.key();
        if (key == "preserve_thinking") {
            if (!it.value().is_boolean()) {
                throw std::invalid_argument(
                    "--chat-template-kwargs.preserve_thinking must be a boolean");
            }
            const bool value = it.value().get<bool>();
            if (preserve_thinking_explicit && options.preserve_thinking != value) {
                throw std::invalid_argument("--preserve-thinking conflicts with "
                                            "--chat-template-kwargs.preserve_thinking");
            }
            options.preserve_thinking = value;
        } else if (key == "enable_thinking") {
            if (!it.value().is_boolean()) {
                throw std::invalid_argument(
                    "--chat-template-kwargs.enable_thinking must be a boolean");
            }
            const bool value = it.value().get<bool>();
            if (enable_thinking_explicit && options.enable_thinking != value) {
                throw std::invalid_argument("--no-thinking conflicts with "
                                            "--chat-template-kwargs.enable_thinking");
            }
            options.enable_thinking = value;
        } else if (key == "reasoning_effort") {
            if (!it.value().is_string()) {
                throw std::invalid_argument(
                    "--chat-template-kwargs.reasoning_effort must be a string");
            }
            options.reasoning_effort_default =
                fallback_requested_reasoning_effort(it.value().get<std::string>());
        } else {
            throw std::invalid_argument("--chat-template-kwargs." + key + " is not supported");
        }
    }
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--host H] [--port N] [--api-key KEY] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] "
           "[--kv-resident-tokens N] [--kv-host-mib N] [--max-concurrency N] "
           "[--rope native|yarn] [--yarn-factor F] [--yarn-origin O] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--log-stats-interval-ms N] [--device N] [--tp 1|2|4] "
           "[--devices N,N,...] [--groups N] [--group-devices G0,G1;G2,G3] "
           "[--global-pending-requests N] [--http-threads N] "
           "[--affinity-slack-tokens N] [--fairness-aging-ms N] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
            "[--kv-dtype bf16|int8|iq4nl] "
            "[--spec none|mtp|dflash|dflash2 --draft-tokens N] [--draft-model PATH] "

           "[--default-max-tokens N] "
             "[--vision] [--cuda-graph|--no-cuda-graph] [--no-prefix-reuse] [--prefix-cache] "
               "[--host-cache-mib N] [--expert-cache-mib auto|N] [--expert-cache-profile PATH] [--expert-mode resident|layered] [--expert-residency device|host|disk] [--expert-host-mib N] [--expert-dma-share F|auto] [--expert-cpu-threads N] [--expert-prewarm 0|1|auto] [--prewarm-reserve-gib N] [--lm-head-draft] [--no-thinking] [--thinking-budget N] [--preserve-thinking] "
            "[--chat-template-kwargs JSON] [--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --default-max-tokens defaults to " +
           std::to_string(kDefaultMaxTokens) +
           " when omitted\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --model-id overrides the artifact identity.model_id reported by the server\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
            "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
            "       --spec dflash2 requires --draft-model PATH naming the standalone DFlash2\n"
            "       companion artifact; --draft-tokens is 1..7 (default 4); mtp/dflash keep\n"
            "       their own bounds\n"

           "       --vision enables media and loads the fixed Vision GPU allocations\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --kv-resident-tokens N decouples the device-resident KV budget from the\n"
           "       logical --kv-capacity ceiling (qwen3.8-flash-next only; 0 = logical extent).\n"
           "       --kv-host-mib N sizes the pinned KV host-tier slab in MiB.\n"
           "       0 covers every logical token page; a non-zero value is a lower-bound\n"
           "       check (N / qsa_layers must cover a layer's full logical slab) and is\n"
           "       rejected at construction when smaller, so it cannot shrink below the\n"
           "       logical pages. It requires --kv-resident-tokens. The active-request\n"
           "       host tier requires --spec none and prefix caching off; MTP/DFlash and\n"
           "       prefix host paging remain device-only.\n"
            "       --no-prefix-reuse disables compatible-prefix caching (enabled by default).\n"
            "       Prefix reuse supports --tp 2 with --spec mtp, including exact prompt hits.\n"
            "       Reuse resumes a retained frontier or complete turn/response checkpoint;\n"
            "       an arbitrary matching token prefix is not a reusable checkpoint.\n"
            "       --prefix-cache enables the hybrid content-addressed prefix cache, which reuses\n"
            "       KV blocks and state snapshots across requests sharing a prompt prefix, even when\n"
            "       earlier context was rewritten between turns. --host-cache-mib N adds a pinned\n"
            "       host-RAM tier (N MiB) so evicted blocks and snapshots survive device pressure;\n"
            "       0 keeps the cache device-only.\n"
            "       --expert-cache-mib sizes the per-rank expert residency cache of the\n"
            "       qwen3.8-flash-next package; auto takes the smaller of the routing-skew\n"
            "       coverage target and the memory left after the other allocations, and an\n"
            "       explicit value above that budget is rejected at load.\n"
            "       --expert-mode resident|layered selects the expert residency policy (default\n"
            "       resident). layered adds routing-driven slot swaps only without a static\n"
            "       profile; with --expert-cache-profile it is identical to resident.\n"
            "       --expert-residency device|host|disk selects where the Flash-Next expert code/scale\n"
            "       bytes come from (default device, the existing artifact-backed miss path); host\n"
            "       pre-reads a pinned host arena and disk names the artifact-backed path explicitly.\n"
            "       --expert-host-mib N sizes the pinned arena (default 4096); pairs outside it fall\n"
            "       back to the artifact. All three modes produce the same tokens.\n"
            "       --expert-dma-share F|auto sets the CPU share of a narrow call's missing experts\n"
            "       (default 0: copy every miss to the GPU; auto fits the share to the machine).\n"
            "       --expert-cpu-threads N bounds that host pool (0: automatic).\n"
            "       --thinking-budget caps model-origin thinking tokens; injected control tokens\n"
            "       consume the output budget but not this budget. Requires --spec none and a\n"
            "       non-grammar (no tool constraint) request; constrained requests ignore it.\n"
            "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
            "       --chat-template-kwargs sets default chat-template options as a JSON object, e.g.\n"
            "       '{\"preserve_thinking\": true, \"reasoning_effort\": \"low\"}'. Supported keys are\n"
            "       preserve_thinking (bool), enable_thinking (bool), and reasoning_effort\n"
            "       (none|minimal|low|medium|high|xhigh|max). It overrides --no-thinking and\n"
            "--preserve-thinking for the keys it names; requests may still override each field.\n"
            "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
            "       --tp selects the tensor-parallel degree (default 1); --tp 2 or --tp 4 splits "
            "the model across that many GPUs and requires --devices; it supports --spec mtp, "
            "--spec dflash at --tp 2, and --vision (the Vision tower runs sharded across the group).\n"
            "       --devices lists one device id per --tp rank, e.g. --devices 1 for --tp 1, or "
            "--devices 0,1 for --tp 2. When given together with --device they must agree on the "
            "primary device. Omitting --devices synthesizes contiguous ids starting at --device; "
            "in the multi-group path an explicit --device must equal the first resolved device.\n"
            "       --groups N serves N independent Engine instances. --group-devices assigns "
            "each group's ranks explicitly (e.g. '0,1;2,3') and infers --tp from the group "
            "width; otherwise --devices lists groups*N ranks in group order. --max-concurrency "
            "and --kv-capacity are per instance in the multi-group path. DFlash is single-group "
            "only.\n"
            "       --global-pending-requests bounds the shared admission queue across groups "
            "(default 16); --http-threads overrides the HTTP worker count; "
            "--affinity-slack-tokens and --fairness-aging-ms tune pool routing.\n"
           "       --rope selects the rotary regime (default native: the checkpoint\'s own RoPE and "
           "its registered 262144-position ceiling). --rope yarn applies YaRN frequency correction "
           "and raises the --max-context ceiling to --yarn-origin x --yarn-factor (at most "
           "1048576); --yarn-origin must equal the artifact\'s registered native capacity (262144) "
           "and defaults to it, --yarn-factor defaults to 4.0. YaRN works at either --tp width and "
           "is rejected with --vision or --spec dflash.\n"
            "       --cuda-graph captures one decode graph per rank, with the NCCL collectives "
            "recorded as nodes in each rank's graph; --no-cuda-graph runs the same forward pass "
            "eagerly. The two produce the same tokens. Eager is the default at --tp > 1 because on "
            "this V100 target the per-rank graph replays with GPU idle bubbles and is slower than "
            "eager; --tp 1 defaults to graphs.\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    bool kv_capacity_explicit        = false;
    bool device_explicit             = false;
    bool devices_explicit            = false;
    bool groups_explicit             = false;
    bool group_devices_explicit      = false;
    bool tp_explicit                 = false;
    bool max_concurrency_explicit    = false;
    std::vector<std::vector<int>> parsed_group_devices;
    bool preserve_thinking_explicit  = false;
    bool enable_thinking_explicit    = false;
    bool cuda_graph_explicit         = false;
    std::string chat_template_kwargs;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--rope") {
            options.rope_mode = parse_rope_mode(require_value("--rope"));
        } else if (arg == "--yarn-factor") {
            options.yarn_factor = parse_yarn_factor(require_value("--yarn-factor"));
        } else if (arg == "--yarn-origin") {
            options.yarn_origin = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--yarn-origin"), "yarn-origin"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--kv-resident-tokens") {
            options.kv_resident_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--kv-resident-tokens"), "kv-resident-tokens"));
        } else if (arg == "--kv-host-mib") {
            options.kv_host_mib = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-host-mib"), "kv-host-mib"));
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
            max_concurrency_explicit = true;
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device  = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
        } else if (arg == "--tp") {
            options.tp = parse_tp(require_value("--tp"));
            tp_explicit = true;
        } else if (arg == "--devices") {
            options.devices  = parse_devices(require_value("--devices"));
            devices_explicit = true;
        } else if (arg == "--groups") {
            options.groups = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--groups"), "groups"));
            groups_explicit = true;
        } else if (arg == "--group-devices") {
            parsed_group_devices = parse_group_devices(require_value("--group-devices"));
            group_devices_explicit = true;
        } else if (arg == "--global-pending-requests") {
            options.global_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--global-pending-requests"), "global-pending-requests"));
        } else if (arg == "--http-threads") {
            options.http_threads = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--http-threads"), "http-threads"));
        } else if (arg == "--affinity-slack-tokens") {
            options.affinity_slack_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--affinity-slack-tokens"), "affinity-slack-tokens"));
        } else if (arg == "--fairness-aging-ms") {
            options.fairness_aging_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--fairness-aging-ms"), "fairness-aging-ms"));
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--draft-model") {
            options.draft_model = require_value("--draft-model");
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--cuda-graph") {
            options.use_cuda_graph = true;
            cuda_graph_explicit    = true;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
            cuda_graph_explicit    = true;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--prefix-cache") {
            options.prefix_cache_enabled = true;
        } else if (arg == "--host-cache-mib") {
            options.host_cache_mib = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--host-cache-mib"), "host-cache-mib"));
        } else if (arg == "--expert-cache-mib") {
            const char* value = require_value("--expert-cache-mib");
            options.expert_cache_mib = std::string_view(value) == "auto"
                ? 0
                : static_cast<std::uint32_t>(parse_nonnegative_int(value, "expert-cache-mib"));
        } else if (arg == "--expert-cache-profile") {
            options.expert_cache_profile = require_value("--expert-cache-profile");
        } else if (arg == "--expert-mode") {
            const char* text = require_value("--expert-mode");
            if (std::string_view(text) == "resident") {
                options.expert_mode = ExpertMode::Resident;
            } else if (std::string_view(text) == "layered") {
                options.expert_mode = ExpertMode::Layered;
            } else {
                throw std::invalid_argument("--expert-mode must be resident or layered");
            }
        } else if (arg == "--expert-residency") {
            const char* text = require_value("--expert-residency");
            if (std::string_view(text) == "device") {
                options.expert_residency = ExpertResidency::Device;
            } else if (std::string_view(text) == "host") {
                options.expert_residency = ExpertResidency::Host;
            } else if (std::string_view(text) == "disk") {
                options.expert_residency = ExpertResidency::Disk;
            } else {
                throw std::invalid_argument("--expert-residency must be device, host or disk");
            }
        } else if (arg == "--expert-host-mib") {
            options.expert_host_mib = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--expert-host-mib"), "expert-host-mib"));
        } else if (arg == "--expert-dma-share") {
            options.expert_dma_share = parse_dma_share(require_value("--expert-dma-share"));
        } else if (arg == "--expert-cpu-threads") {
            options.expert_cpu_threads = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--expert-cpu-threads"), "expert-cpu-threads"));
        } else if (arg == "--expert-prewarm") {
            const std::string text = require_value("--expert-prewarm");
            if (text == "0" || text == "off") {
                options.expert_prewarm = ExpertPrewarm::Off;
            } else if (text == "1" || text == "on") {
                options.expert_prewarm = ExpertPrewarm::On;
            } else if (text == "auto") {
                options.expert_prewarm = ExpertPrewarm::Auto;
            } else {
                throw std::invalid_argument("--expert-prewarm must be 0, 1 or auto");
            }
        } else if (arg == "--prewarm-reserve-gib") {
            options.prewarm_reserve_gib = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prewarm-reserve-gib"), "prewarm-reserve-gib"));
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--thinking-budget") {
            const int budget =
                parse_nonnegative_int(require_value("--thinking-budget"), "thinking-budget");
            if (budget == 0) {
                throw std::invalid_argument("--thinking-budget must be positive");
            }
            options.thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--no-thinking") {
            options.enable_thinking      = false;
            enable_thinking_explicit     = true;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking    = true;
            preserve_thinking_explicit   = true;
        } else if (arg == "--chat-template-kwargs") {
            chat_template_kwargs = require_value("--chat-template-kwargs");
            if (chat_template_kwargs.empty()) {
                throw std::invalid_argument("--chat-template-kwargs must not be empty");
            }
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (!chat_template_kwargs.empty()) {
        apply_chat_template_kwargs(chat_template_kwargs, options, preserve_thinking_explicit,
                                   enable_thinking_explicit);
    }
    if (options.reasoning_effort_default && !options.enable_thinking) {
        throw std::invalid_argument(
            "--chat-template-kwargs reasoning_effort cannot be combined with disabled thinking "
            "(--no-thinking / enable_thinking=false)");
    }
    if (options.thinking_budget && !options.enable_thinking) {
        throw std::invalid_argument(
            "--thinking-budget cannot be combined with disabled thinking "
            "(--no-thinking / enable_thinking=false)");
    }
    if (options.thinking_budget && options.speculative.backend != SpeculativeBackend::None) {
        throw std::invalid_argument(
            "--thinking-budget requires --spec none; speculative backends do not implement "
            "forced thinking close");
    }
    if (options.groups == 0) { throw std::invalid_argument("--groups must be positive"); }
    if (group_devices_explicit) {
        if (!groups_explicit) { options.groups = parsed_group_devices.size(); }
        if (parsed_group_devices.size() != options.groups) {
            throw std::invalid_argument("--group-devices must list exactly --groups groups");
        }
        const std::size_t width = parsed_group_devices.front().size();
        if (!tp_explicit) {
            if (width != 1 && width != 2 && width != 4) {
                throw std::invalid_argument(
                    "--group-devices group width must be 1, 2, or 4 when --tp is omitted");
            }
            options.tp = static_cast<int>(width);
        }
        std::vector<int> flattened;
        for (const auto& group : parsed_group_devices) {
            if (group.size() != static_cast<std::size_t>(options.tp)) {
                throw std::invalid_argument(
                    "--group-devices groups must all have exactly --tp devices");
            }
            flattened.insert(flattened.end(), group.begin(), group.end());
        }
        if (devices_explicit && options.devices != flattened) {
            throw std::invalid_argument("--devices and --group-devices disagree");
        }
        options.devices       = std::move(flattened);
        options.group_devices = options.devices;
    } else if (options.groups > 1) {
        const std::size_t total =
            static_cast<std::size_t>(options.groups) * static_cast<std::size_t>(options.tp);
        if (devices_explicit) {
            if (options.devices.size() != total) {
                throw std::invalid_argument(
                    "--devices must list exactly --groups * --tp device ids");
            }
        } else {
            options.devices.resize(total);
            for (std::size_t index = 0; index < total; ++index) {
                options.devices[index] = options.device + static_cast<int>(index);
            }
        }
    } else if (devices_explicit) {
        if (options.devices.size() != static_cast<std::size_t>(options.tp)) {
            throw std::invalid_argument("--devices must list exactly --tp device ids");
        }
        if (device_explicit && options.devices.front() != options.device) {
            throw std::invalid_argument("--device and --devices disagree on the primary device");
        }
        options.device = options.devices.front();
    } else if (options.tp == 1) {
        options.devices = {options.device};
    }
    if (device_explicit && !options.devices.empty() &&
        (options.groups > 1 || group_devices_explicit) &&
        options.devices.front() != options.device) {
        throw std::invalid_argument(
            "--device and --devices/--group-devices disagree on the primary device");
    }
    {
        std::set<int> unique_devices(options.devices.begin(), options.devices.end());
        if (unique_devices.size() != options.devices.size()) {
            throw std::invalid_argument("--devices must not repeat a device id");
        }
    }
    if (!options.devices.empty()) { options.device = options.devices.front(); }
    if (options.groups > 1 && !max_concurrency_explicit) {
        options.max_concurrency = options.tp == 1 ? 1 : options.tp == 2 ? 4 : 8;
    }
    if (!kv_capacity_explicit) {
        if (options.groups > 1) {
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(align64(
                static_cast<std::uint64_t>(options.max_concurrency) * options.max_context));
        } else {
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
        }
    }
    if (!cuda_graph_explicit) { options.use_cuda_graph = options.tp <= 1; }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.kv_host_mib != 0 && options.kv_resident_tokens == 0) {
        throw std::invalid_argument(
            "--kv-host-mib requires --kv-resident-tokens");
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.global_pending_requests == 0) {
        throw std::invalid_argument("--global-pending-requests must be positive");
    }
    if (!options.group_devices.empty() &&
        options.group_devices.size() !=
            static_cast<std::size_t>(options.groups) * static_cast<std::size_t>(options.tp)) {
        throw std::invalid_argument("--group-devices must cover exactly --groups * --tp devices");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
        options.speculative.draft_tokens == 0) {
        options.speculative.draft_tokens = 4;
    }
    product::validate_speculative_cli_options(options.speculative);
    product::validate_speculative_draft_artifact(options.speculative, options.draft_model);
    if (options.speculative.backend == SpeculativeBackend::DFlash && options.enable_vision) {
        throw std::invalid_argument("--spec dflash cannot be combined with --vision");
    }
    if (options.groups > 1 && options.speculative.backend == SpeculativeBackend::DFlash) {
        throw std::invalid_argument("DFlash 多组暂不支持");
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

} // namespace ninfer::serve
