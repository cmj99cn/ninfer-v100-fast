#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "runtime/prefix_cache/shared_host_tier.h"
#include "serve/console_log.h"
#include "serve/tool_call_parser.h"
#include "serve/translate.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::condition_variable idle;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        {
            std::lock_guard lock(capacity->mutex);
            --capacity->active;
        }
        capacity->idle.notify_all();
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const ninfer::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Cancelled:
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception,
                                      const char* code = "invalid_media") {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(ninfer::product::media_acquire::Error(
            ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }

    remaining_bytes -= source_bytes.size();
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes = std::move(source_bytes);
    return media;
}

[[noreturn]] void throw_request_error(const ninfer::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public ninfer::OutputSink {
public:
    ServiceOutputSink(const StreamSink& sink, bool filter_tool_calls)
        : sink_(&sink), filter_tool_calls_(filter_tool_calls) {}

    void publish(ninfer::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            std::string visible =
                filter_tool_calls_ ? tool_filter_.feed(delta.text) : std::move(delta.text);
            publish_content(visible);
        }
    }

    std::size_t finish(ToolCallTerminal terminal) {
        if (filter_tool_calls_) { publish_content(tool_filter_.finish(terminal)); }
        return content_bytes_;
    }

private:
    void publish_content(const std::string& text) {
        if (text.empty() || !sink_->on_content) { return; }
        sink_->on_content(text);
        content_bytes_ += text.size();
    }

    const StreamSink* sink_ = nullptr;
    bool filter_tool_calls_ = false;
    ToolCallStreamFilter tool_filter_;
    std::size_t content_bytes_ = 0;
};

} // namespace

ninfer::EngineOptions GenerationService::make_engine_options(const std::vector<int>& devices,
                                                              int device) const {
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path            = options_.artifact_path;
    engine_options.device                   = devices.empty() ? device : devices.front();
    engine_options.tp                       = options_.tp;
    engine_options.devices                  = devices;
    engine_options.max_context              = options_.max_context;
    engine_options.rope_mode                = options_.rope_mode;
    engine_options.yarn_factor              = options_.yarn_factor;
    engine_options.yarn_origin              = options_.yarn_origin;
    engine_options.kv_capacity              = options_.kv_capacity;
    engine_options.max_concurrency          = options_.max_concurrency;
    engine_options.max_pending_requests     = options_.max_pending_requests;
    engine_options.pending_timeout_ms       = options_.pending_timeout_ms;
    engine_options.prefill_chunk            = options_.prefill_chunk;
    engine_options.kv_cache                 = options_.kv_cache;
    engine_options.enable_vision            = options_.enable_vision;
    engine_options.use_cuda_graph           = options_.use_cuda_graph;
    engine_options.speculative              = options_.speculative;
    engine_options.media_cache_bytes        = options_.media_cache_bytes;
    engine_options.media_live_bytes         = options_.media_live_bytes;
    engine_options.media_preprocess_threads = options_.media_preprocess_threads;
    engine_options.prefix_cache.enabled     = options_.prefix_cache_enabled;
    engine_options.prefix_cache.host_cache_mib = options_.host_cache_mib;
    engine_options.prefix_cache.disk_cache_path = options_.kv_disk_cache_path;
    engine_options.prefix_cache.disk_cache_mib = options_.kv_disk_cache_mib;
    engine_options.prefix_cache.disk_cache_interval_ms = options_.kv_disk_cache_interval_ms;
    return engine_options;
}

GenerationService::GenerationService(ServeOptions options, LoadProgress load_progress)
    : options_(std::move(options)) {
    if (options_.groups > 1) {
        const std::size_t tp = static_cast<std::size_t>(options_.tp);
        if (options_.devices.size() != static_cast<std::size_t>(options_.groups) * tp) {
            throw std::invalid_argument(
                "multi-group serving requires groups * tp resolved device ids");
        }
        ninfer::EnginePool::Options pool_options;
        pool_options.global_pending_requests = options_.global_pending_requests;
        pool_options.affinity_slack_tokens   = options_.affinity_slack_tokens;
        pool_options.fairness_aging = std::chrono::milliseconds(options_.fairness_aging_ms);
        for (std::uint32_t group = 0; group < options_.groups; ++group) {
            ninfer::EnginePool::GroupOptions group_options;
            const auto begin = options_.devices.begin() +
                               static_cast<std::ptrdiff_t>(group) *
                                   static_cast<std::ptrdiff_t>(tp);
            group_options.devices.assign(begin, begin + static_cast<std::ptrdiff_t>(tp));
            group_options.tp      = options_.tp;
            group_options.engine  = make_engine_options(group_options.devices, options_.device);
            group_options.engine.load_progress = load_progress;
            pool_options.groups.push_back(std::move(group_options));
        }
        pool_ = std::make_unique<ninfer::EnginePool>(std::move(pool_options));
        prompt_capabilities_ = pool_->engines().front()->prompt_capabilities();
        request_capacity_    = std::make_shared<RequestCapacity>(
            static_cast<std::size_t>(options_.groups) * options_.max_concurrency +
            options_.global_pending_requests);
        return;
    }
    ninfer::EngineOptions engine_options =
        make_engine_options(options_.devices, options_.device);
    engine_options.load_progress = std::move(load_progress);
    engine_              = std::make_unique<ninfer::Engine>(std::move(engine_options));
    prompt_capabilities_ = engine_->prompt_capabilities();
    request_capacity_    = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
}

GenerationService::~GenerationService() {
    if (pool_ == nullptr) { return; }
    // HTTP ingress is stopped before this destructor runs. Wait for every PreparedRequest to finish
    // destruction; `PreparedRequest::lifetime` is declared first so it is destroyed last, which
    // means each PoolHandle has already released its permit. Only then may the pool (and its
    // Engines) be destroyed.
    {
        std::unique_lock lock(request_capacity_->mutex);
        request_capacity_->idle.wait(lock,
                                     [this] { return request_capacity_->active == 0; });
    }
    assert(pool_->permits_held() == 0);
    assert(pool_->pending_count() == 0);
    // Persist the shared host tier before engines retire their manifests; retire_owner() drops
    // zero-ref manifests, so a save after pool_.reset() would only see an empty tier.
    if (const std::shared_ptr<SharedHostTier> tier = pool_->shared_host_tier()) {
        tier->stop_disk_thread();
        const SharedHostTier::DiskSaveResult saved = tier->save_disk_image();
        if (saved.written) {
            write_console_log(ConsoleLogLevel::Info,
                              "host cache image saved: " + std::to_string(saved.manifests) +
                                  " manifests, " + std::to_string(saved.pages) + " pages, " +
                                  std::to_string(saved.bytes >> 20U) + " MiB");
        } else if (!saved.error.empty() && saved.error != "no manifests to persist") {
            write_console_log(ConsoleLogLevel::Warning,
                              "host cache image not saved: " + saved.error);
        }
    }
    pool_.reset();
}

const ninfer::Engine& GenerationService::primary_engine() const {
    return pool_ != nullptr ? *pool_->engines().front() : *engine_;
}

ninfer::LoadSummary GenerationService::load_summary() const {
    return primary_engine().load_summary();
}

ninfer::MemorySummary GenerationService::memory_summary() const {
    return primary_engine().memory_summary();
}

ninfer::RuntimeStats GenerationService::runtime_stats() const {
    return pool_ != nullptr ? pool_->metrics().scheduler : engine_->runtime_stats();
}

ninfer::MetricsSnapshot GenerationService::metrics() const {
    return pool_ != nullptr ? pool_->metrics() : engine_->metrics();
}

ServiceHealth GenerationService::health() const {
    if (pool_ != nullptr) {
        const EnginePool::Health pool_health = pool_->health();
        return ServiceHealth{.failed = pool_health.failed,
                             .failed_instances = pool_health.failed_instances};
    }
    ServiceHealth out;
    out.failed = engine_->failed();
    if (out.failed) { out.failed_instances.push_back(0); }
    return out;
}

ninfer::MediaCacheSummary GenerationService::media_cache_summary() const {
    return primary_engine().media_cache_summary();
}

ninfer::ModelSamplingDefaults GenerationService::sampling_defaults() const {
    return primary_engine().sampling_defaults();
}

std::shared_ptr<RequestLifetime> GenerationService::acquire_request_lifetime() const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(ninfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        return std::make_shared<RequestLifetime>(
            request_capacity_, started,
            started + std::chrono::milliseconds(options_.pending_timeout_ms));
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    PreparedRequest prepared;
    ninfer::RequestOptions request_options = to_request_options(request, options_);
    prepared.include_usage                 = request.include_usage;
    prepared.tool_capable                  = request.uses_tools() || request.has_tool_history();
    prepared.tool_name_max_length          = request.tool_name_max_length;
    prepared.tool_argument_types           = build_tool_argument_type_contracts(request);
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    prepared.enable_thinking                   = semantics.enable_thinking;
    prepared.preserve_thinking                 = semantics.preserve_thinking;
    prepared.preserve_thinking_semantic_change = request.preserve_thinking_semantic_change;
    const bool request_has_media               = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    prepared.lifetime = acquire_request_lifetime();

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        ninfer::PreparedPrompt prompt =
            pool_ != nullptr ? pool_->prepare(std::move(input), control)
                             : engine_->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        if (pool_ != nullptr) {
            // The pool owns prefix placement and injects the reuse hint when it routes the request.
            request_options.execution.prefix_reuse_hint = {};
            prepared.pooled_generation = pool_->submit(
                std::move(prompt), std::move(request_options), prepared.lifetime->deadline);
            prepared.sampling = prepared.pooled_generation.resolved_sampling();
        } else {
            prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                                  prepared.lifetime->deadline);
            prepared.sampling   = prepared.generation.resolved_sampling();
        }
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedPromptSemantics semantics =
        resolve_prompt_semantics(request, options_, prompt_capabilities_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(primary_engine().count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) { throw_invalid_input(exception); }
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) {
        output_sink = std::make_unique<ServiceOutputSink>(*sink, prepared.tool_capable);
    }
    ninfer::OutputSink* public_sink = output_sink.get();
    ninfer::CancellationView cancellation;
    if (is_cancelled || (sink != nullptr && sink->is_cancelled)) {
        cancellation = ninfer::CancellationView([external = std::move(is_cancelled), sink]() {
            return (external && external()) ||
                   (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });
    }

    ninfer::GenerationResult result;
    try {
        result = pool_ != nullptr ? prepared.pooled_generation.wait(public_sink, cancellation)
                                  : prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) { throw_request_error(exception); }
    GenerationOutcome outcome;
    outcome.text              = std::move(result.content);
    outcome.reasoning         = std::move(result.reasoning);
    outcome.prompt_tokens     = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens  = static_cast<int>(result.reasoning_tokens);
    outcome.finish_reason     = result.finish_reason;

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds  = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds  = result.timings.decode_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.prefix_reuse_reason         = result.prefix_reuse_reason;
    outcome.metrics.prefix_divergence           = result.prefix_divergence;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);

    bool is_tool_call_response = false;
    bool truncated_tool_call   = false;
    if (prepared.tool_capable) {
        // An output/context-limit finish can cut the generation off inside a <tool_call>. That
        // dangling call is not a usable response and must not leak its raw syntax into content,
        // so it is dropped rather than flushed back as ordinary text.
        const bool truncated = outcome.finish_reason == ninfer::FinishReason::OutputLimit ||
                               outcome.finish_reason == ninfer::FinishReason::ContextCapacity;
        ParsedToolCallOutput parsed =
            parse_qwen_tool_call_output(outcome.text, prepared.tool_name_max_length,
                                        prepared.tool_argument_types, truncated);
        outcome.text          = std::move(parsed.content);
        is_tool_call_response = parsed.is_tool_call_response;
        truncated_tool_call   = parsed.unterminated_tool_call;
        if (is_tool_call_response) { outcome.tool_calls = std::move(parsed.tool_calls); }
    }
    if (output_sink) {
        const ToolCallTerminal terminal = (is_tool_call_response || truncated_tool_call)
                                              ? ToolCallTerminal::Drop
                                              : ToolCallTerminal::Flush;
        outcome.streamed_content_bytes  = output_sink->finish(terminal);
    }
    return outcome;
}

void GenerationService::warmup() {
    try {
        GenerationRequest request;
        ChatTurn turn;
        turn.role = ChatRole::User;
        ContentPart content;
        content.kind     = ContentKind::Text;
        content.text     = "hi";
        content.type_raw = "text";
        turn.content.push_back(std::move(content));
        request.messages.push_back(std::move(turn));
        request.max_tokens       = 4;
        request.max_tokens_set   = true;
        PreparedRequest prepared = prepare(request);
        run(prepared, nullptr);
    } catch (const std::exception& exception) {
        write_console_log(ConsoleLogLevel::Warning,
                          std::string("warmup failed (continuing): ") + exception.what());
    }
}

} // namespace ninfer::serve
