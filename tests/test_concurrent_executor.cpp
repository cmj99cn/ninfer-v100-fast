// The Engine worker loop's exception boundary.
//
// The executor runs every request on one worker thread. Historically ANY exception raised while a
// round was being turned into published text reached worker_loop's catch-all, which calls
// fail_all() and RETURNS: the worker exits, `failed_` latches, and the Engine answers "inference
// engine is unavailable" for the rest of the process. A byte-level vocabulary makes ill-formed
// UTF-8 in generated text an ordinary outcome, so that boundary had to be split by SCOPE:
//
//   * request scope -- detokenization, stop/channel policy and publication of ONE OutputSession:
//     that request fails (or, after the decoder fix, simply publishes U+FFFD), the lane is torn
//     down, and the Engine keeps serving;
//   * engine scope -- the shared execution unit (Program/CUDA): every request fails and the
//     worker stops, exactly as before.
//
// This test drives the real ConcurrentExecutor with a scripted in-process Program, so both halves
// are asserted end to end: submit -> worker thread -> published text / error -> next request.
// It needs a CUDA device (the worker binds itself to one) but no artifact and no model.

#include "runtime/engine/concurrent_executor.h"

#include "targets/qwen3_6/impl/frontend/test_access.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninfer::targets::qwen3_6;
namespace rt  = ninfer::runtime;

using ninfer::TokenId;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

// ---------------------------------------------------------------------------------------------
// Frontend fixture: a synthetic byte-level vocabulary. Every entry is one byte of the GPT-2
// byte-level alphabet, so a test can hand the decoder any byte sequence it likes, one token at a
// time -- which is exactly how a real checkpoint emits text. 6 = <eos>.
//
//   id 0  'x' 0x78      id 10 'ä' 0xE4     id 11 '¸' 0xB8     id 12 'Ń' 0xAD   ("中" = E4 B8 AD)
//   id 13 'À' 0xC0      id 14 'õ' 0xF5     (bytes that can never lead)
//   id 15 'à' 0xE0      id 16 'í' 0xED     id 17 'ð' 0xF0     id 18 'ô' 0xF4
//        (the four leads with a NARROWED second-byte range -- Unicode 15 table 3-7)
//   id 19 'Ģ' 0x80      id 20 'ı' 0x8F     id 21 'Ĳ' 0x90     id 22 'Ł' 0x9F
//   id 23 'ł' 0xA0      id 24 '¿' 0xBF     id 35 'ĺ' 0x98     (continuation bytes at the bounds)
//   id 25 'ñ' 0xF1      id 26 'á' 0xE1     id 27 'Â' 0xC2     (Unicode 15 table 3-8 vector)
//   id 28 'a' 0x61      id 29 'b' 0x62     id 33 'c' 0x63     id 34 'd' 0x64
// ---------------------------------------------------------------------------------------------

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

const std::string& chat_template_source() {
    static const std::string source = [] {
        std::string text = read_file(NINFER_SOURCE_DIR
                                     "/tests/fixtures/frontend/thinking_toggle_chat_template.jinja");
        if (!text.empty() && text.back() == '\n') { text.pop_back(); }
        return text;
    }();
    return source;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

q36::FrontendResources resources() {
    q36::FrontendResources result;
    result.chat_template_jinja  = chat_template_source();
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(3, "thought</thi"),
         added(4, "nk>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(30, "user\n"), added(31, "assistant\n"), added(32, "\n"),
         added(248045, "<|im_start|>", true), added(248046, "<|im_end|>", true),
         added(248053, "<|vision_start|>", true), added(248054, "<|vision_end|>", true),
         added(248056, "<|image_pad|>", true), added(248057, "<|video_pad|>", true),
         added(248068, "<think>"), added(248069, "</think>"),
         added(40, "<tool_call>\n<function=f>\n</function>\n</tool_call>")});
    result.tokenizer_json =
        nlohmann::json{{"model",
                        {{"type", "BPE"},
                         {"vocab",
                          {{"x", 0},   {"ä", 10},  {"¸", 11},  {"Ń", 12},  {"À", 13}, {"õ", 14},
                           {"à", 15},  {"í", 16},  {"ð", 17},  {"ô", 18},  {"Ģ", 19}, {"ı", 20},
                           {"Ĳ", 21},  {"Ł", 22},  {"ł", 23},  {"¿", 24},  {"ñ", 25}, {"á", 26},
                           {"Â", 27},  {"a", 28},  {"b", 29},  {"c", 33},  {"d", 34}, {"ĺ", 35}}},
                         {"merges", nlohmann::json::array()}}},
                       {"added_tokens", tokens}}
            .dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{{"add_bos_token", false},
                                                  {"add_prefix_space", false},
                                                  {"pad_token", "<|endoftext|>"},
                                                  {"chat_template", result.chat_template_jinja},
                                                  {"added_tokens_decoder", std::move(decoder)}}
                                       .dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

// ---------------------------------------------------------------------------------------------
// Scripted Program. It performs no device work: every request pops one token script, prefill
// licenses its first token and each decode round licenses the next one.
// ---------------------------------------------------------------------------------------------

struct ScriptedPlan {
    rt::RequestPlanSummary value;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return value; }
};

struct GenerationScript {
    std::vector<TokenId> tokens;
    // When set, decode_batch throws instead of licensing the token at this index. This is the
    // engine-scope leg: a Program/CUDA failure, not an output-session failure.
    int throw_at_decode_index = -1;
};

class ScriptedProgram {
public:
    explicit ScriptedProgram(std::uint32_t max_concurrency) : max_concurrency_(max_concurrency) {}

    void push_script(GenerationScript script) { queued_.push_back(std::move(script)); }

    [[nodiscard]] rt::AdmissionResources admission_capacity() const noexcept {
        return rt::AdmissionResources{
            .active_lanes = max_concurrency_, .main_kv_pages = max_concurrency_, .backend_kv_pages = 0};
    }

    // The executor seeds and refreshes its published /metrics snapshot from the Program at
    // construction and at every scheduling boundary; the scripted fake carries no resource gauges.
    [[nodiscard]] ninfer::MetricsSnapshot metrics() const noexcept { return {}; }

    // The executor exposes the remaining Program telemetry through the Engine; the scripted fake
    // models no mixed-owner merging and runs no peer egress checking.
    [[nodiscard]] bool mixed_owner_eligible(std::uint32_t) const noexcept { return false; }
    void enable_peer_egress_check(bool) noexcept {}
    [[nodiscard]] std::uint64_t peer_egress_check_rounds() const noexcept { return 0; }
    [[nodiscard]] std::uint64_t peer_egress_check_mismatches() const noexcept { return 0; }

    // The budget comes from the request's own options, never from the script queue: with several
    // requests in flight the executor plans one while another is still holding the queue head.
    [[nodiscard]] ScriptedPlan plan_request_base(const q36::PreparedPrompt& prompt,
                                                 const rt::ResolvedExecutionOptions& execution) const {
        const std::uint32_t output_tokens = execution.requested_output_tokens;
        if (output_tokens == 0) { throw std::logic_error("scripted request has no output budget"); }
        return ScriptedPlan{rt::RequestPlanSummary{
            .prompt_tokens           = prompt.summary().prompt_tokens,
            .reusable_prompt_tokens  = 0,
            .requested_output_tokens = output_tokens,
            .effective_output_tokens = output_tokens,
            .effective_limit_reason  = ninfer::FinishReason::OutputLimit,
            .transient_bytes         = 0,
            .transient_alignment     = 1,
            .admission = rt::AdmissionResources{.active_lanes = 1, .main_kv_pages = 1},
            .service_work_quanta = output_tokens,
        }};
    }

    [[nodiscard]] ScriptedPlan plan_request_for_lane(std::uint32_t, const q36::PreparedPrompt&,
                                                     const ScriptedPlan& base) const {
        return base;
    }

    // Reproduces a pool whose remaining room is held by PREFIX-CACHE residency that no active plan
    // reservation covers: a borrowed prefix page kept pinned by a running sequence, or an in-flight
    // write-through pin. While armed, every empty lane is unreservable, so the scheduler correctly
    // sees the queue head as blocked even though `head + active plans <= capacity` on its own.
    void set_admission_blocked(bool blocked) noexcept {
        admission_blocked_.store(blocked, std::memory_order_relaxed);
    }
    // Non-reclaimable cache residency that the protected-admission arithmetic must account for.
    // Zero until a test arms it; the real Program derives it from the pool and prefix index.
    void set_admission_cache_residue(std::uint32_t main_pages) noexcept {
        residue_main_.store(main_pages, std::memory_order_relaxed);
    }
    [[nodiscard]] rt::AdmissionResources admission_cache_residue() const noexcept {
        return rt::AdmissionResources{
            .active_lanes = 0, .main_kv_pages = residue_main_.load(std::memory_order_relaxed)};
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const ScriptedPlan&) const noexcept {
        if (admission_blocked_.load(std::memory_order_relaxed)) { return false; }
        return lane < max_concurrency_ && lanes_[lane].lifecycle == Lifecycle::Empty;
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const ScriptedPlan& plan) const noexcept {
        return can_admit_lane(lane, plan);
    }

    rt::PrefillStepResult start_prefill_lane(std::uint32_t lane, q36::PreparedPrompt&& prompt,
                                             ScriptedPlan&& plan, rt::TransientRegion) {
        if (queued_.empty()) { throw std::logic_error("scripted program has no remaining script"); }
        Lane& state     = lanes_[lane];
        state.script    = std::move(queued_.front());
        queued_.pop_front();
        state.lifecycle = Lifecycle::Active;
        state.emitted   = 0;
        state.token     = license(lane);
        return rt::PrefillStepResult{
            .summary = rt::BeginSummary{.prompt_tokens = plan.summary().prompt_tokens,
                                        .reused_prompt_tokens = 0,
                                        .prefix_reuse_path = ninfer::PrefixReusePath::FullReset},
            .round   = rt::GeneratedRound{.tokens = std::span<const TokenId>(&state.token, 1)},
            .processed_prompt_tokens = prompt.summary().prompt_tokens,
            .complete                = true,
        };
    }

    rt::PrefillStepResult advance_prefill_lane(std::uint32_t) {
        throw std::logic_error("scripted prefill always completes in one step");
    }

    void resolve_prefill_lane(std::uint32_t lane, bool finished) {
        if (lanes_[lane].lifecycle != Lifecycle::Active) {
            throw std::logic_error("prefill resolution no longer matches Program state");
        }
        if (finished) { clear(lane); }
    }

    bool supports_mixed_unit() const noexcept { return false; }
    rt::MixedBatchResult decode_mixed_batch(std::span<const std::uint32_t>,
                                            std::span<const rt::RoundBudget>, std::uint32_t,
                                            std::span<const rt::GrammarMask> = {}) {
        throw std::logic_error("scripted program has no mixed unit");
    }

    rt::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                           std::span<const rt::RoundBudget>) {
        batch_.clear();
        for (const std::uint32_t lane : lanes) {
            Lane& state = lanes_[lane];
            if (state.lifecycle != Lifecycle::Active) {
                throw std::logic_error("decode batch membership no longer matches Program state");
            }
            if (state.script.throw_at_decode_index >= 0 &&
                state.emitted == static_cast<std::size_t>(state.script.throw_at_decode_index)) {
                throw std::runtime_error("scripted device failure in decode_batch");
            }
            batch_.push_back(license(lane));
            // The round is now OWED a resolution for every one of its rows.
            state.lifecycle = Lifecycle::Pending;
        }
        maximum_batch_rows_ = std::max(maximum_batch_rows_, lanes.size());
        return rt::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(batch_.data(), batch_.size()),
            .row_counts = {},
            .row_stride = 1,
        };
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        if (accepted.size() != lanes.size() || terminal.size() != lanes.size() ||
            cancelled.size() != lanes.size()) {
            throw std::logic_error("pending batch resolution has inconsistent membership");
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // THE precondition the real Program enforces (ProgramImplCore::resolve_pending_batch:
            // "ordinary pending batch no longer matches Program state"). It is what forces the
            // executor to resolve the WHOLE round before tearing any lane down: aborting a failed
            // row first would leave that lane empty here and fail the round for every request in
            // it. Without this check the fake would happily accept the wrong ordering.
            if (lanes_[lanes[row]].lifecycle != Lifecycle::Pending) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // Mirrors the real Program: a cancelled row clears the lane outright; an ordinary row
            // returns to Active unless it finished.
            lanes_[lanes[row]].lifecycle = Lifecycle::Active;
            if (cancelled[row] != 0 || terminal[row] != 0) { clear(lanes[row]); }
        }
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency_) { clear(lane); }
    }

    [[nodiscard]] bool has_retained_lane(std::uint32_t) const noexcept { return false; }
    void evict_retained_lane(std::uint32_t) noexcept {}
    [[nodiscard]] ninfer::GenerationTimings generation_timings_lane(std::uint32_t) const noexcept {
        return {};
    }
    [[nodiscard]] ninfer::SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept {
        return {};
    }
    [[nodiscard]] ninfer::MemorySummary memory_summary() const noexcept { return {}; }
    void reset_memory_peaks() noexcept {}
    [[nodiscard]] std::span<const std::uint16_t> last_round_logits_bf16() const noexcept {
        return {};
    }
    void enable_logits_capture(bool) noexcept {}

    // True once every lane is idle again -- the invariant a request-scope failure must preserve.
    [[nodiscard]] bool all_lanes_idle() const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (lanes_[lane].lifecycle != Lifecycle::Empty) { return false; }
        }
        return true;
    }

    // Widest decode round this Program actually saw. A multi-row isolation test that never
    // produced a multi-row round would be asserting nothing.
    [[nodiscard]] std::size_t maximum_batch_rows() const noexcept { return maximum_batch_rows_; }

private:
    enum class Lifecycle : std::uint8_t {
        Empty,   // no request
        Active,  // owns a sequence, no round outstanding
        Pending, // a decode round licensed tokens and owes this lane a resolution
    };

    struct Lane {
        GenerationScript script;
        std::size_t emitted = 0;
        TokenId token       = 0;
        Lifecycle lifecycle = Lifecycle::Empty;
    };

    TokenId license(std::uint32_t lane) {
        Lane& state = lanes_[lane];
        if (state.emitted >= state.script.tokens.size()) {
            throw std::logic_error("scripted lane licensed more tokens than its script holds");
        }
        state.token = state.script.tokens[state.emitted++];
        return state.token;
    }

    void clear(std::uint32_t lane) noexcept {
        lanes_[lane].lifecycle = Lifecycle::Empty;
        lanes_[lane].emitted   = 0;
    }

    const std::uint32_t max_concurrency_;
    std::array<Lane, ninfer::kMaximumConcurrency> lanes_{};
    std::deque<GenerationScript> queued_;
    std::vector<TokenId> batch_;
    std::size_t maximum_batch_rows_ = 0;
    std::atomic<bool> admission_blocked_{false};
    std::atomic<std::uint32_t> residue_main_{0};
};

struct ScriptedPackage {
    using Program         = ScriptedProgram;
    using RequestBasePlan = ScriptedPlan;
    using RequestPlan     = ScriptedPlan;
    using PreparedPrompt  = q36::PreparedPrompt;
    using OutputSession   = q36::OutputSession;
};

struct ScriptedRequestMemory {
    void activate(std::size_t, std::size_t) {}
    void deactivate() noexcept {}
    [[nodiscard]] rt::TransientRegion region() const noexcept { return {}; }
    [[nodiscard]] ninfer::ArenaMemorySummary summary() const noexcept { return {}; }
    void reset_peak() noexcept {}
};

struct ScriptedLoaded {
    q36::Frontend frontend;
};

struct ScriptedInstance {
    using Package = ScriptedPackage;

    std::shared_ptr<ScriptedLoaded> loaded;
    std::unique_ptr<ScriptedProgram> program;
    ScriptedRequestMemory request_memory;
    rt::KvCapacityResolution kv_capacity_resolution;
};

using Executor = rt::ConcurrentExecutor<ScriptedInstance>;

// ---------------------------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------------------------

struct Outcome {
    bool ok = false;
    std::string content;
    std::string error;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::None;
};

rt::ResolvedRequestOptions request_options(std::uint32_t output_tokens) {
    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = output_tokens;
    return options;
}

Executor::Submission submit_request(Executor& executor, const q36::Frontend& frontend,
                                    std::uint32_t output_tokens) {
    q36::PreparedPrompt prompt          = frontend.prepare_tokens({0});
    const ninfer::PromptSummary summary = prompt.summary();
    return executor.submit(std::move(prompt), summary, 0.0, request_options(output_tokens));
}

Outcome await(Executor::Submission submission) {
    Outcome outcome;
    try {
        const ninfer::GenerationResult result =
            submission.wait(nullptr, ninfer::CancellationView{});
        outcome.ok            = true;
        outcome.content       = result.content;
        outcome.finish_reason = result.finish_reason;
    } catch (const std::exception& error) { outcome.error = error.what(); }
    return outcome;
}

Outcome run_request(Executor& executor, const q36::Frontend& frontend,
                    std::uint32_t output_tokens) {
    try {
        return await(submit_request(executor, frontend, output_tokens));
    } catch (const std::exception& error) {
        Outcome outcome;
        outcome.error = error.what();
        return outcome;
    }
}

ninfer::EngineOptions executor_options(std::uint32_t max_concurrency = 1) {
    ninfer::EngineOptions options;
    options.max_concurrency      = max_concurrency;
    options.max_pending_requests = 4;
    options.pending_timeout_ms   = 30'000;
    return options;
}

constexpr std::string_view kReplacement = "\xef\xbf\xbd";

std::string replaced(int count) {
    std::string text;
    for (int index = 0; index < count; ++index) { text.append(kReplacement); }
    return text;
}

// ---------------------------------------------------------------------------------------------
// Decoder conformance, fed through the family OutputSession exactly as the Engine feeds it: one
// generated token at a time. The sibling cases in tests/targets/qwen3_6/test_frontend.cpp cannot
// execute in every environment (that binary also reads an upstream author's local HF checkpoint
// path), and these are the cases that guard the deleted code-point range check, so they live here
// too -- in a binary that runs.
// ---------------------------------------------------------------------------------------------

void test_decoder_conformance(const q36::Frontend& frontend) {
    struct Case {
        std::string_view name;
        std::vector<TokenId> tokens;
        std::string text;
    };
    // Byte tokens: 'x'=0 0x78, 10=0xE4, 11=0xB8, 12=0xAD, 13=0xC0, 14=0xF5, 15=0xE0, 16=0xED,
    // 17=0xF0, 18=0xF4, 19=0x80, 20=0x8F, 21=0x90, 22=0x9F, 23=0xA0, 24=0xBF, 25=0xF1, 26=0xE1,
    // 27=0xC2, 28='a', 29='b', 33='c', 34='d', 35=0x98.
    const std::vector<Case> cases{
        // --- well-formed, including every narrowed bound at its extreme -------------------------
        {"split code point across tokens", {10, 11, 12}, "\xe4\xb8\xad"},               // U+4E2D
        {"lowest three-byte (E0 A0 80)", {15, 23, 19}, "\xe0\xa0\x80"},                 // U+0800
        {"last before surrogates (ED 9F BF)", {16, 22, 24}, "\xed\x9f\xbf"},            // U+D7FF
        {"lowest four-byte (F0 90 80 80)", {17, 21, 19, 19}, "\xf0\x90\x80\x80"},      // U+10000
        {"highest code point (F4 8F BF BF)", {18, 20, 24, 24}, "\xf4\x8f\xbf\xbf"},    // U+10FFFF
        {"astral code point (F0 9F 98 80)", {17, 22, 35, 19}, "\xf0\x9f\x98\x80"},     // U+1F600

        // --- bytes that can never lead ---------------------------------------------------------
        {"lone continuation byte", {11}, replaced(1)},
        {"invalid lead 0xC0", {13}, replaced(1)},
        {"invalid lead 0xF5", {14}, replaced(1)},

        // --- the narrowed second-byte bounds: what the deleted range check used to catch --------
        // E0 80 80 is an overlong U+0000; the E0 lower bound (A0) rejects it at the second byte,
        // so the maximal subpart is <E0> alone and each 80 then fails on its own.
        {"overlong three-byte (E0 80 80)", {15, 19, 19}, replaced(3)},
        // ED A0 80 is the surrogate U+D800; the ED upper bound (9F) rejects it.
        {"surrogate (ED A0 80)", {16, 23, 19}, replaced(3)},
        // F0 80 is an overlong four-byte; the F0 lower bound (90) rejects it.
        {"overlong four-byte (F0 80)", {17, 19}, replaced(2)},
        // F4 90 would be U+110000; the F4 upper bound (8F) rejects it.
        {"above U+10FFFF (F4 90)", {18, 21}, replaced(2)},

        // --- truncation and resynchronization --------------------------------------------------
        {"truncated sequence then ASCII", {10, 0}, replaced(1) + "x"},
        {"truncated sequence then invalid lead", {10, 11, 13}, replaced(2)},
        {"replacement then split code point", {11, 10, 11, 12}, replaced(1) + "\xe4\xb8\xad"},

        // --- Unicode 15 table 3-8, the canonical U+FFFD substitution vector ---------------------
        // 61 F1 80 80 E1 80 C2 62 80 63 80 BF 64
        //   -> "a" FFFD FFFD FFFD "b" FFFD "c" FFFD FFFD "d"
        {"Unicode table 3-8 vector",
         {28, 25, 19, 19, 26, 19, 27, 29, 19, 33, 19, 24, 34},
         "a" + replaced(3) + "b" + replaced(1) + "c" + replaced(2) + "d"},
    };

    for (const Case& item : cases) {
        auto prompt             = frontend.prepare_tokens({0});
        auto session            = frontend.make_output_session(prompt, {});
        std::uint32_t remaining = static_cast<std::uint32_t>(item.tokens.size()) + 1;
        std::string published;
        bool threw = false;
        try {
            for (const TokenId token : item.tokens) {
                const auto decision = session.preview(std::array<TokenId, 1>{token}, remaining,
                                                      ninfer::FinishReason::OutputLimit);
                remaining -= decision.accepted_tokens;
                for (const ninfer::OutputDelta& delta : session.commit_preview()) {
                    if (delta.channel == ninfer::OutputChannel::Content) { published += delta.text; }
                }
            }
        } catch (...) { threw = true; }
        expect(!threw, "generated-token detokenization threw instead of replacing");
        if (published != item.text) {
            ++failures;
            std::cerr << "FAIL: decoder case '" << item.name << "' published " << published.size()
                      << " bytes, expected " << item.text.size() << '\n';
        }
    }

    // A budget that ends on a still-completable prefix terminalizes to exactly one U+FFFD.
    auto prompt  = frontend.prepare_tokens({0});
    auto session = frontend.make_output_session(prompt, {});
    const auto held =
        session.preview(std::array<TokenId, 1>{10}, 1, ninfer::FinishReason::OutputLimit);
    expect(held.finish_reason == ninfer::FinishReason::OutputLimit,
           "held UTF-8 prefix did not end at the token budget");
    std::string tail;
    for (const ninfer::OutputDelta& delta : session.commit_preview()) {
        if (delta.channel == ninfer::OutputChannel::Content) { tail += delta.text; }
    }
    expect(tail == replaced(1), "truncated tail did not terminalize to one replacement character");
}

// A request whose generated tokens are ill-formed UTF-8 completes with replacement characters,
// and the Engine is still serviceable afterwards. Before the boundary was split by scope, the
// first such request killed the worker thread and every later request answered "inference engine
// is unavailable".
void test_invalid_utf8_request_completes(const q36::Frontend& frontend,
                                         const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    // 11 = a lone 0xB8 continuation byte (prefill's own token), then a code point split across
    // three decode tokens, then a second lone continuation byte.
    instance.program->push_script(GenerationScript{.tokens = {11, 10, 11, 12, 11}});
    instance.program->push_script(GenerationScript{.tokens = {0}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(), device);

    const Outcome first = run_request(executor, frontend, 5);
    expect(first.ok, "ill-formed UTF-8 request did not complete");
    expect(first.content == std::string(kReplacement) + "\xe4\xb8\xad" + std::string(kReplacement),
           "ill-formed UTF-8 request published the wrong text");
    expect(first.finish_reason == ninfer::FinishReason::OutputLimit,
           "ill-formed UTF-8 request did not finish at its token budget");

    const Outcome second = run_request(executor, frontend, 1);
    expect(second.ok && second.content == "x",
           "the Engine did not serve the next request after ill-formed UTF-8");
    expect(program.all_lanes_idle(), "a lane was left active after the requests completed");
}

// A genuine request-scope failure -- here an out-of-vocabulary generated token, which the output
// session rejects -- must fail exactly that request, on both the prefill and the decode path,
// and leave the Engine serving.
void test_request_scope_failure_is_isolated(const q36::Frontend& frontend,
                                            const ninfer::DeviceContext& device,
                                            bool fail_on_prefill) {
    constexpr TokenId out_of_vocabulary = 900'000;
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    if (fail_on_prefill) {
        instance.program->push_script(GenerationScript{.tokens = {out_of_vocabulary}});
    } else {
        instance.program->push_script(GenerationScript{.tokens = {0, out_of_vocabulary}});
    }
    instance.program->push_script(GenerationScript{.tokens = {0}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(), device);

    const Outcome failed = run_request(executor, frontend, fail_on_prefill ? 1U : 2U);
    expect(!failed.ok, "an out-of-vocabulary generated token did not fail its request");
    expect(failed.error.find("outside the checkpoint vocabulary") != std::string::npos,
           "the failing request did not receive its own error");
    expect(program.all_lanes_idle(), "a request-scope failure left its lane active");

    const Outcome next = run_request(executor, frontend, 1);
    expect(next.ok && next.content == "x",
           "the Engine stopped serving after a request-scope failure");
}

// Multi-row isolation -- the reason row_errors exists. Two requests share decode rounds; one of
// them raises a request-scope failure mid-round. The OTHER row of that same batch must be
// unaffected: its text stays complete and exact, and it finishes normally.
void test_multi_row_isolation(const q36::Frontend& frontend,
                              const ninfer::DeviceContext& device) {
    constexpr TokenId out_of_vocabulary = 900'000;
    constexpr int kCodePoints           = 8;
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(2),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    // Healthy neighbour: "中" (E4 B8 AD) eight times, three byte tokens each.
    std::vector<TokenId> healthy;
    std::string expected;
    for (int index = 0; index < kCodePoints; ++index) {
        healthy.insert(healthy.end(), {10, 11, 12});
        expected += "\xe4\xb8\xad";
    }
    instance.program->push_script(GenerationScript{.tokens = healthy});
    // Neighbour that fails inside a shared decode round: two good tokens, then a token the output
    // session rejects.
    instance.program->push_script(GenerationScript{.tokens = {0, 0, out_of_vocabulary}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(2), device);

    Outcome healthy_outcome;
    Outcome failing_outcome;
    try {
        auto healthy_submission = submit_request(executor, frontend,
                                                 static_cast<std::uint32_t>(healthy.size()));
        auto failing_submission = submit_request(executor, frontend, 3);
        healthy_outcome         = await(std::move(healthy_submission));
        failing_outcome         = await(std::move(failing_submission));
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: multi-row submission threw: " << error.what() << '\n';
        return;
    }

    expect(program.maximum_batch_rows() >= 2,
           "no decode round ever carried two rows -- multi-row isolation was not exercised");
    expect(!failing_outcome.ok, "the failing neighbour did not fail");
    expect(failing_outcome.error.find("outside the checkpoint vocabulary") != std::string::npos,
           "the failing neighbour did not receive its own error");
    expect(healthy_outcome.ok, "a neighbour's request-scope failure also failed the healthy row");
    expect(healthy_outcome.content == expected,
           "the healthy row's text was disturbed by its neighbour's failure");
    expect(healthy_outcome.finish_reason == ninfer::FinishReason::OutputLimit,
           "the healthy row did not finish at its own token budget");
    expect(program.all_lanes_idle(), "a lane was left active after a multi-row failure");
}

// The other half of the contract: a failure of the shared execution unit still fails every
// request and takes the Engine out of service. Narrowing the boundary must not weaken this.
void test_engine_scope_failure_still_fails_all(const q36::Frontend& frontend,
                                               const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    instance.program->push_script(
        GenerationScript{.tokens = {0, 0}, .throw_at_decode_index = 1});
    instance.program->push_script(GenerationScript{.tokens = {0}});
    Executor executor(instance, executor_options(), device);

    const Outcome failed = run_request(executor, frontend, 2);
    expect(!failed.ok, "a device failure did not fail the in-flight request");
    expect(failed.error.find("scripted device failure") != std::string::npos,
           "the in-flight request did not receive the device failure");

    const Outcome next = run_request(executor, frontend, 1);
    expect(!next.ok, "the Engine kept serving after a device failure");
    expect(next.error.find("unavailable") != std::string::npos,
           "a request after a device failure was not refused as unavailable");
}

// A pool whose remaining room is held by prefix-cache residency that no active plan reservation
// covers blocks admission while `head + active plans` still fits on its own. The protected-head
// precondition asserted on the plan sum alone and threw "protected head is not blocked by frozen
// incumbents"; the worker loop treated that as an engine-scope failure and stopped serving
// (every later request answered "inference engine is unavailable"). The fix folds the
// non-reclaimable cache residency into the protection arithmetic, so the same state is an
// ordinary blocked head: the incumbent keeps running, the head waits, and it proceeds once the
// cache releases.
void test_protected_head_blocked_by_cache_residency(const q36::Frontend& frontend,
                                                    const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(2),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(2), device);

    // A stays active for the whole test: its script far outruns the rounds it will actually run.
    program.push_script(GenerationScript{.tokens = std::vector<TokenId>(200000, 0)});
    program.push_script(GenerationScript{.tokens = {0}}); // B completes as soon as it admits.

    auto a = submit_request(executor, frontend, 200000);
    for (int spin = 0; spin < 5000 && executor.runtime_stats().running_requests == 0; ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    expect(executor.runtime_stats().running_requests >= 1, "the incumbent was never admitted");

    // The pool now holds cache residency the incumbent's plan does not cover: `head + active plans`
    // fits the pool, but the head is genuinely blocked.
    program.set_admission_cache_residue(1);
    program.set_admission_blocked(true);
    auto b = submit_request(executor, frontend, 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    expect(executor.runtime_stats().running_requests >= 1,
           "a cache-blocked protected head killed the running request (engine-scope failure)");

    // Release the cache residency: the blocked head must proceed and complete normally.
    program.set_admission_blocked(false);
    const Outcome b_outcome = await(std::move(b));
    expect(b_outcome.ok, "the blocked head did not proceed after the cache released");
    expect(b_outcome.error.find("protected head") == std::string::npos,
           "the blocked head was failed by the protected-admission precondition");

    (void)a; // A is cancelled when its handle is destroyed; the Engine must still be alive.
}

// Task 5: grammar token masks must reach Program::decode_batch before sampling, temporary
// grammar lookahead must not mutate grammar state, and output accepts only accepted_prefix.
// The fake Program deliberately samples a disallowed token when no mask reaches it; a correct
// executor must supply the allowed mask before sampling so the sampled token is from the mask.
constexpr ninfer::TokenId kGrammarAllowed = 1;
constexpr ninfer::TokenId kGrammarDisallowed = 2;
constexpr ninfer::TokenId kControlFirst = 7;
constexpr ninfer::TokenId kControlSecond = 8;
constexpr std::size_t kGrammarMaskWords = 1;

class GrammarOutputSession {
public:
    GrammarOutputSession() = default;
    GrammarOutputSession(GrammarOutputSession&&) noexcept = default;
    GrammarOutputSession& operator=(GrammarOutputSession&&) noexcept = default;
    GrammarOutputSession(const GrammarOutputSession&) = delete;
    GrammarOutputSession& operator=(const GrammarOutputSession&) = delete;

    [[nodiscard]] rt::OutputDecision preview(std::span<const ninfer::TokenId> tokens,
                                             std::uint32_t remaining, ninfer::FinishReason) {
        ++preview_calls;
        last_accepted_prefix = static_cast<std::uint32_t>(tokens.size());
        previewed_total += tokens.size();
        const bool limited = previewed_total >= output_limit_after ||
                             tokens.size() == remaining;
        if (thinking_budget != 0 && !thinking_applied && !control_pending && !limited) {
            model_thinking_tokens += static_cast<std::uint32_t>(tokens.size());
            if (model_thinking_tokens > thinking_budget) {
                throw std::logic_error("fake thinking output exceeded its budget");
            }
            if (model_thinking_tokens == thinking_budget) {
                control_pending = true;
                return rt::OutputDecision{
                    .accepted_tokens = static_cast<std::uint32_t>(tokens.size()),
                    .finish_reason = ninfer::FinishReason::None,
                    .continuation = rt::ContinuationAction::ApplyTargetControl};
            }
        }
        return rt::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size()),
                                  .finish_reason = limited ? ninfer::FinishReason::OutputLimit
                                                           : ninfer::FinishReason::None};
    }
    [[nodiscard]] rt::OutputDecision
    preview_control(std::span<const ninfer::TokenId> tokens, std::uint32_t remaining) {
        if (!control_pending || tokens.size() != control_tokens.size() ||
            !std::equal(tokens.begin(), tokens.end(), control_tokens.begin()) ||
            tokens.size() > remaining) {
            throw std::invalid_argument("fake control preview received an invalid span");
        }
        control_pending = false;
        thinking_applied = true;
        injected_control_tokens += static_cast<std::uint32_t>(tokens.size());
        ++control_previews;
        return rt::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
    }
    [[nodiscard]] std::span<const ninfer::TokenId> pending_control_tokens() const noexcept {
        return control_pending ? std::span<const ninfer::TokenId>(control_tokens) : std::span<const ninfer::TokenId>{};
    }
    [[nodiscard]] rt::OutputDecision preview_terminal(ninfer::FinishReason reason) {
        return rt::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
    }
    [[nodiscard]] std::vector<ninfer::OutputEvent> commit_preview() {
        ++output_commits;
        return {};
    }
    void discard_preview() noexcept { ++output_discards; }
    [[nodiscard]] std::vector<ninfer::GeneratedToolCall> take_tool_calls() noexcept { return {}; }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return model_thinking_tokens; }
    [[nodiscard]] std::optional<std::string> output_error() const noexcept { return std::nullopt; }

    [[nodiscard]] bool constrained() const noexcept { return true; }
    [[nodiscard]] std::size_t grammar_mask_words() const noexcept { return kGrammarMaskWords; }
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const ninfer::TokenId> drafts,
                                              std::span<std::uint32_t> words) const {
        (void)drafts;
        std::fill(words.begin(), words.end(), 0U);
        if (words.size() >= kGrammarMaskWords) { words[0] = (1U << kGrammarAllowed); }
        return 0;
    }

    int preview_calls = 0;
    std::uint32_t last_accepted_prefix = 0;
    std::size_t previewed_total = 0;
    std::size_t output_limit_after = 2;
    int output_commits = 0;
    int output_discards = 0;
    std::uint32_t thinking_budget = 0;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_control_tokens = 0;
    bool thinking_applied = false;
    bool control_pending = false;
    std::vector<ninfer::TokenId> control_tokens;
    int control_previews = 0;
};

struct GrammarPlan {
    rt::RequestPlanSummary value;
    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return value; }
};

class GrammarProgram {
public:
    [[nodiscard]] rt::AdmissionResources admission_capacity() const noexcept {
        return rt::AdmissionResources{.active_lanes = mixed_enabled ? 2u : 1u, .main_kv_pages = 1, .backend_kv_pages = 0};
    }
    [[nodiscard]] rt::AdmissionResources admission_cache_residue() const noexcept { return {}; }
    [[nodiscard]] ninfer::MetricsSnapshot metrics() const noexcept { return {}; }
    [[nodiscard]] bool mixed_owner_eligible(std::uint32_t) const noexcept { return mixed_enabled; }
    void enable_peer_egress_check(bool) noexcept {}
    [[nodiscard]] std::uint64_t peer_egress_check_rounds() const noexcept { return 0; }
    [[nodiscard]] std::uint64_t peer_egress_check_mismatches() const noexcept { return 0; }

    [[nodiscard]] GrammarPlan plan_request_base(const q36::PreparedPrompt& prompt,
                                                const rt::ResolvedExecutionOptions& execution) const {
        const std::uint32_t output_tokens = execution.requested_output_tokens;
        return GrammarPlan{rt::RequestPlanSummary{
            .prompt_tokens = prompt.summary().prompt_tokens,
            .reusable_prompt_tokens = 0,
            .requested_output_tokens = output_tokens,
            .effective_output_tokens = output_tokens,
            .effective_limit_reason = ninfer::FinishReason::OutputLimit,
            .transient_bytes = 0,
            .transient_alignment = 1,
            .admission = rt::AdmissionResources{.active_lanes = 1, .main_kv_pages = 1},
            .service_work_quanta = output_tokens,
        }};
    }
    [[nodiscard]] GrammarPlan plan_request_for_lane(std::uint32_t, const q36::PreparedPrompt&,
                                                    const GrammarPlan& base) const { return base; }
    [[nodiscard]] bool can_admit_lane(std::uint32_t, const GrammarPlan&) const noexcept { return true; }
    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t, const GrammarPlan&) const noexcept { return true; }

    [[nodiscard]] rt::PrefillStepResult start_prefill_lane(std::uint32_t lane, q36::PreparedPrompt&& prompt,
                                                           GrammarPlan&&, rt::TransientRegion) {
        (void)prompt;
        lane_active = true;
        prefill_token = kGrammarAllowed;
        // Mixed-unit staging: a partial first chunk keeps this lane as the staged prefill owner so
        // the executor can fold its next chunk into a mixed round with already-decoding lanes.
        const bool complete = !(mixed_enabled && partial_prefill_owner == lane);
        return rt::PrefillStepResult{
            .summary = rt::BeginSummary{.prompt_tokens = 1,
                                        .reused_prompt_tokens = 0,
                                        .prefix_reuse_path = ninfer::PrefixReusePath::FullReset},
            .round = rt::GeneratedRound{.tokens = std::span<const ninfer::TokenId>(&prefill_token, 1)},
            .processed_prompt_tokens = 1,
            .complete = complete,
        };
    }
    [[nodiscard]] rt::PrefillStepResult advance_prefill_lane(std::uint32_t) { return {}; }
    void resolve_prefill_lane(std::uint32_t, bool terminal) { if (terminal) { lane_active = false; } }

    template <class... Masks>
    [[nodiscard]] rt::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                                         std::span<const rt::RoundBudget>, Masks... masks) {
        received_mask = sizeof...(masks) != 0;
        batch_.clear();
        for (const std::uint32_t lane : lanes) {
            (void)lane;
            batch_.push_back(received_mask ? kGrammarAllowed : kGrammarDisallowed);
        }
        last_sampled_token = batch_.empty() ? kGrammarDisallowed : batch_.front();
        return rt::BatchedGeneratedRound{.tokens = std::span<const ninfer::TokenId>(batch_),
                                         .row_counts = {},
                                         .row_stride = 1};
    }

    [[nodiscard]] rt::ForcedControlResult
    forced_control_batch(std::span<const std::uint32_t> lanes,
                         std::span<const ninfer::TokenId> row_major_tokens,
                         std::uint32_t row_stride) {
        ++forced_control_calls;
        forced_control_span = row_major_tokens.size();
        forced_control_stride = row_stride;
        std::vector<ninfer::TokenId> next(lanes.size(), kGrammarAllowed);
        return rt::ForcedControlResult{.next_tokens = std::move(next)};
    }

    [[nodiscard]] rt::MixedBatchResult decode_mixed_batch(std::span<const std::uint32_t> lanes,
                                                          std::span<const rt::RoundBudget>,
                                                          std::uint32_t owner_lane,
                                                          std::span<const rt::GrammarMask> grammar_masks) {
        if (!mixed_enabled) { throw std::logic_error("no mixed unit"); }
        ++mixed_units;
        mixed_decode_rows = lanes.size();
        mixed_owner_lane  = owner_lane;
        // Per-lane grammar masks must reach the mixed unit before sampling, one row per decode lane.
        mixed_mask_rows        = grammar_masks.size();
        mixed_masks_per_lane   = grammar_masks.size() == lanes.size();
        mixed_mask_allows_token = false;
        mixed_mask_active      = false;
        for (const rt::GrammarMask& mask : grammar_masks) {
            mixed_mask_active = mixed_mask_active || mask.active();
            mixed_mask_allows_token = mixed_mask_allows_token || mask.allows(kGrammarAllowed);
        }
        // The fake deliberately samples a disallowed token when no per-lane mask reaches it; a
        // correct executor supplies the allowed mask before sampling.
        const ninfer::TokenId decode_token =
            (mixed_masks_per_lane && mixed_mask_allows_token) ? kGrammarAllowed : kGrammarDisallowed;
        mixed_decode_tokens.assign(lanes.size(), decode_token);
        mixed_owner_token = kGrammarAllowed;
        return rt::MixedBatchResult{
            .decode = rt::BatchedGeneratedRound{.tokens = std::span<const ninfer::TokenId>(mixed_decode_tokens),
                                                .row_counts = {},
                                                .row_stride = 1},
            .owner = rt::PrefillStepResult{
                .summary = rt::BeginSummary{.prompt_tokens = 1,
                                            .reused_prompt_tokens = 0,
                                            .prefix_reuse_path = ninfer::PrefixReusePath::FullReset},
                .round = rt::GeneratedRound{.tokens = std::span<const ninfer::TokenId>(&mixed_owner_token, 1)},
                .processed_prompt_tokens = 1,
                .complete = true,
            },
        };
    }
    [[nodiscard]] bool supports_mixed_unit() const noexcept { return mixed_enabled; }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t>,
                               std::span<const std::uint8_t>, std::span<const std::uint8_t>) {
        ++model_commits;
        (void)lanes;
        lane_active = false;
    }
    void discard_pending_batch(std::span<const std::uint32_t> lanes) noexcept {
        ++model_discards;
        (void)lanes;
        lane_active = false;
    }
    void abort_lane(std::uint32_t) noexcept { lane_active = false; }
    [[nodiscard]] bool has_retained_lane(std::uint32_t) const noexcept { return false; }
    void evict_retained_lane(std::uint32_t) noexcept {}
    [[nodiscard]] ninfer::GenerationTimings generation_timings_lane(std::uint32_t) const noexcept { return {}; }
    [[nodiscard]] ninfer::SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept { return {}; }
    [[nodiscard]] ninfer::MemorySummary memory_summary() const noexcept { return {}; }
    void reset_memory_peaks() noexcept {}
    [[nodiscard]] ninfer::PrefixProbe prefix_probe(std::span<const std::uint64_t>) const { return {}; }
    [[nodiscard]] ninfer::CapacitySnapshot capacity_snapshot() const noexcept { return {}; }
    [[nodiscard]] std::span<const std::uint16_t> last_round_logits_bf16() const noexcept { return {}; }
    void enable_logits_capture(bool) noexcept {}

    bool lane_active = false;
    ninfer::TokenId prefill_token = kGrammarAllowed;
    // Mixed-unit staging (L2): pretend the target planned a mixed frame; `partial_prefill_owner`
    // is a lane whose first prefill chunk stays incomplete so it can own a staged mixed round.
    bool mixed_enabled = false;
    std::uint32_t partial_prefill_owner = UINT32_MAX;
    int mixed_units = 0;
    std::size_t mixed_decode_rows = 0;
    std::uint32_t mixed_owner_lane = UINT32_MAX;
    std::size_t mixed_mask_rows = 0;
    bool mixed_masks_per_lane = false;
    bool mixed_mask_active = false;
    bool mixed_mask_allows_token = false;
    ninfer::TokenId mixed_owner_token = kGrammarAllowed;
    std::vector<ninfer::TokenId> mixed_decode_tokens;
    bool received_mask = false;
    ninfer::TokenId last_sampled_token = kGrammarDisallowed;
    int model_commits = 0;
    int model_discards = 0;
    int forced_control_calls = 0;
    std::size_t forced_control_span = 0;
    std::uint32_t forced_control_stride = 0;
    std::vector<ninfer::TokenId> batch_;
};

class GrammarFrontend {
public:
    explicit GrammarFrontend(q36::Frontend frontend) : frontend_(std::move(frontend)) {}
    [[nodiscard]] q36::PreparedPrompt prepare_tokens(std::vector<ninfer::TokenId> tokens, bool = true) const {
        return frontend_.prepare_tokens(std::move(tokens));
    }
    [[nodiscard]] GrammarOutputSession make_output_session(const q36::PreparedPrompt& prompt,
                                                           const ninfer::StopPolicy& stop,
                                                           const ninfer::OutputOptions& output,
                                                           const ninfer::ToolChoice& choice,
                                                           const ninfer::OutputConstraint& constraint) const {
        return make_output_session(prompt, stop, output, choice, constraint,
                                   ninfer::ThinkingControlOptions{});
    }
    [[nodiscard]] GrammarOutputSession make_output_session(const q36::PreparedPrompt&, const ninfer::StopPolicy&,
                                                           const ninfer::OutputOptions&, const ninfer::ToolChoice&,
                                                           const ninfer::OutputConstraint&,
                                                           const ninfer::ThinkingControlOptions& thinking) const {
        GrammarOutputSession session;
        session.output_limit_after = output_limit_after;
        session.thinking_budget    = thinking.budget.value_or(0);
        session.control_tokens     = {kControlFirst, kControlSecond};
        return session;
    }

    std::size_t output_limit_after = 2;

private:
    q36::Frontend frontend_;
};

struct GrammarLoaded {
    GrammarFrontend frontend;
};

struct GrammarPackage {
    using Program = GrammarProgram;
    using RequestBasePlan = GrammarPlan;
    using RequestPlan = GrammarPlan;
    using PreparedPrompt = q36::PreparedPrompt;
    using OutputSession = GrammarOutputSession;
};

struct GrammarInstance {
    using Package = GrammarPackage;
    std::shared_ptr<GrammarLoaded> loaded;
    std::unique_ptr<GrammarProgram> program;
    ScriptedRequestMemory request_memory;
    rt::KvCapacityResolution kv_capacity_resolution;
};

void test_grammar_masks_applied_before_sampling_and_accepted_prefix_commit(const q36::Frontend& frontend,
                                                                           const ninfer::DeviceContext& device) {
    GrammarInstance instance{.loaded = std::make_shared<GrammarLoaded>(GrammarLoaded{GrammarFrontend(frontend)}),
                             .program = std::make_unique<GrammarProgram>(),
                             .request_memory = {},
                             .kv_capacity_resolution = {}};
    GrammarProgram& program = *instance.program;
    rt::ConcurrentExecutor<GrammarInstance> executor(instance, executor_options(), device);

    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 2;
    auto prompt = instance.loaded->frontend.prepare_tokens({0});
    const ninfer::PromptSummary summary = prompt.summary();
    ninfer::GenerationResult result;
    bool ok = false;
    try {
        result = executor.submit(std::move(prompt), summary, 0.0, options).wait(nullptr, ninfer::CancellationView{});
        ok = true;
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: grammar transaction request failed: " << error.what() << '\n';
    }

    expect(ok, "grammar-masked request did not complete");
    expect(program.received_mask, "grammar mask was not passed to Program::decode_batch before sampling");
    expect(program.last_sampled_token == kGrammarAllowed, "actual sampled token was not from the allowed mask");
    expect(program.model_commits >= 1, "model commit did not happen after output preview");
    expect(result.generated_token_ids.size() == 2, "accepted_prefix was not committed exactly once");
}

// Task: grammar token masks must also reach Program::decode_mixed_batch before sampling in an L2
// mixed unit. `grammar_mask_for` produces one per-lane mask for every decode-ready lane; the
// executor passes `grammar_masks` sized to the decode membership. With no grammar, masks are
// inactive and mixed execution is unchanged.
void test_mixed_unit_passes_per_lane_grammar_masks_before_sampling(const q36::Frontend& frontend,
                                                                   const ninfer::DeviceContext& device) {
    GrammarFrontend grammar_frontend(frontend);
    grammar_frontend.output_limit_after = 4; // finish exactly at the requested output budget
    GrammarInstance instance{.loaded = std::make_shared<GrammarLoaded>(GrammarLoaded{std::move(grammar_frontend)}),
                             .program = std::make_unique<GrammarProgram>(),
                             .request_memory = {},
                             .kv_capacity_resolution = {}};
    GrammarProgram& program = *instance.program;
    // A target that planned a mixed frame; `partial_prefill_owner` lane stages a prefill owner.
    program.mixed_enabled = true;
    program.partial_prefill_owner = 1;
    rt::ConcurrentExecutor<GrammarInstance> executor(instance, executor_options(2), device);

    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 4;
    auto prompt_a = instance.loaded->frontend.prepare_tokens({0});
    const ninfer::PromptSummary summary_a = prompt_a.summary();
    auto first = executor.submit(std::move(prompt_a), summary_a, 0.0, options);
    auto prompt_b = instance.loaded->frontend.prepare_tokens({0});
    const ninfer::PromptSummary summary_b = prompt_b.summary();
    auto second = executor.submit(std::move(prompt_b), summary_b, 0.0, options);

    try { (void)first.wait(nullptr, ninfer::CancellationView{}); } catch (const std::exception&) {}
    try { (void)second.wait(nullptr, ninfer::CancellationView{}); } catch (const std::exception&) {}

    expect(program.mixed_units >= 1, "executor did not run a mixed unit");
    if (program.mixed_units >= 1) {
        expect(program.mixed_mask_rows == program.mixed_decode_rows,
               "grammar_masks was not sized to the decode membership");
        expect(program.mixed_masks_per_lane, "grammar masks are not one per decode lane");
        expect(program.mixed_mask_active, "constrained lane mask reached decode_mixed_batch inactive");
        expect(program.mixed_mask_allows_token, "grammar mask did not reach decode_mixed_batch before sampling");
    }
}

void test_thinking_budget_control_batch(const q36::Frontend& frontend,
                                        const ninfer::DeviceContext& device) {
    GrammarFrontend grammar_frontend(frontend);
    grammar_frontend.output_limit_after = 100;
    GrammarInstance instance{.loaded = std::make_shared<GrammarLoaded>(GrammarLoaded{std::move(grammar_frontend)}),
                             .program = std::make_unique<GrammarProgram>(),
                             .request_memory = {},
                             .kv_capacity_resolution = {}};
    GrammarProgram& program = *instance.program;
    rt::ConcurrentExecutor<GrammarInstance> executor(instance, executor_options(), device);

    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 5;
    options.execution.thinking.budget         = 2;
    auto prompt = instance.loaded->frontend.prepare_tokens({0});
    const ninfer::PromptSummary summary = prompt.summary();
    ninfer::GenerationResult result;
    bool ok = false;
    try {
        result = executor.submit(std::move(prompt), summary, 0.0, options)
                     .wait(nullptr, ninfer::CancellationView{});
        ok = true;
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: thinking control request failed: " << error.what() << '\n';
    }
    expect(ok, "thinking budget request did not complete");
    expect(program.forced_control_calls == 1,
           "executor did not run exactly one forced control unit");
    expect(program.forced_control_stride == 2 && program.forced_control_span == 2,
           "forced control unit did not receive the canonical control span");
    const std::vector<ninfer::TokenId> expected{kGrammarAllowed, kGrammarAllowed, kControlFirst,
                                                kControlSecond, kGrammarAllowed};
    expect(result.generated_token_ids == expected,
           "thinking control token accounting or ordering is incorrect");
    expect(result.finish_reason == ninfer::FinishReason::OutputLimit,
           "post-control token did not reach the output limit as the final token");
}

void test_qwen3_6_tool_call_generation_result(const q36::Frontend& frontend,
                                              const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    instance.program->push_script(GenerationScript{.tokens = {40}});
    Executor executor(instance, executor_options(), device);

    const std::string tool_json =
        R"({"type":"function","function":{"name":"f","description":"test","parameters":{"type":"object","properties":{}}}})";
    auto prompt = frontend.prepare_tokens({0}, true, {tool_json});
    const ninfer::PromptSummary summary = prompt.summary();
    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = 1;
    options.tool_choice.mode                  = ninfer::ToolChoiceMode::Auto;
    options.constraint                        = ninfer::OutputConstraint::tool_call();

    ninfer::GenerationResult result;
    bool ok = false;
    try {
        result = executor.submit(std::move(prompt), summary, 0.0, options)
                     .wait(nullptr, ninfer::CancellationView{});
        ok = true;
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: qwen3_6 tool-call request failed: " << error.what() << '\n';
    }

    expect(ok, "qwen3_6 tool-call request did not complete");
    expect(result.tool_calls.size() == 1, "qwen3_6 GenerationResult.tool_calls is not populated");
    if (result.tool_calls.size() == 1) {
        expect(result.tool_calls.front().name == "f", "qwen3_6 GenerationResult tool name is wrong");
        expect(result.tool_calls.front().arguments_json == "{}",
               "qwen3_6 GenerationResult tool arguments are wrong");
        expect(result.tool_calls.front().status == ninfer::ToolCallStatus::Complete,
               "qwen3_6 GenerationResult tool call is not complete");
    }
    expect(result.content.find("<tool_call>") == std::string::npos,
           "qwen3_6 raw <tool_call> markup leaked into GenerationResult.content");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cerr << "no CUDA device: skipping\n";
        return 77;
    }
    const ninfer::DeviceContext device(0);
    const q36::Frontend frontend = q36::FrontendTestAccess::create_component(resources(), false);

    test_decoder_conformance(frontend);
    test_invalid_utf8_request_completes(frontend, device);
    test_multi_row_isolation(frontend, device);
    test_request_scope_failure_is_isolated(frontend, device, true);
    test_request_scope_failure_is_isolated(frontend, device, false);
    test_engine_scope_failure_still_fails_all(frontend, device);
    test_protected_head_blocked_by_cache_residency(frontend, device);
    test_grammar_masks_applied_before_sampling_and_accepted_prefix_commit(frontend, device);
    test_mixed_unit_passes_per_lane_grammar_masks_before_sampling(frontend, device);
    test_thinking_budget_control_batch(frontend, device);
    test_qwen3_6_tool_call_generation_result(frontend, device);
    return failures == 0 ? 0 : 1;
}
