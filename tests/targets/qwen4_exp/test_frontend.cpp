#include <ninfer/targets/qwen3_8_flash_next/package.h>
#include <ninfer/targets/qwen4_exp/frontend.h>
#include <ninfer/targets/qwen4_exp/runtime.h>

#include "artifact/reader.h"
#include "frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace {

using Json  = nlohmann::json;
using OJson = nlohmann::ordered_json;
namespace q4 = ninfer::targets::qwen4_exp;

constexpr const char* kArtifact =
    "/home/cmj/models/Qwen3.8-Flash-Next-NInfer/qwen3_8_flash_next.ninfer";

namespace {

// Masked-argmax contract on the mixed unit: Program::decode_mixed_batch accepts one per-lane
// runtime::GrammarMask span (or an empty span for no grammar) and returns runtime::MixedBatchResult.
template <class Program>
concept GrammarMaskedMixedUnit =
    requires(Program& program, std::span<const std::uint32_t> lanes,
             std::span<const ninfer::runtime::RoundBudget> budgets, std::uint32_t owner_lane,
             std::span<const ninfer::runtime::GrammarMask> grammar_masks) {
        { program.decode_mixed_batch(lanes, budgets, owner_lane, grammar_masks) }
            -> std::same_as<ninfer::runtime::MixedBatchResult>;
    };

// This target serves one active lane and never plans a mixed frame: supports_mixed_unit() is false
// and mixed_owner_eligible() is false, and ProgramImplCore::decode_mixed_batch rejects every call.
// The masked-argmax-before-sampling grammar path that IS reachable is Program::decode_batch's
// per-lane grammar_masks routing through TextTrunk masked argmax; mixed constrained execution is
// added to the interface for contract completeness but is NOT reachable or claimed to run here.
static_assert(GrammarMaskedMixedUnit<ninfer::targets::qwen3_8_flash_next::Package::Program>,
              "qwen4_exp::Program::decode_mixed_batch must accept per-lane GrammarMask span");

} // namespace

int check(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; return 1; }
    return 0;
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("failed to open " + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

q4::FrontendResources resources_from_artifact(const char* path) {
    const ninfer::artifact::Reader reader(path);
    const auto take = [&](const char* object) {
        const auto* descriptor = reader.find(object);
        if (descriptor == nullptr) { throw std::runtime_error(std::string("missing ") + object); }
        const auto payload = reader.payload(*descriptor).data;
        return std::string(reinterpret_cast<const char*>(payload.data()), payload.size());
    };
    return q4::FrontendResources{
        .tokenizer_json           = take("resource/text/tokenizer.json"),
        .tokenizer_config_json    = take("resource/text/tokenizer_config.json"),
        .chat_template_jinja      = take("resource/text/chat_template.jinja"),
        .generation_config_json   = take("resource/text/generation_config.json"),
        .preprocessor_config_json = take("resource/vision/preprocessor_config.json"),
        .video_preprocessor_config_json =
            take("resource/vision/video_preprocessor_config.json"),
    };
}

ninfer::ChatRole parse_role(const std::string& value) {
    if (value == "system") { return ninfer::ChatRole::System; }
    if (value == "developer") { return ninfer::ChatRole::Developer; }
    if (value == "user") { return ninfer::ChatRole::User; }
    if (value == "assistant") { return ninfer::ChatRole::Assistant; }
    if (value == "tool") { return ninfer::ChatRole::Tool; }
    throw std::runtime_error("unknown chat role in oracle fixture: " + value);
}

ninfer::PromptInput input_from(const OJson& value) {
    ninfer::PromptInput input;
    for (const auto& raw : value.at("messages")) {
        ninfer::ChatMessage message;
        message.role = parse_role(raw.at("role").get<std::string>());
        ninfer::MessagePart part;
        part.kind = ninfer::MessagePartKind::Text;
        part.text = raw.at("content").get<std::string>();
        message.parts.push_back(std::move(part));
        if (raw.contains("tool_calls")) {
            for (const auto& call : raw.at("tool_calls")) {
                message.tool_calls.push_back(ninfer::ToolCall{
                    .id             = call.value("id", ""),
                    .name           = call.at("name").get<std::string>(),
                    .arguments_json = call.at("arguments").dump(),
                });
            }
        }
        input.messages.push_back(std::move(message));
    }
    const auto& options = value.at("options");
    input.options.add_generation_prompt = options.value("add_generation_prompt", true);
    input.options.enable_thinking       = options.value("enable_thinking", true);
    if (options.contains("reasoning_effort")) {
        const std::string effort = options.at("reasoning_effort").get<std::string>();
        if (effort == "low") {
            input.options.reasoning_effort = ninfer::ReasoningEffort::Low;
        } else if (effort == "medium") {
            input.options.reasoning_effort = ninfer::ReasoningEffort::Medium;
        } else {
            input.options.reasoning_effort = ninfer::ReasoningEffort::XHigh;
        }
    }
    if (options.contains("tools")) {
        for (const auto& tool : options.at("tools")) { input.options.tool_jsons.push_back(tool.dump()); }
    }
    return input;
}

int run_cases(const q4::Frontend& frontend, const OJson& fixture) {
    int failures = 0;
    for (const auto& value : fixture.at("cases")) {
        const std::string name = value.at("name").get<std::string>();
        ninfer::PromptInput input = input_from(value);
        std::vector<ninfer::TokenId> expected;
        for (const auto id : value.at("token_ids")) { expected.push_back(id.get<ninfer::TokenId>()); }

        const auto prepared = frontend.prepare(input);
        const auto& data    = q4::PreparedPromptAccess::view(prepared);
        failures += check(data.token_ids == expected, ("token ids for " + name).c_str());
        failures += check(frontend.count_tokens(std::move(input)) == expected.size(),
                          ("count_tokens for " + name).c_str());
        failures += check(prepared.summary().prompt_tokens == expected.size(),
                          ("summary for " + name).c_str());
    }
    return failures;
}

int run_output_semantics(const q4::Frontend& frontend) {
    int failures = 0;
    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "hello"});
    input.messages.push_back(std::move(user));
    const auto prepared = frontend.prepare(input);

    failures += check(q4::PreparedPromptAccess::view(prepared).starts_in_reasoning,
                      "thinking generation prompt starts in reasoning");
    const auto defaults = frontend.default_stop_policy();
    const bool has_eos = std::find(defaults.token_ids.begin(), defaults.token_ids.end(), 248046) !=
                         defaults.token_ids.end();
    failures += check(has_eos, "default stop policy carries <|im_end|>");

    auto session = frontend.make_output_session(prepared, {}, {});
    const ninfer::TokenId think[] = {248068}; // <think>
    auto decision = session.preview(think, 8, ninfer::FinishReason::OutputLimit);
    failures += check(decision.finish_reason == ninfer::FinishReason::None,
                      "thinking prologue is accepted");
    const auto think_delta = session.commit_preview();
    const auto* think_text = think_delta.empty()
                                 ? nullptr
                                 : std::get_if<ninfer::OutputDelta>(&think_delta.front());
    failures += check(think_delta.size() == 1 && think_text != nullptr &&
                          think_text->channel == ninfer::OutputChannel::Reasoning &&
                          think_text->text == "<think>",
                      "<think> is published on the reasoning channel");
    failures += check(session.reasoning_tokens() == 1, "thinking token counted on reasoning");

    const ninfer::TokenId eos[] = {248046}; // <|im_end|>
    decision = session.preview(eos, 8, ninfer::FinishReason::OutputLimit);
    failures += check(decision.finish_reason == ninfer::FinishReason::StopToken,
                      "generation stops on <|im_end|>");
    failures += check(session.commit_preview().empty(), "stop token is not published");

    ninfer::PromptInput no_thinking = input;
    no_thinking.options.enable_thinking = false;
    const auto plain = frontend.prepare(no_thinking);
    failures += check(!q4::PreparedPromptAccess::view(plain).starts_in_reasoning,
                      "no-thinking prompt does not start in reasoning");

    const auto tokens = q4::PreparedPromptAccess::view(prepared).token_ids;
    const auto by_tokens = frontend.prepare_tokens(tokens);
    failures += check(q4::PreparedPromptAccess::view(by_tokens).token_ids == tokens,
                      "prepare_tokens keeps raw token ids");
    return failures;
}

std::string channel_text(const q4::PublishedOutput& output, ninfer::OutputChannel channel) {
    std::string text;
    for (const ninfer::OutputEvent& event : output) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event);
            delta != nullptr && delta->channel == channel) {
            text += delta->text;
        }
    }
    return text;
}

q4::PreparedPrompt thinking_prompt(const q4::Frontend& frontend) {
    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "hello"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = true;
    return frontend.prepare(std::move(input));
}

// Thinking budget contract: model-origin reasoning is published normally until the cap, then a
// tokenizer-derived control suffix closes reasoning atomically; the next model token is content.
int test_thinking_budget_control(const q4::Frontend& frontend,
                                 const q4::FrontendResources& resources) {
    int failures = 0;
    const ninfer::qwen_frontend::Tokenizer tokenizer(
        ninfer::qwen_frontend::TokenizerResources{resources.tokenizer_json,
                                                  resources.tokenizer_config_json,
                                                  resources.generation_config_json});
    const std::vector<int> raw = tokenizer.encode("The quick brown fox jumps over the lazy dog");
    if (raw.size() < 3) { throw std::runtime_error("thinking fixture tokenization too short"); }
    const std::vector<int> answer_raw = tokenizer.encode("answer");
    if (answer_raw.empty()) { throw std::runtime_error("answer tokenization empty"); }

    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(
        prompt, {}, {}, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    failures += check(session.model_token_budget_remaining(20) == 2,
                      "thinking budget did not clamp the model round license");

    const ninfer::TokenId first[] = {static_cast<ninfer::TokenId>(raw[0])};
    auto decision = session.preview(first, 200, ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 1 && !decision.finished() &&
                          decision.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "thinking budget fired before the budget was reached");
    (void)session.commit_preview();
    failures += check(session.reasoning_tokens() == 1 && session.pending_control_tokens().empty(),
                      "pre-budget reasoning token did not remain ordinary reasoning");

    const ninfer::TokenId second[] = {static_cast<ninfer::TokenId>(raw[1])};
    decision = session.preview(second, 199, ninfer::FinishReason::OutputLimit);
    failures += check(
        decision.accepted_tokens == 1 && !decision.finished() &&
            decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
        "thinking boundary did not request target control");
    const auto reasoning_output = session.commit_preview();
    failures += check(!channel_text(reasoning_output, ninfer::OutputChannel::Reasoning).empty() &&
                          channel_text(reasoning_output, ninfer::OutputChannel::Content).empty(),
                      "model reasoning was not published on the reasoning channel");

    const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
    failures += check(pending.size() > 1,
                      "thinking boundary did not expose a multi-token canonical control span");
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    bool insufficient_rejected = false;
    try {
        session.validate_generation_capacity(static_cast<std::uint32_t>(2 + control.size()));
    } catch (const std::invalid_argument&) { insufficient_rejected = true; }
    failures += check(insufficient_rejected,
                      "planning accepted a capacity that cannot fit control plus one token");
    session.validate_generation_capacity(static_cast<std::uint32_t>(3 + control.size()));

    const auto control_decision = session.preview_control(control, 198);
    failures += check(control_decision.accepted_tokens == control.size() &&
                          !control_decision.finished(),
                      "canonical thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    failures += check(!channel_text(control_output, ninfer::OutputChannel::Reasoning).empty() &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "thinking control was published to the content channel");
    const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
    failures += check(stats.configured_budget == 2 && stats.model_thinking_tokens == 2 &&
                          stats.injected_tokens == control.size() && stats.applied &&
                          session.pending_control_tokens().empty(),
                      "thinking control accounting is incorrect");

    const ninfer::TokenId next[] = {static_cast<ninfer::TokenId>(answer_raw.front())};
    decision = session.preview(next, 198 - static_cast<std::uint32_t>(control.size()),
                              ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                      "post-control model token was not a normal preview");
    const auto content_output = session.commit_preview();
    failures += check(!channel_text(content_output, ninfer::OutputChannel::Content).empty(),
                      "post-control model token did not enter the content channel");
    failures += check(session.thinking_stats().model_thinking_tokens == 2 &&
                          session.thinking_stats().injected_tokens == control.size(),
                      "post-control token changed the thinking token accounting");
    return failures;
}

// 任务 1：核心输出契约。构造 get_weather(city) 工具，喂入规范 Qwen tool_call，
// 断言结构化 OutputEvent + GeneratedToolCall + 事务性 commit/discard。
int test_qwen4exp_core_emits_structured_tool_output_and_transactional_discard(
    const q4::Frontend& frontend, const q4::FrontendResources& resources) {
    int failures = 0;

    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                             .text = "What is the weather in Beijing?"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    // 构造 get_weather(city) 工具。
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");

    const auto prepared = frontend.prepare(input);
    auto session        = frontend.make_output_session(prepared, {}, {});

    ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
        resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
    const auto encode = [&](const std::string& text) {
        const std::vector<int> raw = tokenizer.encode(text);
        return std::vector<ninfer::TokenId>(raw.begin(), raw.end());
    };

    const std::string payload =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>\n</tool_call>";
    const std::vector<ninfer::TokenId> tokens = encode(payload);

    const auto decision =
        session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1, ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == tokens.size(), "core accepts the full tool-call round");

    // PublishedOutput = std::vector<OutputEvent>
    const auto published = session.commit_preview();
    bool saw_start   = false;
    bool saw_end     = false;
    bool leaked_xml  = false;
    std::string arguments;
    ninfer::ToolCallStatus end_status = ninfer::ToolCallStatus::Incomplete;
    for (const ninfer::OutputEvent& event : published) {
        if (const auto* start = std::get_if<ninfer::ToolCallStart>(&event)) {
            saw_start = saw_start || start->name == "get_weather";
        } else if (const auto* delta = std::get_if<ninfer::ToolArgumentsDelta>(&event)) {
            arguments += delta->text;
        } else if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            saw_end    = true;
            end_status = end->status;
        } else if (const auto* text = std::get_if<ninfer::OutputDelta>(&event)) {
            leaked_xml = leaked_xml || text->text.find("<tool_call>") != std::string::npos ||
                         text->text.find("<function=") != std::string::npos ||
                         text->text.find("<parameter=") != std::string::npos;
        }
    }
    failures += check(saw_start, "OutputEvent contains ToolCallStart(name=get_weather)");
    failures += check(arguments == R"({"city":"Beijing"})",
                      "ToolArgumentsDelta concatenation == {\"city\":\"Beijing\"}");
    failures += check(saw_end, "OutputEvent contains ToolCallEnd");
    failures += check(end_status == ninfer::ToolCallStatus::Complete, "ToolCallEnd(Complete)");
    failures += check(!leaked_xml, "OutputDelta does not leak tool-call markup");

    // commit_preview 后 take_tool_calls 非空。
    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(!calls.empty(), "commit_preview then take_tool_calls is non-empty");
    if (!calls.empty()) {
        failures += check(calls.front().name == "get_weather", "GeneratedToolCall.name == get_weather");
        failures += check(calls.front().arguments_json == R"({"city":"Beijing"})",
                          "GeneratedToolCall.arguments_json == {\"city\":\"Beijing\"}");
        failures += check(calls.front().status == ninfer::ToolCallStatus::Complete,
                          "GeneratedToolCall.status == Complete");
    }

    // 再做 preview 后 discard_preview 不 append / 不残留 grammar state。
    const std::vector<ninfer::TokenId> second = encode(
        "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nShanghai\n</parameter>\n</function>\n</tool_call>");
    (void)session.preview(second, static_cast<std::uint32_t>(second.size()) + 1,
                          ninfer::FinishReason::OutputLimit);
    session.discard_preview();
    failures += check(session.take_tool_calls().empty(), "discard_preview appends nothing");

    // discard 后状态不残留：普通文本 round 不再产出工具事件。
    (void)session.preview_terminal(ninfer::FinishReason::OutputLimit);
    const auto after = session.commit_preview();
    const bool tool_event_after_discard =
        std::any_of(after.begin(), after.end(), [](const ninfer::OutputEvent& event) {
            return !std::holds_alternative<ninfer::OutputDelta>(event);
        });
    failures += check(!tool_event_after_discard, "no residual tool state after discard_preview");
    failures += check(session.take_tool_calls().empty(), "no residual tool calls after discard_preview");
    return failures;
}

// A non-strict declared tool still keeps the JSON types the checkpoint emitted. Only a schema that
// admits a string keeps the raw payload; integer/boolean values are JSON literals, not strings.
int test_qwen4exp_non_strict_arguments_keep_json_types(const q4::Frontend& frontend,
                                                       const q4::FrontendResources& resources) {
    int failures = 0;

    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                             .text = "What is the forecast?"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_forecast","description":"x","parameters":{"type":"object","properties":{"days":{"type":"integer"},"flag":{"type":"boolean"}},"required":["days","flag"],"additionalProperties":false}}})");

    const auto prepared = frontend.prepare(input);
    auto session        = frontend.make_output_session(prepared, {}, {});

    ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
        resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
    const std::string payload =
        "<tool_call>\n<function=get_forecast>\n"
        "<parameter=days>\n2\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>";
    const std::vector<int> raw = tokenizer.encode(payload);
    const std::vector<ninfer::TokenId> tokens(raw.begin(), raw.end());
    (void)session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1,
                          ninfer::FinishReason::OutputLimit);
    (void)session.commit_preview();

    const auto calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete,
                      "qwen4_exp non-strict typed call is complete");
    if (calls.size() == 1) {
        const Json arguments = Json::parse(calls.front().arguments_json, nullptr, false);
        failures += check(!arguments.is_discarded() && arguments.is_object(),
                          "qwen4_exp non-strict arguments are a JSON object");
        if (arguments.is_object()) {
            failures += check(arguments.contains("days") && arguments["days"].is_number_integer() &&
                                  arguments["days"] == 2,
                              "qwen4_exp non-strict integer parameter stays an integer");
            failures += check(arguments.contains("flag") && arguments["flag"].is_boolean() &&
                                  arguments["flag"] == true,
                              "qwen4_exp non-strict boolean parameter stays a boolean");
        }
    }
    return failures;
}

// raw observed malformed `<function=get_weather\n<parameter=city\nBeijing` + StopToken
// 在 basic constraints 下不能产生 Complete executable call。
int test_qwen4exp_raw_malformed_tool_output_is_not_complete_executable(
    const q4::Frontend& frontend, const q4::FrontendResources& resources) {
    int failures = 0;

    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "weather?"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");

    const auto prepared = frontend.prepare(input);
    auto session        = frontend.make_output_session(prepared, {}, {}); // basic constraints, not raw

    ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
        resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});

    const std::string raw_malformed = "<function=get_weather\n<parameter=city\nBeijing";
    const std::vector<int> raw       = tokenizer.encode(raw_malformed);
    std::vector<ninfer::TokenId> tokens(raw.begin(), raw.end());
    constexpr ninfer::TokenId kStopToken = 248046; // <|im_end|>
    tokens.push_back(kStopToken);

    bool rejected = false;
    q4::PublishedOutput published;
    try {
        (void)session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1,
                              ninfer::FinishReason::OutputLimit);
    } catch (const std::exception& error) {
        rejected = std::string(error.what()).find("selected token violates the request grammar") != std::string::npos;
    }

    failures += check(rejected, "raw malformed output is rejected by request grammar");
    if (!rejected) { published = session.commit_preview(); }

    const bool complete_end =
        std::any_of(published.begin(), published.end(), [](const ninfer::OutputEvent& event) {
            const auto* end = std::get_if<ninfer::ToolCallEnd>(&event);
            return end != nullptr && end->status == ninfer::ToolCallStatus::Complete;
        });
    failures += check(!complete_end, "no ToolCallEnd(Complete) for raw malformed output");

    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
    const bool any_complete =
        std::any_of(calls.begin(), calls.end(), [](const ninfer::GeneratedToolCall& call) {
            return call.status == ninfer::ToolCallStatus::Complete;
        });
    failures += check(!any_complete, "raw malformed output produces no Complete executable tool call");
    return failures;
}

// 任务 3：PreparedPrompt 保留 tools；make_output_session 收 ToolChoice/OutputConstraint；
// 同一 tool contract 给 core decoder；unknown tool 不可执行；raw=true 不构造 tool events。
int test_tools_survive_prepared_prompt_and_choice_reaches_output_session(
    const q4::Frontend& frontend, const q4::FrontendResources& resources) {
    int failures = 0;
    const std::string weather_tool =
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})";

    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "weather?"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(weather_tool);

    const auto prepared = frontend.prepare(input);
    // PreparedPrompt retains tools.
    const auto& data = q4::PreparedPromptAccess::view(prepared);
    failures += check(data.tool_jsons.size() == 1 && data.tool_jsons.front() == weather_tool,
                      "PreparedPrompt retains tools");
    // render uses the same tool (rendered template would carry get_weather); contract matches.
    // tool_choice=Auto
    {
        auto session = frontend.make_output_session(prepared, {}, {}, ninfer::ToolChoice{},
                                                    ninfer::OutputConstraint{});
        const auto& c = session.tool_contract();
        failures += check(session.tool_enabled(), "auto tool enabled");
        failures += check(c.tools.size() == 1 && c.tools.front().name == "get_weather",
                          "contract.tools from PreparedPrompt");
        failures += check(!c.required, "auto not required");
        failures += check(!c.allowed_names, "auto no allowed_names restriction");
        failures += check(c.parallel, "auto parallel");
    }
    // tool_choice=None
    {
        auto session = frontend.make_output_session(prepared, {}, {},
                                                    ninfer::ToolChoice{ninfer::ToolChoiceMode::None},
                                                    ninfer::OutputConstraint{});
        failures += check(!session.tool_enabled(), "none disables tool construction");
        failures += check(session.tool_contract().tools.empty(), "none contract empty");
    }
    // tool_choice=Required
    {
        auto session = frontend.make_output_session(prepared, {}, {},
                                                    ninfer::ToolChoice{ninfer::ToolChoiceMode::Required},
                                                    ninfer::OutputConstraint{});
        failures += check(session.tool_contract().required, "required");
        failures += check(!session.tool_contract().allowed_names, "required no allowed restriction");
    }
    // tool_choice=Named
    {
        ninfer::ToolChoice named{ninfer::ToolChoiceMode::Named};
        named.name = "get_weather";
        auto session = frontend.make_output_session(prepared, {}, {}, named, ninfer::OutputConstraint{});
        const auto& c = session.tool_contract();
        failures += check(c.required, "named required");
        failures += check(c.allowed_names && c.allowed_names->size() == 1 &&
                              c.allowed_names->front() == "get_weather",
                          "named allowed_names");
        failures += check(c.tools.size() == 1 && c.tools.front().name == "get_weather",
                          "named tool retained");
    }
    // allowed_names subset + parallel=false
    {
        ninfer::ToolChoice choice{ninfer::ToolChoiceMode::Auto};
        choice.allowed_names = std::vector<std::string>{"get_weather"};
        choice.parallel = false;
        auto session = frontend.make_output_session(prepared, {}, {}, choice, ninfer::OutputConstraint{});
        const auto& c = session.tool_contract();
        failures += check(c.allowed_names && c.allowed_names->size() == 1, "allowed_names subset");
        failures += check(!c.parallel, "parallel=false");
    }
    // raw=true does not construct tool events.
    {
        auto session = frontend.make_output_session(prepared, {}, ninfer::OutputOptions{.raw = true},
                                                    ninfer::ToolChoice{}, ninfer::OutputConstraint{});
        failures += check(!session.tool_enabled(), "raw=true no tool construction");

        ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
            resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
        const std::string payload =
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>\n</tool_call>";
        const std::vector<int> raw = tokenizer.encode(payload);
        const std::vector<ninfer::TokenId> tokens(raw.begin(), raw.end());
        (void)session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1,
                              ninfer::FinishReason::OutputLimit);
        const auto published = session.commit_preview();
        for (const ninfer::OutputEvent& e : published) {
            failures += check(std::holds_alternative<ninfer::OutputDelta>(e),
                              "raw=true no tool events");
        }
        failures += check(session.take_tool_calls().empty(), "raw=true no generated tool calls");
    }
    // unknown tool not executable.
    {
        auto session = frontend.make_output_session(prepared, {}, {}, ninfer::ToolChoice{},
                                                    ninfer::OutputConstraint{});
        ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
            resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
        const std::string payload =
            "<tool_call>\n<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";
        const std::vector<int> raw = tokenizer.encode(payload);
        const std::vector<ninfer::TokenId> tokens(raw.begin(), raw.end());
        bool rejected = false;
        try {
            (void)session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1,
                                  ninfer::FinishReason::OutputLimit);
        } catch (const std::exception&) {
            rejected = true;
        }
        if (!rejected) { (void)session.commit_preview(); }
        const auto calls = session.take_tool_calls();
        bool exec = false;
        for (const auto& c : calls) { exec = exec || c.status == ninfer::ToolCallStatus::Complete; }
        failures += check(!exec, "unknown tool not executable");
    }
    return failures;
}

// StopString 一致：PublishedOutput 与 GeneratedToolCall 不能在 StopString 下分裂。
int test_stopstring_published_output_and_generated_tool_call_consistent(
    const q4::Frontend& frontend, const q4::FrontendResources& resources) {
    int failures = 0;
    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "weather?"});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"x","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    const auto prepared = frontend.prepare(input);

    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP", .channel = ninfer::OutputChannel::Content});
    auto session = frontend.make_output_session(prepared, stop, {}, ninfer::ToolChoice{},
                                                ninfer::OutputConstraint{});

    ninfer::qwen_frontend::Tokenizer tokenizer(ninfer::qwen_frontend::TokenizerResources{
        resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
    const std::string payload =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>\n</tool_call>STOP";
    const std::vector<int> raw = tokenizer.encode(payload);
    const std::vector<ninfer::TokenId> tokens(raw.begin(), raw.end());
    const auto decision = session.preview(tokens, static_cast<std::uint32_t>(tokens.size()) + 1,
                                          ninfer::FinishReason::OutputLimit);
    failures += check(decision.finish_reason == ninfer::FinishReason::StopString, "StopString finish");
    const auto published = session.commit_preview();
    const auto calls = session.take_tool_calls();
    // count completed tool ends in PublishedOutput vs generated calls
    int complete_ends = 0;
    for (const auto& e : published) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&e)) {
            if (end->status == ninfer::ToolCallStatus::Complete) { ++complete_ends; }
        }
    }
    int complete_calls = 0;
    for (const auto& c : calls) { if (c.status == ninfer::ToolCallStatus::Complete) { ++complete_calls; } }
    failures += check(complete_ends == complete_calls, "StopString: PublishedOutput matches GeneratedToolCall");
    return failures;
}

} // namespace

int main() {
    if (!std::filesystem::exists(kArtifact)) {
        std::cout << "skip: Flash-Next artifact is not available\n";
        return 77;
    }
    const std::string fixture_path =
        std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/frontend/flash_next_chat_reference.json";
    if (!std::filesystem::exists(fixture_path)) {
        std::cout << "skip: Flash-Next oracle fixture is not available\n";
        return 77;
    }
    try {
        const auto resources = resources_from_artifact(kArtifact);
        const auto frontend  = q4::make_frontend(
            resources, q4::FrontendOptions{.vision_enabled = false, .max_context = 8192});
        const auto fixture = OJson::parse(read_file(fixture_path));
        int failures = run_cases(frontend, fixture);
        failures += run_output_semantics(frontend);
        failures += test_thinking_budget_control(frontend, resources);
        failures += test_qwen4exp_core_emits_structured_tool_output_and_transactional_discard(frontend, resources);
        failures += test_qwen4exp_non_strict_arguments_keep_json_types(frontend, resources);
        failures += test_qwen4exp_raw_malformed_tool_output_is_not_complete_executable(frontend, resources);
        failures += test_tools_survive_prepared_prompt_and_choice_reaches_output_session(frontend, resources);
        failures += test_stopstring_published_output_and_generated_tool_call_consistent(frontend, resources);
        if (failures != 0) { return 1; }
        std::cout << "qwen4_exp frontend chat reference and output semantics match\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen4_exp frontend test threw: " << error.what() << "\n";
        return 1;
    }
}
