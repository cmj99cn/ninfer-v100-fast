#include "serve/tool_call_parser.h"

#include "frontend/qwen_tool_call_output_decoder.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }





int test_incremental_filter_valid_tool() {
    ninfer::serve::ToolCallStreamFilter filter;
    std::string visible;
    visible += filter.feed("Calling weather.  \n<tool_");
    visible += filter.feed("call>\n<function=get_weather>");
    visible += filter.feed("\n</function>\n</tool_call>");
    visible += filter.finish(ninfer::serve::ToolCallTerminal::Drop);
    int failures = 0;
    failures += check(visible == "Calling weather.",
                      "valid tool filter did not stream the trimmed content prefix");
    failures +=
        check(filter.emitted_bytes() == visible.size(), "valid tool filter byte count mismatch");
    return failures;
}

int test_incremental_filter_fallback() {
    const std::string original = "prefix  \n<tool_call>\n<function=broken>";
    ninfer::serve::ToolCallStreamFilter malformed;
    std::string restored;
    restored += malformed.feed(original.substr(0, 10));
    restored += malformed.feed(original.substr(10));
    restored += malformed.finish(ninfer::serve::ToolCallTerminal::Flush);

    ninfer::serve::ToolCallStreamFilter normal;
    std::string ordinary;
    ordinary += normal.feed("ordinary text  ");
    ordinary += normal.finish(ninfer::serve::ToolCallTerminal::Flush);

    int failures = 0;
    failures += check(restored == original, "malformed tool filter fallback lost raw bytes");
    failures +=
        check(ordinary == "ordinary text  ", "ordinary filtered output lost trailing whitespace");
    return failures;
}

int test_incremental_filter_drops_truncated_call() {
    ninfer::serve::ToolCallStreamFilter filter;
    std::string visible;
    visible += filter.feed("Now I'll write the file.\n\n<tool_call>\n<function=write>");
    visible += filter.feed("\n<parameter=content>\n<!doctype html>");
    visible += filter.finish(ninfer::serve::ToolCallTerminal::Drop);

    int failures = 0;
    failures += check(visible == "Now I'll write the file.",
                      "truncated call filter dropped the dangling tool region");
    failures += check(filter.emitted_bytes() == visible.size(),
                      "truncated call filter byte count mismatch");
    return failures;
}

// ToolCallStreamFilter, when retained, is only a no-leak streaming projection: it withholds a
// possible <tool_call> region and never produces a tool call. Structured tool output comes solely
// from core's shared ninfer::qwen_frontend::ToolCallOutputDecoder; serve never rescans raw text.
int test_tool_call_stream_filter_is_no_leak_projection() {
    ninfer::serve::ToolCallStreamFilter filter;
    std::string visible;
    visible += filter.feed("text <tool_");
    visible += filter.feed("call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n");
    visible += filter.feed("</function>\n</tool_call> trailing");
    visible += filter.finish(ninfer::serve::ToolCallTerminal::Drop);
    int failures = 0;
    // no tool-call markup leaks through the projection
    failures += check(visible.find("<tool_call>") == std::string::npos, "no <tool_call> leak");
    failures += check(visible.find("<function=") == std::string::npos, "no <function= leak");
    failures += check(visible.find("<parameter=") == std::string::npos, "no <parameter= leak");
    failures += check(visible.find("</parameter>") == std::string::npos, "no </parameter> leak");
    failures += check(visible.find("</function>") == std::string::npos, "no </function> leak");
    failures += check(visible.find("</tool_call>") == std::string::npos, "no </tool_call> leak");
    failures += check(visible == "text", "withheld tool region dropped; only prose projected");
    return failures;
}

// ---- 任务 2：核心严格 ToolCallOutputDecoder 独立 oracle ----

ninfer::ToolCallOutputContract make_weather_contract() {
    ninfer::ToolCallOutputContract contract;
    ninfer::ToolDeclaration tool;
    tool.name = "get_weather";
    tool.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    contract.tools.push_back(tool);
    return contract;
}

const std::string kCanonicalWeather =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</function>\n</tool_call>";

std::vector<ninfer::OutputEvent> run_chunks(ninfer::qwen_frontend::ToolCallOutputDecoder& decoder,
                                            const std::string& text,
                                            const std::vector<std::size_t>& cuts) {
    std::vector<ninfer::OutputEvent> events;
    std::size_t prev = 0;
    for (std::size_t cut : cuts) {
        auto piece = decoder.feed(std::string_view(text).substr(prev, cut - prev));
        events.insert(events.end(), piece.begin(), piece.end());
        prev = cut;
    }
    auto piece = decoder.feed(std::string_view(text).substr(prev));
    events.insert(events.end(), piece.begin(), piece.end());
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    return events;
}

std::string join_args(const std::vector<ninfer::OutputEvent>& events, std::uint32_t index) {
    std::string out;
    for (const auto& e : events) {
        if (const auto* d = std::get_if<ninfer::ToolArgumentsDelta>(&e)) {
            if (d->index == index) { out += d->text; }
        }
    }
    return out;
}

int test_core_decoder_streaming_chunks_match_whole_string() {
    ninfer::qwen_frontend::ToolCallOutputDecoder whole(make_weather_contract());
    const auto whole_events = run_chunks(whole, kCanonicalWeather, {});
    ninfer::qwen_frontend::ToolCallOutputDecoder chunked(make_weather_contract());
    const auto chunked_events =
        run_chunks(chunked, kCanonicalWeather, {1, 2, 3, 7, 11, 19, 23, 41, 47});
    int failures = 0;
    failures += check(join_args(whole_events, 0) == R"({"city":"Beijing"})", "whole-string args");
    failures += check(join_args(chunked_events, 0) == join_args(whole_events, 0),
                      "streaming chunking == whole-string");
    failures += check(whole_events.size() == chunked_events.size(), "same event count");
    const auto calls_whole = whole.take_tool_calls();
    const auto calls_chunked = chunked.take_tool_calls();
    failures += check(calls_whole == calls_chunked, "same generated calls");
    failures += check(calls_whole.size() == 1 &&
                          calls_whole[0].status == ninfer::ToolCallStatus::Complete &&
                          calls_whole[0].arguments_json == R"({"city":"Beijing"})",
                      "one complete call");
    return failures;
}

int test_core_decoder_output_event_order() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    auto events = decoder.feed(kCanonicalWeather);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    int failures = 0;
    bool saw_start = false, saw_delta = false, saw_end = false;
    std::size_t order_start = events.size(), order_delta = events.size(), order_end = events.size();
    for (std::size_t i = 0; i < events.size(); ++i) {
        if (std::holds_alternative<ninfer::ToolCallStart>(events[i])) { saw_start = true; order_start = i; }
        if (std::holds_alternative<ninfer::ToolArgumentsDelta>(events[i])) { saw_delta = true; order_delta = i; }
        if (const auto* e = std::get_if<ninfer::ToolCallEnd>(&events[i])) {
            saw_end = e->status == ninfer::ToolCallStatus::Complete; order_end = i;
        }
    }
    failures += check(saw_start && saw_delta && saw_end, "start/delta/end present");
    failures += check(order_start < order_delta && order_delta < order_end, "event order");
    for (const auto& e : events) {
        if (const auto* d = std::get_if<ninfer::OutputDelta>(&e)) {
            failures += check(d->text.find("<tool_call>") == std::string::npos, "no markup leak");
            failures += check(d->text.find("<function=") == std::string::npos, "no markup leak fn");
            failures += check(d->text.find("<parameter=") == std::string::npos, "no markup leak param");
        }
    }
    return failures;
}

int test_core_decoder_undeclared_tool_not_executable() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    const std::string raw =
        "<tool_call>\n<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    int failures = 0;
    bool any_complete = false;
    for (const auto& e : events) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&e)) {
            any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
        }
    }
    failures += check(!any_complete, "undeclared tool has no Complete");
    const auto calls = decoder.take_tool_calls();
    bool exec = false;
    for (const auto& c : calls) { exec = exec || c.status == ninfer::ToolCallStatus::Complete; }
    failures += check(!exec, "undeclared tool not executable");
    return failures;
}

int test_core_decoder_incomplete_on_output_limit() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    auto events = decoder.feed("<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing");
    auto tail = decoder.finish(ninfer::FinishReason::OutputLimit);
    events.insert(events.end(), tail.begin(), tail.end());
    int failures = 0;
    bool any_complete = false, any_incomplete = false;
    for (const auto& e : events) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&e)) {
            any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
            any_incomplete = any_incomplete || end->status == ninfer::ToolCallStatus::Incomplete;
        }
    }
    failures += check(!any_complete, "output limit never Complete");
    failures += check(any_incomplete, "Incomplete status present");
    const auto calls = decoder.take_tool_calls();
    bool exec = false;
    for (const auto& c : calls) { exec = exec || c.status == ninfer::ToolCallStatus::Complete; }
    failures += check(!exec, "output-limit call not executable");
    return failures;
}

int test_core_decoder_raw_has_no_tool_events() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract(), /*raw=*/true);
    auto events = decoder.feed(kCanonicalWeather);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    int failures = 0;
    for (const auto& e : events) {
        failures += check(std::holds_alternative<ninfer::OutputDelta>(e), "raw: only OutputDelta");
    }
    failures += check(decoder.take_tool_calls().empty(), "raw constructs no tool calls");
    auto required_contract = make_weather_contract();
    required_contract.required = true;
    ninfer::qwen_frontend::ToolCallOutputDecoder raw_required(required_contract, /*raw=*/true);
    auto raw_events = raw_required.feed(kCanonicalWeather);
    auto raw_tail = raw_required.finish(ninfer::FinishReason::StopToken);
    raw_events.insert(raw_events.end(), raw_tail.begin(), raw_tail.end());
    for (const auto& event : raw_events) {
        failures += check(std::holds_alternative<ninfer::OutputDelta>(event), "raw+required only OutputDelta");
    }
    failures += check(raw_required.take_tool_calls().empty(), "raw+required constructs no tool calls");
    failures += check(raw_required.error().has_value(), "raw+required cannot silently succeed");
    return failures;
}

int test_core_decoder_strict_closers_and_no_punctuation() {
    // `</parameter>` and `</function>` are mandatory; nothing is appended to fix punctuation.
    const std::string missing_param_close =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</function>\n</tool_call>";
    const std::string missing_function_close =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n</tool_call>";
    int failures = 0;
    for (const std::string& raw : {missing_param_close, missing_function_close}) {
        ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
        auto events = decoder.feed(raw);
        auto tail = decoder.finish(ninfer::FinishReason::StopToken);
        events.insert(events.end(), tail.begin(), tail.end());
        bool any_complete = false;
        for (const auto& e : events) {
            if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&e)) {
                any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
            }
        }
        failures += check(!any_complete, "missing required closer is not Complete");
        const auto calls = decoder.take_tool_calls();
        bool exec = false;
        for (const auto& c : calls) { exec = exec || c.status == ninfer::ToolCallStatus::Complete; }
        failures += check(!exec, "missing required closer not executable");
        // no fabricated trailing `}` in any emitted JSON
        for (const auto& c : calls) {
            failures += check(c.arguments_json != R"({"city":"Beijing"})" || c.status == ninfer::ToolCallStatus::Complete,
                              "no punctuation fabrication");
        }
    }
    return failures;
}

int test_core_decoder_per_session_index() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    auto a = decoder.feed(kCanonicalWeather);
    auto b = decoder.feed(kCanonicalWeather);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    std::vector<ninfer::OutputEvent> events = a;
    events.insert(events.end(), b.begin(), b.end());
    events.insert(events.end(), tail.begin(), tail.end());
    std::uint32_t first_index = 999, second_index = 999;
    int calls = 0;
    for (const auto& e : events) {
        if (const auto* s = std::get_if<ninfer::ToolCallStart>(&e)) {
            if (calls == 0) { first_index = s->index; } else if (calls == 1) { second_index = s->index; }
            ++calls;
        }
    }
    int failures = 0;
    failures += check(calls == 2, "two calls");
    failures += check(first_index == 0 && second_index == 1, "per-session monotonic index");
    return failures;
}

int test_core_decoder_required_needs_one_complete_tool() {
    auto contract = make_weather_contract();
    contract.required = true;
    int failures = 0;
    {
        ninfer::qwen_frontend::ToolCallOutputDecoder decoder(contract);
        auto events = decoder.feed("ordinary text without a tool call");
        auto tail = decoder.finish(ninfer::FinishReason::StopToken);
        events.insert(events.end(), tail.begin(), tail.end());
        const auto calls = decoder.take_tool_calls();
        bool any_complete = false;
        for (const auto& event : events) {
            if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
                any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
            }
        }
        for (const auto& call : calls) {
            any_complete = any_complete || call.status == ninfer::ToolCallStatus::Complete;
        }
        failures += check(!any_complete, "required plain text is not a tool");
        failures += check(calls.empty(), "required plain text produces no executable call");
        failures += check(decoder.error().has_value(), "required with no complete tool sets request-local error");
    }
    {
        ninfer::qwen_frontend::ToolCallOutputDecoder decoder(contract);
        auto events = decoder.feed(kCanonicalWeather);
        auto tail = decoder.finish(ninfer::FinishReason::StopToken);
        events.insert(events.end(), tail.begin(), tail.end());
        const auto calls = decoder.take_tool_calls();
        failures += check(calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete,
                          "required complete tool satisfies contract");
        failures += check(!decoder.error().has_value(), "required complete tool has no output error");
    }
    return failures;
}

int test_core_decoder_incomplete_prefix_matches_delta_and_is_not_executable() {
    const std::string raw =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n";
    constexpr std::string_view kExpectedPrefix = R"({"city":"Beijing")";
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::OutputLimit);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = decoder.take_tool_calls();
    int failures = 0;
    failures += check(calls.size() == 1, "incomplete call is retained as incomplete");
    if (calls.size() == 1) {
        failures += check(calls.front().status == ninfer::ToolCallStatus::Incomplete,
                          "incomplete call is not executable");
        failures += check(calls.front().arguments_json == kExpectedPrefix,
                          "incomplete arguments_json is unmodified JSON prefix without synthetic punctuation");
    }
    failures += check(join_args(events, 0) == kExpectedPrefix,
                      "incomplete ToolArgumentsDelta concatenation matches arguments_json");
    bool any_complete = false;
    bool any_incomplete = false;
    for (const auto& event : events) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
            any_incomplete = any_incomplete || end->status == ninfer::ToolCallStatus::Incomplete;
        }
    }
    failures += check(!any_complete && any_incomplete, "incomplete event status matches generated call");
    return failures;
}

ninfer::ToolCallOutputContract make_strict_weather_contract() {
    auto contract = make_weather_contract();
    contract.tools.front().strict = true;
    contract.tools.front().parameters_json = R"({
        "type":"object",
        "properties":{
            "city":{"type":"string"},
            "days":{"type":"integer"}
        },
        "required":["city","days"],
        "additionalProperties":false
    })";
    return contract;
}

std::string weather_xml(std::string_view extra_parameter = {}, bool omit_days = false,
                        std::string_view days = "2", std::string_view city = "Beijing") {
    std::string raw = "<tool_call>\n<function=get_weather>\n";
    raw += "<parameter=city>\n" + std::string(city) + "\n</parameter>\n";
    if (!omit_days) { raw += "<parameter=days>\n" + std::string(days) + "\n</parameter>\n"; }
    raw += extra_parameter;
    raw += "</function>\n</tool_call>";
    return raw;
}

bool strict_call_complete(ninfer::ToolCallOutputContract contract, const std::string& raw,
                          std::string* arguments = nullptr) {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(std::move(contract));
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = decoder.take_tool_calls();
    bool complete = calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete;
    for (const auto& event : events) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            complete = complete && end->status == ninfer::ToolCallStatus::Complete;
        }
    }
    if (arguments != nullptr && !calls.empty()) { *arguments = calls.front().arguments_json; }
    return complete;
}

int test_core_decoder_strict_schema_rechecked() {
    int failures = 0;
    std::string arguments;
    failures += check(strict_call_complete(make_strict_weather_contract(), weather_xml(), &arguments),
                      "strict schema-conforming call completes");
    if (!arguments.empty()) {
        failures += check(arguments.find("\"days\":2") != std::string::npos,
                          "strict integer parameter has JSON integer type");
    } else {
        failures += check(false, "strict complete call has arguments");
    }
    failures += check(!strict_call_complete(make_strict_weather_contract(), weather_xml({}, true)),
                      "strict missing required parameter rejected");
    failures += check(!strict_call_complete(
                          make_strict_weather_contract(),
                          weather_xml("<parameter=unknown>\nx\n</parameter>\n")),
                      "strict unknown parameter rejected");
    failures += check(!strict_call_complete(make_strict_weather_contract(), weather_xml({}, false, "two")),
                      "strict wrong parameter type rejected");
    failures += check(!strict_call_complete(make_strict_weather_contract(), weather_xml({}, false, "1.5")),
                      "strict integer rejects non-integer number");
    failures += check(!strict_call_complete(
                          make_strict_weather_contract(),
                          weather_xml("<parameter=unknown>\nx\n</parameter>\n")),
                      "strict additionalProperties=false rejects extra parameter");
    return failures;
}

int test_core_decoder_non_strict_keeps_upstream_basic_semantics() {
    auto contract = make_strict_weather_contract();
    contract.tools.front().strict = false;
    const std::string raw = weather_xml("<parameter=unknown>\nx\n</parameter>\n", true, "two");
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(contract);
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = decoder.take_tool_calls();
    int failures = 0;
    failures += check(calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete,
                      "non-strict schema is not rechecked");
    if (calls.size() == 1) {
        failures += check(calls.front().arguments_json.find("\"unknown\":\"x\"") != std::string::npos,
                          "non-strict unknown parameter keeps basic semantics");
        failures += check(calls.front().arguments_json.find("\"city\":\"Beijing\"") != std::string::npos,
                          "non-strict string parameter keeps basic semantics");
    }
    return failures;
}

// Non-strict declared tools keep the JSON types the checkpoint emitted: only a schema that admits
// a string keeps the raw payload; every other value is a JSON literal, with a string fallback.
int test_core_decoder_non_strict_parses_json_literal_types() {
    ninfer::ToolCallOutputContract contract;
    ninfer::ToolDeclaration tool;
    tool.name = "record";
    tool.strict = false;
    tool.parameters_json = R"({
        "type":"object",
        "properties":{
            "days":{"type":"integer"},
            "flag":{"type":"boolean"},
            "nothing":{"type":"null"},
            "items":{"type":"array"},
            "meta":{"type":"object"},
            "city":{"type":"string"}
        }
    })";
    contract.tools.push_back(tool);
    const std::string raw =
        "<tool_call>\n<function=record>\n"
        "<parameter=days>\n2\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=nothing>\nnull\n</parameter>\n"
        "<parameter=items>\n[1,2]\n</parameter>\n"
        "<parameter=meta>\n{\"a\":1}\n</parameter>\n"
        "<parameter=city>\nBeijing\n</parameter>\n"
        "</function>\n</tool_call>";
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(contract);
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = decoder.take_tool_calls();
    int failures = 0;
    failures += check(calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete,
                      "non-strict typed call completes");
    if (calls.size() == 1) {
        const auto arguments = nlohmann::json::parse(calls.front().arguments_json, nullptr, false);
        failures += check(!arguments.is_discarded() && arguments.is_object(),
                          "non-strict arguments are a JSON object");
        if (arguments.is_object()) {
            failures += check(arguments.contains("days") && arguments["days"].is_number_integer() &&
                                  arguments["days"] == 2,
                              "non-strict integer parameter keeps JSON integer type");
            failures += check(arguments.contains("flag") && arguments["flag"].is_boolean() &&
                                  arguments["flag"] == true,
                              "non-strict boolean parameter keeps JSON boolean type");
            failures += check(arguments.contains("nothing") && arguments["nothing"].is_null(),
                              "non-strict null parameter keeps JSON null type");
            failures += check(arguments.contains("items") && arguments["items"].is_array() &&
                                  arguments["items"] == nlohmann::json::parse("[1,2]"),
                              "non-strict array parameter keeps JSON array type");
            failures += check(arguments.contains("meta") && arguments["meta"].is_object() &&
                                  arguments["meta"] == nlohmann::json::parse(R"({"a":1})"),
                              "non-strict object parameter keeps JSON object type");
            failures += check(arguments.contains("city") && arguments["city"].is_string() &&
                                  arguments["city"] == "Beijing",
                              "non-strict pure string parameter stays a JSON string");
        }
    }
    return failures;
}

int test_core_decoder_duplicate_parameter_never_complete() {
    const std::string raw =
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nBeijing\n</parameter>\n"
        "<parameter=city>\nShanghai\n</parameter>\n"
        "</function>\n</tool_call>";
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_weather_contract());
    auto events = decoder.feed(raw);
    auto tail = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = decoder.take_tool_calls();
    int failures = 0;
    bool any_complete = calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Complete;
    for (const auto& event : events) {
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            any_complete = any_complete || end->status == ninfer::ToolCallStatus::Complete;
        }
    }
    failures += check(!any_complete, "duplicate parameter cannot be Complete");
    failures += check(calls.size() == 1 && calls.front().status == ninfer::ToolCallStatus::Incomplete,
                      "duplicate parameter produces Incomplete");
    if (calls.size() == 1) {
        failures += check(join_args(events, 0) == calls.front().arguments_json,
                          "duplicate incomplete delta concatenation matches arguments_json");
    }
    return failures;
}

// ---- BFCL JSON answer arrays must produce structured core output, never content ----

ninfer::ToolCallOutputContract make_answer_array_contract() {
    ninfer::ToolCallOutputContract contract;
    ninfer::ToolDeclaration tool;
    tool.name = "get_forecast";
    tool.strict = false;
    tool.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"]})";
    contract.tools.push_back(tool);
    return contract;
}

// BFCL delivers the whole answer plan as a JSON array of groups; the first group is a list of
// Qwen tool-call strings. The relaxed dialect has no '>' after the function name and bare tags.
std::string answer_array_text() {
    const std::string first =
        "<tool_call>\n<function=get_forecast>\n<parameter=city>\nBeijing\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";
    const std::string second =
        "<tool_call>\n<function=get_forecast\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n<parameter=undeclared>\nignored\n</parameter=\n"
        "</function>\n</tool_call>";
    nlohmann::json answer = nlohmann::json::array();
    answer.push_back(nlohmann::json::array({first, second}));
    answer.push_back(nlohmann::json::array({std::string()}));
    return answer.dump(2);
}

int test_answer_array_produces_structured_calls() {
    const std::string text = answer_array_text();
    int failures           = 0;

    ninfer::qwen_frontend::ToolCallOutputDecoder whole(make_answer_array_contract());
    auto events = whole.feed(text);
    auto tail   = whole.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    const auto calls = whole.take_tool_calls();

    failures += check(calls.size() == 2, "answer array yields two structured calls");
    failures += check(!whole.error().has_value(), "answer array has no output error");
    if (calls.size() == 2) {
        const auto first  = nlohmann::json::parse(calls[0].arguments_json, nullptr, false);
        const auto second = nlohmann::json::parse(calls[1].arguments_json, nullptr, false);
        failures += check(calls[0].name == "get_forecast" && calls[1].name == "get_forecast",
                          "answer array calls keep the declared name");
        failures += check(calls[0].status == ninfer::ToolCallStatus::Complete &&
                              calls[1].status == ninfer::ToolCallStatus::Complete,
                          "answer array calls are Complete");
        failures += check(!first.is_discarded() && first.is_object() &&
                              first["city"] == "Beijing" && first["days"] == 2,
                          "answer array keeps typed declarative arguments");
        failures += check(!second.is_discarded() && second.is_object() &&
                              second["city"] == "Paris" && second["days"] == 3 &&
                              !second.contains("undeclared"),
                          "answer array filters undeclared parameters");
    }

    bool leaked       = false;
    bool complete_end = false;
    for (const auto& event : events) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) {
            leaked = leaked || delta->text.find("<tool_call>") != std::string::npos ||
                     delta->text.find("get_forecast") != std::string::npos ||
                     delta->text.find('[') != std::string::npos;
        }
        if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            complete_end = complete_end || end->status == ninfer::ToolCallStatus::Complete;
        }
    }
    failures += check(complete_end, "answer array emits ToolCallEnd(Complete)");
    failures += check(!leaked, "answer array is never published as content");

    ninfer::qwen_frontend::ToolCallOutputDecoder chunked(make_answer_array_contract());
    (void)run_chunks(chunked, text, {1, 2, 5, 13, 40, 97, 210});
    failures += check(chunked.take_tool_calls() == calls,
                      "chunked answer array yields identical structured calls");
    return failures;
}

int test_answer_array_ordinary_json_text_stays_content() {
    const std::string text = R"([{"city":"Beijing"},{"city":"Paris"}])";
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_answer_array_contract());
    auto events = decoder.feed(text);
    auto tail   = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    std::string content;
    bool tool_event = false;
    for (const auto& event : events) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) { content += delta->text; }
        else { tool_event = true; }
    }
    int failures = 0;
    failures += check(!tool_event && decoder.take_tool_calls().empty(),
                      "ordinary JSON text produces no tool call");
    failures += check(content == text, "ordinary JSON text passes through unchanged");
    return failures;
}

int test_answer_array_without_tools_stays_content() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(ninfer::ToolCallOutputContract{});
    const std::string text = answer_array_text();
    auto events = decoder.feed(text);
    auto tail   = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    std::string content;
    bool tool_event = false;
    for (const auto& event : events) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) { content += delta->text; }
        else { tool_event = true; }
    }
    int failures = 0;
    failures += check(!tool_event && decoder.take_tool_calls().empty(),
                      "no declared tools: answer array stays content");
    failures += check(content == text, "no declared tools: all bytes pass through");
    return failures;
}

int test_answer_array_raw_stays_content() {
    ninfer::qwen_frontend::ToolCallOutputDecoder decoder(make_answer_array_contract(), /*raw=*/true);
    const std::string text = answer_array_text();
    auto events = decoder.feed(text);
    auto tail   = decoder.finish(ninfer::FinishReason::StopToken);
    events.insert(events.end(), tail.begin(), tail.end());
    std::string content;
    bool tool_event = false;
    for (const auto& event : events) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) { content += delta->text; }
        else { tool_event = true; }
    }
    int failures = 0;
    failures += check(!tool_event && decoder.take_tool_calls().empty(),
                      "raw=true: answer array constructs no tool calls");
    failures += check(content == text, "raw=true: all bytes pass through");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_incremental_filter_valid_tool();
    failures += test_incremental_filter_fallback();
    failures += test_incremental_filter_drops_truncated_call();
    failures += test_tool_call_stream_filter_is_no_leak_projection();
    failures += test_core_decoder_streaming_chunks_match_whole_string();
    failures += test_core_decoder_output_event_order();
    failures += test_core_decoder_undeclared_tool_not_executable();
    failures += test_core_decoder_incomplete_on_output_limit();
    failures += test_core_decoder_raw_has_no_tool_events();
    failures += test_core_decoder_strict_closers_and_no_punctuation();
    failures += test_core_decoder_per_session_index();
    failures += test_core_decoder_required_needs_one_complete_tool();
    failures += test_core_decoder_incomplete_prefix_matches_delta_and_is_not_executable();
    failures += test_core_decoder_strict_schema_rechecked();
    failures += test_core_decoder_non_strict_keeps_upstream_basic_semantics();
    failures += test_core_decoder_non_strict_parses_json_literal_types();
    failures += test_core_decoder_duplicate_parameter_never_complete();
    failures += test_answer_array_produces_structured_calls();
    failures += test_answer_array_ordinary_json_text_stays_content();
    failures += test_answer_array_without_tools_stays_content();
    failures += test_answer_array_raw_stays_content();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
