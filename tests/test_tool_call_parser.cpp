#include "serve/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

int test_single_call() {
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output("Calling weather.\n"
                                                   "<tool_call>\n"
                                                   "<function=get_weather>\n"
                                                   "<parameter=city>\nParis\n</parameter>\n"
                                                   "<parameter=days>\n2\n</parameter>\n"
                                                   "</function>\n"
                                                   "</tool_call>",
                                                   64);

    int failures = 0;
    failures += check(parsed.is_tool_call_response, "single call parsed as tool response");
    failures += check(parsed.content == "Calling weather.", "content prefix trimmed");
    failures += check(parsed.tool_calls.size() == 1, "one parsed call");
    failures += check(parsed.tool_calls[0].id.rfind("call_", 0) == 0, "generated call id prefix");
    failures += check(parsed.tool_calls[0].name == "get_weather", "function name parsed");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args.at("city") == "Paris", "string parameter parsed");
    failures += check(args.at("days") == 2, "number parameter parsed");
    return failures;
}

int test_multiple_calls_and_json_values() {
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n"
        "<function=first>\n"
        "<parameter=payload>\n{\"ok\":true,\"items\":[1,2]}\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=second>\n"
        "<parameter=value>\nplain text\n</parameter>\n"
        "</function>\n"
        "</tool_call>",
        64);

    int failures = 0;
    failures += check(parsed.is_tool_call_response, "multiple calls parsed as tool response");
    failures += check(parsed.tool_calls.size() == 2, "two parsed calls");
    failures += check(parsed.tool_calls[0].name == "first", "first call name");
    failures += check(parsed.tool_calls[1].name == "second", "second call name");
    const Json first = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(first.at("payload").at("ok") == true, "object parameter bool");
    failures += check(first.at("payload").at("items").at(1) == 2, "object parameter array");
    const Json second = Json::parse(parsed.tool_calls[1].arguments_json);
    failures += check(second.at("value") == "plain text", "plain text parameter string");
    return failures;
}

int test_python_literal_parameters() {
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output("<tool_call>\n"
                                                   "<function=lockDoors>\n"
                                                   "<parameter=door>\ndriver\n</parameter>\n"
                                                   "<parameter=unlock>\nFalse\n</parameter>\n"
                                                   "<parameter=enabled>\nTrue\n</parameter>\n"
                                                   "<parameter=note>\nNone\n</parameter>\n"
                                                   "</function>\n"
                                                   "</tool_call>",
                                                   64);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "python literals parsed as tool response");
    failures += check(parsed.tool_calls.size() == 1, "python literal call count");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args.at("door") == "driver", "string parameter still parses");
    failures += check(args.at("unlock").is_boolean() && args.at("unlock") == false,
                      "False is a boolean, not the string \"False\"");
    failures += check(args.at("enabled").is_boolean() && args.at("enabled") == true,
                      "True is a boolean");
    failures += check(args.at("note").is_null(), "None is null");
    return failures;
}

int test_schema_typed_string_parameters() {
    ninfer::serve::GenerationRequest request;
    request.tools.push_back({"estimate_distance", "", R"({
        "type": "object",
        "properties": {
            "cityA": {"type": "string"},
            "cityB": {"type": "string"},
            "active": {"type": "boolean"}
        }
    })", "", false});
    request.tool_choice.mode = ninfer::serve::ToolChoiceMode::Auto;
    const ninfer::serve::ToolArgumentTypeContracts contracts =
        ninfer::serve::build_tool_argument_type_contracts(request);
    int failures = 0;
    failures += check(contracts.tools.size() == 1, "one compiled tool contract");
    failures += check(contracts.tools[0].parameters.size() == 3, "three compiled parameters");

    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output("<tool_call>\n"
                                                   "<function=estimate_distance>\n"
                                                   "<parameter=cityA>\n94016\n</parameter>\n"
                                                   "<parameter=cityB>\n83214\n</parameter>\n"
                                                   "<parameter=active>\nFalse\n</parameter>\n"
                                                   "</function>\n"
                                                   "</tool_call>",
                                                   64, contracts);
    failures += check(parsed.is_tool_call_response, "typed call parsed");
    const Json args = Json::parse(parsed.tool_calls.at(0).arguments_json);
    failures += check(args.at("cityA").is_string() && args.at("cityA") == "94016",
                      "string-typed numeric value stays a string");
    failures += check(args.at("cityB").is_string() && args.at("cityB") == "83214",
                      "second string-typed numeric value stays a string");
    failures += check(args.at("active").is_boolean() && args.at("active") == false,
                      "boolean-typed False is boolean");

    // Without a contract the legacy decode still promotes an unquoted number.
    const ninfer::serve::ParsedToolCallOutput legacy =
        ninfer::serve::parse_qwen_tool_call_output("<tool_call>\n"
                                                   "<function=estimate_distance>\n"
                                                   "<parameter=cityA>\n94016\n</parameter>\n"
                                                   "</function>\n"
                                                   "</tool_call>",
                                                   64);
    const Json legacy_args = Json::parse(legacy.tool_calls.at(0).arguments_json);
    failures += check(legacy_args.at("cityA").is_number(), "legacy decode keeps JSON number");
    return failures;
}

int test_malformed_falls_back_to_text() {
    const std::string text = "<tool_call>\n<function=get_weather>\n";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!parsed.is_tool_call_response, "malformed xml is not tool response");
    failures += check(parsed.content == text, "malformed xml preserved as text");
    failures += check(parsed.tool_calls.empty(), "malformed xml has no calls");
    return failures;
}

int test_truncated_tool_call_is_dropped() {
    const std::string text = "Now I'll write the file.\n\n"
                             "<tool_call>\n"
                             "<function=write>\n"
                             "<parameter=filePath>\n/tmp/x.html\n</parameter>\n"
                             "<parameter=content>\n<!doctype html>\n<html";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64, {}, /*drop_unterminated=*/true);
    int failures = 0;
    failures += check(!parsed.is_tool_call_response, "truncated call is not a tool response");
    failures += check(parsed.unterminated_tool_call, "truncated call is flagged unterminated");
    failures += check(parsed.content == "Now I'll write the file.",
                      "truncated call content keeps only the text before <tool_call>");
    failures += check(parsed.tool_calls.empty(), "truncated call yields no calls");
    return failures;
}

int test_truncated_tail_after_complete_call_is_dropped() {
    const std::string text = "<tool_call>\n<function=first>\n</function>\n</tool_call>\n"
                             "<tool_call>\n<function=second>\n<parameter=a>\nv\n</parameter>\n";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64, {}, /*drop_unterminated=*/true);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "complete leading call survives");
    failures += check(parsed.tool_calls.size() == 1, "exactly the complete call is kept");
    failures += check(parsed.tool_calls[0].name == "first", "kept call is the leading one");
    failures += check(parsed.unterminated_tool_call, "dangling tail is flagged unterminated");
    return failures;
}

int test_suffix_after_tool_falls_back_to_text() {
    const std::string text = "<tool_call>\n"
                             "<function=get_weather>\n"
                             "<parameter=city>\nParis\n</parameter>\n"
                             "</function>\n"
                             "</tool_call>\n"
                             "extra answer";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!parsed.is_tool_call_response, "non-whitespace suffix falls back to text");
    failures += check(parsed.content == text, "suffix fallback preserves text");
    return failures;
}

int test_configured_name_limit() {
    const std::string name(128, 'a');
    const std::string text = "<tool_call>\n<function=" + name + ">\n</function>\n</tool_call>";

    const ninfer::serve::ParsedToolCallOutput anthropic =
        ninfer::serve::parse_qwen_tool_call_output(text, 128);
    const ninfer::serve::ParsedToolCallOutput openai =
        ninfer::serve::parse_qwen_tool_call_output(text, 64);
    const std::string too_long_text =
        "<tool_call>\n<function=" + std::string(129, 'a') + ">\n</function>\n</tool_call>";
    const ninfer::serve::ParsedToolCallOutput too_long =
        ninfer::serve::parse_qwen_tool_call_output(too_long_text, 128);

    int failures = 0;
    failures += check(anthropic.is_tool_call_response && anthropic.tool_calls.size() == 1 &&
                          anthropic.tool_calls[0].name == name,
                      "128-character name accepted with Anthropic limit");
    failures +=
        check(!openai.is_tool_call_response, "128-character name rejected with OpenAI limit");
    failures +=
        check(!too_long.is_tool_call_response, "129-character name rejected with Anthropic limit");
    return failures;
}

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

// The oracle cases below are independently written (not transcribed) from the Qwen tool-call
// grammar, informed by Neroued/ninfer commit 40dec5ff
// (tests/models/common/qwen/test_tool_call_parser.cpp, Apache-2.0). Expected values come from that
// grammar, never from this repository's parser output. The Flash-Next dialect cases extend the
// oracle to the relaxed framing this checkpoint emits. Note that
// test_oracle_incomplete_header_is_not_a_call expects a text fallback here, whereas the upstream
// analogue surfaces a request error; this fork's contract has no such request-error path.

ninfer::serve::ToolArgumentTypeContracts make_oracle_contract(
    const std::string& tool, const std::vector<std::pair<std::string, bool>>& parameters) {
    Json properties = Json::object();
    Json required   = Json::array();
    for (const auto& [name, string_typed] : parameters) {
        properties[name] = Json{{"type", string_typed ? "string" : "integer"}};
        required.push_back(name);
    }
    ninfer::serve::GenerationRequest request;
    request.tools.push_back({tool, "",
                             Json{{"type", "object"}, {"properties", properties},
                                  {"required", required}}
                                 .dump(),
                             "", false});
    request.tool_choice.mode = ninfer::serve::ToolChoiceMode::Auto;
    return ninfer::serve::build_tool_argument_type_contracts(request);
}

int test_oracle_typed_values_and_whitespace() {
    const auto contracts = make_oracle_contract(
        "configure", {{"content", true}, {"truthy", false}, {"nullish", false}, {"windows", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n"
        "<function=configure>\n"
        "<parameter=content>\n  {\"x\":1}\n\n</parameter>\n"
        "<parameter=truthy>\ntrue\n</parameter>\n"
        "<parameter=nullish>\nnull\n</parameter>\n"
        "<parameter=windows>\r\n  value  \r\n</parameter>\n"
        "</function>\n"
        "</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "oracle: typed call recognized");
    failures += check(parsed.tool_calls.size() == 1, "oracle: one call");
    if (parsed.tool_calls.size() != 1) { return failures; }
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args.at("content").is_string() && args.at("content") == "  {\"x\":1}\n",
                      "oracle: JSON-looking content stays a string under string contract");
    failures += check(args.at("truthy") == true, "oracle: JSON boolean");
    failures += check(args.at("nullish").is_null(), "oracle: JSON null");
    failures += check(args.at("windows") == "  value  ", "oracle: CRLF framing removed");
    return failures;
}

int test_oracle_nested_parameter_text() {
    const auto contracts = make_oracle_contract("bash", {{"command", true}});
    const std::string command = "pattern='<parameter=inner>' then echo '<tool_call>'";
    const Json encoded        = Json(command);
    const std::string text =
        "<tool_call>\n<function=bash>\n<parameter=command>\n" + command +
        "\n</parameter>\n</function>\n</tool_call>";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "oracle: nested markers are literal payload");
    if (!parsed.is_tool_call_response) { return failures; }
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args.at("command") == encoded, "oracle: nested markers round-trip verbatim");
    return failures;
}

int test_oracle_incomplete_header_is_not_a_call() {
    const std::string text = "prefix  \n<tool_call>\n<function=missing>";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64);
    int failures = 0;
    failures += check(!parsed.is_tool_call_response, "oracle: incomplete header is text");
    failures += check(parsed.content == text, "oracle: incomplete header keeps all bytes");
    return failures;
}

int test_dialect_newline_framing() {
    const auto contracts = make_oracle_contract("get_weather", {{"city", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=get_weather\n<parameter=city\nParis\n</parameter>\n"
        "</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: newline framing parsed");
    if (!parsed.is_tool_call_response) { return failures; }
    failures += check(parsed.tool_calls.size() == 1, "dialect: one call");
    failures += check(parsed.tool_calls[0].name == "get_weather", "dialect: function name");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"city", "Paris"}}, "dialect: string-typed city argument");
    failures += check(parsed.content.empty(), "dialect: tool XML withheld from content");
    return failures;
}

int test_dialect_value_wrapper_and_closer() {
    const auto contracts = make_oracle_contract("get_weather", {{"city", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=get_weather\n<parameter=city\nvalue=\"Paris\"\n"
        "</parameter=\n</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: value wrapper parsed");
    if (!parsed.is_tool_call_response) { return failures; }
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"city", "Paris"}}, "dialect: value=\"...\" unwrapped");
    return failures;
}

int test_dialect_bare_parameter_tag() {
    const auto contracts = make_oracle_contract("mkdir", {{"dir_name", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=mkdir>\n<dir_name>\ntemp\n</parameter=\n"
        "</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: bare parameter tag parsed");
    if (!parsed.is_tool_call_response) { return failures; }
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"dir_name", "temp"}}, "dialect: bare tag argument");
    return failures;
}

int test_dialect_draft_decorated_name() {
    const auto contracts = make_oracle_contract("get_weather", {{"city", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=call:default:call:get_weather:call:get_weather:0>\n"
        "<parameter=city>\nParis\n</parameter=\n</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: decorated name parsed");
    if (!parsed.is_tool_call_response) { return failures; }
    failures += check(parsed.tool_calls[0].name == "get_weather", "dialect: declared name recovered");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"city", "Paris"}}, "dialect: recovered call arguments");
    return failures;
}

int test_dialect_drops_undeclared_parameters() {
    const auto contracts = make_oracle_contract("get_weather", {{"city", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=get_weather\n<parameter=city: Paris\n</parameter>\n"
        "<parameter=example_parameter_1\nvalue_1\n</parameter>\n</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: example params skipped");
    if (!parsed.is_tool_call_response) { return failures; }
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"city", "Paris"}}, "dialect: only declared parameters survive");
    return failures;
}

int test_dialect_answer_array() {
    const auto contracts = make_oracle_contract("mkdir", {{"dir_name", true}});
    const std::string text =
        "[\n  [\n    \"<tool_call>\\n<function=mkdir>\\n<dir_name>\\ntemp\\n</parameter=\\n"
        "</function>\\n</tool_call>\"\n  ],\n  [\n    \"\"\n  ]\n]";
    const ninfer::serve::ParsedToolCallOutput parsed =
        ninfer::serve::parse_qwen_tool_call_output(text, 64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response, "dialect: BFCL answer array unwrapped");
    if (!parsed.is_tool_call_response) { return failures; }
    failures += check(parsed.tool_calls.size() == 1, "dialect: first answer group only");
    failures += check(parsed.tool_calls[0].name == "mkdir", "dialect: answer array call name");
    const Json args = Json::parse(parsed.tool_calls[0].arguments_json);
    failures += check(args == Json{{"dir_name", "temp"}}, "dialect: answer array arguments");
    failures += check(parsed.content.empty(), "dialect: answer array withheld from content");
    return failures;
}

int test_dialect_multiple_calls() {
    const auto contracts = make_oracle_contract("get_weather", {{"city", true}});
    const ninfer::serve::ParsedToolCallOutput parsed = ninfer::serve::parse_qwen_tool_call_output(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>\n<tool_call>\n<function=get_weather\n<parameter=city\nRome\n"
        "</parameter=\n</function>\n</tool_call>",
        64, contracts);
    int failures = 0;
    failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 2,
                      "dialect: canonical and relaxed calls both parsed");
    if (parsed.tool_calls.size() != 2) { return failures; }
    const Json first  = Json::parse(parsed.tool_calls[0].arguments_json);
    const Json second = Json::parse(parsed.tool_calls[1].arguments_json);
    failures += check(first == Json{{"city", "Paris"}}, "dialect: first call arguments");
    failures += check(second == Json{{"city", "Rome"}}, "dialect: second call arguments");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_single_call();
    failures += test_multiple_calls_and_json_values();
    failures += test_python_literal_parameters();
    failures += test_schema_typed_string_parameters();
    failures += test_malformed_falls_back_to_text();
    failures += test_truncated_tool_call_is_dropped();
    failures += test_truncated_tail_after_complete_call_is_dropped();
    failures += test_suffix_after_tool_falls_back_to_text();
    failures += test_configured_name_limit();
    failures += test_incremental_filter_valid_tool();
    failures += test_incremental_filter_fallback();
    failures += test_incremental_filter_drops_truncated_call();
    failures += test_oracle_typed_values_and_whitespace();
    failures += test_oracle_nested_parameter_text();
    failures += test_oracle_incomplete_header_is_not_a_call();
    failures += test_dialect_newline_framing();
    failures += test_dialect_value_wrapper_and_closer();
    failures += test_dialect_bare_parameter_tag();
    failures += test_dialect_draft_decorated_name();
    failures += test_dialect_drops_undeclared_parameters();
    failures += test_dialect_answer_array();
    failures += test_dialect_multiple_calls();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
