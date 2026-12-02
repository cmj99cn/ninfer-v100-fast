#include "frontend/qwen_tool_call_grammar.h"
#include "text/grammar.h"

#include <ninfer/types.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

namespace {

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check(bool condition, const std::string& message) { return condition ? 0 : fail(message); }

bool allowed(const std::vector<std::uint32_t>& mask, std::int32_t token) {
    return (mask.at(static_cast<std::size_t>(token) / 32) & (1u << (static_cast<std::size_t>(token) % 32))) != 0;
}

std::int32_t token_id(const std::vector<std::string>& vocabulary, std::string_view piece) {
    const auto found = std::find(vocabulary.begin(), vocabulary.end(), piece);
    if (found == vocabulary.end()) { throw std::runtime_error("test vocabulary is missing token"); }
    return static_cast<std::int32_t>(std::distance(vocabulary.begin(), found));
}

std::vector<std::string> make_vocabulary() {
    std::vector<std::string> vocabulary = {
        "<", ">", "function", "parameter", "=", "get_weather", "city", "</", "tool_call", "\n", "Beijing",
        "<tool_call>", "<function=", "<parameter=", "</parameter>", "</function>", "</tool_call>", "unknown", "special", ",",
        "</parameter=",
    };
    vocabulary.emplace_back();
    return vocabulary;
}

ninfer::ToolCallOutputContract make_contract() {
    ninfer::ToolCallOutputContract contract;
    contract.required = true;
    contract.tools.push_back(ninfer::ToolDeclaration{
        .name = "get_weather",
        .parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})",
    });
    return contract;
}

std::vector<std::int32_t> canonical_call(const std::vector<std::string>& vocabulary) {
    const std::vector<std::string_view> pieces = {
        "<tool_call>", "\n", "<function=", "get_weather", ">", "\n",
        "<parameter=", "city", ">", "\n", "Beijing", "\n", "</parameter>", "\n", "</function>", "\n", "</tool_call>",
    };
    std::vector<std::int32_t> tokens;
    tokens.reserve(pieces.size());
    for (std::string_view piece : pieces) { tokens.push_back(token_id(vocabulary, piece)); }
    return tokens;
}

std::vector<std::uint32_t> current_masks(ninfer::text::GrammarSession& session) {
    std::vector<std::uint32_t> mask(session.mask_words(), 0xFFFFFFFFU);
    (void)session.masks(std::span<const std::int32_t>{}, std::span<std::uint32_t>(mask));
    return mask;
}

int test_basic_tool_grammar_forces_qwen_xml_frame() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    const ninfer::ToolCallOutputContract contract = make_contract();
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);

    failures += check(session->mask_words() == (vocabulary.size() + 31) / 32, "mask words are (vocab + 31) / 32");
    const std::vector<std::uint32_t> initial = current_masks(*session);
    const std::int32_t less_than = token_id(vocabulary, "<");
    const std::int32_t tool_call = token_id(vocabulary, "<tool_call>");
    const std::int32_t function_open = token_id(vocabulary, "<function=");
    const std::int32_t parameter_open = token_id(vocabulary, "<parameter=");
    const std::int32_t newline = token_id(vocabulary, "\n");
    const std::int32_t greater_than = token_id(vocabulary, ">");
    const std::int32_t close = token_id(vocabulary, "</");
    const std::int32_t get_weather = token_id(vocabulary, "get_weather");
    const std::int32_t city = token_id(vocabulary, "city");
    const std::int32_t beijing = token_id(vocabulary, "Beijing");
    const std::int32_t special = token_id(vocabulary, "special");

    failures += check(allowed(initial, less_than) || allowed(initial, tool_call), "tool opening is allowed");
    failures += check(!allowed(initial, function_open), "function cannot start before tool_call");
    failures += check(!allowed(initial, parameter_open), "parameter cannot start before function");
    failures += check(!allowed(initial, newline), "newline cannot replace tool_call");
    failures += check(!allowed(initial, greater_than), "> cannot close an unopened token");
    failures += check(!allowed(initial, close), "closing markup cannot start before tool_call");
    failures += check(!allowed(initial, get_weather), "tool name cannot precede function opener");
    failures += check(!allowed(initial, city), "parameter name cannot precede parameter opener");
    failures += check(!allowed(initial, beijing), "value cannot precede parameter opener");
    failures += check(!allowed(initial, eos), "EOS is disallowed before a complete tool call");
    failures += check(!allowed(initial, special), "special tokens are disallowed");

    const std::vector<std::int32_t> call = canonical_call(vocabulary);
    const std::vector<std::int32_t> prefix(call.begin(), call.begin() + 4);
    std::vector<std::uint32_t> prefix_masks((prefix.size() + 1) * session->mask_words(), 0xFFFFFFFFU);
    (void)session->masks(std::span<const std::int32_t>(prefix), std::span<std::uint32_t>(prefix_masks));
    const std::vector<std::uint32_t> before_function_close(prefix_masks.begin() + prefix.size() * session->mask_words(), prefix_masks.end());
    failures += check(allowed(before_function_close, greater_than), "<function=name requires >");
    failures += check(!allowed(before_function_close, newline), "newline cannot replace > after function name");
    failures += check(!allowed(before_function_close, city), "city cannot precede parameter opener");
    session->discard();

    session->accept(std::span<const std::int32_t>(call));
    session->confirm();
    const std::vector<std::uint32_t> complete = current_masks(*session);
    failures += check(allowed(complete, eos), "EOS is allowed after a complete tool call");
    failures += check(!allowed(complete, beijing), "no ordinary token is allowed after completion");
    session->discard();

    return failures;
}

int test_basic_tool_grammar_temporary_lookahead_does_not_mutate() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, make_contract(), "", "", std::nullopt);
    const std::vector<std::int32_t> call = canonical_call(vocabulary);
    session->accept(std::span<const std::int32_t>(call.data(), 8));
    session->confirm();

    const std::vector<std::uint32_t> before = current_masks(*session);
    const std::int32_t greater_than = token_id(vocabulary, ">");
    const std::int32_t newline = token_id(vocabulary, "\n");
    const std::int32_t drafts[] = {greater_than};
    std::vector<std::uint32_t> lookahead(2 * session->mask_words(), 0xFFFFFFFFU);
    (void)session->masks(std::span<const std::int32_t>(drafts, 1), std::span<std::uint32_t>(lookahead));
    failures += check(allowed(std::vector<std::uint32_t>(lookahead.begin(), lookahead.begin() + session->mask_words()), greater_than),
                      "draft > is allowed at parameter close");
    failures += check(allowed(std::vector<std::uint32_t>(lookahead.begin() + session->mask_words(), lookahead.end()), newline),
                      "lookahead exposes state after simulated >");
    const std::vector<std::uint32_t> after = current_masks(*session);
    failures += check(before == after, "temporary lookahead does not mutate matcher");
    session->discard();
    return failures;
}

int test_raw_malformed_tool_frame_cannot_be_accepted() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, make_contract(), "", "", std::nullopt);
    session->accept(token_id(vocabulary, "<tool_call>"));
    session->accept(token_id(vocabulary, "\n"));
    session->accept(token_id(vocabulary, "<function="));
    session->accept(token_id(vocabulary, "get_weather"));
    bool rejected = false;
    try {
        session->accept(token_id(vocabulary, "\n"));
    } catch (const std::logic_error&) {
        rejected = true;
    }
    failures += check(rejected, "raw malformed <function=name without > cannot be accepted");
    session->discard();
    return failures;
}

int test_strict_tool_grammar_uses_schema() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    ninfer::ToolCallOutputContract contract = make_contract();
    contract.tools.at(0).strict = true;
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    const std::vector<std::int32_t> call = canonical_call(vocabulary);
    session->accept(std::span<const std::int32_t>(call));
    session->confirm();
    failures += check(allowed(current_masks(*session), eos), "strict schema accepts schema-conforming canonical call");
    session->discard();
    return failures;
}

// A tool that declares `parameters_json` must be constrained by that schema even when the caller
// leaves `strict=false`. Otherwise the basic fallback lets the model spell an arbitrary parameter
// name, so the observed `<parameter=city=Beijing,,,,...` run-away is accepted and the request only
// ends at the output limit.
int test_declared_schema_constrains_parameter_names_and_uniqueness() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    const ninfer::ToolCallOutputContract contract = make_contract();
    const std::int32_t tool_call = token_id(vocabulary, "<tool_call>");
    const std::int32_t newline = token_id(vocabulary, "\n");
    const std::int32_t function_open = token_id(vocabulary, "<function=");
    const std::int32_t get_weather = token_id(vocabulary, "get_weather");
    const std::int32_t greater_than = token_id(vocabulary, ">");
    const std::int32_t parameter_open = token_id(vocabulary, "<parameter=");
    const std::int32_t city = token_id(vocabulary, "city");
    const std::int32_t unknown = token_id(vocabulary, "unknown");
    const std::int32_t equals = token_id(vocabulary, "=");
    const std::int32_t comma = token_id(vocabulary, ",");
    const std::int32_t beijing = token_id(vocabulary, "Beijing");
    const std::int32_t parameter_close = token_id(vocabulary, "</parameter>");
    const std::int32_t parameter_close_eq = token_id(vocabulary, "</parameter=");
    const std::int32_t function_close = token_id(vocabulary, "</function>");
    const std::int32_t tool_close = token_id(vocabulary, "</tool_call>");

    const std::vector<std::int32_t> header = {tool_call, newline, function_open, get_weather,
                                              greater_than, newline, parameter_open};
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    session->accept(std::span<const std::int32_t>(header));
    session->confirm();
    std::vector<std::uint32_t> mask = current_masks(*session);
    failures += check(allowed(mask, city), "declared schema allows the declared parameter name");
    failures += check(!allowed(mask, unknown), "declared schema rejects an undeclared parameter name");
    failures += check(!allowed(mask, equals), "declared schema rejects '=' inside a parameter name");
    failures += check(!allowed(mask, comma), "declared schema rejects ',' inside a parameter name");
    session->discard();

    std::unique_ptr<ninfer::text::GrammarSession> name_session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    name_session->accept(std::span<const std::int32_t>(header));
    name_session->confirm();
    name_session->accept(city);
    name_session->confirm();
    mask = current_masks(*name_session);
    failures += check(!allowed(mask, equals), "declared schema cannot leave the parameter name for a raw value");
    failures += check(!allowed(mask, comma), "declared schema cannot leave the parameter name for commas");
    name_session->discard();

    const std::vector<std::int32_t> value_prefix = {tool_call, newline, function_open, get_weather,
                                                    greater_than, newline, parameter_open, city,
                                                    greater_than, newline, beijing, newline};
    std::unique_ptr<ninfer::text::GrammarSession> value_session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    value_session->accept(std::span<const std::int32_t>(value_prefix));
    value_session->confirm();
    mask = current_masks(*value_session);
    failures += check(allowed(mask, parameter_close), "the exact </parameter> closer is allowed");
    failures += check(!allowed(mask, parameter_close_eq), "the relaxed </parameter= closer cannot swallow the value");
    value_session->discard();

    const std::vector<std::int32_t> first_parameter = {
        tool_call, newline, function_open, get_weather, greater_than, newline, parameter_open, city,
        greater_than, newline, beijing, newline, parameter_close, newline,
    };
    std::unique_ptr<ninfer::text::GrammarSession> repeat_session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    repeat_session->accept(std::span<const std::int32_t>(first_parameter));
    repeat_session->confirm();
    mask = current_masks(*repeat_session);
    failures += check(!allowed(mask, parameter_open), "a completed parameter cannot start a duplicate parameter");
    bool rejected = false;
    try {
        repeat_session->accept(parameter_open);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    failures += check(rejected, "duplicate parameter opener cannot be accepted");
    repeat_session->discard();

    std::unique_ptr<ninfer::text::GrammarSession> complete_session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    complete_session->accept(std::span<const std::int32_t>(first_parameter));
    complete_session->confirm();
    complete_session->accept(function_close);
    complete_session->accept(newline);
    complete_session->accept(tool_close);
    complete_session->confirm();
    failures += check(allowed(current_masks(*complete_session), eos), "declared schema call completes and accepts EOS");
    complete_session->discard();

    return failures;
}

// Even without an explicit `additionalProperties:false`, a declared schema is authoritative: only
// the declared parameter names may appear.
int test_declared_schema_without_additional_properties_is_closed() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    ninfer::ToolCallOutputContract contract = make_contract();
    contract.tools.at(0).parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    const std::vector<std::int32_t> header = {
        token_id(vocabulary, "<tool_call>"), token_id(vocabulary, "\n"),
        token_id(vocabulary, "<function="), token_id(vocabulary, "get_weather"),
        token_id(vocabulary, ">"), token_id(vocabulary, "\n"),
        token_id(vocabulary, "<parameter="),
    };
    session->accept(std::span<const std::int32_t>(header));
    session->confirm();
    const std::vector<std::uint32_t> mask = current_masks(*session);
    failures += check(allowed(mask, token_id(vocabulary, "city")), "declared schema admits its declared parameter");
    failures += check(!allowed(mask, token_id(vocabulary, "unknown")),
                      "declared schema rejects undeclared parameters without additionalProperties");
    session->discard();
    return failures;
}

// A tool without a declared schema keeps the permissive fallback, but its parameter name still may
// not absorb '=' or ',' (the raw run-away shape) and the parameter value still ends at
// </parameter>.
int test_schema_less_tool_fallback_rejects_runaway_name() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    ninfer::ToolCallOutputContract contract = make_contract();
    contract.tools.at(0).parameters_json.clear();
    contract.tools.at(0).strict = false;
    const std::int32_t tool_call = token_id(vocabulary, "<tool_call>");
    const std::int32_t newline = token_id(vocabulary, "\n");
    const std::int32_t function_open = token_id(vocabulary, "<function=");
    const std::int32_t get_weather = token_id(vocabulary, "get_weather");
    const std::int32_t greater_than = token_id(vocabulary, ">");
    const std::int32_t parameter_open = token_id(vocabulary, "<parameter=");
    const std::int32_t equals = token_id(vocabulary, "=");
    const std::int32_t comma = token_id(vocabulary, ",");

    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    const std::vector<std::int32_t> header = {tool_call, newline, function_open, get_weather,
                                              greater_than, newline, parameter_open};
    session->accept(std::span<const std::int32_t>(header));
    session->confirm();
    const std::vector<std::uint32_t> mask = current_masks(*session);
    failures += check(!allowed(mask, equals), "schema-less fallback rejects '=' in a parameter name");
    failures += check(!allowed(mask, comma), "schema-less fallback rejects ',' in a parameter name");
    session->discard();

    const std::vector<std::int32_t> call = canonical_call(vocabulary);
    std::unique_ptr<ninfer::text::GrammarSession> canonical =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, contract, "", "", std::nullopt);
    canonical->accept(std::span<const std::int32_t>(call));
    canonical->confirm();
    failures += check(allowed(current_masks(*canonical), eos), "schema-less fallback still accepts a canonical call");
    canonical->discard();

    return failures;
}

// GrammarSession::accept must stay silent: no debug output on stderr, regardless of
// which overload or token span is used. Capturing stderr at the fd level proves no
// `std::fprintf(stderr, ...)` (or any other fd-2 write) escapes.
int test_accept_is_silent_on_stderr() {
    int failures = 0;
    const std::vector<std::string> vocabulary = make_vocabulary();
    const std::int32_t eos = token_id(vocabulary, "");
    ninfer::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);
    std::unique_ptr<ninfer::text::GrammarSession> session =
        ninfer::qwen_frontend::qwen_tool_grammar(compiler, make_contract(), "", "", std::nullopt);
    const std::vector<std::int32_t> call = canonical_call(vocabulary);

    std::fflush(stderr);
    const int saved_stderr = dup(fileno(stderr));
    std::FILE* capture = std::tmpfile();
    dup2(fileno(capture), fileno(stderr));

    session->accept(call.front());                       // scalar overload
    session->accept(std::span<const std::int32_t>(call.data() + 1, call.size() - 1)); // span overload
    session->confirm();

    std::fflush(stderr);
    dup2(saved_stderr, fileno(stderr));
    close(saved_stderr);

    std::rewind(capture);
    std::string captured;
    char buffer[256];
    std::size_t read = 0;
    while ((read = std::fread(buffer, 1, sizeof(buffer), capture)) != 0) { captured.append(buffer, read); }
    std::fclose(capture);

    failures += check(captured.empty(), "GrammarSession::accept writes nothing to stderr");
    session->discard();
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_basic_tool_grammar_forces_qwen_xml_frame();
    failures += test_basic_tool_grammar_temporary_lookahead_does_not_mutate();
    failures += test_raw_malformed_tool_frame_cannot_be_accepted();
    failures += test_strict_tool_grammar_uses_schema();
    failures += test_declared_schema_constrains_parameter_names_and_uniqueness();
    failures += test_declared_schema_without_additional_properties_is_closed();
    failures += test_schema_less_tool_fallback_rejects_runaway_name();
    failures += test_accept_is_silent_on_stderr();
    if (failures != 0) { return 1; }
    std::cout << "qwen tool grammar token masks match\n";
    return 0;
}
