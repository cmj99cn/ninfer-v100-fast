#include "serve/tool_call_parser.h"

#include "frontend/qwen_tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

std::string trim_ascii(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return std::string(text.substr(begin, end - begin));
}

std::string rtrim_ascii(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return std::string(text.substr(0, end));
}

void skip_ws(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    if (name.empty() || name.size() > max_name_length) { return false; }
    for (const unsigned char c : name) {
        if (std::isalnum(c) == 0 && c != '_' && c != '-') { return false; }
    }
    return true;
}

std::string new_tool_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "call_%016llx",
                  static_cast<unsigned long long>(dist(rng)));
    return std::string(buf.data());
}

bool is_json_schema_type(std::string_view type) {
    return type == "string" || type == "integer" || type == "number" || type == "boolean" ||
           type == "object" || type == "array" || type == "null";
}

bool explicit_parameter_encoding(const Json& property,
                                 ToolArgumentTypeContracts::Encoding& encoding) {
    if (!property.is_object()) { return false; }
    const auto type = property.find("type");
    if (type == property.end()) { return false; }

    if (type->is_string()) {
        const std::string& name = type->get_ref<const std::string&>();
        if (!is_json_schema_type(name)) { return false; }
        encoding = name == "string" ? ToolArgumentTypeContracts::Encoding::String
                                    : ToolArgumentTypeContracts::Encoding::Json;
        return true;
    }
    if (!type->is_array() || type->empty()) { return false; }
    bool admits_string = false;
    for (const Json& member : *type) {
        if (!member.is_string()) { return false; }
        const std::string& name = member.get_ref<const std::string&>();
        if (!is_json_schema_type(name)) { return false; }
        admits_string |= name == "string";
    }
    encoding = admits_string ? ToolArgumentTypeContracts::Encoding::String
                             : ToolArgumentTypeContracts::Encoding::Json;
    return true;
}

ToolArgumentTypeContracts::Tool compile_tool_contract(const ToolDefinition& definition) {
    ToolArgumentTypeContracts::Tool contract;
    contract.name = definition.name;

    const Json schema = Json::parse(definition.parameters_json, nullptr, false);
    if (!schema.is_object()) { return contract; }
    const auto properties = schema.find("properties");
    if (properties == schema.end() || !properties->is_object()) { return contract; }

    for (const auto& [name, property] : properties->items()) {
        ToolArgumentTypeContracts::Encoding encoding;
        if (explicit_parameter_encoding(property, encoding)) {
            contract.parameters.push_back({name, encoding});
        }
    }
    return contract;
}

bool same_contract(const ToolArgumentTypeContracts::Tool& lhs,
                   const ToolArgumentTypeContracts::Tool& rhs) {
    if (lhs.parameters.size() != rhs.parameters.size()) { return false; }
    for (std::size_t i = 0; i < lhs.parameters.size(); ++i) {
        if (lhs.parameters[i].name != rhs.parameters[i].name ||
            lhs.parameters[i].encoding != rhs.parameters[i].encoding) {
            return false;
        }
    }
    return true;
}

void append_tool_contract(ToolArgumentTypeContracts& contracts, const ToolDefinition& definition) {
    ToolArgumentTypeContracts::Tool compiled = compile_tool_contract(definition);
    const auto existing =
        std::find_if(contracts.tools.begin(), contracts.tools.end(),
                     [&](const auto& tool) { return tool.name == compiled.name; });
    if (existing == contracts.tools.end()) {
        contracts.tools.push_back(std::move(compiled));
        return;
    }
    if (existing->unambiguous && !same_contract(*existing, compiled)) {
        existing->parameters.clear();
        existing->unambiguous = false;
    }
}

const ToolArgumentTypeContracts::Parameter*
find_parameter_contract(const ToolArgumentTypeContracts& contracts, std::string_view tool_name,
                        std::string_view parameter_name) {
    const auto tool =
        std::find_if(contracts.tools.begin(), contracts.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    if (tool == contracts.tools.end() || !tool->unambiguous) { return nullptr; }
    const auto parameter =
        std::find_if(tool->parameters.begin(), tool->parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool->parameters.end() ? nullptr : &*parameter;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool parse_literal(const std::string& raw, Json& out) {
    Json parsed = Json::parse(raw, nullptr, false);
    if (!parsed.is_discarded()) {
        out = std::move(parsed);
        return true;
    }
    // Qwen emits Python-style literals for boolean and null parameters. Plain JSON parsing
    // rejects `False`, and the old string fallback silently turned a boolean into the
    // nonempty string "False" (truthy to the tool), which changes tool semantics.
    if (raw == "True") {
        out = true;
        return true;
    }
    if (raw == "False") {
        out = false;
        return true;
    }
    if (raw == "None") {
        out = nullptr;
        return true;
    }
    return false;
}

bool parse_parameter(std::string_view inner, std::size_t& pos, Json& args,
                     std::string_view tool_name, const ToolArgumentTypeContracts& contracts) {
    constexpr std::string_view kParamOpen  = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";
    if (!starts_with_at(inner, pos, kParamOpen)) { return false; }
    const std::size_t name_begin = pos + kParamOpen.size();
    const std::size_t name_end   = inner.find('>', name_begin);
    if (name_end == std::string_view::npos || name_end == name_begin) { return false; }
    const std::string key       = std::string(inner.substr(name_begin, name_end - name_begin));
    pos                         = name_end + 1;
    const std::size_t value_end = inner.find(kParamClose, pos);
    if (value_end == std::string_view::npos) { return false; }
    const std::string_view encoded_value = inner.substr(pos, value_end - pos);
    const ToolArgumentTypeContracts::Parameter* contract =
        find_parameter_contract(contracts, tool_name, key);
    if (contract != nullptr && contract->encoding == ToolArgumentTypeContracts::Encoding::String) {
        // The tag grammar writes strings without JSON quoting. Keeping the payload verbatim is
        // the only interpretation that preserves a numeric-looking string (e.g. a zip code).
        args[key] = std::string(remove_parameter_framing_newlines(encoded_value));
    } else {
        const std::string raw_value = trim_ascii(encoded_value);
        Json parsed;
        if (!parse_literal(raw_value, parsed)) {
            if (contract != nullptr) { return false; }
            parsed = Json(raw_value);
        }
        args[key] = std::move(parsed);
    }
    pos = value_end + kParamClose.size();
    return true;
}

bool parse_one_tool_call(std::string_view block, std::size_t max_name_length,
                         const ToolArgumentTypeContracts& contracts, ToolCall& out) {
    constexpr std::string_view kFunctionOpen  = "<function=";
    constexpr std::string_view kFunctionClose = "</function>";
    std::size_t pos                           = 0;
    skip_ws(block, pos);
    if (!starts_with_at(block, pos, kFunctionOpen)) { return false; }
    const std::size_t name_begin = pos + kFunctionOpen.size();
    const std::size_t name_end   = block.find('>', name_begin);
    if (name_end == std::string_view::npos || name_end == name_begin) { return false; }
    const std::string name = std::string(block.substr(name_begin, name_end - name_begin));
    if (!valid_function_name(name, max_name_length)) { return false; }
    pos = name_end + 1;

    const std::size_t function_end = block.find(kFunctionClose, pos);
    if (function_end == std::string_view::npos) { return false; }
    const std::string_view params = block.substr(pos, function_end - pos);
    Json args                     = Json::object();
    std::size_t param_pos         = 0;
    for (;;) {
        skip_ws(params, param_pos);
        if (param_pos >= params.size()) { break; }
        if (!parse_parameter(params, param_pos, args, name, contracts)) { return false; }
    }

    pos = function_end + kFunctionClose.size();
    skip_ws(block, pos);
    if (pos != block.size()) { return false; }

    out.id             = new_tool_call_id();
    out.name           = name;
    out.arguments_json = args.dump();
    return true;
}

ParsedToolCallOutput fallback(const std::string& text) {
    ParsedToolCallOutput out;
    out.content = text;
    return out;
}

// The established strict Qwen XML path stays authoritative: canonical responses are handled
// above exactly as before. A response that fails the strict grammar is given one structured
// second pass with the upstream-derived relaxed parser before it is declared ordinary text.
ParsedToolCallOutput relaxed_fallback(const std::string& text, std::size_t max_tool_name_length,
                                      const ToolArgumentTypeContracts& contracts,
                                      bool drop_unterminated) {
    if (text.find("<tool_call>") == std::string::npos) { return fallback(text); }

    ninfer::qwen_frontend::QwenToolShapeContracts shapes;
    shapes.tools.reserve(contracts.tools.size());
    for (const auto& tool : contracts.tools) {
        ninfer::qwen_frontend::QwenToolShapeContract shaped;
        shaped.name = tool.name;
        shaped.parameters.reserve(tool.parameters.size());
        for (const auto& parameter : tool.parameters) {
            shaped.parameters.push_back({
                parameter.name,
                parameter.encoding == ToolArgumentTypeContracts::Encoding::String
                    ? ninfer::qwen_frontend::QwenToolValueContract::Encoding::String
                    : ninfer::qwen_frontend::QwenToolValueContract::Encoding::Json});
        }
        shapes.tools.push_back(std::move(shaped));
    }

    ninfer::qwen_frontend::QwenToolTextOutput parsed =
        ninfer::qwen_frontend::parse_qwen_tool_call_dialect(text, max_tool_name_length, shapes);
    if (!parsed.is_tool_call_response) {
        if (drop_unterminated && parsed.unterminated) {
            ParsedToolCallOutput out;
            out.unterminated_tool_call = true;
            out.content                = std::move(parsed.content);
            return out;
        }
        return fallback(text);
    }

    ParsedToolCallOutput out;
    out.is_tool_call_response = true;
    out.content               = std::move(parsed.content);
    out.tool_calls.reserve(parsed.calls.size());
    for (auto& call : parsed.calls) {
        out.tool_calls.push_back(ToolCall{.id             = new_tool_call_id(),
                                          .name           = std::move(call.name),
                                          .arguments_json = std::move(call.arguments_json)});
    }
    return out;
}

} // namespace

ToolArgumentTypeContracts build_tool_argument_type_contracts(const GenerationRequest& request) {
    ToolArgumentTypeContracts contracts;
    if (!request.uses_tools()) { return contracts; }

    if (request.tool_choice.mode == ToolChoiceMode::Named) {
        const auto selected =
            std::find_if(request.tools.begin(), request.tools.end(),
                         [&](const auto& tool) { return tool.name == request.tool_choice.name; });
        if (selected != request.tools.end()) { append_tool_contract(contracts, *selected); }
        return contracts;
    }

    contracts.tools.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) { append_tool_contract(contracts, tool); }
    return contracts;
}

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolArgumentTypeContracts& contracts,
                                                 bool drop_unterminated) {
    constexpr std::string_view kToolOpen  = "<tool_call>";
    constexpr std::string_view kToolClose = "</tool_call>";

    const std::size_t first = text.find(kToolOpen);
    if (first == std::string::npos) { return fallback(text); }

    ParsedToolCallOutput out;
    out.content = rtrim_ascii(std::string_view(text).substr(0, first));

    std::size_t pos = first;
    while (pos < text.size()) {
        skip_ws(text, pos);
        if (pos >= text.size()) { break; }
        if (!starts_with_at(text, pos, kToolOpen)) {
            return relaxed_fallback(text, max_tool_name_length, contracts, drop_unterminated);
        }
        const std::size_t inner_begin = pos + kToolOpen.size();
        const std::size_t close       = text.find(kToolClose, inner_begin);
        if (close == std::string::npos) {
            // The opening tag is never closed: the generation was cut off inside the call. A
            // truncated call is not a complete response, so it cannot be parsed; report it and
            // keep only the text that precedes it when the caller asked to drop it.
            if (!drop_unterminated) {
                return relaxed_fallback(text, max_tool_name_length, contracts, drop_unterminated);
            }
            out.unterminated_tool_call = true;
            out.is_tool_call_response  = !out.tool_calls.empty();
            return out;
        }
        ToolCall call;
        if (!parse_one_tool_call(std::string_view(text).substr(inner_begin, close - inner_begin),
                                 max_tool_name_length, contracts, call)) {
            return relaxed_fallback(text, max_tool_name_length, contracts, drop_unterminated);
        }
        out.tool_calls.push_back(std::move(call));
        pos = close + kToolClose.size();
    }

    if (out.tool_calls.empty()) {
        return relaxed_fallback(text, max_tool_name_length, contracts, drop_unterminated);
    }
    out.is_tool_call_response = true;
    return out;
}

std::string ToolCallStreamFilter::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call stream filter is already finished"); }
    if (text.empty()) { return {}; }
    if (saw_tool_marker_) {
        tool_region_.append(text);
        return {};
    }

    constexpr std::string_view kToolOpen = "<tool_call>";
    pending_.append(text);
    const std::size_t marker = pending_.find(kToolOpen);
    if (marker != std::string::npos) {
        std::size_t safe_end = marker;
        while (safe_end != 0 &&
               std::isspace(static_cast<unsigned char>(pending_[safe_end - 1])) != 0) {
            --safe_end;
        }
        std::string visible = pending_.substr(0, safe_end);
        tool_region_        = pending_.substr(safe_end);
        pending_.clear();
        saw_tool_marker_ = true;
        emitted_bytes_ += visible.size();
        return visible;
    }

    const std::size_t prefix = longest_suffix_prefix(pending_, kToolOpen);
    std::size_t safe_end     = pending_.size() - prefix;
    while (safe_end != 0 && std::isspace(static_cast<unsigned char>(pending_[safe_end - 1])) != 0) {
        --safe_end;
    }
    std::string visible = pending_.substr(0, safe_end);
    pending_.erase(0, safe_end);
    emitted_bytes_ += visible.size();
    return visible;
}

std::string ToolCallStreamFilter::finish(ToolCallTerminal terminal) {
    if (finished_) { throw std::logic_error("tool-call stream filter is already finished"); }
    finished_ = true;
    if (terminal == ToolCallTerminal::Drop) {
        pending_.clear();
        tool_region_.clear();
        return {};
    }
    std::string tail = std::move(pending_);
    tail += tool_region_;
    tool_region_.clear();
    emitted_bytes_ += tail.size();
    return tail;
}

} // namespace ninfer::serve
