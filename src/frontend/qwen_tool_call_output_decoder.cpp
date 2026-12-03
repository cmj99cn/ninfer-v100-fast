#include "frontend/qwen_tool_call_output_decoder.h"

#include "frontend/qwen_tool_call_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace ninfer::qwen_frontend {

namespace {

constexpr std::string_view kToolCallOpen = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::string_view kFunctionOpen = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParameterOpen = "<parameter=";
constexpr std::string_view kParameterClose = "</parameter>";

std::string_view trim(std::string_view value) {
    const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!value.empty() && is_space(static_cast<unsigned char>(value.front()))) { value.remove_prefix(1); }
    while (!value.empty() && is_space(static_cast<unsigned char>(value.back()))) { value.remove_suffix(1); }
    return value;
}

// Trim one structural newline pair around a parameter value (Qwen `<parameter=k>\nV\n</parameter>`).
std::string trim_parameter_value(std::string value) {
    if (value.rfind("\r\n", 0) == 0) { value.erase(0, 2); }
    else if (!value.empty() && value.front() == '\n') { value.erase(0, 1); }
    if (value.size() >= 2 && value.compare(value.size() - 2, 2, "\r\n") == 0) { value.erase(value.size() - 2); }
    else if (!value.empty() && value.back() == '\n') { value.pop_back(); }
    return value;
}

// Append-only JSON string. Never adds punctuation, never repairs the value.
std::string json_escape(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2);
    for (const char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20U) {
                const char hex[] = "0123456789abcdef";
                out += "\\u00";
                out += hex[(c >> 4) & 0xF];
                out += hex[c & 0xF];
            } else {
                out += c;
            }
        }
    }
    return out;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

} // namespace

ToolCallOutputDecoder::ToolCallOutputDecoder(ninfer::ToolCallOutputContract contract, bool raw)
    : contract_(std::move(contract)), raw_(raw) {}

bool ToolCallOutputDecoder::tool_enabled() const noexcept {
    if (raw_) { return false; }
    // A tool call is only constructible when there is a tool to call. `allowed_names` empty means
    // no restriction beyond `tools`; an explicit empty `allowed_names` list permits nothing.
    if (contract_.allowed_names && contract_.allowed_names->empty()) { return false; }
    if (!contract_.tools.empty()) { return true; }
    // No declared tools: no contract to satisfy -> construct nothing executable.
    return contract_.allowed_names && !contract_.allowed_names->empty();
}

bool ToolCallOutputDecoder::name_allowed(const std::string& name) const noexcept {
    if (name.empty()) { return false; }
    if (contract_.allowed_names) {
        const auto& names = *contract_.allowed_names;
        if (std::find(names.begin(), names.end(), name) == names.end()) { return false; }
    }
    if (!contract_.tools.empty()) {
        const bool declared = std::any_of(contract_.tools.begin(), contract_.tools.end(),
                                          [&](const ninfer::ToolDeclaration& tool) {
                                              return tool.name == name;
                                          });
        if (!declared) { return false; }
    }
    return true;
}

void ToolCallOutputDecoder::emit_plain(std::vector<ninfer::OutputEvent>& out,
                                       std::string_view text) const {
    if (text.empty()) { return; }
    if (!out.empty()) {
        if (auto* last = std::get_if<ninfer::OutputDelta>(&out.back());
            last != nullptr && last->channel == ninfer::OutputChannel::Content) {
            last->text += text;
            return;
        }
    }
    out.push_back(ninfer::OutputDelta{.channel = ninfer::OutputChannel::Content,
                                      .text    = std::string(text)});
}

struct Parameter {
    std::string key;
    std::string value;
};

struct ScannedCall {
    std::string name;
    std::string args_prefix = "{";
    std::vector<Parameter> parameters;
    bool name_ok = false;
    bool function_closed = false;
    bool parameters_ok = true;
    bool duplicate_parameter = false;
};

using Json = nlohmann::json;

void scan_parameters(std::string_view inside, std::size_t scan, std::size_t params_end,
                     ScannedCall& call) {
    bool first_param = true;
    while (scan < params_end) {
        const std::size_t p = inside.find(kParameterOpen, scan);
        if (p == std::string::npos || p >= params_end) { break; }
        const std::size_t key_begin = p + kParameterOpen.size();
        const std::size_t key_end = inside.find('>', key_begin);
        if (key_end == std::string::npos || key_end > params_end) {
            call.parameters_ok = false;
            break;
        }
        const std::string key(trim(inside.substr(key_begin, key_end - key_begin)));
        const std::size_t val_begin = key_end + 1;
        const std::size_t val_end = inside.find(kParameterClose, val_begin);
        if (val_end == std::string::npos || val_end > params_end) {
            call.parameters_ok = false;
            break;
        }
        std::string value = trim_parameter_value(std::string(inside.substr(val_begin, val_end - val_begin)));
        const bool duplicate = std::any_of(call.parameters.begin(), call.parameters.end(),
                                           [&](const Parameter& parameter) { return parameter.key == key; });
        call.duplicate_parameter = call.duplicate_parameter || duplicate;
        call.parameters.push_back(Parameter{.key = key, .value = value});
        if (!first_param) { call.args_prefix += ","; }
        first_param = false;
        call.args_prefix += "\"" + json_escape(key) + "\":\"" + json_escape(value) + "\"";
        scan = val_end + kParameterClose.size();
    }
    if (scan <= params_end) {
        const std::string tail(trim(inside.substr(scan, params_end - scan)));
        if (!tail.empty()) { call.parameters_ok = false; }
    }
}

ScannedCall scan_call(std::string_view inside) {
    ScannedCall call;
    const std::size_t fn = inside.find(kFunctionOpen);
    if (fn == std::string::npos) { return call; }
    const std::size_t name_begin = fn + kFunctionOpen.size();
    const std::size_t name_end = inside.find('>', name_begin);
    if (name_end == std::string::npos) { return call; }
    call.name = std::string(trim(inside.substr(name_begin, name_end - name_begin)));
    call.name_ok = !call.name.empty();
    const std::size_t func_end = inside.find(kFunctionClose, name_end + 1);
    call.function_closed = func_end != std::string::npos;
    const std::size_t params_end = call.function_closed ? func_end : inside.size();
    scan_parameters(inside, name_end + 1, params_end, call);
    return call;
}

const Json* find_property(const Json& schema, std::string_view key) {
    const auto properties = schema.find("properties");
    if (properties == schema.end() || !properties->is_object()) { return nullptr; }
    const auto property = properties->find(std::string(key));
    return property == properties->end() ? nullptr : &*property;
}

// A schema that admits a string keeps the tag payload verbatim (a numeric-looking zip code stays
// a string). Every other value is decoded as a JSON literal.
bool schema_admits_string(const Json* schema) {
    if (schema == nullptr || !schema->is_object()) { return false; }
    const auto type = schema->find("type");
    if (type == schema->end()) { return false; }
    if (type->is_string()) { return type->get_ref<const std::string&>() == "string"; }
    if (!type->is_array()) { return false; }
    return std::any_of(type->begin(), type->end(), [](const Json& entry) {
        return entry.is_string() && entry.get_ref<const std::string&>() == "string";
    });
}

// Qwen emits Python-style literals for boolean and null parameters. Normalize them so a `False`
// does not become the truthy string "False".
bool parse_literal(std::string_view raw, Json& out) {
    Json parsed = Json::parse(raw.begin(), raw.end(), nullptr, false);
    if (!parsed.is_discarded()) {
        out = std::move(parsed);
        return true;
    }
    if (raw == "True") { out = true; return true; }
    if (raw == "False") { out = false; return true; }
    if (raw == "None") { out = nullptr; return true; }
    return false;
}

Json decode_parameter_value(std::string_view value, const Json* property) {
    if (schema_admits_string(property)) { return Json(std::string(value)); }
    Json parsed;
    if (parse_literal(value, parsed)) { return parsed; }
    return Json(std::string(value));
}

bool json_type_matches(const Json& value, std::string_view type) {
    if (type == "null") { return value.is_null(); }
    if (type == "boolean") { return value.is_boolean(); }
    if (type == "object") { return value.is_object(); }
    if (type == "array") { return value.is_array(); }
    if (type == "string") { return value.is_string(); }
    if (type == "number") { return value.is_number(); }
    if (type == "integer") {
        if (value.is_number_integer() || value.is_number_unsigned()) { return true; }
        if (!value.is_number_float()) { return false; }
        const double number = value.get<double>();
        return number == std::floor(number);
    }
    return false;
}

bool valid_type_declaration(const Json& type) {
    const auto valid_name = [](const Json& name) {
        if (!name.is_string()) { return false; }
        const std::string& value = name.get_ref<const std::string&>();
        return value == "null" || value == "boolean" || value == "object" || value == "array" ||
               value == "number" || value == "string" || value == "integer";
    };
    if (type.is_string()) { return valid_name(type); }
    if (!type.is_array() || type.empty()) { return false; }
    return std::all_of(type.begin(), type.end(), valid_name);
}

bool type_matches(const Json& value, const Json& type) {
    if (type.is_string()) { return json_type_matches(value, type.get_ref<const std::string&>()); }
    if (!type.is_array()) { return false; }
    return std::any_of(type.begin(), type.end(), [&](const Json& name) {
        return name.is_string() && json_type_matches(value, name.get_ref<const std::string&>());
    });
}

bool validate_json_schema(const Json& value, const Json& schema) {
    if (!schema.is_object()) { return false; }
    const auto type = schema.find("type");
    if (type != schema.end()) {
        if (!valid_type_declaration(*type) || !type_matches(value, *type)) { return false; }
    }

    if (value.is_object()) {
        const auto properties = schema.find("properties");
        if (properties != schema.end() && !properties->is_object()) { return false; }
        const auto required = schema.find("required");
        if (required != schema.end()) {
            if (!required->is_array()) { return false; }
            for (const Json& key : *required) {
                if (!key.is_string() || !value.contains(key.get_ref<const std::string&>())) { return false; }
            }
        }
        const auto additional = schema.find("additionalProperties");
        const Json* additional_schema = nullptr;
        if (additional != schema.end()) {
            if (additional->is_boolean()) {
                if (!additional->get<bool>()) {
                    for (const auto& [key, member] : value.items()) {
                        (void)member;
                        if (properties == schema.end() || !properties->contains(key)) { return false; }
                    }
                }
            } else if (additional->is_object()) {
                additional_schema = &*additional;
            } else {
                return false;
            }
        }
        for (const auto& [key, member] : value.items()) {
            const bool known = properties != schema.end() && properties->contains(key);
            if (known) {
                if (!validate_json_schema(member, properties->at(key))) { return false; }
            } else if (additional_schema != nullptr) {
                if (!validate_json_schema(member, *additional_schema)) { return false; }
            }
        }
    }

    if (value.is_array()) {
        const auto items = schema.find("items");
        if (items != schema.end()) {
            for (const Json& member : value) {
                if (!validate_json_schema(member, *items)) { return false; }
            }
        }
    }
    return true;
}

bool parse_tool_schema(const ninfer::ToolDeclaration& tool, Json& schema) {
    schema = Json::object();
    if (tool.parameters_json.empty()) { return true; }
    schema = Json::parse(tool.parameters_json, nullptr, false);
    return !schema.is_discarded() && schema.is_object();
}

// Project the shared tool contract onto the relaxed parser's shape contract. Only declared
// parameters survive, and each keeps its schema-directed encoding so typed arguments stay typed.
QwenToolShapeContracts make_shape_contracts(const ninfer::ToolCallOutputContract& contract) {
    QwenToolShapeContracts shape_contracts;
    for (const ninfer::ToolDeclaration& tool : contract.tools) {
        QwenToolShapeContract shape;
        shape.name = tool.name;
        Json schema;
        if (parse_tool_schema(tool, schema)) {
            const auto properties = schema.find("properties");
            if (properties != schema.end() && properties->is_object()) {
                for (auto property = properties->begin(); property != properties->end(); ++property) {
                    QwenToolValueContract value;
                    value.name = property.key();
                    value.encoding = schema_admits_string(&*property)
                                         ? QwenToolValueContract::Encoding::String
                                         : QwenToolValueContract::Encoding::Json;
                    shape.parameters.push_back(std::move(value));
                }
            }
        }
        shape_contracts.tools.push_back(std::move(shape));
    }
    return shape_contracts;
}

// Structural BFCL answer plan: an array whose first group is a list of strings and at least one
// string carries a Qwen tool call. Ordinary JSON arrays of objects never match.
bool looks_like_answer_array(const Json& document) {
    if (!document.is_array() || document.empty()) { return false; }
    const Json& group = document.front().is_array() ? document.front() : document;
    if (!group.is_array()) { return false; }
    bool saw_tool_call = false;
    for (const Json& item : group) {
        if (!item.is_string()) { return false; }
        if (item.get_ref<const std::string&>().find("<tool_call>") != std::string::npos) {
            saw_tool_call = true;
        }
    }
    return saw_tool_call;
}

Json decode_arguments(const Json& schema, const ScannedCall& call) {
    Json arguments = Json::object();
    for (const Parameter& parameter : call.parameters) {
        const Json* property = find_property(schema, parameter.key);
        arguments[parameter.key] = decode_parameter_value(parameter.value, property);
    }
    return arguments;
}

bool strict_arguments_valid(const ninfer::ToolDeclaration& tool, const ScannedCall& call,
                            std::string& encoded_arguments) {
    Json schema;
    if (!parse_tool_schema(tool, schema)) { return false; }
    const Json arguments = decode_arguments(schema, call);
    if (!validate_json_schema(arguments, schema)) { return false; }
    encoded_arguments = arguments.dump();
    return true;
}

void non_strict_arguments(const ninfer::ToolDeclaration& tool, const ScannedCall& call,
                          std::string& encoded_arguments) {
    Json schema;
    if (!parse_tool_schema(tool, schema)) { schema = Json::object(); }
    encoded_arguments = decode_arguments(schema, call).dump();
}

void ToolCallOutputDecoder::close_incomplete(std::vector<ninfer::OutputEvent>& out,
                                             const std::string& name,
                                             const std::string& args_prefix) {
    const std::uint32_t index = tool_index_++;
    out.push_back(ninfer::ToolCallStart{.index = index, .name = name});
    if (!args_prefix.empty()) {
        out.push_back(ninfer::ToolArgumentsDelta{.index = index,
                                                 .text = args_prefix,
                                                 .parameter_complete = false});
    }
    out.push_back(ninfer::ToolCallEnd{.index = index, .status = ninfer::ToolCallStatus::Incomplete});
    tool_calls_.push_back(ninfer::GeneratedToolCall{.name = name,
                                                    .arguments_json = args_prefix,
                                                    .status = ninfer::ToolCallStatus::Incomplete});
    error_ = "incomplete or malformed <tool_call>";
}

void ToolCallOutputDecoder::emit_call(std::vector<ninfer::OutputEvent>& out,
                                      const std::string& inside) {
    const ScannedCall call = scan_call(inside);
    const std::uint32_t index = tool_index_;
    const bool allowed = name_allowed(call.name);
    const bool parallel_ok = contract_.parallel || tool_index_ == 0;
    std::string args_json;
    bool strict_ok = true;
    if (call.name_ok && allowed && call.function_closed && call.parameters_ok &&
        !call.duplicate_parameter) {
        const auto tool = std::find_if(contract_.tools.begin(), contract_.tools.end(),
                                       [&](const ninfer::ToolDeclaration& declaration) {
                                           return declaration.name == call.name;
                                       });
        if (tool != contract_.tools.end()) {
            if (tool->strict) { strict_ok = strict_arguments_valid(*tool, call, args_json); }
            else { non_strict_arguments(*tool, call, args_json); }
        }
    }

    if (!call.name_ok || !call.function_closed || !call.parameters_ok ||
        call.duplicate_parameter || !allowed || !parallel_ok || !strict_ok) {
        close_incomplete(out, call.name, call.args_prefix);
        error_ = !allowed ? "unknown or disallowed tool"
                 : call.duplicate_parameter ? "duplicate <parameter>"
                 : !strict_ok ? "strict schema validation failed"
                 : "incomplete or malformed <tool_call>";
        return;
    }

    if (args_json.empty()) { args_json = call.args_prefix + "}"; }
    out.push_back(ninfer::ToolCallStart{.index = index, .name = call.name});
    out.push_back(ninfer::ToolArgumentsDelta{.index = index, .text = args_json, .parameter_complete = true});
    out.push_back(ninfer::ToolCallEnd{.index = index, .status = ninfer::ToolCallStatus::Complete});
    tool_calls_.push_back(ninfer::GeneratedToolCall{.name = call.name,
                                                    .arguments_json = args_json,
                                                    .status = ninfer::ToolCallStatus::Complete});
    tool_index_ = index + 1;
    ++completed_calls_;
}

void ToolCallOutputDecoder::emit_answer_calls(std::vector<ninfer::OutputEvent>& out,
                                              const QwenToolTextOutput& parsed) {
    for (const QwenToolTextCall& call : parsed.calls) {
        if (!name_allowed(call.name)) { continue; }
        if (!contract_.parallel && completed_calls_ != 0) { break; }
        const std::uint32_t index = tool_index_;
        out.push_back(ninfer::ToolCallStart{.index = index, .name = call.name});
        out.push_back(ninfer::ToolArgumentsDelta{
            .index = index, .text = call.arguments_json, .parameter_complete = true});
        out.push_back(ninfer::ToolCallEnd{.index = index, .status = ninfer::ToolCallStatus::Complete});
        tool_calls_.push_back(ninfer::GeneratedToolCall{.name = call.name,
                                                        .arguments_json = call.arguments_json,
                                                        .status = ninfer::ToolCallStatus::Complete});
        tool_index_ = index + 1;
        ++completed_calls_;
    }
}

ToolCallOutputDecoder::LeadCheck
ToolCallOutputDecoder::check_leading_answer_array(std::vector<ninfer::OutputEvent>& out) {
    if (leading_checked_ || in_tool_call_) { return LeadCheck::Proceed; }
    const std::string_view view = trim(pending_);
    if (view.empty()) { return LeadCheck::Hold; }
    if (view.front() != '[') {
        leading_checked_ = true;
        return LeadCheck::Proceed;
    }
    const Json document = Json::parse(view.begin(), view.end(), nullptr, false);
    if (document.is_discarded()) { return LeadCheck::Hold; }
    leading_checked_ = true;
    if (!looks_like_answer_array(document)) { return LeadCheck::Proceed; }

    // Consume the whole plan even when every call is filtered out; the raw array is never content.
    const QwenToolTextOutput parsed =
        parse_qwen_tool_call_dialect(pending_, 256, make_shape_contracts(contract_));
    if (parsed.is_tool_call_response) { emit_answer_calls(out, parsed); }
    pending_.clear();
    return LeadCheck::Consumed;
}

void ToolCallOutputDecoder::scan_pending(std::vector<ninfer::OutputEvent>& out) {
    for (;;) {
        if (!in_tool_call_) {
            const std::size_t open = pending_.find(kToolCallOpen);
            if (open == std::string::npos) {
                const std::size_t hold = longest_suffix_prefix(pending_, kToolCallOpen);
                const std::size_t safe = pending_.size() - hold;
                if (safe != 0) {
                    emit_plain(out, std::string_view(pending_).substr(0, safe));
                    pending_.erase(0, safe);
                }
                return;
            }
            if (open != 0) {
                emit_plain(out, std::string_view(pending_).substr(0, open));
                pending_.erase(0, open);
            }
            pending_.erase(0, kToolCallOpen.size());
            in_tool_call_ = true;
        } else {
            const std::size_t close = pending_.find(kToolCallClose);
            if (close == std::string::npos) { return; }
            const std::string inside = pending_.substr(0, close);
            pending_.erase(0, close + kToolCallClose.size());
            in_tool_call_ = false;
            emit_call(out, inside);
        }
    }
}

std::vector<ninfer::OutputEvent> ToolCallOutputDecoder::feed(std::string_view bytes) {
    std::vector<ninfer::OutputEvent> out;
    if (finished_) { return out; }

    if (!tool_enabled()) {
        emit_plain(out, bytes);
        return out;
    }

    pending_.append(bytes);
    if (check_leading_answer_array(out) != LeadCheck::Proceed) { return out; }
    scan_pending(out);
    return out;
}

std::vector<ninfer::OutputEvent> ToolCallOutputDecoder::finish(ninfer::FinishReason reason) {
    std::vector<ninfer::OutputEvent> out;
    if (finished_) { return out; }
    finished_ = true;

    if (tool_enabled()) {
        // A leading array that never became a complete/valid answer plan is not a tool call;
        // release it through the ordinary scanner so no tool markup leaks or is lost.
        const LeadCheck lead = check_leading_answer_array(out);
        if (lead == LeadCheck::Hold) {
            leading_checked_ = true;
            scan_pending(out);
        } else if (lead == LeadCheck::Proceed && !pending_.empty()) {
            scan_pending(out);
        }

        if (in_tool_call_) {
            const ScannedCall call = scan_call(pending_);
            close_incomplete(out, call.name, call.args_prefix);
            error_ = "unterminated <tool_call>";
            in_tool_call_ = false;
            pending_.clear();
        } else if (!pending_.empty()) {
            emit_plain(out, pending_);
            pending_.clear();
        }
    }
    (void)reason;
    if (contract_.required && completed_calls_ == 0) {
        error_ = "tool choice required but no complete tool call";
    }
    return out;
}

std::vector<ninfer::GeneratedToolCall> ToolCallOutputDecoder::take_tool_calls() noexcept {
    std::vector<ninfer::GeneratedToolCall> calls = std::move(tool_calls_);
    tool_calls_.clear();
    return calls;
}

} // namespace ninfer::qwen_frontend
