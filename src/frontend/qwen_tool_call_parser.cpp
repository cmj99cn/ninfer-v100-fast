#include "frontend/qwen_tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>
#include <utility>

namespace ninfer::qwen_frontend {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kToolOpen    = "<tool_call>";
constexpr std::string_view kToolClose   = "</tool_call>";
constexpr std::string_view kFunction    = "<function=";
constexpr std::string_view kFunctionEnd = "</function>";
constexpr std::string_view kParam       = "<parameter=";
constexpr std::string_view kParamEnd    = "</parameter";

bool is_format_space(char byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

bool valid_name(std::string_view name, std::size_t limit) {
    if (name.empty() || name.size() > limit) { return false; }
    return std::all_of(name.begin(), name.end(), [](unsigned char byte) {
        return std::isalnum(byte) != 0 || byte == '_' || byte == '-';
    });
}

std::string_view trim(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_space(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_space(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

std::string_view rtrim(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_space(text[end - 1])) { --end; }
    return text.substr(0, end);
}

bool parse_literal(std::string_view raw, Json& out) {
    const Json parsed = Json::parse(raw.begin(), raw.end(), nullptr, false);
    if (!parsed.is_discarded()) {
        out = parsed;
        return true;
    }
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

std::string encode_string(std::string_view value) { return Json(std::string(value)).dump(); }

// A relaxed header may carry the draft model's `call:default:<name>:0` decoration. Prefer the
// longest declared tool that actually appears in the candidate; the contract is the authority on
// which names can become tool calls.
const QwenToolShapeContract* match_tool(const QwenToolShapeContracts& contracts,
                                        std::string_view candidate) {
    const QwenToolShapeContract* exact = nullptr;
    const QwenToolShapeContract* best  = nullptr;
    for (const auto& tool : contracts.tools) {
        if (tool.name == candidate) { exact = &tool; }
        if (candidate.find(tool.name) != std::string_view::npos &&
            (best == nullptr || tool.name.size() > best->name.size())) {
            best = &tool;
        }
    }
    return exact != nullptr ? exact : best;
}

const QwenToolValueContract* match_parameter(const QwenToolShapeContract* tool,
                                             std::string_view name) {
    if (tool == nullptr) { return nullptr; }
    const auto parameter =
        std::find_if(tool->parameters.begin(), tool->parameters.end(),
                     [&](const auto& candidate) { return candidate.name == name; });
    return parameter == tool->parameters.end() ? nullptr : &*parameter;
}

// Names in the relaxed dialect end at the first structural byte rather than strictly at '>'.
std::size_t name_end(std::string_view text, std::size_t begin, bool stop_at_colon) {
    std::size_t end = begin;
    while (end < text.size()) {
        const char byte = text[end];
        if (byte == '>' || byte == '\n' || byte == '\r' || byte == '<' ||
            (stop_at_colon && byte == ':')) {
            break;
        }
        ++end;
    }
    return end;
}

// A value that ends the text without a `</parameter>` closer is bounded by whichever structural
// marker comes next (the next parameter, the function/tool closers) or by end of text.
std::size_t next_structural(std::string_view text, std::size_t begin) {
    static constexpr std::array<std::string_view, 4> kMarkers{"<parameter=", "</parameter",
                                                              "</function", "</tool_call"};
    std::size_t best = text.size();
    for (std::string_view marker : kMarkers) {
        const std::size_t found = text.find(marker, begin);
        if (found != std::string_view::npos && found < best) { best = found; }
    }
    return best;
}

std::string_view unwrap_value(std::string_view raw) {
    std::string_view value = trim(raw);
    const std::size_t nested = value.find("</");
    if (nested != std::string_view::npos) { value = rtrim(value.substr(0, nested)); }
    if (value.size() >= 7 && value.starts_with("value=\"") && value.back() == '"') {
        value = value.substr(7, value.size() - 8);
    }
    return value;
}

class DialectParser {
public:
    DialectParser(const std::string& text, std::size_t max_name,
                  const QwenToolShapeContracts& contracts)
        : text_(text), max_name_(max_name), contracts_(contracts) {}

    QwenToolTextOutput parse() {
        const std::size_t first = text_.find(kToolOpen);
        if (first == std::string::npos) { return {}; }
        out_.content = std::string(rtrim(std::string_view(text_).substr(0, first)));
        pos_         = first;

        while (pos_ < text_.size()) {
            skip_space();
            if (pos_ >= text_.size()) { break; }
            if (!starts(kToolOpen)) { return {}; }
            pos_ += kToolOpen.size();
            if (!parse_call()) { return {}; }
            skip_space();
            // A call that reaches end of text without a `</tool_call>` is still returned; the
            // dialect stops after the last value when the model ends its turn.
            if (pos_ >= text_.size()) { break; }
            if (!starts(kToolClose)) { return {}; }
            pos_ += kToolClose.size();
        }

        if (out_.calls.empty()) { return {}; }
        out_.is_tool_call_response = true;
        return std::move(out_);
    }

private:
    void skip_space() {
        while (pos_ < text_.size() && is_format_space(text_[pos_])) { ++pos_; }
    }

    bool starts(std::string_view marker) const {
        return text_.compare(pos_, marker.size(), marker) == 0;
    }

    bool parse_call() {
        skip_space();
        if (!starts(kFunction)) { return false; }
        pos_ += kFunction.size();
        const std::size_t end = name_end(text_, pos_, false);
        const std::string candidate(text_, pos_, end - pos_);
        pos_ = end;
        const QwenToolShapeContract* tool = match_tool(contracts_, candidate);
        if (tool == nullptr && !valid_name(candidate, max_name_)) { return false; }
        if (tool == nullptr && !contracts_.tools.empty()) { return false; }
        if (pos_ < text_.size() && text_[pos_] == '>') { ++pos_; }

        QwenToolTextCall call;
        call.name = tool != nullptr ? tool->name : candidate;
        bool first = true;
        bool closed = false;
        bool saw_parameter = false;

        for (;;) {
            skip_space();
            if (starts(kFunctionEnd)) {
                pos_ += kFunctionEnd.size();
                closed = true;
                break;
            }
            if (pos_ >= text_.size() || starts(kToolClose)) { break; }

            std::string_view parameter_name;
            if (starts(kParam)) {
                pos_ += kParam.size();
                const std::size_t parameter_end = name_end(text_, pos_, true);
                parameter_name = trim(std::string_view(text_).substr(pos_, parameter_end - pos_));
                pos_ = parameter_end;
                if (pos_ < text_.size() && (text_[pos_] == '>' || text_[pos_] == ':')) { ++pos_; }
            } else if (text_[pos_] == '<') {
                const std::size_t close = text_.find('>', pos_ + 1);
                if (close == std::string::npos) { return false; }
                parameter_name = std::string_view(text_).substr(pos_ + 1, close - pos_ - 1);
                pos_ = close + 1;
            } else {
                return false;
            }
            saw_parameter = true;

            // The emitted dialect may omit the `</parameter>` closer entirely; in that case the
            // value ends at the next structural marker or at end of text.
            const std::size_t closer = text_.find(kParamEnd, pos_);
            const bool has_closer     = closer != std::string::npos;
            const std::size_t value_end = has_closer ? closer : next_structural(text_, pos_);
            const std::string_view raw = std::string_view(text_).substr(pos_, value_end - pos_);
            pos_ = value_end;
            if (has_closer) {
                pos_ += kParamEnd.size();
                if (pos_ < text_.size() && text_[pos_] == '=') { ++pos_; }
                if (pos_ < text_.size() && text_[pos_] == '>') { ++pos_; }
            }

            const QwenToolValueContract* parameter = match_parameter(tool, parameter_name);
            if (contracts_.tools.empty() || parameter != nullptr) {
                const std::string_view value = unwrap_value(raw);
                std::string encoded;
                if (parameter != nullptr &&
                    parameter->encoding == QwenToolValueContract::Encoding::String) {
                    encoded = encode_string(value);
                } else {
                    Json parsed;
                    encoded = parse_literal(value, parsed) ? parsed.dump() : encode_string(value);
                }
                if (!first) { call.arguments_json += ','; }
                first = false;
                call.arguments_json += encode_string(parameter_name) + ':' + encoded;
            }
        }

        // An incomplete header with no parameter body stays ordinary text (see the incomplete-header
        // oracle). Once a parameter has been seen, a missing closer is a truncated dialect call: keep
        // the parsed call and flag it so the truncation policy can still drop it for output limits.
        if (!closed && !saw_parameter) { return false; }
        if (!closed) { out_.unterminated = true; }
        call.arguments_json = "{" + call.arguments_json + "}";
        out_.calls.push_back(std::move(call));
        return true;
    }

    const std::string& text_;
    std::size_t max_name_;
    const QwenToolShapeContracts& contracts_;
    std::size_t pos_ = 0;
    QwenToolTextOutput out_;
};

} // namespace

// BFCL's multi-turn harness sometimes receives the whole answer plan as a JSON array whose first
// group is a list of Qwen tool-call strings. Unwrap that group before the XML state machine so the
// same structured output is produced instead of returning the raw array as text.
QwenToolTextOutput parse_answer_array(const std::string& text, std::size_t max_tool_name_length,
                                      const QwenToolShapeContracts& contracts) {
    const std::string_view trimmed = trim(text);
    if (!trimmed.starts_with('[')) { return {}; }
    const Json answer = Json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
    if (answer.is_discarded() || !answer.is_array() || answer.empty()) { return {}; }
    const Json& group = answer.front().is_array() ? answer.front() : answer;

    QwenToolTextOutput merged;
    for (const Json& item : group) {
        if (!item.is_string()) { continue; }
        const std::string& encoded = item.get_ref<const std::string&>();
        if (encoded.find("<tool_call>") == std::string::npos) { continue; }
        QwenToolTextOutput parsed =
            parse_qwen_tool_call_dialect(encoded, max_tool_name_length, contracts);
        if (!parsed.is_tool_call_response) { continue; }
        if (!merged.is_tool_call_response) {
            merged              = std::move(parsed);
            merged.content.clear();
        } else {
            for (auto& call : parsed.calls) { merged.calls.push_back(std::move(call)); }
        }
    }
    return merged;
}

QwenToolTextOutput parse_qwen_tool_call_dialect(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const QwenToolShapeContracts& contracts) {
    QwenToolTextOutput parsed = DialectParser(text, max_tool_name_length, contracts).parse();
    if (parsed.is_tool_call_response || parsed.unterminated) { return parsed; }
    return parse_answer_array(text, max_tool_name_length, contracts);
}

} // namespace ninfer::qwen_frontend
