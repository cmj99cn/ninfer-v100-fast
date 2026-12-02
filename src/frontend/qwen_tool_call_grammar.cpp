#include "frontend/qwen_tool_call_grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"
#include "json_string_grammar.h"

namespace ninfer::qwen_frontend {
namespace {

using Json = nlohmann::ordered_json;

inline constexpr std::string_view kToolOpen = "<tool_call>";
inline constexpr std::string_view kToolClose = "</tool_call>";
inline constexpr std::string_view kFunctionOpen = "<function=";
inline constexpr std::string_view kFunctionClose = "</function>";
inline constexpr std::string_view kParamOpen = "<parameter=";
inline constexpr std::string_view kParameterEnd = "\n</parameter>";
inline constexpr std::string_view kParameterCloser = "</parameter";
inline constexpr std::string_view kFunctionCloser = "</function";
inline constexpr std::string_view kToolCloser = "</tool_call";

bool valid_parameter_name(std::string_view name) {
    return !name.empty() && name.find_first_of("<>\r\n") == std::string_view::npos;
}

bool match_tool_delimiter(std::string_view marker, std::size_t& matched, char byte) {
    while (matched != 0 && marker[matched] != byte) {
        auto next = matched - 1;
        while (next != 0 && marker.substr(0, next) != marker.substr(matched - next, next)) { --next; }
        matched = next;
    }
    if (marker[matched] == byte) { ++matched; }
    if (matched != marker.size()) { return false; }
    matched = 0;
    return true;
}

xgrammar::Grammar strict_arguments(const ninfer::ToolDeclaration& tool) {
    try {
        const std::string schema = tool.parameters_json.empty() ? "{}" : tool.parameters_json;
        return xgrammar::JSONSchemaToGrammar(
            schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, true, std::nullopt, false,
            xgrammar::JSONFormat::kQwenXML,
            {std::string(kParameterCloser), std::string(kFunctionCloser), std::string(kToolCloser)});
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        throw std::invalid_argument("tool '" + tool.name + "': " + error.what());
    } catch (const xgrammar::LogFatalError& error) {
        throw std::invalid_argument("tool '" + tool.name + "': " + error.what());
    }
}

int32_t basic_arguments(xgrammar::GrammarBuilder& builder, xgrammar::StringDispatch& names) {
    std::vector<std::pair<std::string, int32_t>> cases;
    const auto parameter = builder.AddSequence({builder.AddByteString(std::string(kParamOpen)), builder.AddRuleRef(names.Add(cases))});
    return builder.AddRuleWithHint("parameters", builder.AddRepeatFromExpr("parameter", parameter, 0, -1));
}

class ToolNameConstraint final : public ninfer::text::GrammarStateConstraint {
public:
    ToolNameConstraint(std::shared_ptr<const ninfer::text::GrammarVocabulary> vocabulary, std::string_view close, bool combined)
        : vocabulary_(std::move(vocabulary)), endings_(vocabulary_->containing('>')), reasoning_close_(close), combined_(combined) {
        cursor_.phase = !close.empty() ? Phase::Reasoning : body_phase();
        committed_ = mark();
    }

    void filter(std::span<std::uint32_t> mask) override {
        if (cursor_.phase == Phase::Body) { return; }
        const auto before = mark();
        for (const auto id : endings_) {
            if (id < 0 || static_cast<std::size_t>(id / 32) >= mask.size()) { continue; }
            if ((mask[static_cast<std::size_t>(id / 32)] & (1u << (id % 32))) == 0) { continue; }
            const auto& bytes = vocabulary_->pieces()[static_cast<std::size_t>(id)];
            if (cursor_.phase != Phase::Name && !(cursor_.phase == Phase::Parameters && cursor_.matched != 0) &&
                bytes.find(kParamOpen) == std::string::npos) {
                continue;
            }
            try {
                if (!consume(bytes)) { mask[static_cast<std::size_t>(id / 32)] &= ~(1u << (id % 32)); }
            } catch (...) {
                restore(before);
                throw;
            }
            restore(before);
        }
    }

    bool accept(std::string_view bytes) override {
        const auto before = mark();
        try {
            if (consume(bytes)) { return true; }
        } catch (...) {
            restore(before);
            throw;
        }
        restore(before);
        return false;
    }

    void confirm() noexcept override {
        inserted_.clear();
        for (auto it = seen_.begin(); it != seen_.end();) {
            if (it->first != cursor_.call) { it = seen_.erase(it); } else { ++it; }
        }
        if (cursor_.phase == Phase::Name) { names_.erase(0, cursor_.name_begin); } else { names_.clear(); }
        cursor_.name_begin = 0;
        committed_ = mark();
    }

    void discard() noexcept override { restore(committed_); }

private:
    enum class Phase { Reasoning, Branch, Text, Function, Parameters, Name, ValueStart, Value, ToolClose, Body };

    struct Cursor {
        Phase phase = Phase::Text;
        std::size_t matched = 0;
        std::size_t closing = 0;
        std::size_t call = 0;
        std::size_t name_begin = 0;
        std::size_t function_matched = 0;
    };

    struct Inserted {
        std::size_t call;
        const std::string* name;
    };

    struct Mark {
        Cursor cursor;
        std::size_t bytes;
        std::size_t inserted;
    };

    Phase body_phase() const { return combined_ ? Phase::Branch : Phase::Text; }
    Mark mark() const { return {cursor_, names_.size(), inserted_.size()}; }

    void restore(const Mark& mark) noexcept {
        while (inserted_.size() > mark.inserted) {
            const auto value = inserted_.back();
            auto found = seen_.find(value.call);
            if (found != seen_.end()) {
                found->second.erase(*value.name);
                if (found->second.empty()) { seen_.erase(found); }
            }
            inserted_.pop_back();
        }
        names_.resize(mark.bytes);
        cursor_ = mark.cursor;
    }

    bool consume(std::string_view bytes) {
        for (const char byte : bytes) {
            switch (cursor_.phase) {
            case Phase::Reasoning:
                if (match_tool_delimiter(reasoning_close_, cursor_.matched, byte)) { cursor_.phase = body_phase(); }
                break;
            case Phase::Branch:
                if (byte == ' ' || byte == '\n' || byte == '\r' || byte == '\t') { break; }
                cursor_.phase = byte == '<' ? Phase::Text : Phase::Body;
                if (cursor_.phase == Phase::Body) { break; }
                [[fallthrough]];
            case Phase::Text:
                if (match_tool_delimiter(kToolOpen, cursor_.matched, byte)) {
                    ++cursor_.call;
                    cursor_.phase = Phase::Function;
                } else if (match_tool_delimiter(kFunctionOpen, cursor_.function_matched, byte)) {
                    return false;
                }
                break;
            case Phase::Function:
                if (byte == '>') { cursor_.phase = Phase::Parameters; }
                break;
            case Phase::Parameters:
                if (match_tool_delimiter(kParamOpen, cursor_.matched, byte)) {
                    cursor_.phase = Phase::Name;
                    cursor_.closing = 0;
                    cursor_.name_begin = names_.size();
                } else if (match_tool_delimiter(kFunctionClose, cursor_.closing, byte)) {
                    cursor_.phase = Phase::ToolClose;
                    cursor_.matched = 0;
                }
                break;
            case Phase::Name:
                if (byte != '>') {
                    names_ += byte;
                } else {
                    auto& names = seen_[cursor_.call];
                    const auto [entry, added] = names.emplace(names_.substr(cursor_.name_begin));
                    if (!added) { return false; }
                    inserted_.push_back({cursor_.call, &*entry});
                    cursor_.phase = Phase::ValueStart;
                }
                break;
            case Phase::ValueStart:
                cursor_.phase = Phase::Value;
                break;
            case Phase::Value:
                if (match_tool_delimiter(kParameterEnd, cursor_.matched, byte)) { cursor_.phase = Phase::Parameters; }
                break;
            case Phase::ToolClose:
                if (match_tool_delimiter(kToolClose, cursor_.matched, byte)) { cursor_.phase = Phase::Text; }
                break;
            case Phase::Body:
                break;
            }
        }
        return true;
    }

    std::shared_ptr<const ninfer::text::GrammarVocabulary> vocabulary_;
    const std::vector<std::int32_t>& endings_;
    std::string reasoning_close_;
    bool combined_;
    Cursor cursor_;
    std::string names_;
    std::unordered_map<std::size_t, std::unordered_set<std::string>> seen_;
    std::vector<Inserted> inserted_;
    Mark committed_;
};

std::optional<ninfer::OutputConstraint> body_constraint(const std::optional<ninfer::OutputConstraint>& body) {
    if (!body || body->kind == ninfer::OutputConstraintKind::None || body->kind == ninfer::OutputConstraintKind::ToolCall) { return std::nullopt; }
    return body;
}

std::vector<ninfer::ToolDeclaration> selected_tools(const ninfer::ToolCallOutputContract& contract) {
    std::vector<ninfer::ToolDeclaration> selected;
    if (contract.allowed_names) {
        for (const auto& name : *contract.allowed_names) {
            const bool declared = std::any_of(contract.tools.begin(), contract.tools.end(),
                                             [&](const auto& tool) { return tool.name == name; });
            if (!declared) { throw std::invalid_argument("tool choice refers to undeclared tool: " + name); }
        }
    }
    for (const auto& tool : contract.tools) {
        if (!contract.allowed_names || std::find(contract.allowed_names->begin(), contract.allowed_names->end(), tool.name) !=
                                           contract.allowed_names->end()) {
            selected.push_back(tool);
        }
    }
    return selected;
}

xgrammar::Grammar build(ninfer::text::GrammarCompiler& compiler, const ninfer::ToolCallOutputContract& contract,
                        const std::vector<ninfer::ToolDeclaration>& tools, const std::optional<ninfer::OutputConstraint>& body) {
    std::optional<xgrammar::Grammar> json;
    if (body) { json = compiler.build_constraint(*body); }
    if (json && tools.empty()) { return *json; }
    xgrammar::GrammarBuilder builder;
    if (tools.empty()) {
        return builder.Get(builder.AddRuleWithHint(
            "root", builder.AddTagDispatch(xgrammar::Grammar::Impl::TagDispatch{{}, false, {std::string(kToolOpen)}})));
    }
    std::vector<int32_t> choices;
    const auto raw_value = xgrammar::SubGrammarAdder::Apply(
        &builder, xgrammar::StringConstraints({}, 0, -1,
                                              {std::string(kParameterCloser), std::string(kFunctionCloser),
                                               std::string(kToolCloser)},
                                              false));
    const auto raw_rule = builder.AddRuleWithHint(
        "parameter_value", builder.AddSequence({builder.AddRuleRef(raw_value), builder.AddByteString(std::string(kParameterEnd) + "\n")}));
    xgrammar::StringDispatch names(builder, ">\n", raw_rule, "<>\r\n=,\t ", true);
    for (const auto& tool : tools) {
        const bool schema_bound = tool.strict || !tool.parameters_json.empty();
        const auto parameters = schema_bound ? xgrammar::SubGrammarAdder::Apply(&builder, strict_arguments(tool))
                                             : basic_arguments(builder, names);
        choices.push_back(builder.AddSequence({builder.AddByteString("\n<function=" + tool.name + ">\n"), builder.AddRuleRef(parameters),
                                               builder.AddByteString("</function>\n</tool_call>")}));
    }
    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto next_call = builder.AddSequence({builder.AddByteString("\n<tool_call>"), builder.AddRuleRef(call_body)});
    const auto tail = contract.parallel ? builder.AddRepeatFromExpr("calls", next_call, 0, -1) : builder.AddEmptyStr();
    const auto first = builder.AddRuleWithHint("calls", builder.AddSequence({builder.AddRuleRef(call_body), tail}));
    const auto root = (contract.required || body)
                          ? builder.AddSequence({builder.AddByteString(std::string(kToolOpen)), builder.AddRuleRef(first)})
                          : builder.AddTagDispatch(xgrammar::Grammar::Impl::TagDispatch{
                                {{std::string(kToolOpen), first}}, false, {}});
    auto calls = xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    return json && !contract.required ? xgrammar::Grammar::Union(std::vector<xgrammar::Grammar>{*json, calls}) : calls;
}

} // namespace

std::unique_ptr<ninfer::text::GrammarSession>
qwen_tool_grammar(ninfer::text::GrammarCompiler& compiler, const ninfer::ToolCallOutputContract& contract, std::string_view reasoning_close,
                  std::string_view continuation, const std::optional<ninfer::OutputConstraint>& body) {
    auto tools = selected_tools(contract);
    const auto effective_body = body_constraint(body);
    Json identity{{"qwen_tools", Json::array()}, {"required", contract.required}, {"parallel", contract.parallel}};
    if (effective_body) {
        identity["body"] = {{"kind", static_cast<int>(effective_body->kind)}, {"source", effective_body->source}};
    }
    for (const auto& tool : tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}, {"schema", tool.parameters_json}, {"definition", tool.definition_json}};
        identity["qwen_tools"].push_back(std::move(entry));
    }
    if (effective_body) {
        identity["body"]["choices"] = effective_body->choices;
    }
    return compiler.compile_model(identity.dump(), [&] { return build(compiler, contract, tools, effective_body); }, reasoning_close, continuation,
                                  tools.empty() ? nullptr
                                                : std::make_unique<ToolNameConstraint>(compiler.vocabulary(), reasoning_close, effective_body.has_value()));
}

} // namespace ninfer::qwen_frontend
