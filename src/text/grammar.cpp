#include "text/grammar.h"

#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "fsm_builder.h"
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "json_string_grammar.h"
#include "regex_converter.h"
#include "text/unicode.h"

namespace ninfer::text {
namespace {

void validate_utf8(std::string_view value) {
    (void)unicode_internal::utf8_codepoints(value, "output constraint");
}

xgrammar::Grammar choice_grammar(const std::vector<std::string>& choices) {
    if (choices.empty()) { throw std::invalid_argument("choice requires at least one string"); }
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> alternatives;
    alternatives.reserve(choices.size());
    for (const auto& value : choices) {
        validate_utf8(value);
        alternatives.push_back(builder.AddByteString(value));
    }
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", builder.AddChoices(alternatives))));
}

xgrammar::Grammar reasoning_prefix(std::string_view delimiter) {
    if (delimiter.empty()) { throw std::logic_error("empty reasoning delimiter"); }
    const int length = static_cast<int>(delimiter.size());
    std::vector<int> failure(static_cast<std::size_t>(length));
    for (int i = 1, matched = 0; i < length; ++i) {
        while (matched != 0 && delimiter[static_cast<std::size_t>(i)] != delimiter[static_cast<std::size_t>(matched)]) {
            matched = failure[static_cast<std::size_t>(matched - 1)];
        }
        if (delimiter[static_cast<std::size_t>(i)] == delimiter[static_cast<std::size_t>(matched)]) { ++matched; }
        failure[static_cast<std::size_t>(i)] = matched;
    }
    xgrammar::FSM fsm;
    for (int state = 0; state <= length; ++state) { fsm.AddState(); }
    for (int state = 0; state < length; ++state) {
        const auto advance = [&](int byte) {
            int matched = state;
            while (matched != 0 && byte != static_cast<unsigned char>(delimiter[static_cast<std::size_t>(matched)])) {
                matched = failure[static_cast<std::size_t>(matched - 1)];
            }
            return matched + (byte == static_cast<unsigned char>(delimiter[static_cast<std::size_t>(matched)]));
        };
        int begin = 0;
        int destination = advance(0);
        for (int byte = 1; byte <= 256; ++byte) {
            const int next = byte < 256 ? advance(byte) : -1;
            if (next == destination) { continue; }
            fsm.AddEdge(state, destination, begin, byte - 1);
            begin = byte;
            destination = next;
        }
    }
    xgrammar::GrammarBuilder builder;
    const auto value = xgrammar::AddScalarStringFSM(builder, xgrammar::FSMWithStartEnd(fsm, 0, {length}), "reasoning", false);
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", value)));
}

void validate(const xgrammar::Grammar& grammar, const std::vector<std::string>& vocab, const std::vector<std::int32_t>& eos) {
    for (int i = 0; i < grammar->NumRules(); ++i) {
        const auto& rule = grammar->GetRule(i);
        if (rule.max_tokens >= 0 || rule.max_chars >= 0 || !rule.capture_name.empty() || rule.is_lazy || rule.temperature ||
            grammar->GetSuffixStopInfo(i)) {
            throw std::invalid_argument("GBNF rules cannot set budgets, captures, lazy matching or temperature");
        }
    }
    using Type = xgrammar::Grammar::Impl::GrammarExprType;
    for (int i = 0; i < grammar->NumGrammarExprs(); ++i) {
        const auto expression = grammar->GetGrammarExpr(i);
        if (expression.type == Type::kTagDispatch || expression.type == Type::kTokenTagDispatch || expression.type == Type::kRegex ||
            expression.type == Type::kByteFSM || expression.type == Type::kSubstring) {
            throw std::invalid_argument("grammar uses an extension outside the GBNF contract");
        }
        if (expression.type == Type::kToken || expression.type == Type::kExcludeToken) {
            for (int id : expression) {
                if (id < 0 || static_cast<std::size_t>(id) >= vocab.size() || vocab[static_cast<std::size_t>(id)].empty() ||
                    std::find(eos.begin(), eos.end(), id) != eos.end()) {
                    throw std::invalid_argument("GBNF token references must name ordinary vocabulary tokens");
                }
            }
        }
    }
}

xgrammar::Grammar json_schema_grammar(std::string_view source) {
    const std::string schema = source.empty() ? "{}" : std::string(source);
    return xgrammar::Grammar::FromJSONSchema(schema);
}

} // namespace

class GrammarVocabulary::Impl {
public:
    explicit Impl(std::vector<std::string> value) : pieces(std::move(value)) {}

    std::vector<std::string> pieces;
    mutable std::mutex mutex;
    mutable std::map<unsigned char, std::vector<std::int32_t>> indexes;
};

GrammarVocabulary::GrammarVocabulary(std::vector<std::string> pieces) : impl_(std::make_unique<Impl>(std::move(pieces))) {}
GrammarVocabulary::~GrammarVocabulary() = default;
GrammarVocabulary::GrammarVocabulary(GrammarVocabulary&&) noexcept = default;
GrammarVocabulary& GrammarVocabulary::operator=(GrammarVocabulary&&) noexcept = default;

const std::vector<std::string>& GrammarVocabulary::pieces() const noexcept { return impl_->pieces; }

const std::vector<std::int32_t>& GrammarVocabulary::containing(unsigned char byte) const {
    std::lock_guard lock(impl_->mutex);
    const auto found = impl_->indexes.find(byte);
    if (found != impl_->indexes.end()) { return found->second; }
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < impl_->pieces.size(); ++i) {
        if (impl_->pieces[i].find(static_cast<char>(byte)) != std::string::npos) { ids.push_back(static_cast<std::int32_t>(i)); }
    }
    return impl_->indexes.emplace(byte, std::move(ids)).first->second;
}

class GrammarCompiler::Impl {
public:
    Impl(std::vector<std::string> vocab_, std::vector<std::int32_t> eos_, std::size_t bytes)
        : vocabulary(std::make_shared<GrammarVocabulary>(std::move(vocab_))),
          vocab(vocabulary->pieces()),
          eos(std::move(eos_)),
          tokenizer(vocab, xgrammar::VocabType::RAW, static_cast<int>(vocab.size()), eos),
          compiler(tokenizer, 1, true, static_cast<std::int64_t>(bytes)) {}

    std::shared_ptr<const GrammarVocabulary> vocabulary;
    const std::vector<std::string>& vocab;
    std::vector<std::int32_t> eos;
    xgrammar::TokenizerInfo tokenizer;
    xgrammar::GrammarCompiler compiler;
};

class GrammarSession::Impl {
public:
    Impl(const xgrammar::CompiledGrammar& grammar, int vocab) : matcher(grammar), vocabulary(vocab), words((vocab + 31) / 32) {}

    xgrammar::GrammarMatcher matcher;
    int vocabulary;
    std::size_t words;
    int tentative = 0;
    std::shared_ptr<const GrammarVocabulary> token_bytes;
    std::unique_ptr<GrammarStateConstraint> state;

    void fill(std::span<std::uint32_t> target) {
        if (matcher.IsTerminated()) {
            std::fill(target.begin(), target.end(), 0);
            return;
        }
        std::int64_t shape[] = {1, static_cast<std::int64_t>(words)};
        DLTensor tensor{target.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
        matcher.FillNextTokenBitmask(&tensor);
        if (vocabulary % 32 != 0) { target.back() &= (1u << (vocabulary % 32)) - 1u; }
        if (state) { state->filter(target); }
    }
};

GrammarCompiler::GrammarCompiler(std::vector<std::string> vocabulary, std::vector<std::int32_t> eos, std::size_t cache_bytes)
    : impl_(std::make_unique<Impl>(std::move(vocabulary), std::move(eos), cache_bytes)) {}
GrammarCompiler::~GrammarCompiler() = default;
GrammarCompiler::GrammarCompiler(GrammarCompiler&&) noexcept = default;
GrammarCompiler& GrammarCompiler::operator=(GrammarCompiler&&) noexcept = default;

std::shared_ptr<const GrammarVocabulary> GrammarCompiler::vocabulary() const { return impl_->vocabulary; }

xgrammar::Grammar GrammarCompiler::build_constraint(const ninfer::OutputConstraint& constraint) const {
    try {
        auto choices = constraint.choices;
        if (constraint.kind == ninfer::OutputConstraintKind::Choice) {
            if (!constraint.source.empty()) { throw std::invalid_argument("choice uses literal alternatives, not source text"); }
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
        } else if (!choices.empty()) {
            throw std::invalid_argument("literal alternatives require a choice constraint");
        }
        if (constraint.kind == ninfer::OutputConstraintKind::Grammar) {
            auto parsed = xgrammar::Grammar::FromEBNF(constraint.source, "root");
            validate(parsed, impl_->vocab, impl_->eos);
            return parsed;
        }
        if (constraint.kind == ninfer::OutputConstraintKind::Choice) { return choice_grammar(choices); }
        if (constraint.kind == ninfer::OutputConstraintKind::Regex) {
            validate_utf8(constraint.source);
            return xgrammar::Grammar::FromRegex(xgrammar::NormalizeRegexPattern(constraint.source, true));
        }
        if (constraint.kind == ninfer::OutputConstraintKind::JsonObject) { return json_schema_grammar("{\"type\":\"object\"}"); }
        if (constraint.kind == ninfer::OutputConstraintKind::JsonSchema) { return json_schema_grammar(constraint.source); }
        throw std::invalid_argument("constraint kind is not a standalone grammar");
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        throw std::invalid_argument(std::string(error.what()) + (error.pointer.empty() ? "" : " at " + error.pointer));
    } catch (const xgrammar::LogFatalError& error) {
        throw std::invalid_argument(error.what());
    }
}

std::unique_ptr<GrammarSession> GrammarCompiler::compile_model(
    std::string_view identity, const std::function<xgrammar::Grammar()>& build, std::string_view close, std::string_view continuation,
    std::unique_ptr<GrammarStateConstraint> state) {
    const std::string key = "model:" + std::to_string(close.size()) + ":" + std::string(close) + std::string(identity);
    xgrammar::CompilationCacheAccess access;
    auto compiled = impl_->compiler.CompileCachedGrammar(key, [&] {
        auto grammar = build();
        return close.empty() ? grammar : xgrammar::Grammar::Concat({reasoning_prefix(close), grammar});
    }, &access);
    auto session = std::make_unique<GrammarSession::Impl>(compiled, static_cast<int>(impl_->vocab.size()));
    session->token_bytes = impl_->vocabulary;
    session->state = std::move(state);
    if (!continuation.empty()) {
        if (!session->matcher.AcceptString(std::string(continuation)) || (session->state && !session->state->accept(continuation))) {
            throw std::invalid_argument("assistant continuation is not a prefix of the tool constraint");
        }
        if (session->state) { session->state->confirm(); }
    }
    return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
}

std::unique_ptr<GrammarSession> GrammarCompiler::compile(const ninfer::OutputConstraint& constraint, std::string_view close,
                                                         std::string_view continuation) {
    try {
        auto choices = constraint.choices;
        if (constraint.kind == ninfer::OutputConstraintKind::Choice) {
            if (!constraint.source.empty()) { throw std::invalid_argument("choice uses literal alternatives, not source text"); }
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
        } else if (!choices.empty()) {
            throw std::invalid_argument("literal alternatives require a choice constraint");
        }
        std::string key = std::to_string(static_cast<int>(constraint.kind)) + ":" + std::to_string(close.size()) + ":" +
                          std::string(close) + constraint.source;
        for (const auto& value : choices) { key += std::to_string(value.size()) + ":" + value; }
        xgrammar::CompilationCacheAccess access;
        auto compiled = impl_->compiler.CompileCachedGrammar(key, [&] {
            auto grammar = build_constraint(constraint);
            return close.empty() ? grammar : xgrammar::Grammar::Concat({reasoning_prefix(close), grammar});
        }, &access);
        auto session = std::make_unique<GrammarSession::Impl>(compiled, static_cast<int>(impl_->vocab.size()));
        session->token_bytes = impl_->vocabulary;
        if (!continuation.empty() && !session->matcher.AcceptString(std::string(continuation))) {
            throw std::invalid_argument("assistant continuation is not a prefix of the grammar");
        }
        return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        throw std::invalid_argument(std::string(error.what()) + (error.pointer.empty() ? "" : " at " + error.pointer));
    } catch (const xgrammar::LogFatalError& error) {
        throw std::invalid_argument(error.what());
    }
}

GrammarSession::GrammarSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GrammarSession::~GrammarSession() = default;
GrammarSession::GrammarSession(GrammarSession&&) noexcept = default;
GrammarSession& GrammarSession::operator=(GrammarSession&&) noexcept = default;

std::size_t GrammarSession::mask_words() const noexcept { return impl_->words; }

std::uint32_t GrammarSession::masks(std::span<const std::int32_t> drafts, std::span<std::uint32_t> words) {
    if (drafts.size() >= 32 || impl_->tentative || words.size() != (drafts.size() + 1) * impl_->words) {
        throw std::logic_error("invalid grammar lookahead transaction");
    }
    int advanced = 0;
    bool reachable = true;
    std::uint32_t dead = 0;
    try {
        for (std::size_t position = 0; position <= drafts.size(); ++position) {
            auto mask = words.subspan(position * impl_->words, impl_->words);
            if (reachable && !impl_->matcher.IsTerminated()) {
                impl_->fill(mask);
                if (std::all_of(mask.begin(), mask.end(), [](auto word) { return word == 0; })) {
                    dead |= 1u << position;
                    reachable = false;
                    mask[0] = 1;
                }
            } else {
                std::fill(mask.begin(), mask.end(), 0);
                mask[0] = 1;
            }
            if (position == drafts.size()) { break; }
            const auto draft = drafts[position];
            if (reachable && !impl_->matcher.IsTerminated() && draft >= 0 && draft < impl_->vocabulary &&
                (mask[static_cast<std::size_t>(draft) / 32] & (1u << (static_cast<std::size_t>(draft) % 32))) != 0 &&
                impl_->matcher.AcceptToken(draft)) {
                ++advanced;
                if (impl_->state && !impl_->state->accept(impl_->token_bytes->pieces()[static_cast<std::size_t>(draft)])) {
                    throw std::logic_error("grammar state mask admitted an invalid draft");
                }
            } else {
                reachable = false;
            }
        }
    } catch (...) {
        if (advanced != 0) { impl_->matcher.Rollback(advanced); }
        if (impl_->state) { impl_->state->discard(); }
        throw;
    }
    if (advanced != 0) { impl_->matcher.Rollback(advanced); }
    if (impl_->state) { impl_->state->discard(); }
    return dead;
}

void GrammarSession::accept(std::int32_t token) { accept(std::span(&token, 1)); }

void GrammarSession::accept(std::span<const std::int32_t> tokens) {
    for (const auto token : tokens) {
        if (token < 0 || token >= impl_->vocabulary || impl_->matcher.IsTerminated() || !impl_->matcher.AcceptToken(token)) {
            throw std::logic_error("selected token violates the request grammar");
        }
        ++impl_->tentative;
        if (impl_->state && !impl_->state->accept(impl_->token_bytes->pieces()[static_cast<std::size_t>(token)])) {
            discard();
            throw std::logic_error("selected token violates the request grammar state");
        }
    }
}

void GrammarSession::confirm() noexcept {
    impl_->tentative = 0;
    if (impl_->state) { impl_->state->confirm(); }
}

void GrammarSession::discard() {
    if (impl_->tentative != 0) { impl_->matcher.Rollback(impl_->tentative); }
    impl_->tentative = 0;
    if (impl_->state) { impl_->state->discard(); }
}

} // namespace ninfer::text
