#pragma once

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xgrammar {
class Grammar;
}

namespace ninfer::text {

class GrammarVocabulary {
public:
    explicit GrammarVocabulary(std::vector<std::string> pieces);
    ~GrammarVocabulary();
    GrammarVocabulary(GrammarVocabulary&&) noexcept;
    GrammarVocabulary& operator=(GrammarVocabulary&&) noexcept;
    GrammarVocabulary(const GrammarVocabulary&) = delete;
    GrammarVocabulary& operator=(const GrammarVocabulary&) = delete;

    [[nodiscard]] const std::vector<std::string>& pieces() const noexcept;
    [[nodiscard]] const std::vector<std::int32_t>& containing(unsigned char byte) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

class GrammarStateConstraint {
public:
    virtual ~GrammarStateConstraint() = default;
    virtual void filter(std::span<std::uint32_t> mask) = 0;
    virtual bool accept(std::string_view bytes) = 0;
    virtual void confirm() noexcept = 0;
    virtual void discard() noexcept = 0;
};

class GrammarSession {
public:
    ~GrammarSession();
    GrammarSession(GrammarSession&&) noexcept;
    GrammarSession& operator=(GrammarSession&&) noexcept;
    GrammarSession(const GrammarSession&) = delete;
    GrammarSession& operator=(const GrammarSession&) = delete;

    [[nodiscard]] std::uint32_t masks(std::span<const std::int32_t> drafts, std::span<std::uint32_t> words);
    void accept(std::int32_t token);
    void accept(std::span<const std::int32_t> tokens);
    void confirm() noexcept;
    void discard();
    [[nodiscard]] std::size_t mask_words() const noexcept;

private:
    class Impl;
    explicit GrammarSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class GrammarCompiler;
};

class GrammarCompiler {
public:
    GrammarCompiler(std::vector<std::string> vocabulary, std::vector<std::int32_t> eos, std::size_t cache_bytes);
    ~GrammarCompiler();
    GrammarCompiler(GrammarCompiler&&) noexcept;
    GrammarCompiler& operator=(GrammarCompiler&&) noexcept;
    GrammarCompiler(const GrammarCompiler&) = delete;
    GrammarCompiler& operator=(const GrammarCompiler&) = delete;

    [[nodiscard]] std::unique_ptr<GrammarSession> compile(const ninfer::OutputConstraint& constraint,
                                                           std::string_view reasoning_close,
                                                           std::string_view continuation);
    [[nodiscard]] xgrammar::Grammar build_constraint(const ninfer::OutputConstraint& constraint) const;
    [[nodiscard]] std::unique_ptr<GrammarSession> compile_model(
        std::string_view identity, const std::function<xgrammar::Grammar()>& build, std::string_view reasoning_close,
        std::string_view continuation, std::unique_ptr<GrammarStateConstraint> state = {});
    [[nodiscard]] std::shared_ptr<const GrammarVocabulary> vocabulary() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::text
