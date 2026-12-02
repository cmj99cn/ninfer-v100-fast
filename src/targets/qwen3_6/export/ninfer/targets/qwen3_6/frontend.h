#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::qwen3_6 {

inline constexpr std::size_t kTokenDomain = 248077;

struct FrontendOptions {
    bool vision_enabled                    = true;
    std::uint32_t max_context              = 2'048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
};

struct FrontendResources;
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
};

// One round's published output. `OutputDelta` remains available through the existing
// OutputDelta-only range interface; `events()` exposes the full `OutputEvent` stream, including
// structured tool-call events. `OutputEvent` order in `events()` matches publication order.
class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;
    PublishedOutput(PublishedOutput&& other) noexcept;
    PublishedOutput& operator=(PublishedOutput&& other) noexcept;

    [[nodiscard]] bool empty() const noexcept { return events_.empty(); }

    // Number of channel `OutputDelta`s, not the total `OutputEvent` count.
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.end(); }

    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }

    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }

    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }

    [[nodiscard]] const std::vector<ninfer::OutputEvent>& events() const noexcept { return events_; }

    void clear() noexcept;
    void push_back(OutputDelta value);
    void push_event(ninfer::OutputEvent event);

private:
    std::vector<OutputDelta> values_;
    std::vector<ninfer::OutputEvent> events_;
};

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    // Drain model-origin structured tool calls accumulated by committed previews.
    [[nodiscard]] std::vector<ninfer::GeneratedToolCall> take_tool_calls() noexcept;
    // Request-local output/tool error. No error pending means no value; published events are not retracted.
    [[nodiscard]] std::optional<std::string> output_error() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;

    // TEMPORARY debug capture aid (see runtime/engine/raw_output_log.h). Decodes the committed
    // generated-token stream with this session's own detokenization options and returns exactly the
    // text the reasoning/content parser routed — the structural `</think>` / `<tool_call>` markers
    // are NOT stripped, so a caller can see the raw shard the parser decided on. Not part of the
    // product output contract; remove with the raw-output capture.
    [[nodiscard]] std::string debug_raw_text(std::span<const TokenId> tokens) const;

    // TEMPORARY debug capture aid: decodes the tail of the prompt this session was built from, so a
    // caller can see whether the model was fed a continuation (e.g. a prompt ending mid-tool-call).
    [[nodiscard]] std::string debug_prompt_tail() const;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                 bool allow_prefix_identity = true,
                                                 std::vector<std::string> tool_jsons = {}) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                     const StopPolicy& caller_stop,
                                                     const OutputOptions& output = {},
                                                     const ninfer::ToolChoice& tool_choice = {},
                                                     const ninfer::OutputConstraint& constraint = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

} // namespace ninfer::targets::qwen3_6
