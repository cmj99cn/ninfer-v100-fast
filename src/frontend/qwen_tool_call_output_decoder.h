#pragma once

// Strict Qwen `<tool_call>` output decoder (core, model-origin only).
//
// Unlike the relaxed `parse_qwen_tool_call_dialect`, this scanner is *strict*: a `<tool_call>` is
// executable only when the full `<tool_call> ... <function=NAME> ... </function> </tool_call>`
// frame is present and every `<parameter=KEY> VALUE </parameter>` has its `</parameter>`. Required
// closers `</function>` / `</parameter>` / `</tool_call>` are mandatory; nothing is fabricated —
// no punctuation is appended, no missing required parameter is invented, no incomplete call is
// `Complete`. Malformed or truncated calls produce `ToolCallEnd(Incomplete)` and an
// `ninfer::GeneratedToolCall` with `ToolCallStatus::Incomplete`, never an executable `Complete`.
//
// Feeding is streaming: `feed` may receive arbitrarily chunked bytes (including across UTF-8
// boundaries and across every marker); `streaming chunking == whole-string`. Per-session `index`
// on `ToolCallStart`/`ToolArgumentsDelta`/`ToolCallEnd` is monotonic and never reused.
//
// `raw=true` (or no tool contract) constructs no tool events; content passes through untouched.
// The tool contract is the *same* `ninfer::ToolCallOutputContract` used for prompt rendering:
// an undeclared/unknown tool is not executable; `allowed_names` restricts names; `parallel=false`
// forbids a second call. Content outside `<tool_call>` regions is emitted as `OutputDelta`.

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::qwen_frontend {

struct QwenToolTextOutput;

class ToolCallOutputDecoder {
public:
    explicit ToolCallOutputDecoder(ninfer::ToolCallOutputContract contract = {}, bool raw = false);

    // Feed committed content bytes; returns events appended since the previous call, in order.
    std::vector<ninfer::OutputEvent> feed(std::string_view bytes);

    // Terminate the stream. FinishReason truncation (`OutputLimit`, `ContextCapacity`, `Cancelled`,
    // `StopString`, `StopToken`, `None`) never turns an open/incomplete call into `Complete`.
    // `StopString` consistency: any `GeneratedToolCall` emitted matches the tool events published.
    std::vector<ninfer::OutputEvent> finish(ninfer::FinishReason reason);

    // Drain completed `GeneratedToolCall`s (Complete and Incomplete) in emission order.
    [[nodiscard]] std::vector<ninfer::GeneratedToolCall> take_tool_calls() noexcept;

    [[nodiscard]] bool in_tool_call() const noexcept { return in_tool_call_; }
    [[nodiscard]] bool raw() const noexcept { return raw_; }
    [[nodiscard]] std::uint32_t next_tool_index() const noexcept { return tool_index_; }
    [[nodiscard]] const ninfer::ToolCallOutputContract& contract() const noexcept { return contract_; }
    // Request-local output diagnostic. Absent means no error pending; published events are not
    // retracted. Set for malformed/disallowed/duplicate output and when required has no Complete.
    [[nodiscard]] std::optional<std::string> error() const { return error_; }

private:
    // A BFCL answer plan arrives as a whole JSON array of Qwen tool-call strings. It is not XML and
    // may contain literal `<tool_call>` text inside a JSON string, so a leading array must be
    // resolved with the shared relaxed parser before the strict XML scanner sees it.
    enum class LeadCheck { Proceed, Hold, Consumed };

    ninfer::ToolCallOutputContract contract_;
    bool raw_ = false;
    std::string pending_;      // unprocessed content
    std::string inside_;       // accumulated inside `<tool_call>`
    bool in_tool_call_ = false;
    bool started_ = false;     // `<tool_call>` seen for the current block
    std::uint32_t tool_index_ = 0;
    std::vector<ninfer::GeneratedToolCall> tool_calls_;
    std::optional<std::string> error_;
    bool finished_ = false;
    std::uint32_t completed_calls_ = 0;
    bool leading_checked_ = false;

    bool tool_enabled() const noexcept;
    bool name_allowed(const std::string& name) const noexcept;
    void emit_plain(std::vector<ninfer::OutputEvent>& out, std::string_view text) const;
    void emit_call(std::vector<ninfer::OutputEvent>& out, const std::string& inside);
    void close_incomplete(std::vector<ninfer::OutputEvent>& out, const std::string& name,
                          const std::string& args_prefix);
    LeadCheck check_leading_answer_array(std::vector<ninfer::OutputEvent>& out);
    void emit_answer_calls(std::vector<ninfer::OutputEvent>& out,
                           const QwenToolTextOutput& parsed);
    void scan_pending(std::vector<ninfer::OutputEvent>& out);
};

} // namespace ninfer::qwen_frontend
