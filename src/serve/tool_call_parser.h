#pragma once

#include "serve/request.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace ninfer::serve {

// Protocol wire identifier for a model-origin tool call (`call_<16 hex>`); core has no id.
[[nodiscard]] std::string new_tool_call_id();

// Terminal disposition of the region withheld behind a possible Qwen <tool_call>.
enum class ToolCallTerminal {
    Flush, // no structured call: emit the withheld region as ordinary content
    Drop,  // structured call, or a truncated dangling one: discard the withheld region
};

// Incrementally publishes text that is provably outside a possible Qwen
// <tool_call> suffix. At terminal time the withheld region is either flushed
// verbatim (ordinary/malformed text) or discarded. This is a no-leak streaming
// projection only: it never produces a tool call. Structured tool output comes
// solely from core's shared ninfer::qwen_frontend::ToolCallOutputDecoder.
class ToolCallStreamFilter {
public:
    std::string feed(std::string_view text);
    std::string finish(ToolCallTerminal terminal);

    [[nodiscard]] std::size_t emitted_bytes() const noexcept { return emitted_bytes_; }

private:
    std::string pending_;
    std::string tool_region_;
    std::size_t emitted_bytes_ = 0;
    bool saw_tool_marker_      = false;
    bool finished_             = false;
};

} // namespace ninfer::serve
