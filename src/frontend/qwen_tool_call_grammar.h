#pragma once

#include <ninfer/types.h>
#include "text/grammar.h"

#include <memory>
#include <optional>
#include <string_view>

namespace ninfer::qwen_frontend {

[[nodiscard]] std::unique_ptr<ninfer::text::GrammarSession>
qwen_tool_grammar(ninfer::text::GrammarCompiler& compiler, const ninfer::ToolCallOutputContract& contract,
                  std::string_view reasoning_close, std::string_view continuation,
                  const std::optional<ninfer::OutputConstraint>& body = {});

} // namespace ninfer::qwen_frontend
