#pragma once

// Copyright 2026 NInfer contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Qwen tool-call format contract and its dialect handling follow Neroued/ninfer:
//         src/models/common/qwen/frontend/tool_call_parser.h
//         https://github.com/Neroued/ninfer
//         commit 40dec5ff312809d162cbe41dd5682e054e0bcc00
// This is NOT a faithful port of the upstream streaming ToolCallOutputDecoder state machine
// (multiple states, UTF-8 split-marker holding, tri-state codec). Upstream publishes OutputEvent
// deltas through its BodyDecoder contract, while this fork's Engine publishes only Content/
// Reasoning text (OutputDelta) and the serving adapter owns tool-call output framing. Instead this
// is a whole-string fallback parser for the relaxed dialect this checkpoint emits: a single
// DialectParser with only Json/String value encoding, plus fork-specific match_tool, unwrap_value
// and parse_answer_array. It is string-in / string-out and needs no OutputDelta/OutputSession
// contract change.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::qwen_frontend {

struct QwenToolValueContract {
    enum class Encoding : std::uint8_t { Json, String };

    std::string name;
    Encoding encoding = Encoding::Json;
};

struct QwenToolShapeContract {
    std::string name;
    std::vector<QwenToolValueContract> parameters;
    bool unambiguous = true;
};

struct QwenToolShapeContracts {
    std::vector<QwenToolShapeContract> tools;
};

struct QwenToolTextCall {
    std::string name;
    std::string arguments_json;
};

struct QwenToolTextOutput {
    bool is_tool_call_response = false;
    bool unterminated          = false;
    std::string content;
    std::vector<QwenToolTextCall> calls;
};

// Parses the Qwen <tool_call> output dialect. Canonical XML is handled byte-for-byte by the
// serving adapter's established path; this parser recognizes the relaxed dialect emitted by
// Flash-Next checkpoints: names terminated by a newline instead of '>', bare <parameter_name>
// tags, `value="..."` payloads and `</parameter=` closers. Declared contracts decide which
// parameters survive and whether a value is JSON-decoded or kept as a string.
[[nodiscard]] QwenToolTextOutput
parse_qwen_tool_call_dialect(const std::string& text, std::size_t max_tool_name_length,
                             const QwenToolShapeContracts& contracts);

} // namespace ninfer::qwen_frontend
