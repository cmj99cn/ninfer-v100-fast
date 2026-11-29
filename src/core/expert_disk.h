// Copyright 2026 The NInfer Authors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Port of upstream `src/core/expert_disk.h` from iamwavecut/ninfer-all (Apache-2.0), commit
// 9ba1276 (2026-11-28). Adaptation: `ExpertDirect` is declared here instead of including the upstream `ninfer/model_enums.h`, which this fork does not carry. The enum values and the `ExpertDiskReads` fields are unchanged.
#pragma once

#include <cstdint>
#include <filesystem>

namespace ninfer {

// The upstream enum lives in `ninfer/model_enums.h`, which this fork does not carry. Its three
// values are kept verbatim; only its declaration site moved.
enum class ExpertDirect : std::uint8_t {
    Auto,
    On,
    Off,
};

// How disk experts reach the device: from the artifact's files, or striped over them and a drive
// mirror's copies (core/expert_mirror.h); through host memory, or with ExpertDirect straight into
// device memory (core/expert_direct.h).
struct ExpertDiskReads {
    std::filesystem::path mirror;
    ExpertDirect direct = ExpertDirect::Auto;
    // Tests: with ExpertDirect::On, the direct path's host window (DirectExpertWindow::open).
    bool host_window = false;
};

} // namespace ninfer
