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
// Port of upstream `src/core/file_read_error.h` from iamwavecut/ninfer-all
// (Apache-2.0), commit 9ba1276 (2026-11-28). Only this provenance header was
// added; the class is unchanged.

#pragma once

#include <stdexcept>

namespace ninfer {

// A positioned read of a model file that failed while the Engine ran. The round that needed the
// bytes cannot finish, but the reader keeps nothing resident that the failed read would have
// supplied, so an Engine may fail the requests of that round and keep serving.
class FileReadError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace ninfer
