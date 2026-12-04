#pragma once

// Process health for the /health endpoint. Kept separate from the transport so the status code and
// body are unit-testable without an Engine or an artifact.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

struct ServiceHealth {
    bool failed = false;
    // Failed instance indices in pool order; a single-Engine server reports {0} when failed.
    std::vector<std::uint32_t> failed_instances;
};

// 200 {"status":"ok"} while every instance serves; 503
// {"status":"failed","failed_instances":[...]} once any shared execution unit has failed.
[[nodiscard]] std::pair<int, std::string> health_response(const ServiceHealth& health);

} // namespace ninfer::serve
