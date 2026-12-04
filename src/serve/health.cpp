#include "serve/health.h"

#include <nlohmann/json.hpp>

namespace ninfer::serve {

std::pair<int, std::string> health_response(const ServiceHealth& health) {
    if (!health.failed) { return {200, nlohmann::json{{"status", "ok"}}.dump()}; }
    nlohmann::json body{{"status", "failed"}};
    body["failed_instances"] = health.failed_instances;
    return {503, body.dump()};
}

} // namespace ninfer::serve
