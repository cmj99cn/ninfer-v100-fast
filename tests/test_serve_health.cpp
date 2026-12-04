// Host-only /health contract: status code and body for a healthy and a failed process. No Engine,
// artifact, device or HTTP transport is involved.

#include "serve/health.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

void test_healthy() {
    const auto [status, body] = ninfer::serve::health_response(ninfer::serve::ServiceHealth{});
    check(status == 200, "healthy /health did not return 200");
    const nlohmann::json parsed = nlohmann::json::parse(body);
    check(parsed.at("status") == "ok", "healthy /health did not report status ok");
    check(!parsed.contains("failed_instances"),
          "healthy /health carried a failed_instances field");
}

void test_failed() {
    ninfer::serve::ServiceHealth health;
    health.failed             = true;
    health.failed_instances   = {0, 2};
    const auto [status, body] = ninfer::serve::health_response(health);
    check(status == 503, "failed /health did not return 503");
    const nlohmann::json parsed = nlohmann::json::parse(body);
    check(parsed.at("status") == "failed", "failed /health did not report status failed");
    check(parsed.at("failed_instances") == std::vector<std::uint32_t>{0, 2},
          "failed /health did not name the failed instances");
}

} // namespace

int main() {
    test_healthy();
    test_failed();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
