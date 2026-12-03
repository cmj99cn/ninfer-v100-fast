#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {
namespace {

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

void validate_curve(const SequenceCapacityCurve& curve) {
    if (curve.main_page_tokens == 0 || curve.minimum_main_page_groups == 0 ||
        curve.minimum_main_page_groups > curve.maximum_main_page_groups ||
        curve.minimum_device_reservation_bytes == 0) {
        throw std::invalid_argument("sequence capacity curve is invalid");
    }
    if (curve.minimum_main_page_groups < curve.maximum_main_page_groups &&
        curve.bytes_per_additional_main_page_group == 0) {
        throw std::invalid_argument("expandable sequence capacity curve has zero byte stride");
    }
}

std::uint32_t explicit_page_groups(const KvCapacityPolicy& policy,
                                   const SequenceCapacityCurve& curve) {
    if (policy.explicit_tokens == 0) {
        throw std::invalid_argument("explicit KV capacity must be positive");
    }
    const std::uint64_t pages =
        1ULL + (static_cast<std::uint64_t>(policy.explicit_tokens) - 1ULL) / curve.main_page_tokens;
    if (pages > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("explicit KV page count exceeds uint32");
    }
    return static_cast<std::uint32_t>(pages);
}

} // namespace

std::size_t SequenceCapacityCurve::reservation_bytes(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::size_t additional =
        static_cast<std::size_t>(main_page_groups - minimum_main_page_groups);
    return checked_add(minimum_device_reservation_bytes,
                       checked_mul(additional, bytes_per_additional_main_page_group,
                                   "sequence capacity increment overflows size_t"),
                       "sequence capacity reservation overflows size_t");
}

std::size_t SequenceCapacityCurve::resident_reservation_bytes(
    std::uint32_t resident_groups, std::uint32_t logical_groups) const {
    validate_curve(*this);
    if (resident_groups == 0 || logical_groups == 0) {
        throw std::invalid_argument("resident/logical Main KV page counts must be positive");
    }
    if (resident_groups > logical_groups) {
        throw std::invalid_argument("resident Main KV page count exceeds the logical plan");
    }
    // The split budget must be expressible from a uniform per-group cost. A zero-intercept curve
    // has `minimum_device_reservation_bytes == minimum_main_page_groups * per_group`; a curve with
    // a separate fixed component is not a device-extent curve and is rejected here.
    if (minimum_device_reservation_bytes % minimum_main_page_groups != 0) {
        throw std::invalid_argument(
            "resident KV budgeting requires a zero-intercept capacity curve");
    }
    const std::size_t per_group = minimum_device_reservation_bytes / minimum_main_page_groups;
    if (minimum_main_page_groups < maximum_main_page_groups &&
        per_group != bytes_per_additional_main_page_group) {
        throw std::invalid_argument(
            "resident KV budgeting requires a uniform per-group capacity curve");
    }
    if (main_page_token_bytes > per_group ||
        main_page_resident_bytes != per_group - main_page_token_bytes) {
        throw std::invalid_argument(
            "resident KV budgeting requires a token/resident split of the per-group cost");
    }
    // Only the token K/V planes shrink with the device extent; the always-resident remainder
    // (index-K) is allocated for every logical page group. The resident-only fixed buffers and
    // per-page page tables are part of the same device allocation and are charged here.
    const std::size_t token_bytes =
        checked_mul(resident_groups, main_page_token_bytes,
                    "resident sequence capacity token budget overflows size_t");
    const std::size_t index_bytes =
        checked_mul(logical_groups, main_page_resident_bytes,
                    "resident sequence capacity index budget overflows size_t");
    const std::size_t token_table_bytes =
        checked_mul(resident_groups, resident_per_token_page_bytes,
                    "resident sequence capacity token table budget overflows size_t");
    const std::size_t logical_table_bytes =
        checked_mul(logical_groups, resident_per_logical_page_bytes,
                    "resident sequence capacity logical table budget overflows size_t");
    const std::size_t tables = checked_add(
        checked_add(token_table_bytes, logical_table_bytes,
                    "resident sequence capacity table budget overflows size_t"),
        resident_fixed_bytes, "resident sequence capacity fixed budget overflows size_t");
    return checked_add(
        checked_add(token_bytes, index_bytes,
                    "resident sequence capacity reservation overflows size_t"),
        tables, "resident sequence capacity reservation overflows size_t");
}

std::uint32_t SequenceCapacityCurve::resolved_tokens(std::uint32_t main_page_groups) const {
    validate_curve(*this);
    if (main_page_groups < minimum_main_page_groups ||
        main_page_groups > maximum_main_page_groups) {
        throw std::invalid_argument("Main KV page count is outside the target capacity curve");
    }
    const std::uint64_t tokens = static_cast<std::uint64_t>(main_page_groups) * main_page_tokens;
    if (tokens > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resolved KV token capacity exceeds uint32");
    }
    return static_cast<std::uint32_t>(tokens);
}

KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                         const SequenceCapacityCurve& curve,
                                         std::size_t available_runtime_bytes,
                                         std::uint32_t resident_tokens) {
    validate_curve(curve);

    std::uint32_t pages         = curve.minimum_main_page_groups;
    std::size_t capacity_budget = available_runtime_bytes;
    switch (policy.mode) {
    case KvCapacityMode::Explicit:
        if (policy.automatic_headroom_bytes != 0) {
            throw std::invalid_argument("explicit KV capacity must not carry automatic headroom");
        }
        pages = explicit_page_groups(policy, curve);
        break;
    case KvCapacityMode::Automatic:
        if (available_runtime_bytes < policy.automatic_headroom_bytes) {
            throw std::invalid_argument(
                "automatic KV headroom requires " +
                std::to_string(policy.automatic_headroom_bytes) + " bytes, but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        capacity_budget -= policy.automatic_headroom_bytes;
        if (capacity_budget < curve.minimum_device_reservation_bytes) {
            throw std::invalid_argument(
                "minimum Engine runtime reservation requires " +
                std::to_string(curve.minimum_device_reservation_bytes) + " bytes in addition to " +
                std::to_string(policy.automatic_headroom_bytes) +
                " bytes of automatic headroom, but only " +
                std::to_string(available_runtime_bytes) + " bytes are available after weights");
        }
        if (curve.minimum_main_page_groups < curve.maximum_main_page_groups) {
            const std::size_t additional =
                (capacity_budget - curve.minimum_device_reservation_bytes) /
                curve.bytes_per_additional_main_page_group;
            const std::uint64_t candidate =
                static_cast<std::uint64_t>(curve.minimum_main_page_groups) + additional;
            pages = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(candidate, curve.maximum_main_page_groups));
        }
        break;
    default:
        throw std::invalid_argument("unknown KV capacity policy");
    }

    // Device-resident extent: `0` keeps it equal to the logical plan; otherwise it is the declared
    // token budget rounded up to page groups and clamped to [1, logical pages]. A resident count
    // below the curve's logical minimum is legal because it is only a device budget.
    std::uint32_t resident_pages = pages;
    if (resident_tokens != 0) {
        const std::uint64_t requested =
            1ULL + (static_cast<std::uint64_t>(resident_tokens) - 1ULL) / curve.main_page_tokens;
        resident_pages = static_cast<std::uint32_t>(
            std::clamp<std::uint64_t>(requested, 1ULL, pages));
        // A selected block union, the write span, and the tail must all fit on device. Clamp the
        // requested device extent up to the target's floor, never past the logical plan.
        if (curve.minimum_resident_main_page_groups != 0) {
            resident_pages = std::min(
                pages, std::max(resident_pages, curve.minimum_resident_main_page_groups));
        }
    }

    // Logical and resident reservations coincide in the default path, preserving the exact bytes.
    // The active path carries one more logical QSA page than `pages` (the trailing page), which
    // the index plane and per-logical-page tables allocate for.
    const std::size_t reservation =
        resident_pages == pages ? curve.reservation_bytes(pages)
                                : curve.resident_reservation_bytes(resident_pages, pages + 1U);
    if (reservation > capacity_budget) {
        throw std::invalid_argument("requested Engine runtime reservation requires " +
                                    std::to_string(reservation) + " bytes, but only " +
                                    std::to_string(capacity_budget) +
                                    " bytes are available for runtime capacity");
    }
    const std::uint64_t resident_tokens64 =
        static_cast<std::uint64_t>(resident_pages) * curve.main_page_tokens;
    if (resident_tokens64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("resident KV token capacity exceeds uint32");
    }

    return KvCapacityResolution{
        .mode                                 = policy.mode,
        .main_page_groups                     = pages,
        .maximum_main_page_groups             = curve.maximum_main_page_groups,
        .resolved_tokens                      = curve.resolved_tokens(pages),
        .resident_page_groups                 = resident_pages,
        .resident_resolved_tokens             = static_cast<std::uint32_t>(resident_tokens64),
        .minimum_runtime_reservation_bytes    = curve.minimum_device_reservation_bytes,
        .bytes_per_additional_main_page_group = curve.bytes_per_additional_main_page_group,
        .runtime_reservation_bytes            = reservation,
        .available_after_weights_bytes        = available_runtime_bytes,
        .automatic_headroom_bytes             = policy.automatic_headroom_bytes,
        .planned_slack_bytes                  = available_runtime_bytes - reservation,
    };
}

KvCapacityResolution
resolve_kv_capacity_symmetric(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                              std::span<const std::size_t> available_runtime_bytes_per_device,
                              std::uint32_t resident_tokens) {
    if (available_runtime_bytes_per_device.empty()) {
        throw std::invalid_argument(
            "KV capacity resolution requires at least one device budget");
    }
    // Every device must end up with the same page count (KV addressing is symmetric across
    // devices), so the plan is bounded by whichever device has the least free memory. Each
    // device's own curve is symmetric by construction (equal head split), so resolving once
    // against the bottleneck budget yields the correct per-device reservation for every device.
    const std::size_t bottleneck_bytes = *std::min_element(
        available_runtime_bytes_per_device.begin(), available_runtime_bytes_per_device.end());
    return resolve_kv_capacity(policy, curve, bottleneck_bytes, resident_tokens);
}

} // namespace ninfer::runtime
