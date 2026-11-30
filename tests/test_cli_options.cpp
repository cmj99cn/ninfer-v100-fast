// The CLI stop-policy and diagnostic option surface that is not the rope surface.
//
// Host-only: no artifact, no device, no engine construction. The subject is
// `ninfer::cli::parse_options` plus the one public default it has to agree with.
//
// `--ignore-eos` exists because a fixed-length decode to the context ceiling is impossible
// otherwise: the checkpoint's own `eos_token_id` set ends generation after ~1,900 tokens, it comes
// from `generation_config.json` inside the artifact, and nothing else on the CLI or the serve
// surface can drop it. Getting its default wrong is not a visible error -- it is a soak that ends
// early, or a product request that never terminates -- so the default is asserted here as
// explicitly as the flag itself.
//
// SCOPE NOTE, deliberate: the wiring `request.stop.include_model_defaults = !cli.ignore_eos` lives
// in `apps/cli/main.cpp`'s `main()`, which cannot be linked into a test without also constructing
// an Engine and loading an artifact. So this file tests the parsed option, and pins the other half
// of that expression -- that `StopPolicy::include_model_defaults` defaults to `true`, i.e. that
// `!ignore_eos` reproduces the pre-existing behavior when the flag is absent. If the assignment in
// main.cpp is ever deleted, these checks still pass; what they prevent is the option surface
// drifting under it.

#include "options.h" // apps/cli

#include "ninfer/types.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

ninfer::cli::Options parse_cli(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

// The minimum legal invocation: an artifact path and exactly one of --prompt/--messages.
std::vector<std::string> base() { return {"ninfer", "m.ninfer", "--prompt", "hi"}; }

std::vector<std::string> with(std::vector<std::string> extra) {
    std::vector<std::string> arguments = base();
    for (std::string& item : extra) { arguments.push_back(std::move(item)); }
    return arguments;
}

void check_ignore_eos() {
    const ninfer::cli::Options omitted = parse_cli(base());
    check(!omitted.ignore_eos, "--ignore-eos is not off by default");

    const ninfer::cli::Options set = parse_cli(with({"--ignore-eos"}));
    check(set.ignore_eos, "--ignore-eos did not set ignore_eos");

    // The public default the CLI's `!ignore_eos` has to reproduce when the flag is absent: with no
    // flag, the request must keep the checkpoint's own stop tokens.
    const ninfer::StopPolicy policy_default;
    check(policy_default.include_model_defaults,
          "StopPolicy::include_model_defaults no longer defaults to true, so `!ignore_eos` no "
          "longer reproduces the default stop behavior");
    check(policy_default.include_model_defaults == !omitted.ignore_eos,
          "the CLI default and the StopPolicy default disagree about model stop tokens");

    // It is a valueless flag: it must not swallow the following argument.
    const ninfer::cli::Options followed = parse_cli(with({"--ignore-eos", "--max-new", "64"}));
    check(followed.ignore_eos && followed.max_new == 64U,
          "--ignore-eos consumed the option that followed it");

    // Position independence, and no interference with the flags the 1M soak runs it beside.
    const ninfer::cli::Options soak = parse_cli(
        with({"--greedy", "--ignore-eos", "--no-thinking", "--print-token-ids", "--max-new", "16"}));
    check(soak.ignore_eos, "--ignore-eos was lost among the other soak flags");
    check(soak.greedy && soak.sampling.temperature.has_value() &&
              soak.sampling.temperature.value() == 0.0F,
          "--greedy did not survive alongside --ignore-eos");
    check(!soak.enable_thinking, "--no-thinking did not survive alongside --ignore-eos");
    check(soak.print_token_ids, "--print-token-ids did not survive alongside --ignore-eos");
    check(soak.max_new == 16U, "--max-new did not survive alongside --ignore-eos");

    // Explicit stop conditions are a separate mechanism and must remain usable with it: the flag
    // drops the CHECKPOINT's stop tokens, not the caller's.
    const ninfer::cli::Options with_stops =
        parse_cli(with({"--ignore-eos", "--stop-token-id", "7", "--stop", "END"}));
    check(with_stops.ignore_eos, "--ignore-eos was lost when explicit stops were present");
    check(with_stops.stop_token_ids.size() == 1 && with_stops.stop_token_ids.front() == 7,
          "--stop-token-id was lost alongside --ignore-eos");
    check(with_stops.stop_strings.size() == 1 && with_stops.stop_strings.front().text == "END",
          "--stop was lost alongside --ignore-eos");
}

void check_speculative_companion() {
    const ninfer::cli::Options dflash2 = parse_cli(
        with({"--spec", "dflash2", "--draft-tokens", "7", "--draft-model", "draft.infernix"}));
    check(dflash2.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
              dflash2.speculative.draft_tokens == 7U &&
              dflash2.draft_model == "draft.infernix",
          "--spec dflash2/--draft-model did not reach the CLI options");

    bool missing_model_rejected = false;
    try {
        (void)parse_cli(with({"--spec", "dflash2", "--draft-tokens", "7"}));
    } catch (const std::invalid_argument& error) {
        missing_model_rejected =
            std::string(error.what()).find("--spec dflash2 requires --draft-model <path>") !=
            std::string::npos;
    }
    check(missing_model_rejected, "--spec dflash2 without --draft-model was accepted");

    const ninfer::cli::Options disabled = parse_cli(with({"--spec", "none"}));
    check(disabled.speculative.backend == ninfer::SpeculativeBackend::None,
          "--spec none did not select the disabled backend");
}

void check_expert_mode() {
    check(parse_cli(base()).expert_mode == ninfer::ExpertMode::Resident,
          "--expert-mode is not resident by default");
    check(parse_cli(with({"--expert-mode", "layered"})).expert_mode == ninfer::ExpertMode::Layered,
          "--expert-mode layered did not reach the CLI options");
    check(parse_cli(with({"--expert-mode", "resident"})).expert_mode == ninfer::ExpertMode::Resident,
          "--expert-mode resident was not accepted");

    bool invalid_rejected = false;
    try {
        (void)parse_cli(with({"--expert-mode", "other"}));
    } catch (const std::invalid_argument&) {
        invalid_rejected = true;
    }
    check(invalid_rejected, "an invalid --expert-mode value was accepted");
}

void check_expert_residency() {
    check(parse_cli(base()).expert_residency == ninfer::ExpertResidency::Device,
          "--expert-residency is not device by default");
    check(parse_cli(base()).expert_host_mib == 4096, "the host arena budget is not 4096 by default");
    check(parse_cli(with({"--expert-residency", "host"})).expert_residency ==
              ninfer::ExpertResidency::Host,
          "--expert-residency host did not reach the CLI options");
    check(parse_cli(with({"--expert-residency", "disk"})).expert_residency ==
              ninfer::ExpertResidency::Disk,
          "--expert-residency disk did not reach the CLI options");
    check(parse_cli(with({"--expert-residency", "device"})).expert_residency ==
              ninfer::ExpertResidency::Device,
          "--expert-residency device was not accepted");
    check(parse_cli(with({"--expert-host-mib", "128"})).expert_host_mib == 128,
          "--expert-host-mib did not reach the CLI options");

    bool invalid_rejected = false;
    try {
        (void)parse_cli(with({"--expert-residency", "other"}));
    } catch (const std::invalid_argument&) {
        invalid_rejected = true;
    }
    check(invalid_rejected, "an invalid --expert-residency value was accepted");

    check(parse_cli(base()).expert_dma_share == 0.0,
          "--expert-dma-share is not zero by default");
    check(parse_cli(with({"--expert-dma-share", "0.25"})).expert_dma_share == 0.25,
          "--expert-dma-share F did not reach the CLI options");
    check(parse_cli(with({"--expert-dma-share", "auto"})).expert_dma_share == -1.0,
          "--expert-dma-share auto did not reach the CLI options");
    check(parse_cli(with({"--expert-cpu-threads", "4"})).expert_cpu_threads == 4,
          "--expert-cpu-threads did not reach the CLI options");
    bool share_rejected = false;
    try {
        (void)parse_cli(with({"--expert-dma-share", "1.5"}));
    } catch (const std::invalid_argument&) {
        share_rejected = true;
    }
    check(share_rejected, "an out-of-range --expert-dma-share was accepted");
    check(parse_cli(with({"--pcie-frac", "0.75"})).expert_dma_share == 0.25,
          "--pcie-frac F did not map to the complementary CPU share");
    check(parse_cli(with({"--pcie-frac", "auto"})).expert_dma_share == -1.0,
          "--pcie-frac auto did not select the fitted share");
    check(parse_cli(with({"--pool-workers", "6"})).expert_cpu_threads == 6,
          "--pool-workers did not reach the CPU pool bound");

    check(parse_cli(base()).expert_prewarm == ninfer::ExpertPrewarm::Auto,
          "background prewarm is not auto by default");
    check(parse_cli(base()).prewarm_reserve_gib == 12, "the prewarm reserve is not 12 GiB by default");
    check(parse_cli(with({"--expert-prewarm", "0"})).expert_prewarm == ninfer::ExpertPrewarm::Off,
          "--expert-prewarm 0 did not disable prewarm");
    check(parse_cli(with({"--expert-prewarm", "1"})).expert_prewarm == ninfer::ExpertPrewarm::On,
          "--expert-prewarm 1 did not enable prewarm");
    check(parse_cli(with({"--expert-prewarm", "auto"})).expert_prewarm == ninfer::ExpertPrewarm::Auto,
          "--expert-prewarm auto was not accepted");
    check(parse_cli(with({"--prewarm-reserve-gib", "24"})).prewarm_reserve_gib == 24,
          "--prewarm-reserve-gib did not reach the CLI options");
    bool prewarm_rejected = false;
    try {
        (void)parse_cli(with({"--expert-prewarm", "maybe"}));
    } catch (const std::invalid_argument&) {
        prewarm_rejected = true;
    }
    check(prewarm_rejected, "an invalid --expert-prewarm value was accepted");
    check(parse_cli(with({"--expert-cache-profile", "profile.txt"})).expert_cache_profile ==
              "profile.txt",
          "--expert-cache-profile did not reach the CLI options");
}

// The option surface is a contract with the operator, not only with the parser: an option that
// parses but is undocumented is an option nobody finds.
void check_documented() {
    const std::string usage = ninfer::cli::usage_text("ninfer");
    check(usage.find("--ignore-eos") != std::string::npos,
          "--ignore-eos is missing from the CLI usage text");
    check(usage.find("--draft-model") != std::string::npos,
          "--draft-model is missing from the CLI usage text");
    check(usage.find("--expert-mode") != std::string::npos,
          "--expert-mode is missing from the CLI usage text");
    check(usage.find("--expert-residency") != std::string::npos,
          "--expert-residency is missing from the CLI usage text");
    check(usage.find("--expert-host-mib") != std::string::npos,
          "--expert-host-mib is missing from the CLI usage text");
    check(usage.find("--expert-dma-share") != std::string::npos,
          "--expert-dma-share is missing from the CLI usage text");
    check(usage.find("--expert-cpu-threads") != std::string::npos,
          "--expert-cpu-threads is missing from the CLI usage text");
    check(usage.find("--pcie-frac") != std::string::npos,
          "--pcie-frac is missing from the CLI usage text");
    check(usage.find("--pool-workers") != std::string::npos,
          "--pool-workers is missing from the CLI usage text");
    check(usage.find("--expert-prewarm") != std::string::npos,
          "--expert-prewarm is missing from the CLI usage text");
    check(usage.find("--prewarm-reserve-gib") != std::string::npos,
          "--prewarm-reserve-gib is missing from the CLI usage text");
}

} // namespace

int main() {
    check_ignore_eos();
    check_speculative_companion();
    check_expert_mode();
    check_expert_residency();
    check_documented();
    if (failures != 0) {
        std::cerr << failures << " CLI option check(s) failed\n";
        return 1;
    }
    std::cout << "OK CLI stop-policy and diagnostic options\n";
    return 0;
}
