#pragma once

#include "ds41_startup_agree.hpp"

#include <cstdint>

namespace ds41 {

/// True iff the engine's exact-reuse capability (`DS41_CAP_REUSE_EXACT`) is active:
/// both `DS41_PREFIX_REUSE_DECODE_CKPT` and `DS41_CED_REPLAY_128` must be off.
inline constexpr bool ds41_cap_reuse_exact(
    bool decode_ckpt_enabled,
    bool ced_replay_128_enabled
) noexcept {
    return !decode_ckpt_enabled && !ced_replay_128_enabled;
}

/// Effective `reuse_exact` telemetry bit (`ds41_sched_switches_t::reuse_exact`),
/// requiring both `cfg.reuse_exact != 0` and `ds41_cap_reuse_exact(...)`.
inline constexpr uint8_t ds41_effective_reuse_exact(
    uint32_t cfg_reuse_exact,
    bool decode_ckpt_enabled,
    bool ced_replay_128_enabled
) noexcept {
    return (cfg_reuse_exact != 0u && ds41_cap_reuse_exact(decode_ckpt_enabled, ced_replay_128_enabled)) ? 1u : 0u;
}

/// Cross-rank `StartupAgreement::settings` bits for exact-reuse policy.
/// `STARTUP_SETTING_REUSE_EXACT_POLICY_V1` is unconditionally set so all 8 combinations
/// remain strictly non-zero against older ranks in either rank order.
inline constexpr uint32_t reuse_exact_startup_settings(
    bool /*decode_ckpt_enabled*/,
    bool /*ced_replay_128_enabled*/,
    bool cfg_reuse_exact_enabled
) noexcept {
    return STARTUP_SETTING_REUSE_EXACT_POLICY_V1 |
           (cfg_reuse_exact_enabled ? STARTUP_SETTING_CFG_REUSE_EXACT : 0u);
}

} // namespace ds41

using ds41::ds41_cap_reuse_exact;
using ds41::ds41_effective_reuse_exact;
