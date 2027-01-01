#!/usr/bin/env python3
"""Exact C++-parity fleet contract validator & UMA host-credit floor invariants.

Zero third-party packages; pure Python 3.11+ stdlib.
Mirrors the C++ runtime/communication/spec switch parsers verbatim:
  - include/ds41_spec.hpp (default_on_unless_zero)
  - src/runtime/02_env_flags.cuh (env_batch_invariant_exact)
  - src/engine/06_cluster_mesh.cuh (comm_.sp_prefill_enabled)
  - include/ds41_force_prefill_fast.hpp (parse_into, parse, sp256_on)
  - include/ds41_prefix_resume.hpp (sp_min_rows_from_env, micro_cont_*)
  - include/ds41_prefill_cyclic4_ced.cuh (c4_stride, ced_win_tail, cyclic_tail_on)
  - include/ds41_ced_replay128.hpp (default_on_env_active)
  - src/runtime/22_init_lifecycle.cuh (sp_prefill_env_on_, ced_*)
  - src/runtime/35_slot_state.cuh (micro_cont_runtime_ready)
  - src/engine/14_c_api.cuh (prefix_micro_cont_enabled, prefix_reuse_decode_ckpt_enabled)
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

HOST_CREDIT_PROTOCOL_VERSION = 2
RDP_SELECTOR_CONTRACT = 2
CLUSTER_CONFIG_SCHEMA_VERSION = 1

INT32_MAX = 2147483647
INT32_MIN = -2147483648
MAX_KEEP_FREE_MIB = 1 << 20
DEFAULT_MAX_BATCH_TOKENS = 8192
SYSTEMD_HOST_CREDIT_ENV_DEFAULT = "/etc/ds41-fleet/host-credit.env"

# Host-floor-coupled variables live exclusively in host-credit.env and MUST be omitted
# from per-rank env.conf and router workers.env.
HOST_CREDIT_ENV_KEYS: frozenset[str] = frozenset({
    "DS41_HOST_CREDIT_SHM",
    "DS41_HOST_CREDIT_FLOOR_MIB",
    "DSGB10_HOST_CREDIT_FLOOR_MIB",
    "DS41_MIN_FREE_MIB",
})

# Keys forbidden in ring.env_overrides (host-floor-coupled, retired, test-only, or CLI-owned).
RESERVED_ENV_OVERRIDES: frozenset[str] = frozenset({
    "DS41_RDP",
    "DS41_START_HELD",
    "DS41_REDRAW_TEST",
    "DS41_PAGE_KINDS_EXPERT_ADOPT",
    "DS41_HOST_CREDIT_SHM",
    "DS41_HOST_CREDIT_FLOOR_MIB",
    "DSGB10_HOST_CREDIT_FLOOR_MIB",
    "DS41_MIN_FREE_MIB",
    "DS41_NVME_KV_DIR",
    "DS41_NVME_KV_GIB",
    "DS41_NVME_KV_MIN_FREE_GIB",
    "DS41_EXTERNAL_VISION_URL",
    "DS41_IMG_SPOOL_DIR",
    "DS41_IMG_SPOOL_CAP_GIB",
    "DS41_TRANSPORT",
    "DS41_SPARKNET_MAP",
    "LD_LIBRARY_PATH",
})

MANAGED_SHM_PATH_RE = re.compile(r"\A/dev/shm/ds41-[a-z0-9._-]+\.shm\Z")
CANONICAL_UINT_RE = re.compile(r"\A[0-9]+\Z")
HEX_32_RE = re.compile(r"\A[0-9a-f]{32}\Z")
HEX_64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_ATOI_RE = re.compile(r"\A[ \t\n\r\f\v]*([+-]?[0-9]+)")

TOPOLOGY_RANKS: dict[str, int] = {
    "tp1": 1,
    "tp2": 2,
    "tp3-ring": 3,
    "tp4-switched": 4,
    "tp4-ring": 4,
}


class FleetContractError(ValueError):
    """Fail-closed fleet contract validation error."""


# ============================================================================
# Exact C++ Switch Parser Mirrors
# ============================================================================


def cpp_atoi(val: str | None, default: int = 0) -> int:
    """Exact mirror of C/C++ std::atoi clamped to 32-bit signed int."""
    if val is None:
        return int(default)
    m = _ATOI_RE.match(val)
    if not m:
        return 0
    v = int(m.group(1), 10)
    return max(INT32_MIN, min(INT32_MAX, v))


def default_on_atoi(val: str | None) -> bool:
    """Mirror of ds41::ced_replay128::default_on_env_active (unset/'' -> True, else atoi != 0)."""
    if val is None or val == "":
        return True
    return cpp_atoi(val, 0) != 0


def default_on_unless_zero(env: dict[str, str], key: str) -> bool:
    """Mirror of include/ds41_spec.hpp (unset/''/'1' -> True, else False)."""
    val = env.get(key)
    if val is None or val == "":
        return True
    return val == "1"


def batch_invariant_exact_val(env: dict[str, str]) -> int:
    """Mirror of src/runtime/02_env_flags.cuh (unset/'' -> 1, else std::atoi)."""
    val = env.get("DS41_BATCH_INVARIANT_EXACT")
    if val is None or val == "":
        return 1
    return cpp_atoi(val, 0)


def parse_force_prefill_fast(val: str | None) -> tuple[bool, int]:
    """Mirror of include/ds41_force_prefill_fast.hpp (parse_into / parse)."""
    k_exact, k_exact_parts, k_all = 1, 2 | 4 | 8, 31
    if val is None or val == "":
        return True, k_exact | k_exact_parts
    if val[0] == "0":
        return (len(val) == 1), 0
    m = 0
    for ch in val:
        if ch < "0" or ch > "9":
            return False, 0
        m = m * 10 + (ord(ch) - ord("0"))
        if m > k_all:
            return False, 0
    return True, ((m | k_exact_parts) if (m & k_exact) else m)


def sp256_on(env: dict[str, str], world: int) -> bool:
    val = env.get("DS41_FORCE_PREFILL_FAST")
    if world == 3 and (val is None or val == ""):
        return True
    _, mask = parse_force_prefill_fast(val)
    return (mask & 16) != 0


def sp_min_rows_from_env(env: dict[str, str], binv_pos: bool, world: int) -> int:
    val = env.get("DS41_SP_MIN_M")
    lowest = 256 if (bool(binv_pos) and sp256_on(env, world)) else 640
    m = lowest if (val is None or val == "") else max(256, cpp_atoi(val, 0))
    return max(lowest, m) if binv_pos else m


def sp_prefill_effective(env: dict[str, str], world: int, binv_pos: bool) -> tuple[bool, int]:
    if world not in (2, 3, 4):
        return False, INT32_MAX
    comm_sp = True if "DS41_SP_PREFILL" not in env else (cpp_atoi(env["DS41_SP_PREFILL"], 0) != 0)
    sp_env_on = default_on_atoi(env.get("DS41_SP_PREFILL"))
    if not (sp_env_on and comm_sp):
        return False, INT32_MAX
    sp_min_m = sp_min_rows_from_env(env, binv_pos, world)
    return (sp_min_m < INT32_MAX), sp_min_m


def ced_win_tail(layer_id: int) -> int:
    return (128 + 127 * (39 - layer_id)) if 20 <= layer_id < 40 else 0


def tp_sp_stride(rows: int, world: int) -> int:
    if rows <= 0 or not (1 <= world <= 4):
        return 0
    s = (rows + world - 1) // world
    return ((s + 1) & ~1) if world in (2, 3) else s


def cyclic3_banks_fit(max_batch_tokens: int) -> bool:
    return tp_sp_stride(ced_win_tail(20), 3) <= (max_batch_tokens // 3)


def env_bool_default_on_char(env: dict[str, str], key: str) -> bool:
    val = env.get(key)
    if val is None or val == "":
        return True
    return val[0] not in ("0", "f", "F", "n", "N")


def cyclic_tail_on(world: int, max_batch_tokens: int, env: dict[str, str]) -> bool:
    if world == 3:
        return env_bool_default_on_char(env, "DS41_TP3_CYCLIC3_CED") and cyclic3_banks_fit(max_batch_tokens)
    if world == 4:
        return env_bool_default_on_char(env, "DS41_CED_CYCLIC4_SP")
    return False


def micro_cont_enabled_from_env(env: dict[str, str]) -> bool:
    val = env.get("DS41_PREFIX_MICRO_CONT")
    return True if (val is None or val == "") else (val != "0")


def env_ced_early_c4(env: dict[str, str]) -> bool:
    val = env.get("DS41_CED_EARLY_C4")
    return bool(val) and val[0] in ("1", "t", "T", "y", "Y")


def env_pf_scratch_effective(env: dict[str, str]) -> bool:
    val = env.get("DS41_PF_SCRATCH")
    if val is None or val == "":
        return True
    return val in ("1", "true", "TRUE", "yes", "YES", "on", "ON")


def compute_effective_switches(
    env: dict[str, str],
    world: int,
    *,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
) -> dict[str, Any]:
    """Compute exact C++-parity effective runtime switch states and expected attestations."""
    prefix_park = default_on_unless_zero(env, "DS41_PREFIX_PARK")
    binv_val = batch_invariant_exact_val(env)
    binv_pos = binv_val > 0
    ced_prefill_on = default_on_atoi(env.get("DS41_CED_PREFILL"))
    ced_exact_trim_on = default_on_atoi(env.get("DS41_CED_EXACT_TRIM"))
    fpf_recognised, fpf_mask = parse_force_prefill_fast(env.get("DS41_FORCE_PREFILL_FAST"))
    sp_eff, sp_min_m = sp_prefill_effective(env, world, binv_pos)
    cyc_tail = cyclic_tail_on(world, max_batch_tokens, env)
    mc_env = micro_cont_enabled_from_env(env)
    mc_one = env.get("DS41_PREFIX_MICRO_CONT") == "1"
    mc_tail_ok = (world <= 2) or cyc_tail or (world == 3 and mc_one)
    mc_ranks_ok = (world == 1) or (sp_eff and mc_tail_ok)
    eff_micro_cont = mc_env and prefix_park and binv_pos and ced_prefill_on and ced_exact_trim_on and mc_ranks_ok
    eff_decode_ckpt_reuse = (
        prefix_park and eff_micro_cont and binv_pos and (env.get("DS41_PREFIX_REUSE_DECODE_CKPT") == "1")
    )
    eff_ced_replay_128 = (env.get("DS41_CED_REPLAY_128") == "1") and ced_prefill_on and ced_exact_trim_on
    eff_reuse_exact = (not eff_decode_ckpt_reuse) and (not eff_ced_replay_128)
    math_prov_sig = "0x0000000000000001" if eff_ced_replay_128 else "0x0000000000000000"
    return {
        "world": world,
        "max_batch_tokens": max_batch_tokens,
        "prefix_park": prefix_park,
        "batch_invariant_exact_val": binv_val,
        "batch_invariant_exact_pos": binv_pos,
        "ced_prefill_on": ced_prefill_on,
        "ced_exact_trim_on": ced_exact_trim_on,
        "force_prefill_fast_recognised": fpf_recognised,
        "force_prefill_fast_mask": fpf_mask,
        "sp256_on": sp256_on(env, world),
        "sp_prefill_effective": sp_eff,
        "sp_min_m": sp_min_m,
        "cyclic_tail_on": cyc_tail,
        "eff_micro_cont": eff_micro_cont,
        "eff_decode_ckpt_reuse": eff_decode_ckpt_reuse,
        "eff_ced_replay_128": eff_ced_replay_128,
        "eff_reuse_exact": eff_reuse_exact,
        "math_prov_sig": math_prov_sig,
        "reuse_exact_int": 1 if eff_reuse_exact else 0,
    }


# ============================================================================
# Managed SHM Path, Floor Invariants, & Profile/Spec Contract Validators
# ============================================================================


def parse_strict_uint(name: str, raw: str | int, *, max_val: int = MAX_KEEP_FREE_MIB) -> int:
    if isinstance(raw, bool):
        raise FleetContractError(f"invalid {name}={raw!r}: bool not allowed")
    s = str(raw)
    if not CANONICAL_UINT_RE.match(s):
        raise FleetContractError(f"invalid {name}={raw!r}: must contain ASCII decimal digits only")
    val = int(s, 10)
    if val > max_val:
        raise FleetContractError(f"invalid {name}={raw!r}: exceeds maximum allowed bound {max_val}")
    return val


def validate_managed_shm_path(path: str) -> str:
    """Validate host_credit_shm path strictly (`^/dev/shm/ds41-[a-z0-9._-]+\\.shm$`)."""
    if not isinstance(path, str) or not path:
        raise FleetContractError("fleet.host_credit_shm must be a non-empty string")
    if "\n" in path or "\r" in path or "\x00" in path or ".." in path.split("/"):
        raise FleetContractError(f"fleet.host_credit_shm contains forbidden characters or '..': {path!r}")
    if not MANAGED_SHM_PATH_RE.match(path):
        raise FleetContractError(f"fleet.host_credit_shm {path!r} must match {MANAGED_SHM_PATH_RE.pattern}")
    if os.path.islink(path):
        raise FleetContractError(f"fleet.host_credit_shm must not be a symlink: {path!r}")
    return path


def validate_reserved_env_overrides(env_overrides: dict[str, Any] | None, *, ring_id: str = "") -> None:
    if not env_overrides:
        return
    if not isinstance(env_overrides, dict):
        raise FleetContractError(f"ring {ring_id!r}: env_overrides must be a table/dict")
    bad = sorted(k for k in env_overrides if str(k) in RESERVED_ENV_OVERRIDES)
    if bad:
        raise FleetContractError(f"ring {ring_id!r}: reserved key(s) forbidden in env_overrides: {bad}")


def compute_effective_min_free_mib(
    fleet_cfg: dict[str, Any],
    profile_env: dict[str, str] | None = None,
    *,
    floor_mib: int | None = None,
) -> int:
    f_mib = int(floor_mib if floor_mib is not None else fleet_cfg.get("host_credit_floor_mib", 4096))
    fleet_min_raw = fleet_cfg.get("min_free_mib", 0)
    fleet_min = parse_strict_uint("fleet.min_free_mib", fleet_min_raw) if fleet_min_raw not in (None, "") else 0
    prof_min = 0
    if isinstance(profile_env, dict) and profile_env.get("DS41_MIN_FREE_MIB") not in (None, ""):
        prof_min = parse_strict_uint("profile.DS41_MIN_FREE_MIB", str(profile_env["DS41_MIN_FREE_MIB"]))
    return max(fleet_min, prof_min, f_mib)


def compute_fleet_shared_min_free_mib(
    fleet_cfg: dict[str, Any],
    rings: list[dict[str, Any]],
    registry: dict[str, Any],
    *,
    floor_mib: int | None = None,
) -> int:
    f_mib = int(floor_mib if floor_mib is not None else fleet_cfg.get("host_credit_floor_mib", 4096))
    shared = compute_effective_min_free_mib(fleet_cfg, None, floor_mib=f_mib)
    profiles = registry.get("profiles") or {}
    for ring in rings:
        prof = profiles.get(str(ring.get("profile", "")))
        prof_env = prof.get("env") if isinstance(prof, dict) else None
        shared = max(shared, compute_effective_min_free_mib(fleet_cfg, prof_env, floor_mib=f_mib))
    return shared


def validate_floor_memory_invariants(
    env: dict[str, str],
    *,
    host_credit_floor_mib: int,
    effective_min_free_mib: int,
    mem_low_hard_gib: float | None = None,
    context: str = "",
) -> None:
    pfx = f"{context}: " if context else ""
    if isinstance(host_credit_floor_mib, bool) or not isinstance(host_credit_floor_mib, int) or host_credit_floor_mib < 512:
        raise FleetContractError(f"{pfx}host_credit_floor_mib={host_credit_floor_mib!r} must be integer >= 512")
    if isinstance(effective_min_free_mib, bool) or not isinstance(effective_min_free_mib, int):
        raise FleetContractError(f"{pfx}effective_min_free_mib must be integer")
    if effective_min_free_mib < host_credit_floor_mib:
        raise FleetContractError(
            f"{pfx}effective_min_free_mib ({effective_min_free_mib}) must be >= host_credit_floor_mib ({host_credit_floor_mib})"
        )
    raw_pk = env.get("DS41_PAGE_KINDS_KEEP_FREE_MIB")
    if raw_pk is None or str(raw_pk) == "":
        raise FleetContractError(f"{pfx}DS41_PAGE_KINDS_KEEP_FREE_MIB is required")
    pk_keep = parse_strict_uint("DS41_PAGE_KINDS_KEEP_FREE_MIB", str(raw_pk))
    if pk_keep < effective_min_free_mib + 512:
        raise FleetContractError(
            f"{pfx}DS41_PAGE_KINDS_KEEP_FREE_MIB ({pk_keep}) must be >= effective_min_free_mib + 512 "
            f"({effective_min_free_mib + 512})"
        )
    if "DS41_ENGRAM_SAFETY_FLOOR_MIB" in env and str(env["DS41_ENGRAM_SAFETY_FLOOR_MIB"]) != "":
        parse_strict_uint("DS41_ENGRAM_SAFETY_FLOOR_MIB", str(env["DS41_ENGRAM_SAFETY_FLOOR_MIB"]))
    if mem_low_hard_gib is not None:
        low_gib = float(mem_low_hard_gib)
        if not math.isfinite(low_gib) or low_gib <= 0.0:
            raise FleetContractError(f"{pfx}mem_low_hard_gib ({low_gib}) must be finite and > 0")
        floor_bytes_f = float(host_credit_floor_mib * 1_048_576)
        low_bytes_f = float(repr(low_gib)) * 1_073_741_824.0
        if abs(floor_bytes_f - low_bytes_f) != 0.0:
            raise FleetContractError(
                f"{pfx}router mem_low_hard_gib ({repr(low_gib)} GiB = {low_gib * 1024.0:.6f} MiB) must equal "
                f"host_credit_floor_mib ({host_credit_floor_mib} MiB)"
            )


def validate_fleet_memory_two_pass(cfg: dict[str, Any], registry: dict[str, Any]) -> int:
    fleet = cfg["fleet"]
    rings = cfg.get("rings") or []
    floor_mib = int(fleet.get("host_credit_floor_mib", 4096))
    shared_min_free_mib = compute_fleet_shared_min_free_mib(fleet, rings, registry, floor_mib=floor_mib)
    router = cfg.get("router") or {}
    mem_low_gib = float(router["mem_low_hard_gib"]) if router.get("enabled") else None
    profiles = registry.get("profiles") or {}

    for ring in rings:
        rid = str(ring.get("id", ""))
        prof = profiles.get(str(ring.get("profile", "")))
        if not isinstance(prof, dict):
            raise FleetContractError(f"ring {rid!r}: unknown profile {ring.get('profile')!r}")
        merged = {str(k): str(v) for k, v in (prof.get("env") or {}).items()}
        merged.update({str(k): str(v) for k, v in (ring.get("env_overrides") or {}).items()})
        merged["DS41_MIN_FREE_MIB"] = str(shared_min_free_mib)
        validate_floor_memory_invariants(
            merged,
            host_credit_floor_mib=floor_mib,
            effective_min_free_mib=shared_min_free_mib,
            mem_low_hard_gib=mem_low_gib,
            context=f"ring {rid!r}",
        )
    return shared_min_free_mib


def validate_profile_switch_contract(
    profile_name: str,
    merged_env: dict[str, str],
    world: int,
    *,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    context: str = "",
) -> dict[str, Any]:
    pfx = f"{context}: " if context else ""
    sw = compute_effective_switches(merged_env, world, max_batch_tokens=max_batch_tokens)
    if profile_name == "tp4-strict-cold":
        if not sw["eff_reuse_exact"] or sw["eff_decode_ckpt_reuse"] or sw["eff_ced_replay_128"]:
            raise FleetContractError(f"{pfx}profile 'tp4-strict-cold' contract violated: {sw}")
    elif profile_name == "tp4-strict-decode-reuse":
        if not sw["eff_decode_ckpt_reuse"] or sw["eff_ced_replay_128"] or sw["eff_reuse_exact"]:
            raise FleetContractError(f"{pfx}profile 'tp4-strict-decode-reuse' contract violated: {sw}")
    elif profile_name == "tp4-low-ttft-ced128":
        if not sw["eff_ced_replay_128"] or sw["eff_reuse_exact"]:
            raise FleetContractError(f"{pfx}profile 'tp4-low-ttft-ced128' contract violated: {sw}")
    if merged_env.get("DS41_NVME_KV", "0") == "1":
        if not sw["prefix_park"]:
            raise FleetContractError(
                f"{pfx}DS41_NVME_KV=1 requires effective DS41_PREFIX_PARK=1 (src/engine/10b_nvme_kv.cuh:142)"
            )
        if merged_env.get("DS41_KV_PACKED_ONLY") == "0":
            raise FleetContractError(
                f"{pfx}DS41_NVME_KV=1 requires effective DS41_KV_PACKED_ONLY=1 (src/engine/10b_nvme_kv.cuh:143)"
            )
    return sw


def _argv_flag_val(argv: list[str], flag: str) -> str | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return str(argv[idx + 1])
    return None


def validate_rendered_launch_specs(
    cfg: dict[str, Any],
    ring: dict[str, Any],
    specs: list[dict[str, Any]],
    registry: dict[str, Any],
) -> dict[str, Any]:
    """Validate final rendered per-rank argv and merged effective env against C++ engine guards."""
    rid = str(ring.get("id", ""))
    fleet = cfg["fleet"]
    world = TOPOLOGY_RANKS.get(str(ring["topology"]), 0)
    if world <= 0 or len(specs) != world:
        raise FleetContractError(f"ring {rid!r}: expected {world} launch specs, got {len(specs)}")

    validate_reserved_env_overrides(ring.get("env_overrides"), ring_id=rid)
    shm_path = validate_managed_shm_path(str(fleet.get("host_credit_shm", "")))
    floor_mib = int(fleet.get("host_credit_floor_mib", 4096))
    eff_min_free_mib = compute_fleet_shared_min_free_mib(fleet, cfg.get("rings") or [ring], registry, floor_mib=floor_mib)
    router = cfg.get("router") or {}
    mem_low_gib = float(router["mem_low_hard_gib"]) if router.get("enabled") else None
    hc_env = {
        "DS41_HOST_CREDIT_SHM": shm_path,
        "DS41_HOST_CREDIT_FLOOR_MIB": str(floor_mib),
        "DSGB10_HOST_CREDIT_FLOOR_MIB": str(floor_mib),
        "DS41_MIN_FREE_MIB": str(eff_min_free_mib),
    }

    last_sw: dict[str, Any] = {}
    for sp in specs:
        rank = int(sp["rank"])
        argv = sp.get("argv") or []
        per_rel_env = sp.get("env") or {}
        if not isinstance(argv, list) or not argv or not isinstance(per_rel_env, dict):
            raise FleetContractError(f"ring {rid!r} rank {rank}: invalid argv/env")
        leaked_hc = sorted(k for k in HOST_CREDIT_ENV_KEYS if k in per_rel_env)
        if leaked_hc:
            raise FleetContractError(f"ring {rid!r} rank {rank}: per-rank env must omit host-credit keys {leaked_hc}")
        if "DS41_START_HELD" in per_rel_env or "--start-held" in argv:
            raise FleetContractError(f"ring {rid!r} rank {rank}: declarative units must not enable DS41_START_HELD")
        if rank == 0:
            if "--worker" in argv:
                raise FleetContractError(f"ring {rid!r} rank 0: serving rank must not pass --worker")
            for req_flag in ("--bind", "--load-hosts", "--tokenizer", "--api-key-file", "--admin-sock", "--model-name"):
                if not _argv_flag_val(argv, req_flag):
                    raise FleetContractError(f"ring {rid!r} rank 0: missing required {req_flag}")
        elif "--worker" not in argv:
            raise FleetContractError(f"ring {rid!r} rank {rank}: non-serving rank must pass --worker")

        merged = dict(hc_env)
        merged.update({str(k): str(v) for k, v in per_rel_env.items()})
        if merged.get("DS41_REDRAW_TEST", "0") not in ("", "0"):
            raise FleetContractError(f"ring {rid!r} rank {rank}: DS41_REDRAW_TEST forbidden in production")
        if merged.get("DS41_PAGE_KINDS_EXPERT_ADOPT", "0") not in ("", "0"):
            raise FleetContractError(f"ring {rid!r} rank {rank}: DS41_PAGE_KINDS_EXPERT_ADOPT is disabled")
        if world == 4 and (
            env_ced_early_c4(merged)
            and (not env_pf_scratch_effective(merged))
            and (not env_bool_default_on_char(merged, "DS41_CED_C4_FUSED_IDX_AG"))
            and (not default_on_atoi(merged.get("DS41_CQSP64_PHYS_CACHE")))
        ):
            raise FleetContractError(f"ring {rid!r} rank {rank}: unsupported H8 4-switch combination")

        validate_floor_memory_invariants(
            merged,
            host_credit_floor_mib=floor_mib,
            effective_min_free_mib=eff_min_free_mib,
            mem_low_hard_gib=mem_low_gib,
            context=f"ring {rid!r} rank {rank}",
        )
        if merged.get("DS41_NVME_KV_IMAGES", "0") == "1" and merged.get("DS41_NVME_KV", "0") != "1":
            raise FleetContractError(f"ring {rid!r} rank {rank}: DS41_NVME_KV_IMAGES=1 requires DS41_NVME_KV=1")
        if merged.get("DS41_NVME_KV", "0") == "1" and not merged.get("DS41_NVME_KV_DIR"):
            raise FleetContractError(f"ring {rid!r} rank {rank}: DS41_NVME_KV=1 requires DS41_NVME_KV_DIR")

        vis = ring.get("vision") or {}
        vmode = str(vis.get("mode", "builtin"))
        if merged.get("DS41_VISION_TP", "") == "1":
            if world != 4 or (vmode == "builtin" and merged.get("DS41_VISION_ASYNC", "") == "1"):
                raise FleetContractError(f"ring {rid!r} rank {rank}: invalid DS41_VISION_TP=1 combination")
        if vmode == "off" and "--no-vision" not in argv:
            raise FleetContractError(f"ring {rid!r} rank {rank}: vision.mode='off' requires --no-vision")
        if vmode in ("builtin", "external") and "--vision" not in argv:
            raise FleetContractError(f"ring {rid!r} rank {rank}: vision.mode={vmode!r} requires --vision")

        if _argv_flag_val(argv, "--rdp"):
            rdp_parts = _argv_flag_val(argv, "--rdp-parts") or "attn"
            if merged.get("DS41_SPEC_MEM", "") == "1":
                raise FleetContractError(f"ring {rid!r} rank {rank}: DS41_SPEC_MEM=1 forbidden with --rdp")
            l20_raw = merged.get("DS41_L20_CKPT", "")
            l20_env_on = (world == 4) if not l20_raw else (l20_raw == "1")
            sw_rank = compute_effective_switches(merged, world)
            if (
                l20_env_on and sw_rank["prefix_park"] and sw_rank["eff_micro_cont"]
                and sw_rank["batch_invariant_exact_pos"] and sw_rank["ced_prefill_on"]
                and not (rdp_parts == "attn" and default_on_atoi(merged.get("DS41_PP_GLP")))
            ):
                raise FleetContractError(f"ring {rid!r} rank {rank}: incompatible RDP/L20 config")

        last_sw = validate_profile_switch_contract(
            str(ring["profile"]), merged, world, context=f"ring {rid!r} rank {rank}"
        )
    return last_sw


def validate_host_credit_protocol_output(stdout_text: str, *, binary_name: str = "binary") -> int:
    raw = str(stdout_text or "").strip()
    if not CANONICAL_UINT_RE.match(raw):
        raise FleetContractError(f"{binary_name} --print-host-credit-protocol returned non-integer {raw!r}")
    ver = int(raw, 10)
    if ver != HOST_CREDIT_PROTOCOL_VERSION:
        raise FleetContractError(
            f"{binary_name} host_credit_protocol_version={ver} != required {HOST_CREDIT_PROTOCOL_VERSION}"
        )
    return ver
