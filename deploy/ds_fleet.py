#!/usr/bin/env python3
"""Declarative fleet validator, key generator, deterministic renderer, and read-only verifier.

Zero third-party dependencies (Python 3.11+ stdlib only).
Six subcommands (no remote mutations):
  - validate   : strict TOML, switch registry, profile, memory floor, path & port validation
  - init-keys  : local 0600 key generation into --out <dir> (values never printed)
  - render     : deterministic per-host config + systemd units + manifest.json + SHA256SUMS
  - preflight  : read-only SSH host readiness check (user, binaries, ldd, packs, RAM, disk, RDMA, keys)
  - status     : read-only cluster status (systemd, /health, /health/load, /health/vision, router)
  - verify     : read-only post-deploy contract verification (+ optional --smoke 1-token probe)
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import datetime
import errno
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import pathlib
import platform
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import zlib
from typing import Any, Protocol
from urllib.parse import urlsplit

DEPLOY_DIR = pathlib.Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import fleet_contract as fc  # noqa: E402

REGISTRY_PATH = DEPLOY_DIR / "switch_registry.json"
PROFILES_DIR = DEPLOY_DIR / "profiles"
SYSTEMD_DIR = DEPLOY_DIR / "systemd"

FLEET_BUNDLE_MARKER = "ds41-fast-fleet-render-v1"
DIAG_TTL_HOURS_MIN = 1
DIAG_TTL_HOURS_MAX = 72
DIAG_MAX_MIB_MIN = 64
DIAG_MAX_MIB_MAX = 16384
MIN_COLD_CREDIT_GIB = 16.0 / 1024.0  # Exact 16 MiB minimum cold request peak (router/src/engine.rs)
CANONICAL_RDP_TIERS = [0.0, 1.0]
STOP_FENCE_OP_RE = re.compile(r"\A[A-Za-z0-9._:-]{1,64}\Z")
SAFE_ID_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z")
RELEASE_ID_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z")
SERVICE_USER_RE = re.compile(r"\A[a-z_][a-z0-9_-]{0,31}\Z")
LOAD_KEY_RE = re.compile(r"\A[A-Za-z0-9._-]{1,64}\Z")
ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
SSH_TARGET_RE = re.compile(r"\A(?:[A-Za-z0-9._-]+@)?(?:\[[0-9A-Fa-f:]+\]|[A-Za-z0-9._-]+)\Z")
VERBS_SPEC_RE = re.compile(r"\A[A-Za-z0-9_.-]+:[0-9]+(?:,[A-Za-z0-9_.-]+:[0-9]+)*\Z")
HOSTNAME_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?\Z")

TOPOLOGY_VERBS_COUNTS: dict[str, frozenset[int]] = {
    "tp2": frozenset({2, 4}),
    "tp3-ring": frozenset({4}),
    "tp4-switched": frozenset({2}),
}

ALLOWED_TOP_KEYS = frozenset({"schema_version", "fleet", "router", "rings"})
ALLOWED_FLEET_KEYS = frozenset({
    "name", "service_user", "base_dir", "cuda_lib_dir",
    "host_credit_shm", "host_credit_floor_mib", "host_credit_env_file", "min_free_mib",
})
ALLOWED_ROUTER_KEYS = frozenset({
    "enabled", "ssh", "data_host", "data_port", "admin_host", "admin_port",
    "cost_routing_mode", "mem_low_hard_gib", "mem_high_ok_gib", "load_stale_secs",
    "max_body_mib", "state_path", "lane_key_env", "client_keys", "cp_keys",
    "workers_env_file", "diag_capture_dir", "diag_capture_bodies",
    "diag_capture_ttl_hours", "diag_capture_max_mib",
})
ALLOWED_RING_KEYS = frozenset({
    "id", "topology", "profile", "bind_host", "port", "allow_remote_bind",
    "max_slots", "max_body_mib", "model_name", "model_aliases", "pack_dir",
    "tokenizer_path", "nvme_kv_root", "nvme_kv_gib", "nvme_kv_min_free_gib",
    "api_key_file", "admin_sock", "maint_file", "verbs", "roce_port",
    "vision", "rdp", "nodes", "env_overrides",
})
ALLOWED_VISION_KEYS = frozenset({"mode", "external_url", "img_spool_dir", "img_spool_cap_gib"})
ALLOWED_RDP_KEYS = frozenset({"enabled", "pack_path", "parts", "verified_tiers"})
ALLOWED_NODE_KEYS = frozenset({"rank", "ssh", "roce_ip", "load_key"})


class FleetError(RuntimeError):
    """Fail-closed CLI error."""


class Runner(Protocol):
    def probe(self, ssh_target: str, payload: dict[str, Any], *, timeout: int) -> dict[str, Any]:
        ...


# ============================================================================
# Shared Helpers & Normalizers
# ============================================================================


def _check_allowed_keys(obj: dict[str, Any], allowed: frozenset[str], context: str) -> None:
    if not isinstance(obj, dict):
        raise FleetError(f"{context}: expected table/object")
    extra = sorted(k for k in obj if k not in allowed)
    if extra:
        raise FleetError(f"{context}: unknown configuration key(s): {extra}")


def _validate_abs_path(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FleetError(f"{label}: must be a non-empty absolute path")
    s = raw
    if s != s.strip() or any(c in s for c in ("\n", "\r", "\x00", "\t")):
        raise FleetError(f"{label}: contains leading/trailing whitespace or control chars: {s!r}")
    if not s.startswith("/") or ".." in s.split("/"):
        raise FleetError(f"{label}: must be a clean absolute path without '..': {s!r}")
    norm = os.path.normpath(s)
    if norm == "/":
        raise FleetError(f"{label}: '/' is not a valid target path")
    return norm


def _validate_ssh_target(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FleetError(f"{label}: must be a non-empty SSH target")
    s = raw.strip()
    if s != raw or s.startswith("-") or not SSH_TARGET_RE.match(s):
        raise FleetError(f"{label}: invalid SSH target {raw!r}")
    return s


def _host_key(ssh: str) -> str:
    host = ssh.rsplit("@", 1)[-1].strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        return str(ip_obj)
    except ValueError:
        return host


def _host_dir_name(host_key: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]", "_", host_key.lower())
    if not cleaned or cleaned in (".", ".."):
        raise FleetError(f"cannot sanitize host directory name for {host_key!r}")
    return cleaned


def _validate_bind_ip_str(raw: Any, label: str, *, allow_localhost_alias: bool = False) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FleetError(f"{label}: must be a non-empty numeric IP address")
    s = raw.strip()
    if s != raw or any(c in s for c in ("\n", "\r", "\x00", " ", "\t")):
        raise FleetError(f"{label}: invalid bind address {raw!r}")
    bare = s[1:-1] if (s.startswith("[") and s.endswith("]")) else s
    if allow_localhost_alias and bare.lower() == "localhost":
        return "127.0.0.1"
    if "%" in bare:
        raise FleetError(f"{label}: scoped IPv6 zone identifier is not supported by router/engine, got {raw!r}")
    try:
        ip_obj = ipaddress.ip_address(bare)
        if getattr(ip_obj, "scope_id", None) is not None:
            raise FleetError(f"{label}: scoped IPv6 zone identifier is not supported by router/engine, got {raw!r}")
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            return str(ip_obj.ipv4_mapped)
        return str(ip_obj)
    except ValueError as exc:
        hint = " (or 'localhost', normalized to 127.0.0.1)" if allow_localhost_alias else ""
        raise FleetError(f"{label}: must be a numeric IP address{hint}, got {raw!r}") from exc


def _expected_ring_model_ids(ring: dict[str, Any]) -> list[str]:
    """Mirror front/src/xs_contract.rs:1331-1340 + front/src/rdp.rs:21 model catalog advertisement."""
    bases = [str(ring["model_name"]), *[str(a) for a in (ring.get("model_aliases") or [])]]
    rdp_on = bool((ring.get("rdp") or {}).get("enabled"))
    ids: list[str] = []
    for base in bases:
        ids.append(base)
        if rdp_on:
            ids.append(f"{base}:nsfw")
    return sorted(set(ids))


def _validate_host_str(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FleetError(f"{label}: must be a non-empty host or IP")
    s = raw.strip()
    if s != raw or any(c in s for c in ("\n", "\r", "\x00", " ", "\t")):
        raise FleetError(f"{label}: invalid host {raw!r}")
    bare = s[1:-1] if (s.startswith("[") and s.endswith("]")) else s
    if "%" in bare:
        raise FleetError(f"{label}: scoped IPv6 zone identifier is not supported, got {raw!r}")
    try:
        ip_obj = ipaddress.ip_address(bare)
        if getattr(ip_obj, "scope_id", None) is not None:
            raise FleetError(f"{label}: scoped IPv6 zone identifier is not supported, got {raw!r}")
        return bare
    except ValueError:
        if not HOSTNAME_RE.match(bare):
            raise FleetError(f"{label}: invalid host/IP {raw!r}")
        return bare


def _validate_port(raw: Any, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (1 <= raw <= 65535):
        raise FleetError(f"{label}: port must be integer in 1..65535, got {raw!r}")
    return int(raw)


def _require_bool(raw: Any, label: str) -> bool:
    if not isinstance(raw, bool):
        raise FleetError(f"{label}: must be a TOML boolean (true/false), got {raw!r}")
    return raw


def _require_int_range(raw: Any, label: str, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (lo <= raw <= hi):
        raise FleetError(f"{label}: must be integer in {lo}..{hi}, got {raw!r}")
    return int(raw)


def _require_finite_float(raw: Any, label: str, lo: float, hi: float, *, lo_inc: bool = True) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise FleetError(f"{label}: must be a finite number, got {raw!r}")
    v = float(raw)
    if not math.isfinite(v) or (v < lo if lo_inc else v <= lo) or v > hi:
        raise FleetError(f"{label}: {v!r} out of allowed range [{lo}, {hi}]")
    return v


def _format_host_port(host: str, port: int) -> str:
    bare = host[1:-1] if (host.startswith("[") and host.endswith("]")) else host
    return f"[{bare}]:{port}" if ":" in bare else f"{bare}:{port}"


def _format_http_url(host: str, port: int) -> str:
    return f"http://{_format_host_port(host, port)}"


def _local_probe_url(bind_host: str, port: int) -> str:
    if bind_host == "0.0.0.0":
        return f"http://127.0.0.1:{port}"
    if bind_host == "::":
        return f"http://[::1]:{port}"
    return _format_http_url(bind_host, port)


def _normalize_exact_worker_url(url: str) -> str:
    """Mirror router/src/auth.rs:595-683 normalize_exact_worker_url (preserves IPv6 spelling after lowercasing)."""
    trimmed = url.strip().rstrip("/")
    if "://" not in trimmed:
        raise FleetError(f"invalid worker url {url!r}: only http scheme allowed")
    scheme, rest = trimmed.split("://", 1)
    if scheme.lower() != "http":
        raise FleetError(f"invalid worker url {url!r}: only http scheme allowed")
    if not rest or any(ch in rest for ch in ("?", "#", "/", "\\", "@")) or any(ord(c) <= 32 or ord(c) == 127 for c in rest):
        raise FleetError(f"invalid worker url {url!r}: explicit host and port required")
    if rest.startswith("["):
        end_b = rest.find("]")
        if end_b < 0 or not rest[end_b + 1 :].startswith(":"):
            raise FleetError(f"invalid worker url {url!r}: explicit host and port required")
        inner = rest[1:end_b]
        p_str = rest[end_b + 2 :]
        try:
            ipaddress.IPv6Address(inner)
        except ValueError as exc:
            raise FleetError(f"invalid worker url {url!r}: {exc}") from exc
        host = f"[{inner.lower()}]"
    else:
        if ":" not in rest:
            raise FleetError(f"invalid worker url {url!r}: explicit host and port required")
        h, p_str = rest.split(":", 1)
        if not h or ":" in h:
            raise FleetError(f"invalid worker url {url!r}: explicit host and port required")
        host = h.lower()
    if not p_str.isdigit() or not (0 <= int(p_str) <= 65535):
        raise FleetError(f"invalid worker url {url!r}: invalid port")
    return f"http://{host}:{int(p_str)}"


def _canonical_endpoint_key(url: str) -> str:
    """Mirror router/src/auth.rs:635-648 canonical endpoint identity (folding IPv4-mapped IPv6 to IPv4, preserving :0)."""
    parsed = urlsplit(url.strip())
    scheme = (parsed.scheme or "http").lower()
    host = (parsed.hostname or "").lower()
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        host = str(ip_obj)
    except ValueError:
        pass
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return f"{scheme}://{_format_host_port(host, port)}"


def _normalize_ip_for_classification(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    bare = host.strip()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    if bare.lower() == "localhost":
        return ipaddress.IPv4Address("127.0.0.1")
    try:
        ip_obj = ipaddress.ip_address(bare)
    except ValueError:
        return None
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped
    return ip_obj


def _is_loopback_host(host: str) -> bool:
    ip_obj = _normalize_ip_for_classification(host)
    return bool(ip_obj is not None and ip_obj.is_loopback)


def _is_unspecified_host(host: str) -> bool:
    ip_obj = _normalize_ip_for_classification(host)
    return bool(ip_obj is not None and ip_obj.is_unspecified)


def _systemd_escape_arg(arg: str) -> str:
    if any(c in arg for c in ("\n", "\r", "\x00")):
        raise FleetError(f"systemd argument contains forbidden control char: {arg!r}")
    escaped = arg.replace("%", "%%")
    if any(c in escaped for c in (" ", "\t", '"', "'", "\\", ";", "$")):
        inner = escaped.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{inner}"'
    return escaped


def _render_systemd_exec(argv: list[str]) -> str:
    return " ".join(_systemd_escape_arg(a) for a in argv)


def render_systemd_env_file(env: dict[str, str], *, header: str = "# Generated by deploy/ds_fleet.py render") -> str:
    lines = [header]
    for k in sorted(env):
        if not ENV_KEY_RE.match(k):
            raise FleetError(f"invalid environment key {k!r}")
        v = str(env[k])
        if any(c in v for c in ("\n", "\r", "\x00")):
            raise FleetError(f"environment variable {k} contains control character")
        if any(c in v for c in (" ", "\t", '"', "'", "\\", "#", ";", "$")):
            inner = v.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{k}="{inner}"')
        else:
            lines.append(f"{k}={v}")
    return "\n".join(lines) + "\n"


def _parse_env_file_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise FleetError(f"malformed env line: {raw_line!r}")
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        out[k] = v
    return out


# ============================================================================
# Registry, Profile Parity & Strict Config Validation
# ============================================================================


def load_registry(path: pathlib.Path = REGISTRY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_profiles_match_registry(registry: dict[str, Any], profiles_dir: pathlib.Path = PROFILES_DIR) -> None:
    profiles = registry.get("profiles") or {}
    for name, meta in sorted(profiles.items()):
        conf_path = profiles_dir / f"{name}.conf"
        if not conf_path.is_file():
            raise FleetError(f"missing profile file {conf_path} declared in switch_registry.json")
        file_env = _parse_env_file_text(conf_path.read_text(encoding="utf-8"))
        reg_env = {str(k): str(v) for k, v in (meta.get("env") or {}).items()}
        if file_env != reg_env:
            raise FleetError(f"profile {name}.conf drifts from switch_registry.json")


def _validate_env_overrides(
    merged_env: dict[str, str],
    registry: dict[str, Any],
    topology: str,
    ring_id: str,
) -> None:
    sw_by_name = {s["name"]: s for s in (registry.get("switches") or [])}
    for k, v in merged_env.items():
        if not ENV_KEY_RE.match(k):
            raise FleetError(f"ring '{ring_id}': invalid env key {k!r}")
        if any(c in str(v) for c in ("\n", "\r", "\x00")):
            raise FleetError(f"ring '{ring_id}': env {k} contains control character")
        spec = sw_by_name.get(k)
        if not spec:
            continue
        if spec.get("status") == "disabled-negative-result" and str(v) != str(spec.get("binary_default", "0")):
            raise FleetError(f"ring '{ring_id}': switch {k}={v!r} is disabled ({spec.get('summary')})")
        valid_vals = spec.get("valid_values") or []
        if spec.get("type") in ("bool_int", "enum_int", "bitmask_int", "int") and valid_vals:
            if str(v) not in valid_vals:
                raise FleetError(f"ring '{ring_id}': {k}={v!r} not in valid values {valid_vals}")
        sup_topos = spec.get("supported_topologies") or []
        if sup_topos and topology not in sup_topos and str(v) != str(spec.get("binary_default", "")):
            raise FleetError(f"ring '{ring_id}': switch {k}={v!r} unsupported on topology {topology!r}")
    if merged_env.get("DS41_PREFIX_REUSE_DECODE_CKPT_IMAGES", "0") == "1" and merged_env.get("DS41_PREFIX_REUSE_DECODE_CKPT", "0") != "1":
        raise FleetError(f"ring '{ring_id}': DS41_PREFIX_REUSE_DECODE_CKPT_IMAGES=1 requires DS41_PREFIX_REUSE_DECODE_CKPT=1")
    if merged_env.get("DS41_NVME_KV_IMAGES", "0") == "1" and merged_env.get("DS41_NVME_KV", "0") != "1":
        raise FleetError(f"ring '{ring_id}': DS41_NVME_KV_IMAGES=1 requires DS41_NVME_KV=1")


def _validate_path_and_port_collisions(cfg: dict[str, Any]) -> None:
    fleet = cfg["fleet"]
    router = cfg.get("router") or {}
    rings = cfg["rings"]
    base_dir = fleet["base_dir"]
    hc_env = fleet["host_credit_env_file"]
    shm_p = fleet["host_credit_shm"]

    hosts: set[str] = set()
    r_hk = _host_key(router["ssh"]) if router.get("enabled") else None
    if r_hk:
        hosts.add(r_hk)
    for ring in rings:
        for n in ring["nodes"]:
            hosts.add(_host_key(n["ssh"]))

    # Ensure sanitized host dir names never collide across distinct hosts
    dir_to_host: dict[str, str] = {}
    for hk in sorted(hosts):
        dn = _host_dir_name(hk)
        if dn in dir_to_host:
            raise FleetError(f"host directory name collision: {hk!r} and {dir_to_host[dn]!r} both map to {dn!r}")
        dir_to_host[dn] = hk

    files_by_host: dict[str, dict[str, str]] = {hk: {} for hk in hosts}
    dirs_by_host: dict[str, dict[str, str]] = {hk: {base_dir: "fleet.base_dir"} for hk in hosts}
    ports_by_host: dict[str, dict[int, str]] = {hk: {} for hk in hosts}

    def reg_file(hk: str, path: str, label: str) -> None:
        if path in dirs_by_host[hk]:
            raise FleetError(f"managed_path_collision: {label} ({path!r}) collides with {dirs_by_host[hk][path]} on {hk}")
        if path in files_by_host[hk]:
            raise FleetError(f"managed_path_collision: {label} ({path!r}) collides with {files_by_host[hk][path]} on {hk}")
        files_by_host[hk][path] = label

    def reg_port(hk: str, port: int, label: str) -> None:
        if port in ports_by_host[hk]:
            raise FleetError(f"port_collision: {label} (:{port}) collides with {ports_by_host[hk][port]} on {hk}")
        ports_by_host[hk][port] = label

    for hk in sorted(hosts):
        reg_file(hk, shm_p, "fleet.host_credit_shm")
        reg_file(hk, shm_p + ".lock", "fleet.host_credit_shm.lock")
        reg_file(hk, hc_env, "fleet.host_credit_env_file")
        reg_file(hk, "/etc/systemd/system/deepseek-router.service", "systemd:deepseek-router.service")
        reg_file(hk, "/etc/systemd/system/ds-diag-expire.service", "systemd:ds-diag-expire.service")
        reg_file(hk, "/etc/systemd/system/ds-diag-expire.timer", "systemd:ds-diag-expire.timer")

    if router.get("enabled") and r_hk:
        reg_port(r_hk, router["data_port"], "router.data_port")
        reg_port(r_hk, router["admin_port"], "router.admin_port")
        reg_file(r_hk, router["workers_env_file"], "router.workers_env_file")
        reg_file(r_hk, router["lane_key_env"], "router.lane_key_env")
        reg_file(r_hk, router["client_keys"], "router.client_keys")
        reg_file(r_hk, router["cp_keys"], "router.cp_keys")
        sp = router["state_path"]
        reg_file(r_hk, sp, "router.state_path")
        for suf in (".lock", "-wal", "-shm", "-journal", ".prefix-cache.v2", ".prefix-cache.v2.lock"):
            reg_file(r_hk, sp + suf, f"router.state_path{suf}")
        if router.get("diag_capture_dir"):
            if router["diag_capture_dir"] in files_by_host[r_hk]:
                raise FleetError(f"managed_path_collision: router.diag_capture_dir collides on {r_hk}")

    for ring in rings:
        rid = ring["id"]
        world = len(ring["nodes"])
        verbs_cnt = len(str(ring.get("verbs", "") or "").split(",")) if world > 1 else 0
        for n in ring["nodes"]:
            hk = _host_key(n["ssh"])
            rank = n["rank"]
            reg_file(hk, f"/etc/systemd/system/ds41-rank-{rid}-rank{rank}.service", f"ring '{rid}' rank {rank} unit")
            if world > 1:
                bp = int(ring["roce_port"])
                # Reserve actual C++ engine listening ports (src/engine/04_net_helpers.cuh & 06_cluster_mesh.cuh):
                # - Rank 0 listens on control sockets base_port + 100 + r for r in 1..world-1
                # - Rank a listens on pairwise server sockets base_port + a*4 + b for b in a+1..world-1
                # - World==2 quad-rail (4 verbs tokens) also listens on base_port + 16 on rank 0
                if rank == 0:
                    for peer_r in range(1, world):
                        reg_port(hk, bp + 100 + peer_r, f"ring '{rid}' rank 0 ctrl_port(r{peer_r})")
                    if world == 2 and verbs_cnt == 4:
                        reg_port(hk, bp + 16, f"ring '{rid}' rank 0 quad_rail_aux_port")
                for peer_b in range(rank + 1, world):
                    reg_port(hk, bp + rank * 4 + peer_b, f"ring '{rid}' rank {rank} pairwise_port(r{peer_b})")
            if rank == 0:
                reg_port(hk, ring["port"], f"ring '{rid}' HTTP port")
                reg_file(hk, ring["api_key_file"], f"ring '{rid}'.api_key_file")
                reg_file(hk, ring["admin_sock"], f"ring '{rid}'.admin_sock")
                reg_file(hk, ring["admin_sock"] + ".lock", f"ring '{rid}'.admin_sock.lock")
                reg_file(hk, ring["maint_file"], f"ring '{rid}'.maint_file")
            if ring["nvme_kv_root"] in files_by_host[hk]:
                raise FleetError(f"managed_path_collision: ring '{rid}'.nvme_kv_root collides on {hk}")


def load_and_validate_config(
    config_path: pathlib.Path,
    registry: dict[str, Any] | None = None,
    *,
    check_profile_files: bool = True,
) -> dict[str, Any]:
    reg = registry if registry is not None else load_registry()
    if check_profile_files:
        verify_profiles_match_registry(reg)
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _check_allowed_keys(cfg, ALLOWED_TOP_KEYS, "root")
    if cfg.get("schema_version") != fc.CLUSTER_CONFIG_SCHEMA_VERSION:
        raise FleetError(f"unsupported schema_version: {cfg.get('schema_version')!r} (expected 1)")

    fleet = cfg.get("fleet")
    if not isinstance(fleet, dict):
        raise FleetError("[fleet] table is required")
    _check_allowed_keys(fleet, ALLOWED_FLEET_KEYS, "[fleet]")
    raw_name = fleet.get("name")
    if not isinstance(raw_name, str) or raw_name != raw_name.strip() or not SAFE_ID_RE.match(raw_name):
        raise FleetError(f"invalid fleet.name {raw_name!r} (must be a string matching {SAFE_ID_RE.pattern})")
    raw_user = fleet.get("service_user")
    if not isinstance(raw_user, str) or raw_user != raw_user.strip() or not SERVICE_USER_RE.match(raw_user) or raw_user in ("root", "0"):
        raise FleetError(f"fleet.service_user={raw_user!r} must be a valid non-root Unix username string")
    svc_user = raw_user
    fleet["base_dir"] = _validate_abs_path(fleet.get("base_dir"), "fleet.base_dir")
    fleet["cuda_lib_dir"] = _validate_abs_path(fleet.get("cuda_lib_dir"), "fleet.cuda_lib_dir")
    fleet["host_credit_env_file"] = _validate_abs_path(
        fleet.get("host_credit_env_file", fc.SYSTEMD_HOST_CREDIT_ENV_DEFAULT), "fleet.host_credit_env_file"
    )
    floor_mib = _require_int_range(fleet.get("host_credit_floor_mib", 4096), "fleet.host_credit_floor_mib", 512, fc.MAX_KEEP_FREE_MIB)
    fleet["host_credit_floor_mib"] = floor_mib
    try:
        fleet["host_credit_shm"] = fc.validate_managed_shm_path(str(fleet.get("host_credit_shm", "")))
    except fc.FleetContractError as exc:
        raise FleetError(str(exc)) from exc

    router = cfg.get("router") or {}
    if router:
        _check_allowed_keys(router, ALLOWED_ROUTER_KEYS, "[router]")
    router_enabled = _require_bool(router.get("enabled", False), "router.enabled")
    if router:
        router["enabled"] = router_enabled
    if router_enabled:
        router["ssh"] = _validate_ssh_target(router.get("ssh"), "router.ssh")
        router["data_host"] = _validate_bind_ip_str(router.get("data_host", "0.0.0.0"), "router.data_host")
        router["data_port"] = _validate_port(router.get("data_port", 30000), "router.data_port")
        router["admin_host"] = _validate_bind_ip_str(
            router.get("admin_host", "127.0.0.1"), "router.admin_host", allow_localhost_alias=True
        )
        if not _is_loopback_host(router["admin_host"]):
            raise FleetError(f"router.admin_host={router['admin_host']!r} must be loopback (127.0.0.1, ::1, or localhost)")
        router["admin_port"] = _validate_port(router.get("admin_port", 29000), "router.admin_port")
        crm = str(router.get("cost_routing_mode", "active"))
        if crm not in ("off", "shadow", "active"):
            raise FleetError(f"router.cost_routing_mode={crm!r} must be 'off', 'shadow', or 'active'")
        router["cost_routing_mode"] = crm
        low_gib = _require_finite_float(router.get("mem_low_hard_gib", 4.0), "router.mem_low_hard_gib", 0.1, 128.0)
        high_gib = _require_finite_float(router.get("mem_high_ok_gib", 5.0), "router.mem_high_ok_gib", 0.1, 128.0)
        if high_gib < low_gib:
            raise FleetError(f"router.mem_high_ok_gib ({high_gib}) must be >= mem_low_hard_gib ({low_gib})")
        router["mem_low_hard_gib"] = low_gib
        router["mem_high_ok_gib"] = high_gib
        if "load_stale_secs" in router:
            router["load_stale_secs"] = _require_finite_float(router["load_stale_secs"], "router.load_stale_secs", 0.0, 3600.0, lo_inc=False)
        if "max_body_mib" in router:
            router["max_body_mib"] = _require_int_range(router["max_body_mib"], "router.max_body_mib", 1, 384)
        sp = _validate_abs_path(router.get("state_path"), "router.state_path")
        if sp.lower().endswith(".json") or not sp.lower().endswith(".db"):
            raise FleetError(f"router.state_path={sp!r} must end with '.db'")
        router["state_path"] = sp
        for kfld in ("lane_key_env", "client_keys", "cp_keys", "workers_env_file"):
            router[kfld] = _validate_abs_path(router.get(kfld), f"router.{kfld}")
        diag_dir = str(router.get("diag_capture_dir", "") or "").strip()
        router["diag_capture_dir"] = _validate_abs_path(diag_dir, "router.diag_capture_dir") if diag_dir else ""
        diag_bodies = _require_bool(router.get("diag_capture_bodies", False), "router.diag_capture_bodies")
        if diag_bodies and not router["diag_capture_dir"]:
            raise FleetError("router.diag_capture_bodies=true requires non-empty router.diag_capture_dir")
        router["diag_capture_bodies"] = diag_bodies
        if "diag_capture_ttl_hours" in router:
            router["diag_capture_ttl_hours"] = _require_int_range(
                router["diag_capture_ttl_hours"], "router.diag_capture_ttl_hours", DIAG_TTL_HOURS_MIN, DIAG_TTL_HOURS_MAX
            )
        if "diag_capture_max_mib" in router:
            router["diag_capture_max_mib"] = _require_int_range(
                router["diag_capture_max_mib"], "router.diag_capture_max_mib", DIAG_MAX_MIB_MIN, DIAG_MAX_MIB_MAX
            )

    rings = cfg.get("rings")
    if not isinstance(rings, list) or not rings:
        raise FleetError("config must declare at least one [[rings]] entry")

    profiles = reg.get("profiles") or {}
    seen_ring_ids: set[str] = set()
    seen_endpoints: dict[str, str] = {}
    seen_rank_hosts: set[str] = set()

    for ring in rings:
        _check_allowed_keys(ring, ALLOWED_RING_KEYS, "[[rings]]")
        raw_rid = ring.get("id")
        if not isinstance(raw_rid, str) or not SAFE_ID_RE.match(raw_rid) or raw_rid in seen_ring_ids:
            raise FleetError(f"invalid or duplicate ring id {raw_rid!r} (must be a string matching {SAFE_ID_RE.pattern})")
        rid = raw_rid
        seen_ring_ids.add(rid)

        raw_topo = ring.get("topology")
        if not isinstance(raw_topo, str):
            raise FleetError(f"ring '{rid}': topology must be a string, got {raw_topo!r}")
        topo = raw_topo
        if topo == "tp4-ring":
            raise FleetError(
                f"ring '{rid}': topology 'tp4-ring' (switchless Sparknet ring) is not supported by declarative "
                "ds_fleet.py (requires Sparknet build and DS41_SPARKNET_MAP); use 'tp4-switched' for switched 4-node RoCE"
            )
        if topo not in fc.TOPOLOGY_RANKS:
            raise FleetError(f"ring '{rid}': unsupported topology {topo!r}")
        world = fc.TOPOLOGY_RANKS[topo]

        raw_prof = ring.get("profile")
        if not isinstance(raw_prof, str) or raw_prof not in profiles or topo not in profiles[raw_prof]["supported_topologies"]:
            raise FleetError(f"ring '{rid}': unsupported profile {raw_prof!r} for topology {topo!r}")
        prof_name = raw_prof
        prof = profiles[prof_name]

        bhost = _validate_bind_ip_str(ring.get("bind_host"), f"ring '{rid}'.bind_host")
        if router_enabled and _is_unspecified_host(bhost):
            raise FleetError(f"ring '{rid}': bind_host={bhost!r} cannot be wildcard when router.enabled=true")
        port = _validate_port(ring.get("port"), f"ring '{rid}'.port")
        allow_remote = _require_bool(ring.get("allow_remote_bind", False), f"ring '{rid}'.allow_remote_bind")
        if not allow_remote and not _is_loopback_host(bhost):
            raise FleetError(
                f"ring '{rid}': non-loopback bind_host={bhost!r} requires explicit allow_remote_bind=true (front/src/main.rs)"
            )
        ring["bind_host"] = bhost
        ring["port"] = port
        ring["allow_remote_bind"] = allow_remote
        canon_ep = _canonical_endpoint_key(_format_http_url(bhost, port))
        if canon_ep in seen_endpoints:
            raise FleetError(f"ring '{rid}': endpoint {canon_ep!r} collides with ring '{seen_endpoints[canon_ep]}'")
        seen_endpoints[canon_ep] = rid

        ring["max_slots"] = _require_int_range(ring.get("max_slots", 32), f"ring '{rid}'.max_slots", 1, 128)
        ring["max_body_mib"] = _require_int_range(ring.get("max_body_mib", 384), f"ring '{rid}'.max_body_mib", 1, 384)
        # Mirror include/ds41_nvme_kv_tier.hpp:79-80 (file_bytes 1..=4096 GiB, min_free_bytes 0..=65536 GiB)
        ring["nvme_kv_gib"] = _require_int_range(ring.get("nvme_kv_gib", 128), f"ring '{rid}'.nvme_kv_gib", 1, 4096)
        ring["nvme_kv_min_free_gib"] = _require_int_range(ring.get("nvme_kv_min_free_gib", 32), f"ring '{rid}'.nvme_kv_min_free_gib", 1, 4096)
        for pfld in ("pack_dir", "tokenizer_path", "nvme_kv_root", "api_key_file", "admin_sock", "maint_file"):
            ring[pfld] = _validate_abs_path(ring.get(pfld), f"ring '{rid}'.{pfld}")

        mname = ring.get("model_name")
        if (
            not isinstance(mname, str) or not mname or mname != mname.strip()
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in mname)
            or len(mname.encode("utf-8")) > 256
        ):
            raise FleetError(f"ring '{rid}': invalid model_name {mname!r}")
        if ":" in mname or mname.startswith("claude-"):
            raise FleetError(f"ring '{rid}': model_name {mname!r} must not contain ':' or start with 'claude-'")
        aliases = ring.get("model_aliases") or []
        if not isinstance(aliases, list):
            raise FleetError(f"ring '{rid}': model_aliases must be a list")
        seen_models = {mname}
        for al in aliases:
            if (
                not isinstance(al, str) or not al or al != al.strip()
                or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in al)
                or len(al.encode("utf-8")) > 256
            ):
                raise FleetError(f"ring '{rid}': invalid model_alias {al!r}")
            if ":" in al or al.startswith("claude-") or al in seen_models:
                raise FleetError(
                    f"ring '{rid}': model_alias {al!r} must be unique, must not contain ':' (front/src/rdp.rs), and must not start with 'claude-'"
                )
            seen_models.add(al)

        try:
            fc.validate_reserved_env_overrides(ring.get("env_overrides"), ring_id=rid)
        except fc.FleetContractError as exc:
            raise FleetError(str(exc)) from exc
        merged_env = {str(k): str(v) for k, v in prof["env"].items()}
        merged_env.update({str(k): str(v) for k, v in (ring.get("env_overrides") or {}).items()})
        _validate_env_overrides(merged_env, reg, topo, rid)
        try:
            fc.validate_profile_switch_contract(prof_name, merged_env, world, context=f"ring '{rid}'")
        except fc.FleetContractError as exc:
            raise FleetError(str(exc)) from exc

        if world > 1:
            verbs_raw = str(ring.get("verbs", "") or "").strip()
            if not VERBS_SPEC_RE.match(verbs_raw):
                raise FleetError(f"ring '{rid}': multi-rank topology requires valid RDMA verbs '<dev>:<gid>,...'")
            entries = verbs_raw.split(",")
            allowed_cnt = (
                (frozenset({2}) if merged_env.get("DS41_TP3_SWITCHED", "0") == "1" else frozenset({4}))
                if topo == "tp3-ring" else TOPOLOGY_VERBS_COUNTS[topo]
            )
            if len(entries) not in allowed_cnt:
                raise FleetError(f"ring '{rid}': topology '{topo}' requires {sorted(allowed_cnt)} verbs entries")
            devs, gids = [], []
            for entry in entries:
                d, g = entry.split(":", 1)
                gi = int(g, 10)
                if gi > 255:
                    raise FleetError(f"ring '{rid}': verbs GID out of range 0..255 in {entry!r}")
                devs.append(d)
                gids.append(gi)
            if topo == "tp3-ring" and len(set(devs)) != len(devs):
                raise FleetError(f"ring '{rid}': tp3-ring verbs devices must be distinct")
            for pi in range(0, len(gids), 2):
                if gids[pi] != gids[pi + 1]:
                    raise FleetError(f"ring '{rid}': paired RDMA devices have mismatched GID indices")
            ring["verbs"] = verbs_raw
            max_base_port = 65535 - 100 - (world - 1)  # src/engine/04_net_helpers.cuh:control_ports_fit
            roce_port = _require_int_range(ring.get("roce_port", 29610), f"ring '{rid}'.roce_port", 1, max_base_port)
            ring["roce_port"] = roce_port

        nodes = ring.get("nodes") or []
        if not isinstance(nodes, list) or len(nodes) != world:
            raise FleetError(f"ring '{rid}': topology '{topo}' requires {world} nodes, got {len(nodes)}")
        ranks: list[int] = []
        seen_lks: set[str] = set()
        for n in nodes:
            _check_allowed_keys(n, ALLOWED_NODE_KEYS, f"ring '{rid}'.nodes")
            rk = _require_int_range(n.get("rank"), f"ring '{rid}'.nodes.rank", 0, world - 1)
            ranks.append(rk)
            n["ssh"] = _validate_ssh_target(n.get("ssh"), f"ring '{rid}' rank {rk}.ssh")
            hk = _host_key(n["ssh"])
            if hk in seen_rank_hosts:
                raise FleetError(f"ring '{rid}': duplicate physical rank host {hk!r}")
            seen_rank_hosts.add(hk)
            if world > 1:
                raw_rip = n.get("roce_ip")
                if not isinstance(raw_rip, str) or not raw_rip or raw_rip != raw_rip.strip():
                    raise FleetError(f"ring '{rid}' rank {rk}.roce_ip: must be a non-wildcard numeric IPv4 address (src/engine/04_net_helpers.cuh)")
                try:
                    rip_obj = ipaddress.ip_address(raw_rip)
                except ValueError as exc:
                    raise FleetError(
                        f"ring '{rid}' rank {rk}.roce_ip={raw_rip!r}: must be a numeric IPv4 address (src/engine/04_net_helpers.cuh)"
                    ) from exc
                if not isinstance(rip_obj, ipaddress.IPv4Address) or rip_obj == ipaddress.IPv4Address("0.0.0.0"):
                    raise FleetError(
                        f"ring '{rid}' rank {rk}.roce_ip={raw_rip!r}: must be a non-wildcard IPv4 address (not IPv6 or 0.0.0.0)"
                    )
                n["roce_ip"] = str(rip_obj)
            lk = str(n.get("load_key", f"r{rk}"))
            if not LOAD_KEY_RE.match(lk) or lk in seen_lks:
                raise FleetError(f"ring '{rid}': invalid or duplicate load_key {lk!r}")
            n["load_key"] = lk
            seen_lks.add(lk)
        if sorted(ranks) != list(range(world)):
            raise FleetError(f"ring '{rid}': node ranks must be contiguous 0..{world - 1}")
        if router_enabled and _is_loopback_host(bhost):
            rank0_node = next(n for n in nodes if n["rank"] == 0)
            r_hk = _host_key(router["ssh"])
            r0_hk = _host_key(rank0_node["ssh"])
            if r_hk != r0_hk:
                raise FleetError(
                    f"ring '{rid}': loopback bind_host={bhost!r} is unreachable from router host {r_hk!r} "
                    f"(rank 0 is on {r0_hk!r}); use a routable bind_host or colocate router and rank 0 on the same host"
                )

        vis = ring.get("vision") or {"mode": "builtin"}
        _check_allowed_keys(vis, ALLOWED_VISION_KEYS, f"ring '{rid}'.vision")
        vmode = str(vis.get("mode", "builtin"))
        if vmode not in ("builtin", "external", "off"):
            raise FleetError(f"ring '{rid}': invalid vision.mode {vmode!r}")
        if vmode == "external":
            raw_eurl = vis.get("external_url")
            if not isinstance(raw_eurl, str) or not raw_eurl or raw_eurl != raw_eurl.strip():
                raise FleetError(f"ring '{rid}': external vision requires numeric tcp://IP:PORT or http://IP:PORT external_url")
            if raw_eurl.startswith("tcp://"):
                addr_part = raw_eurl[len("tcp://"):]
            elif raw_eurl.startswith("http://"):
                addr_part = raw_eurl[len("http://"):]
            else:
                raise FleetError(f"ring '{rid}': external_url {raw_eurl!r} must start with tcp:// or http://")
            if any(c in addr_part for c in ("/", "?", "#", "@", " ", "\t", "\n", "\r")) or ":" not in addr_part:
                raise FleetError(f"ring '{rid}': external_url {raw_eurl!r} must be numeric IP:PORT with no URL extras")
            if addr_part.startswith("["):
                if "]:" not in addr_part:
                    raise FleetError(f"ring '{rid}': invalid bracketed IPv6 external_url {raw_eurl!r}")
                ip_s, port_s = addr_part[1:].split("]:", 1)
                try:
                    parsed_ip = ipaddress.ip_address(ip_s)
                except ValueError as exc:
                    raise FleetError(f"ring '{rid}': external_url host {ip_s!r} must be numeric IPv6") from exc
                if not isinstance(parsed_ip, ipaddress.IPv6Address):
                    raise FleetError(
                        f"ring '{rid}': bracketed external_url {raw_eurl!r} must contain IPv6, not IPv4 (front/src/external_vision.rs)"
                    )
            else:
                if "[" in addr_part or "]" in addr_part or addr_part.count(":") != 1:
                    raise FleetError(
                        f"ring '{rid}': external_url {raw_eurl!r} must be IPv4:PORT or [IPv6]:PORT (front/src/external_vision.rs)"
                    )
                ip_s, port_s = addr_part.rsplit(":", 1)
                try:
                    parsed_ip = ipaddress.ip_address(ip_s)
                except ValueError as exc:
                    raise FleetError(
                        f"ring '{rid}': external_url host {ip_s!r} must be a numeric IP address (front/src/external_vision.rs)"
                    ) from exc
                if not isinstance(parsed_ip, ipaddress.IPv4Address):
                    raise FleetError(
                        f"ring '{rid}': IPv6 external_url {raw_eurl!r} must be bracketed as [IPv6]:PORT"
                    )
            if not fc.CANONICAL_UINT_RE.match(port_s) or not (1 <= int(port_s, 10) <= 65535):
                raise FleetError(f"ring '{rid}': external_url port {port_s!r} must be in 1..65535")
            if vis.get("img_spool_dir"):
                vis["img_spool_dir"] = _validate_abs_path(vis["img_spool_dir"], f"ring '{rid}'.vision.img_spool_dir")
                vis["img_spool_cap_gib"] = _require_int_range(vis.get("img_spool_cap_gib", 16), f"ring '{rid}'.vision.img_spool_cap_gib", 1, 4096)
        elif vis.get("external_url") or vis.get("img_spool_dir"):
            raise FleetError(f"ring '{rid}': external_url/img_spool_dir only valid when vision.mode='external'")
        ring["vision"] = vis

        rdp = ring.get("rdp") or {"enabled": False}
        _check_allowed_keys(rdp, ALLOWED_RDP_KEYS, f"ring '{rid}'.rdp")
        rdp_enabled = _require_bool(rdp.get("enabled", False), f"ring '{rid}'.rdp.enabled")
        rdp["enabled"] = rdp_enabled
        if rdp_enabled:
            rdp["pack_path"] = _validate_abs_path(rdp.get("pack_path"), f"ring '{rid}'.rdp.pack_path")
            parts = str(rdp.get("parts", "attn"))
            if parts not in ("attn", "attn+ffn"):
                raise FleetError(f"ring '{rid}': rdp.parts must be 'attn' or 'attn+ffn'")
            rdp["parts"] = parts
            raw_tiers = rdp.get("verified_tiers", [0.0, 1.0])
            if not isinstance(raw_tiers, list) or not raw_tiers:
                raise FleetError(f"ring '{rid}': rdp.verified_tiers must be a non-empty list")
            tiers = sorted({_require_finite_float(t, f"ring '{rid}'.rdp.verified_tiers", 0.0, 1.0) for t in raw_tiers})
            if tiers != CANONICAL_RDP_TIERS:
                raise FleetError(
                    f"ring '{rid}': rdp.verified_tiers={tiers!r} must equal canonical frontend tiers {CANONICAL_RDP_TIERS!r}"
                )
            rdp["verified_tiers"] = tiers
        ring["rdp"] = rdp

    _validate_path_and_port_collisions(cfg)
    try:
        fc.validate_fleet_memory_two_pass(cfg, reg)
    except fc.FleetContractError as exc:
        raise FleetError(str(exc)) from exc
    return cfg


# ============================================================================
# Deterministic Launch Spec, Router Config & Systemd Rendering
# ============================================================================


def build_launch_specs(
    cfg: dict[str, Any],
    ring: dict[str, Any],
    release_id: str,
    registry: dict[str, Any],
) -> list[dict[str, Any]]:
    if not RELEASE_ID_RE.match(release_id):
        raise FleetError(f"invalid release_id {release_id!r}")
    fleet = cfg["fleet"]
    prof = registry["profiles"][ring["profile"]]
    compat_ns = prof["cache_compat_namespace"]
    base_dir = fleet["base_dir"].rstrip("/")
    ring_root = f"{base_dir}/rings/{ring['id']}"
    rel_dir = f"{ring_root}/releases/{release_id}"
    cur_dir = f"{ring_root}/current"
    nvme_dir = f"{ring['nvme_kv_root'].rstrip('/')}/{compat_ns}"

    nodes = sorted(ring["nodes"], key=lambda x: int(x["rank"]))
    world = len(nodes)
    peers_csv = ",".join(f"{_format_host_port(n['roce_ip'], ring['roce_port'])}" for n in nodes) if world > 1 else ""
    load_hosts_csv = ",".join(n["load_key"] for n in nodes)

    base_env = {k: str(v) for k, v in prof["env"].items() if k not in fc.HOST_CREDIT_ENV_KEYS}
    base_env.update({str(k): str(v) for k, v in (ring.get("env_overrides") or {}).items()})
    base_env.update({
        "LD_LIBRARY_PATH": fleet["cuda_lib_dir"],
        "DS41_NVME_KV_DIR": nvme_dir,
        "DS41_NVME_KV_GIB": str(ring["nvme_kv_gib"]),
        "DS41_NVME_KV_MIN_FREE_GIB": str(ring["nvme_kv_min_free_gib"]),
    })
    for hc_k in fc.HOST_CREDIT_ENV_KEYS:
        base_env.pop(hc_k, None)

    vis = ring["vision"]
    vmode = str(vis.get("mode", "builtin"))
    if vmode == "external":
        base_env["DS41_EXTERNAL_VISION_URL"] = str(vis["external_url"])
        if vis.get("img_spool_dir"):
            base_env["DS41_IMG_SPOOL_DIR"] = str(vis["img_spool_dir"])
            base_env["DS41_IMG_SPOOL_CAP_GIB"] = str(vis["img_spool_cap_gib"])

    rdp = ring["rdp"]
    sw = fc.compute_effective_switches(base_env, world)
    eff_min_free_mib = fc.compute_fleet_shared_min_free_mib(fleet, cfg["rings"], registry)

    specs: list[dict[str, Any]] = []
    for n in nodes:
        r = int(n["rank"])
        argv = [
            f"{cur_dir}/bin/ds41-serve",
            "--rank", str(r),
            "--world-size", str(world),
            "--max-slots", str(ring["max_slots"]),
            "--lib", f"{cur_dir}/lib/libds41_fast.so",
            "--pack", f"{ring['pack_dir'].rstrip('/')}/rank{r}.ds41",
        ]
        if world > 1:
            argv += ["--peers", peers_csv, "--verbs", ring["verbs"]]
        argv.append("--vision" if vmode in ("builtin", "external") else "--no-vision")
        if rdp.get("enabled"):
            argv += ["--rdp", rdp["pack_path"], "--rdp-parts", rdp["parts"]]
        if r == 0:
            argv += [
                "--bind", _format_host_port(ring["bind_host"], ring["port"]),
                "--load-hosts", load_hosts_csv,
                "--tokenizer", ring["tokenizer_path"],
                "--api-key-file", ring["api_key_file"],
                "--admin-sock", ring["admin_sock"],
                "--maint-file", ring["maint_file"],
                "--model-name", ring["model_name"],
                "--max-body-mib", str(ring["max_body_mib"]),
            ]
            if ring.get("allow_remote_bind", False):
                argv.append("--allow-remote-bind")
            for alias in ring.get("model_aliases") or []:
                argv += ["--model-alias", alias]
        else:
            argv.append("--worker")

        specs.append({
            "schema_version": 1,
            "ring_id": ring["id"],
            "topology": ring["topology"],
            "rank": r,
            "world_size": world,
            "ssh": n["ssh"],
            "host_key": _host_key(n["ssh"]),
            "load_key": n["load_key"],
            "service_user": fleet["service_user"],
            "release_id": release_id,
            "release_dir": rel_dir,
            "current_dir": cur_dir,
            "env_file_target": f"{rel_dir}/env/rank{r}.env",
            "env_file_current": f"{cur_dir}/env/rank{r}.env",
            "host_credit_env_file": fleet["host_credit_env_file"],
            "service_name": f"ds41-rank-{ring['id']}-rank{r}.service",
            "effective_min_free_mib": eff_min_free_mib,
            "profile": ring["profile"],
            "numerical_tier": prof["numerical_tier"],
            "compat_namespace": compat_ns,
            "expected_math_prov_sig": sw["math_prov_sig"],
            "expected_reuse_exact": sw["reuse_exact_int"],
            "nvme_kv_dir": nvme_dir,
            "env": dict(sorted(base_env.items())),
            "argv": argv,
        })

    try:
        fc.validate_rendered_launch_specs(cfg, ring, specs, registry)
    except fc.FleetContractError as exc:
        raise FleetError(str(exc)) from exc
    return specs


def build_host_credit_env(cfg: dict[str, Any], registry: dict[str, Any]) -> dict[str, str]:
    fleet = cfg["fleet"]
    floor_mib = int(fleet["host_credit_floor_mib"])
    shared_min = fc.compute_fleet_shared_min_free_mib(fleet, cfg["rings"], registry, floor_mib=floor_mib)
    return {
        "DS41_HOST_CREDIT_SHM": fleet["host_credit_shm"],
        "DS41_HOST_CREDIT_FLOOR_MIB": str(floor_mib),
        "DSGB10_HOST_CREDIT_FLOOR_MIB": str(floor_mib),
        "DS41_MIN_FREE_MIB": str(shared_min),
    }


def build_router_workers(
    cfg: dict[str, Any],
    *,
    bootstrap_empty: bool = False,
    exclude_rings: set[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    excluded = set(exclude_rings or ())
    known_ids = {r["id"] for r in cfg["rings"]}
    unknown = sorted(excluded - known_ids)
    if unknown:
        raise FleetError(f"--exclude-ring unknown ring id(s): {unknown} (configured: {sorted(known_ids)})")
    if bootstrap_empty and excluded and excluded != known_ids:
        raise FleetError(
            f"--bootstrap-empty cannot be combined with a partial --exclude-ring set {sorted(excluded)!r} "
            f"(configured rings: {sorted(known_ids)!r}; exclude all rings explicitly or omit --bootstrap-empty)"
        )
    allowed_urls: list[str] = []
    workers: list[dict[str, Any]] = []
    for ring in cfg["rings"]:
        url = _format_http_url(ring["bind_host"], ring["port"])
        allowed_urls.append(url)
        if not bootstrap_empty and ring["id"] not in excluded:
            nodes = sorted(ring["nodes"], key=lambda x: int(x["rank"]))
            w: dict[str, Any] = {
                "id": ring["id"],
                "url": url,
                "expected_hosts": [n["load_key"] for n in nodes],
            }
            if (ring.get("rdp") or {}).get("enabled"):
                w["verified_rdp_tiers"] = list(ring["rdp"]["verified_tiers"])
            workers.append(w)
    if not bootstrap_empty and not workers:
        raise FleetError("--exclude-ring excluded every configured ring; pass --bootstrap-empty explicitly to start with empty WORKERS_JSON")
    return ",".join(sorted(set(allowed_urls))), workers


def build_router_args(
    cfg: dict[str, Any],
    *,
    bootstrap_empty: bool = False,
    safety_store_id: str | None = None,
) -> list[str]:
    fleet, router = cfg["fleet"], cfg["router"]
    cur_dir = f"{fleet['base_dir'].rstrip('/')}/router/current"
    args = [
        f"{cur_dir}/bin/deepseek-router",
        "--data-host", router["data_host"],
        "--data-port", str(router["data_port"]),
        "--admin-host", router["admin_host"],
        "--admin-port", str(router["admin_port"]),
        "--client-keys", router["client_keys"],
        "--cp-keys", router["cp_keys"],
        "--lane-key-env", router["lane_key_env"],
        "--mem-low-hard-gib", repr(float(router["mem_low_hard_gib"])),
        "--mem-high-ok-gib", repr(float(router["mem_high_ok_gib"])),
        "--host-credit-shm", fleet["host_credit_shm"],
        "--state-path", router["state_path"],
        "--cost-routing-mode", router["cost_routing_mode"],
    ]
    if safety_store_id is not None:
        if not fc.HEX_32_RE.match(safety_store_id):
            raise FleetError(f"invalid --safety-store-id {safety_store_id!r}: expected 32 lowercase hex chars")
        args += ["--require-existing-safety-store-id", safety_store_id]
    if "load_stale_secs" in router:
        args += ["--load-stale-secs", repr(float(router["load_stale_secs"]))]
    if "max_body_mib" in router:
        args += ["--max-body-mib", str(router["max_body_mib"])]
    if router.get("diag_capture_dir"):
        args += ["--diag-capture-dir", router["diag_capture_dir"]]
    if not router.get("diag_capture_bodies", False):
        args.append("--diag-events-only")
    if "diag_capture_ttl_hours" in router:
        args += ["--diag-capture-ttl-hours", str(router["diag_capture_ttl_hours"])]
    if "diag_capture_max_mib" in router:
        args += ["--diag-capture-max-mib", str(router["diag_capture_max_mib"])]
    if bootstrap_empty:
        args.append("--bootstrap-empty")
    return args


def render_rank_systemd_unit(spec: dict[str, Any]) -> str:
    tmpl = (SYSTEMD_DIR / "ds41-rank@.service.tmpl").read_text(encoding="utf-8")
    return (
        tmpl.replace("__INSTANCE_LABEL__", f"{spec['ring_id']} rank {spec['rank']}")
        .replace("__SERVICE_USER__", spec["service_user"])
        .replace("__HOST_CREDIT_ENV_FILE__", spec["host_credit_env_file"])
        .replace("__ENV_FILE__", spec["env_file_current"])
        .replace("__EXEC_START__", _render_systemd_exec(spec["argv"]))
    )


def render_router_workers_env(allowed_csv: str, workers: list[dict[str, Any]]) -> str:
    compact = json.dumps(workers, separators=(",", ":"), sort_keys=True)
    if any(c in compact for c in ("'", "\n", "\r", "\\")):
        raise FleetError("rendered WORKERS_JSON contains forbidden quoting characters")
    if any(c in allowed_csv for c in ("'", '"', "\n", "\r", " ", "\\")):
        raise FleetError("rendered ALLOWED_WORKER_URLS contains forbidden characters")
    return (
        "# Generated by deploy/ds_fleet.py render (single-quoted for systemd EnvironmentFile)\n"
        f"ALLOWED_WORKER_URLS={allowed_csv}\n"
        f"WORKERS_JSON='{compact}'\n"
    )


_ALLOWED_ROUTER_INLINE_ENV_KEYS = frozenset({"MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_"})
_MANDATORY_ROUTER_UNSET_ENV = (
    "DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER",
    "DEEPSEEK_ROUTER_START_UNCERTAIN",
    "ROLLBACK_MODE",
)
_DIAG_ROUTER_UNSET_ENV = (
    "ROUTER_DIAG_CAPTURE_DIR",
    "ROUTER_DIAG_EXPIRE_DIR",
    "ROUTER_DIAG_CAPTURE_TTL_HOURS",
    "ROUTER_DIAG_EXPIRE_TTL_HOURS",
    "ROUTER_DIAG_CAPTURE_MAX_MIB",
)
_KNOWN_ROUTER_DIAG_ENV_KEYS = tuple(
    sorted(set(_DIAG_ROUTER_UNSET_ENV) | {"ROUTER_DIAG_EVENTS_ONLY"})
)
_KNOWN_FLEET_ENV_KEYS = tuple(
    sorted(
        set(fc.HOST_CREDIT_ENV_KEYS)
        | set(_MANDATORY_ROUTER_UNSET_ENV)
        | set(_KNOWN_ROUTER_DIAG_ENV_KEYS)
        | {"ALLOWED_WORKER_URLS", "WORKERS_JSON", "LANE_API_KEY"}
    )
)
_KNOWN_INLINE_UNIT_ENV_KEYS = frozenset(_KNOWN_FLEET_ENV_KEYS) | frozenset({
    "MALLOC_ARENA_MAX",
    "MALLOC_MMAP_THRESHOLD_",
})
_KNOWN_ROUTER_CLI_FLAGS = frozenset({
    "--data-host", "--data-port", "--admin-host", "--admin-port", "--client-keys", "--cp-keys",
    "--lane-key-env", "--mem-low-hard-gib", "--mem-high-ok-gib", "--host-credit-shm",
    "--state-path", "--cost-routing-mode", "--require-existing-safety-store-id",
    "--load-stale-secs", "--max-body-mib", "--diag-capture-dir", "--diag-events-only",
    "--diag-capture-ttl-hours", "--diag-capture-max-mib", "--bootstrap-empty",
    "--workers-json", "--allowed-worker-urls", "--allow-ephemeral-state",
    "--start-topology-frozen-owner", "--start-uncertain",
})


def render_router_systemd_unit(
    cfg: dict[str, Any],
    *,
    bootstrap_empty: bool = False,
    safety_store_id: str | None = None,
) -> str:
    fleet, router = cfg["fleet"], cfg["router"]
    tmpl = (SYSTEMD_DIR / "deepseek-router.service.tmpl").read_text(encoding="utf-8")
    argv = build_router_args(cfg, bootstrap_empty=bootstrap_empty, safety_store_id=safety_store_id)
    diag_unset = (
        ""
        if router.get("diag_capture_dir")
        else f"UnsetEnvironment={' '.join(_DIAG_ROUTER_UNSET_ENV)}\n"
    )
    return (
        tmpl.replace("__SERVICE_USER__", fleet["service_user"])
        .replace("__HOST_CREDIT_ENV_FILE__", fleet["host_credit_env_file"])
        .replace("__ROUTER_ENV_FILE__", router["lane_key_env"])
        .replace("__WORKERS_ENV_FILE__", router["workers_env_file"])
        .replace("__DIAG_UNSET_LINE__", diag_unset)
        .replace("__EXEC_START__", _render_systemd_exec(argv))
    )


def build_diag_expire_args(cfg: dict[str, Any]) -> list[str]:
    fleet, router = cfg["fleet"], cfg["router"]
    cur_dir = f"{fleet['base_dir'].rstrip('/')}/router/current"
    argv = [
        f"{cur_dir}/bin/deepseek-router",
        "--diag-sweep-once",
        "--diag-capture-dir", router["diag_capture_dir"],
    ]
    if "diag_capture_ttl_hours" in router:
        argv += ["--diag-capture-ttl-hours", str(router["diag_capture_ttl_hours"])]
    return argv


def render_diag_expire_unit(cfg: dict[str, Any]) -> str:
    fleet = cfg["fleet"]
    tmpl = (SYSTEMD_DIR / "ds-diag-expire.service.tmpl").read_text(encoding="utf-8")
    argv = build_diag_expire_args(cfg)
    return (
        tmpl.replace("__SERVICE_USER__", fleet["service_user"])
        .replace("__EXEC_START__", _render_systemd_exec(argv))
    )


def render_diag_expire_timer() -> str:
    return (SYSTEMD_DIR / "ds-diag-expire.timer").read_text(encoding="utf-8")


# ============================================================================
# Safe Local I/O Helpers (init-keys & render)
# ============================================================================


def _assert_no_symlink_in_tree(root: pathlib.Path) -> None:
    if os.path.lexists(root) and root.is_symlink():
        raise FleetError(f"refusing symlink output path: {root}")
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = pathlib.Path(dirpath)
            for name in list(dirnames) + list(filenames):
                p = dp / name
                if p.is_symlink():
                    raise FleetError(f"refusing existing symlink inside output directory: {p}")


def _write_file_secure_with_id(path: pathlib.Path, content: str, *, mode: int, force: bool) -> tuple[str, tuple[int, int]]:
    """Atomically write a file and return (sha256, (st_dev, st_ino)) captured via fstat on the created descriptor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        if path.is_symlink():
            raise FleetError(f"refusing to write through symlink: {path}")
        if not force:
            raise FleetError(f"file already exists (pass --force to overwrite): {path}")
    data = content.encode("utf-8")
    fd_flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    tmp_path = path.parent / f".{path.name}.tmp.{secrets.token_hex(8)}"
    fd = os.open(tmp_path, fd_flags, mode)
    tmp_unlinked = False
    created_st: os.stat_result | None = None
    try:
        os.fchmod(fd, mode)
        created_st = os.fstat(fd)
        dev_ino = (created_st.st_dev, created_st.st_ino)
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
        cur_tmp = os.lstat(tmp_path)
        if not stat.S_ISREG(cur_tmp.st_mode) or (cur_tmp.st_dev, cur_tmp.st_ino) != dev_ino:
            raise FleetError(f"temporary file was replaced before publish: {path}")
        os.lseek(fd, 0, os.SEEK_SET)
        got_chunks: list[bytes] = []
        while True:
            blk = os.read(fd, 65536)
            if not blk:
                break
            got_chunks.append(blk)
        if b"".join(got_chunks) != data:
            raise FleetError(f"temporary file bytes were modified before publish: {path}")
        os.replace(tmp_path, path)
        tmp_unlinked = True
        pub_st = os.lstat(path)
        if not stat.S_ISREG(pub_st.st_mode) or (pub_st.st_dev, pub_st.st_ino) != dev_ino:
            raise FleetError(f"staged file was replaced concurrently during write: {path}")
    except Exception:
        if not tmp_unlinked and created_st is not None:
            try:
                cur_t = os.lstat(tmp_path)
                if (cur_t.st_dev, cur_t.st_ino) == (created_st.st_dev, created_st.st_ino):
                    os.unlink(tmp_path)
            except OSError:
                pass
        raise
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest(), dev_ino


def _write_file_secure(path: pathlib.Path, content: str, *, mode: int, force: bool) -> str:
    digest, _ = _write_file_secure_with_id(path, content, mode=mode, force=force)
    return digest


def verify_rendered_bundle(out_dir: pathlib.Path) -> dict[str, Any]:
    """Verify SHA256SUMS covers every rendered file with zero missing, extra, or symlink entries."""
    _assert_no_symlink_in_tree(out_dir)
    sums_path = out_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FleetError(f"missing SHA256SUMS in {out_dir}")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            raise FleetError(f"malformed SHA256SUMS line: {line!r}")
        digest, rel = line.split("  ", 1)
        if not fc.HEX_64_RE.match(digest) or rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts:
            raise FleetError(f"invalid SHA256SUMS entry: {line!r}")
        if rel in expected:
            raise FleetError(f"duplicate SHA256SUMS entry: {rel!r}")
        expected[rel] = digest
    if not expected or "manifest.json" not in expected:
        raise FleetError(f"SHA256SUMS in {out_dir} is empty or missing manifest.json")

    actual_files: set[str] = set()
    for p in sorted(out_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel == "SHA256SUMS":
            continue
        actual_files.add(rel)

    missing = sorted(set(expected) - actual_files)
    extra = sorted(actual_files - set(expected))
    if missing or extra:
        raise FleetError(f"SHA256SUMS inventory mismatch: missing={missing}, extra={extra}")
    for rel, want in sorted(expected.items()):
        got = hashlib.sha256((out_dir / rel).read_bytes()).hexdigest()
        if got != want:
            raise FleetError(f"SHA256SUMS digest mismatch for {rel}: got={got}, want={want}")
    return {"ok": True, "files_verified": len(expected)}


# ============================================================================
# Read-Only SSH Probe Runner
# ============================================================================

_REMOTE_PROBE_PY = r"""
import errno, fcntl, hashlib, ipaddress, json, math, os, pwd, re, shlex, shutil, stat, struct, subprocess, sys, time, urllib.error, urllib.parse, urllib.request

req = json.loads(sys.stdin.read())
mode = req["mode"]
out = {"ok": True, "probe_unix_ts": time.time(), "checks": {}, "errors": []}

HOST_CREDIT_ALLOWED_KEYS = __HOST_CREDIT_ALLOWED_KEYS__
WORKERS_ENV_ALLOWED_KEYS = ("ALLOWED_WORKER_URLS", "WORKERS_JSON")
ENV_KEY_RE = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")
HEX_32_RE = re.compile(r"\A[0-9a-f]{32}\Z")
DIAG_PATH_RE = re.compile(r"\A/[A-Za-z0-9._/-]{1,255}\Z")
DIAG_UINT_RE = re.compile(r"\A[0-9]{1,8}\Z")
MANAGED_SHM_PATH_RE = re.compile(r"\A/dev/shm/ds41-[a-z0-9._-]+\.shm\Z")
CANONICAL_UINT_RE = re.compile(r"\A[0-9]{1,12}\Z")
SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
SAFE_LOAD_KEY_RE = re.compile(r"\A[A-Za-z0-9._-]{1,64}\Z")
ALLOWED_CP_ROLES = frozenset({"admin", "viewer", "readonly", "operator"})
KNOWN_ROUTER_CLI_FLAGS = frozenset({
    "--data-host", "--data-port", "--admin-host", "--admin-port", "--client-keys", "--cp-keys",
    "--lane-key-env", "--mem-low-hard-gib", "--mem-high-ok-gib", "--host-credit-shm",
    "--state-path", "--cost-routing-mode", "--require-existing-safety-store-id",
    "--load-stale-secs", "--max-body-mib", "--diag-capture-dir", "--diag-events-only",
    "--diag-capture-ttl-hours", "--diag-capture-max-mib", "--bootstrap-empty",
    "--workers-json", "--allowed-worker-urls", "--allow-ephemeral-state",
    "--start-topology-frozen-owner", "--start-uncertain",
})
KNOWN_ROUTER_DIAG_ENV_KEYS = frozenset(__KNOWN_ROUTER_DIAG_ENV_KEYS__)
KNOWN_FLEET_ENV_KEYS = frozenset(__KNOWN_FLEET_ENV_KEYS__)
KNOWN_INLINE_UNIT_ENV_KEYS = KNOWN_FLEET_ENV_KEYS | frozenset({
    "MALLOC_ARENA_MAX",
    "MALLOC_MMAP_THRESHOLD_",
})
ST_RDONLY_FLAG = getattr(os, "ST_RDONLY", 1)

def valid_model_id(mid):
    return (
        isinstance(mid, str)
        and 1 <= len(mid.encode("utf-8")) <= 261
        and mid == mid.strip()
        and not any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in mid)
    )

def read_mem_avail_mib():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        return None
    return None

def is_finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and (v == v) and abs(float(v)) != float("inf")

def validate_numeric_worker_url(raw):
    if not isinstance(raw, str):
        return False
    s = raw.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    try:
        sp = urllib.parse.urlsplit(s)
    except ValueError:
        return False
    if sp.scheme not in ("http", "https") or sp.username is not None or sp.password is not None:
        return False
    if sp.query or sp.fragment or sp.path not in ("", "/"):
        return False
    if not sp.hostname:
        return False
    try:
        ipaddress.ip_address(sp.hostname)
        port = sp.port
    except ValueError:
        return False
    return isinstance(port, int) and 1 <= port <= 65535

def sanitize_allowed_env_value(k, v, schema):
    if schema == "host_credit":
        if k == "DS41_HOST_CREDIT_SHM":
            return (v, True) if MANAGED_SHM_PATH_RE.match(v) else ("<redacted_invalid_value>", False)
        if k in HOST_CREDIT_ALLOWED_KEYS:
            return (v, True) if CANONICAL_UINT_RE.match(v) else ("<redacted_invalid_value>", False)
        return ("<redacted_invalid_value>", False)
    if schema == "workers_env":
        if k == "ALLOWED_WORKER_URLS":
            parts = [u.strip() for u in v.split(",")]
            if not parts or any(not validate_numeric_worker_url(p) for p in parts):
                return ("<redacted_invalid_value>", False)
            return (",".join(parts), True)
        if k == "WORKERS_JSON":
            try:
                doc = json.loads(v)
            except Exception:
                return ("<redacted_invalid_value>", False)
            if not isinstance(doc, list):
                return ("<redacted_invalid_value>", False)
            allowed_obj_keys = {"id", "url", "expected_hosts", "verified_rdp_tiers"}
            clean = []
            for item in doc:
                if not isinstance(item, dict) or not set(item.keys()).issubset(allowed_obj_keys):
                    return ("<redacted_invalid_value>", False)
                wid = item.get("id")
                wurl = item.get("url")
                if not isinstance(wid, str) or not SAFE_ID_RE.match(wid) or not validate_numeric_worker_url(wurl):
                    return ("<redacted_invalid_value>", False)
                ent = {"id": wid, "url": wurl.strip()}
                if "expected_hosts" in item and item["expected_hosts"] is not None:
                    eh = item["expected_hosts"]
                    if not isinstance(eh, list) or any(not isinstance(h, str) or not SAFE_LOAD_KEY_RE.match(h) for h in eh):
                        return ("<redacted_invalid_value>", False)
                    ent["expected_hosts"] = list(eh)
                if "verified_rdp_tiers" in item and item["verified_rdp_tiers"] is not None:
                    vt = item["verified_rdp_tiers"]
                    if not isinstance(vt, list) or any(not is_finite_num(t) for t in vt):
                        return ("<redacted_invalid_value>", False)
                    ent["verified_rdp_tiers"] = [float(t) for t in vt]
                clean.append(ent)
            return (json.dumps(clean, separators=(",", ":"), sort_keys=True), True)
        return ("<redacted_invalid_value>", False)
    return (v, True)

def parse_env_filtered(txt, allowed_keys, schema=None, extra_known=None, expected_values=None):
    # Secret-safe boundary parser: ONLY allowlisted non-secret keys that pass strict remote schema validation return
    # normalized values (or remote-only equality comparisons for expected_values); arbitrary/malformed LHS records
    # and invalid values are redacted so pasted secrets NEVER cross the wire!
    allowed = set(allowed_keys)
    known = allowed | KNOWN_FLEET_ENV_KEYS | set(extra_known or ())
    values = {}
    seen_counts = {}
    unexpected_labels = set()
    unexpected_unknown_count = 0
    invalid_value_keys = set()
    mismatched_keys = set()
    malformed = 0
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            malformed += 1
            continue
        k_raw, v_raw = s.split("=", 1)
        k = k_raw.strip()
        # Reject non-identifier LHS (spaces, punctuation, lowercase/mixed-case base64) and base64 '='/'==' padding!
        if not ENV_KEY_RE.match(k) or (k not in known and (v_raw.strip() == "" or v_raw.startswith("="))):
            malformed += 1
            continue
        label = k if k in known else "<redacted_unexpected_key>"
        seen_counts[label] = seen_counts.get(label, 0) + 1
        if expected_values is not None and k in expected_values:
            v = v_raw.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if seen_counts[label] == 1 and v != str(expected_values[k]):
                mismatched_keys.add(k)
        elif k in allowed:
            v = v_raw.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if seen_counts[label] == 1:
                san_v, ok_v = sanitize_allowed_env_value(k, v, schema)
                values[k] = san_v
                if not ok_v:
                    invalid_value_keys.add(k)
        else:
            unexpected_labels.add(label)
            if k not in known:
                unexpected_unknown_count += 1
    out_p = {
        "values": values,
        "present_keys": sorted(seen_counts.keys()),
        "unexpected_keys": sorted(unexpected_labels),
        "unexpected_unknown_count": unexpected_unknown_count,
        "invalid_value_keys": sorted(invalid_value_keys),
        "duplicate_keys": sorted(lbl for lbl, c in seen_counts.items() if c > 1),
        "malformed_lines": malformed,
    }
    if expected_values is not None:
        out_p["missing_keys"] = sorted(k for k in expected_values if k not in seen_counts)
        out_p["mismatched_keys"] = sorted(mismatched_keys)
    return out_p

def valid_http_token_secret(val):
    return isinstance(val, str) and len(val) > 0 and all(33 <= ord(c) <= 126 for c in val)

def inspect_key_file(path, kind):
    info = {"path": path, "exists": False, "mode_ok": False, "valid": False, "secret_sha256": None, "error": None}
    try:
        st = os.lstat(path)
    except OSError as exc:
        info["error"] = str(exc)
        return info
    if not stat.S_ISREG(st.st_mode):
        info["error"] = "not_a_regular_file_or_symlink"
        return info
    info["exists"] = True
    info["mode"] = oct(stat.S_IMODE(st.st_mode))
    info["mode_ok"] = (stat.S_IMODE(st.st_mode) & 0o077) == 0
    if kind == "raw_lane":
        # Mirror front/src/xs_contract.rs:536-549 byte-level ASCII trimming + MAX_KEY_BYTES=512
        try:
            raw_b = open(path, "rb").read()
        except OSError as exc:
            info["error"] = str(exc)
            return info
        key_b = raw_b.strip(b" \t\n\r\x0c")
        if not key_b:
            info["error"] = "empty_api_key"
        elif len(key_b) > 512:
            info["error"] = "api_key_exceeds_512_bytes"
        elif not all(0x21 <= b <= 0x7E for b in key_b):
            info["error"] = "invalid_http_token_secret"
        else:
            info["valid"] = True
            info["secret_sha256"] = hashlib.sha256(key_b).hexdigest()
        return info
    try:
        raw = open(path, "r", encoding="utf-8").read()
    except OSError as exc:
        info["error"] = str(exc)
        return info
    if kind == "lane_env":
        # Match router/src/auth.rs:load_lane_key_env, reject duplicates/unexpected/malformed keys, never emit values!
        parsed_meta = parse_env_filtered(raw, ())
        info["unexpected_keys"] = [k for k in parsed_meta["unexpected_keys"] if k != "LANE_API_KEY"]
        info["duplicate_keys"] = parsed_meta["duplicate_keys"]
        info["malformed_lines"] = parsed_meta["malformed_lines"]
        matches = []
        for ln in raw.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("LANE_API_KEY="):
                rest = s[len("LANE_API_KEY="):]
                val = rest.strip().strip('"').strip("'")
                matches.append(val)
        if len(matches) == 0:
            info["error"] = "missing_LANE_API_KEY"
        elif len(matches) > 1:
            info["error"] = "duplicate_LANE_API_KEY"
        elif info["unexpected_keys"]:
            info["error"] = "unexpected_keys_in_lane_env"
        elif info["malformed_lines"] > 0:
            info["error"] = "malformed_lines_in_lane_env"
        elif not valid_http_token_secret(matches[0]) or len(matches[0].encode("ascii")) > 512:
            info["error"] = "invalid_LANE_API_KEY_token"
        else:
            info["valid"] = True
            info["secret_sha256"] = hashlib.sha256(matches[0].encode("ascii")).hexdigest()
    elif kind == "client_keys":
        # Mirror router/src/auth.rs:load_client_keys exact required schema
        rows = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not rows:
            info["error"] = "empty_jsonl"
            return info
        key_hashes = []
        for ln in rows:
            try:
                obj = json.loads(ln)
            except Exception as exc:
                info["error"] = f"bad_jsonl: {exc}"
                return info
            if not isinstance(obj, dict):
                info["error"] = "client_keys_row_not_object"
                return info
            for req_f in ("id", "consumer", "key", "allowed_models", "allowed_lambdas"):
                if req_f not in obj:
                    info["error"] = f"client_keys_missing_{req_f}"
                    return info
            for sf in ("id", "consumer"):
                if not isinstance(obj[sf], str) or not obj[sf].strip():
                    info["error"] = f"client_keys_invalid_{sf}"
                    return info
            kval = obj["key"]
            if not isinstance(kval, str) or not valid_http_token_secret(kval.strip()):
                info["error"] = "jsonl_row_invalid_or_missing_key"
                return info
            am = obj["allowed_models"]
            if am != "*":
                if not isinstance(am, list) or not am or not all(isinstance(m, str) and m.strip() for m in am):
                    info["error"] = "client_keys_invalid_allowed_models"
                    return info
            al = obj["allowed_lambdas"]
            if al != "*":
                if not isinstance(al, list) or not al or not all(is_finite_num(v) for v in al):
                    info["error"] = "client_keys_invalid_allowed_lambdas"
                    return info
            key_hashes.append(hashlib.sha256(kval.strip().encode("ascii")).hexdigest())
        info["valid"] = True
        info["secret_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        info["entry_key_sha256s"] = key_hashes
    elif kind == "cp_keys":
        # Mirror router/src/auth.rs:load_cp_keys (JSONL or 4-colon format) + emit non-secret role/hash metadata
        rows = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not rows:
            info["error"] = "empty_cp_keys"
            return info
        entries_meta = []
        for ln in rows:
            if ln.startswith("{"):
                try:
                    obj = json.loads(ln)
                except Exception as exc:
                    info["error"] = f"bad_jsonl: {exc}"
                    return info
                if not isinstance(obj, dict):
                    info["error"] = "cp_keys_row_not_object"
                    return info
                for sf in ("id", "name", "role"):
                    if not isinstance(obj.get(sf), str) or not obj[sf].strip():
                        info["error"] = f"cp_keys_invalid_{sf}"
                        return info
                kval = obj.get("key")
                if not isinstance(kval, str) or not valid_http_token_secret(kval.strip()):
                    info["error"] = "cp_keys_invalid_key"
                    return info
                role = obj["role"].strip()
                sec = kval.strip()
            else:
                parts = ln.split(":", 3)
                if len(parts) != 4:
                    info["error"] = "cp_keys_bad_colon_row"
                    return info
                kid, nm, role, sec = (p.strip() for p in parts)
                if not (kid and nm and role) or not valid_http_token_secret(sec):
                    info["error"] = "cp_keys_invalid_colon_fields"
                    return info
            if role not in ALLOWED_CP_ROLES:
                info["error"] = "cp_keys_unrecognized_role"
                return info
            entries_meta.append({"is_admin": (role == "admin"), "secret_sha256": hashlib.sha256(sec.encode("ascii")).hexdigest()})
        if not any(e["is_admin"] for e in entries_meta):
            info["error"] = "cp_keys_missing_admin_role"
            return info
        info["valid"] = True
        info["secret_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        info["cp_entries_meta"] = entries_meta
    return info

def extract_validated_raw_lane_token(path, key_info):
    if not (isinstance(key_info, dict) and key_info.get("exists") and key_info.get("mode_ok") and key_info.get("valid")):
        return None
    try:
        raw_b = open(path, "rb").read()
    except OSError:
        return None
    key_b = raw_b.strip(b" \t\n\r\x0c")
    if not key_b or len(key_b) > 512 or not all(0x21 <= b <= 0x7E for b in key_b):
        return None
    tok = key_b.decode("ascii")
    if not valid_http_token_secret(tok):
        return None
    if hashlib.sha256(key_b).hexdigest() != key_info.get("secret_sha256"):
        return None
    return tok

def _client_key_allows(obj, model=None, rdp_lambda=None):
    if model is None:
        return True
    eff_lam = float(rdp_lambda) if rdp_lambda is not None else (1.0 if model.endswith(":nsfw") else 0.0)
    base = model[:-5] if model.endswith(":nsfw") else model
    al = obj.get("allowed_lambdas")
    if al != "*":
        if not isinstance(al, list) or not any(is_finite_num(x) and float(x) == eff_lam for x in al):
            return False
    am = obj.get("allowed_models")
    if am != "*":
        if not isinstance(am, list):
            return False
        if eff_lam == 0.0:
            if base not in am:
                return False
        else:
            alias_ok = f"{base}:nsfw" in am
            base_with_lam_ok = (base in am) and isinstance(al, list) and any(is_finite_num(x) and float(x) == eff_lam for x in al)
            if not (alias_ok or base_with_lam_ok):
                return False
    return True

def extract_validated_client_token(path, key_info, model=None, rdp_lambda=None):
    if not (isinstance(key_info, dict) and key_info.get("exists") and key_info.get("mode_ok") and key_info.get("valid")):
        return None
    try:
        raw = open(path, "r", encoding="utf-8").read()
    except OSError:
        return None
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != key_info.get("secret_sha256"):
        return None
    for ln in raw.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if isinstance(obj, dict) and isinstance(obj.get("key"), str):
            tok = obj["key"].strip()
            if valid_http_token_secret(tok) and _client_key_allows(obj, model=model, rdp_lambda=rdp_lambda):
                return tok
    return None

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect_forbidden_{code}", headers, fp)

def build_safe_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

def auth_http_get_models(base_url, token, timeout=10, expected_models=None, pre_auth_check=None):
    if not token or not valid_http_token_secret(token):
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "invalid_auth_token"}
    opener = build_safe_opener()
    models_url = f"{base_url.rstrip('/')}/v1/models"
    # First confirm unauthenticated /v1/models is rejected (401) and record X-DS-Worker-Instance!
    unauth_req = urllib.request.Request(models_url, method="GET")
    unauth_wid = None
    try:
        with opener.open(unauth_req, timeout=timeout) as uresp:
            return {"status": int(uresp.status), "ok": False, "worker_instance_id": None, "models": [], "error": "unauthenticated_models_allowed"}
    except urllib.error.HTTPError as uhe:
        if int(uhe.code) != 401:
            return {"status": int(uhe.code), "ok": False, "worker_instance_id": None, "models": [], "error": f"unexpected_unauth_http_{int(uhe.code)}"}
        raw_uw = uhe.headers.get("X-DS-Worker-Instance") if uhe.headers else None
        if isinstance(raw_uw, str) and raw_uw.strip():
            unauth_wid = raw_uw.strip()
    except TimeoutError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "timeout"}
    except urllib.error.URLError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "transport_error"}
    except OSError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "io_error"}
    except Exception:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "request_failed"}

    # Re-verify listener ownership + PID + inode set IMMEDIATELY BEFORE transmitting Bearer credential!
    if pre_auth_check is not None and not pre_auth_check():
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "listener_ownership_changed_before_auth"}

    hreq = urllib.request.Request(
        models_url,
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    try:
        with opener.open(hreq, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            raw_aw = resp.headers.get("X-DS-Worker-Instance") if resp.headers else None
            auth_wid = raw_aw.strip() if isinstance(raw_aw, str) and raw_aw.strip() else None
            raw_data = doc.get("data") if isinstance(doc, dict) else None
            if not isinstance(raw_data, list) or len(raw_data) == 0:
                return {"status": int(resp.status), "ok": False, "worker_instance_id": auth_wid, "models": [], "error": "unexpected_models_payload"}
            parsed_models = []
            for m_ent in raw_data:
                if not isinstance(m_ent, dict):
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": auth_wid, "models": [], "error": "unexpected_models_payload"}
                mid = m_ent.get("id")
                if not valid_model_id(mid):
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": auth_wid, "models": [], "error": "invalid_model_id_in_payload"}
                parsed_models.append(mid)
            if not auth_wid or not HEX_32_RE.match(auth_wid):
                return {"status": int(resp.status), "ok": False, "worker_instance_id": None, "models": [], "error": "invalid_or_missing_worker_instance_header"}
            if not unauth_wid or not HEX_32_RE.match(unauth_wid):
                return {"status": int(resp.status), "ok": False, "worker_instance_id": auth_wid, "models": [], "error": "missing_unauth_worker_instance_header"}
            if auth_wid != unauth_wid:
                return {"status": int(resp.status), "ok": False, "worker_instance_id": auth_wid, "models": [], "error": "worker_instance_changed_during_auth"}
            dup_cnt = len(parsed_models) - len(set(parsed_models))
            if dup_cnt > 0:
                return {
                    "status": int(resp.status), "ok": False, "worker_instance_id": auth_wid,
                    "models": [], "models_match_expected": False, "duplicate_model_count": dup_cnt,
                    "error": "duplicate_model_ids_in_payload",
                }
            if isinstance(expected_models, list):
                exp_set = set(expected_models)
                got_set = set(parsed_models)
                unexp_cnt = len(got_set - exp_set)
                miss_cnt = len(exp_set - got_set)
                return {
                    "status": int(resp.status),
                    "ok": int(resp.status) == 200,
                    "worker_instance_id": auth_wid,
                    "models": sorted(got_set & exp_set),
                    "models_match_expected": (unexp_cnt == 0 and miss_cnt == 0 and dup_cnt == 0),
                    "duplicate_model_count": dup_cnt,
                    "unexpected_model_count": unexp_cnt,
                    "missing_model_count": miss_cnt,
                    "error": None,
                }
            return {
                "status": int(resp.status),
                "ok": int(resp.status) == 200,
                "worker_instance_id": auth_wid,
                "models": sorted(parsed_models),
                "duplicate_model_count": 0,
                "error": None,
            }
    except urllib.error.HTTPError as he:
        return {"status": int(he.code), "ok": False, "worker_instance_id": None, "models": [], "error": f"http_{int(he.code)}"}
    except json.JSONDecodeError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "invalid_json_response"}
    except TimeoutError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "timeout"}
    except urllib.error.URLError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "transport_error"}
    except OSError:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "io_error"}
    except Exception:
        return {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "request_failed"}

def fdinfo_has_exclusive_flock(fdinfo_txt, router_pid, st_dev, st_ino):
    want_maj = os.major(st_dev)
    want_min = os.minor(st_dev)
    want_pid = str(router_pid)
    for ln in fdinfo_txt.splitlines():
        if not ln.startswith("lock:"):
            continue
        toks = ln.split(":", 1)[1].strip().split()
        # Linux fs/locks.c: "<N>: FLOCK ADVISORY WRITE <pid> <maj_hex>:<min_hex>:<ino_dec> ..."
        if len(toks) < 6:
            continue
        if toks[1] != "FLOCK" or toks[2] != "ADVISORY" or toks[3] != "WRITE" or toks[4] != want_pid:
            continue
        dev_parts = toks[5].split(":")
        if len(dev_parts) != 3:
            continue
        try:
            maj = int(dev_parts[0], 16)
            mn = int(dev_parts[1], 16)
            ino = int(dev_parts[2], 10)
        except ValueError:
            continue
        if maj == want_maj and mn == want_min and ino == st_ino:
            return True
    return False

def inspect_safety_store_lock(lock_path, router_pid):
    res = {"path": lock_path, "state": "unknown", "held_by_router_pid": False}
    try:
        lst = os.lstat(lock_path)
    except FileNotFoundError:
        res["state"] = "missing"
        return res
    except OSError:
        res["state"] = "unreadable"
        return res
    if not stat.S_ISREG(lst.st_mode):
        res["state"] = "not_regular"
        return res
    if lst.st_nlink != 1:
        res["state"] = "multiple_hard_links"
        return res
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags)
    except OSError:
        res["state"] = "unreadable"
        return res
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            res["state"] = "replaced_during_check"
            return res
        if fst.st_nlink != 1:
            res["state"] = "multiple_hard_links"
            return res
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                res["state"] = "flock_error"
                return res
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            res["state"] = "uncontested"
            return res
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if not isinstance(router_pid, int) or router_pid <= 0:
        res["state"] = "router_main_pid_unavailable"
        return res
    fd_dir = f"/proc/{router_pid}/fd"
    try:
        fd_names = os.listdir(fd_dir)
    except OSError:
        res["state"] = "proc_fd_unreadable"
        return res
    target_id = (fst.st_dev, fst.st_ino)
    saw_matching_fd = False
    saw_fdinfo_unreadable = False
    saw_router_flock = False
    for name in fd_names:
        try:
            ost = os.stat(f"{fd_dir}/{name}")
        except OSError:
            continue
        if (ost.st_dev, ost.st_ino) != target_id:
            continue
        saw_matching_fd = True
        try:
            with open(f"/proc/{router_pid}/fdinfo/{name}", "r", encoding="utf-8", errors="replace") as fdi_f:
                fdi_txt = fdi_f.read()
        except OSError:
            saw_fdinfo_unreadable = True
            continue
        if fdinfo_has_exclusive_flock(fdi_txt, router_pid, fst.st_dev, fst.st_ino):
            saw_router_flock = True
            break
    if not saw_matching_fd:
        res["state"] = "contested_by_other_or_replaced_inode"
        return res
    if not saw_router_flock:
        res["state"] = "proc_fdinfo_unreadable" if saw_fdinfo_unreadable else "open_fd_without_router_flock"
        return res
    # Revalidate pathname identity after kernel fdinfo check to eliminate unlink/replace races!
    try:
        lst2 = os.lstat(lock_path)
    except OSError:
        res["state"] = "replaced_during_check"
        return res
    if not stat.S_ISREG(lst2.st_mode) or lst2.st_nlink != 1 or (lst2.st_dev, lst2.st_ino) != target_id:
        res["state"] = "replaced_during_check"
        return res
    res["state"] = "held_by_router"
    res["held_by_router_pid"] = True
    return res

def inspect_tcp_listener_owner(bind_host, port, expected_pid):
    res = {"host": bind_host, "port": int(port), "pid": expected_pid, "inodes": [], "state": "unknown", "owned_by_pid": False}
    if not isinstance(expected_pid, int) or expected_pid <= 0:
        res["state"] = "pid_unavailable"
        return res
    try:
        ip = ipaddress.ip_address(bind_host)
    except ValueError:
        res["state"] = "invalid_bind_host"
        return res
    port_hex = f"{int(port):04X}"
    targets = []
    if isinstance(ip, ipaddress.IPv4Address):
        v4_hex = f"{struct.unpack('=I', ip.packed)[0]:08X}:{port_hex}"
        targets.append(("/proc/net/tcp", v4_hex))
        v4m = ipaddress.IPv6Address(f"::ffff:{ip}")
        v4m_hex = "".join(f"{w:08X}" for w in struct.unpack("=4I", v4m.packed)) + f":{port_hex}"
        targets.append(("/proc/net/tcp6", v4m_hex))
    else:
        v6_hex = "".join(f"{w:08X}" for w in struct.unpack("=4I", ip.packed)) + f":{port_hex}"
        targets.append(("/proc/net/tcp6", v6_hex))
    matching_inodes = set()
    read_any_table = False
    for proc_net_path, want_local in targets:
        try:
            with open(proc_net_path, "r", encoding="utf-8", errors="replace") as pf:
                lines = pf.readlines()
            read_any_table = True
        except OSError:
            continue
        for ln in lines[1:]:
            toks = ln.split()
            if len(toks) < 10:
                continue
            if toks[3].upper() != "0A":
                continue
            if toks[1].upper() == want_local and toks[9].isdigit() and toks[9] != "0":
                matching_inodes.add(toks[9])
    if not read_any_table:
        res["state"] = "proc_net_unreadable"
        return res
    if not matching_inodes:
        res["state"] = "no_matching_listener"
        return res
    fd_dir = f"/proc/{expected_pid}/fd"
    try:
        fd_names = os.listdir(fd_dir)
    except OSError:
        res["state"] = "proc_fd_unreadable"
        return res
    pid_inodes = set()
    for name in fd_names:
        try:
            tgt = os.readlink(f"{fd_dir}/{name}")
        except OSError:
            continue
        if tgt.startswith("socket:[") and tgt.endswith("]"):
            ino = tgt[8:-1]
            if ino.isdigit():
                pid_inodes.add(ino)
    owned = matching_inodes & pid_inodes
    res["inodes"] = sorted(matching_inodes)
    if not owned:
        res["state"] = "owned_by_other_pid"
        return res
    if owned != matching_inodes:
        res["state"] = "shared_with_other_pid"
        return res
    res["state"] = "owned_by_pid"
    res["owned_by_pid"] = True
    return res

def auth_http_smoke(base_url, token, model, timeout=30, rdp_lambda=None):
    if not token or not valid_http_token_secret(token):
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "invalid_auth_token"}
    body_obj = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 1,
        "temperature": 0,
    }
    if rdp_lambda is not None:
        body_obj["custom_params"] = {"rdp_lambda": float(rdp_lambda)}
    payload = json.dumps(body_obj).encode("utf-8")
    hreq = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    opener = build_safe_opener()
    try:
        with opener.open(hreq, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            raw_sw = resp.headers.get("X-DS-Worker-Instance") if resp.headers else None
            sm_wid = raw_sw.strip() if isinstance(raw_sw, str) and HEX_32_RE.match(raw_sw.strip()) else None
            ok_ch = isinstance(doc, dict) and isinstance(doc.get("choices"), list) and len(doc["choices"]) >= 1
            if not ok_ch:
                return {
                    "status": int(resp.status),
                    "ok": False,
                    "worker_instance_id": sm_wid,
                    "error": "unexpected_smoke_payload",
                }
            if rdp_lambda is not None:
                # Mirror front/src/rdp.rs:340-359 & front/src/main.rs:6545-6560: explicit OpenAI override MUST
                # echo {"lambda": <requested>, "alias": false, "phase": "done"} so version-skewed frontends that
                # ignore custom_params.rdp_lambda cannot pass!
                rdp_obj = doc.get("rdp")
                if not isinstance(rdp_obj, dict):
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": sm_wid, "error": "missing_rdp_echo"}
                got_lam = rdp_obj.get("lambda")
                if not is_finite_num(got_lam) or float(got_lam) != float(rdp_lambda):
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": sm_wid, "error": "rdp_lambda_mismatch"}
                if rdp_obj.get("alias") is not False:
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": sm_wid, "error": "rdp_alias_flag_unexpected"}
                if rdp_obj.get("phase") != "done":
                    return {"status": int(resp.status), "ok": False, "worker_instance_id": sm_wid, "error": "rdp_phase_not_done"}
            return {
                "status": int(resp.status),
                "ok": int(resp.status) == 200,
                "worker_instance_id": sm_wid,
                "error": None,
            }
    except urllib.error.HTTPError as he:
        return {"status": int(he.code), "ok": False, "worker_instance_id": None, "error": f"http_{int(he.code)}"}
    except json.JSONDecodeError:
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "invalid_json_response"}
    except TimeoutError:
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "timeout"}
    except urllib.error.URLError:
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "transport_error"}
    except OSError:
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "io_error"}
    except Exception:
        return {"status": None, "ok": False, "worker_instance_id": None, "error": "request_failed"}

def http_get_json(url, timeout=5):
    opener = build_safe_opener()
    try:
        with opener.open(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            raw_wi = resp.headers.get("X-DS-Worker-Instance") if resp.headers else None
            wi = raw_wi.strip() if isinstance(raw_wi, str) and raw_wi.strip() else None
            try:
                doc = json.loads(body)
            except Exception:
                doc = {
                    "redacted_non_json_body": True,
                    "len": len(body),
                    "sha16": hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()[:16],
                }
            out_r = {"status": resp.status, "body": doc}
            if wi is not None:
                out_r["worker_instance_id"] = wi
            return out_r
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            doc = json.loads(body)
        except Exception:
            doc = {
                "redacted_non_json_body": True,
                "len": len(body),
                "sha16": hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()[:16],
            }
        return {"status": exc.code, "body": doc}
    except Exception as exc:
        return {"status": None, "error": str(exc)}

def systemd_unit_info(unit):
    sd_bin = shutil.which("systemctl")
    if not sd_bin:
        return {"unit": unit, "rc": -1, "error": "systemctl_not_found"}
    p = subprocess.run(
        [sd_bin, "show", "-p", "ActiveState,SubState,UnitFileState,MainPID", unit],
        capture_output=True, text=True, timeout=10,
    )
    info = {"unit": unit, "rc": p.returncode}
    for ln in p.stdout.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            info[k] = v
    pid = int(info.get("MainPID", "0") or "0")
    if pid > 0:
        try:
            info["proc_exe"] = os.readlink(f"/proc/{pid}/exe")
        except OSError as exc:
            info["proc_exe_error"] = str(exc)
    return info

out["mem_avail_mib"] = read_mem_avail_mib()

if mode == "preflight":
    svc_uid = None
    try:
        pw = pwd.getpwnam(req["service_user"])
        svc_uid = pw.pw_uid
        out["checks"]["service_user"] = {"exists": True, "uid": pw.pw_uid, "non_root": pw.pw_uid != 0}
    except KeyError:
        out["checks"]["service_user"] = {"exists": False}
    sd_bin = shutil.which("systemctl")
    if not sd_bin:
        out["checks"]["systemd"] = {"ok": False, "error": "systemctl_not_found"}
    else:
        p_sd = subprocess.run([sd_bin, "--version"], capture_output=True, text=True, timeout=10)
        out["checks"]["systemd"] = {"ok": p_sd.returncode == 0}

    bins = {}
    for b in req.get("binaries", []):
        exists = os.path.isfile(b)
        exe = os.access(b, os.X_OK) if exists else False
        bins[b] = {"exists": exists, "executable": exe}
    out["checks"]["binaries"] = bins

    ldd_res = {}
    ld_env = dict(os.environ)
    if req.get("cuda_lib_dir"):
        ld_env["LD_LIBRARY_PATH"] = req["cuda_lib_dir"] + (":" + ld_env["LD_LIBRARY_PATH"] if ld_env.get("LD_LIBRARY_PATH") else "")
    for target in req.get("ldd_targets", []):
        if not os.path.isfile(target):
            ldd_res[target] = {"ok": False, "error": "missing"}
            continue
        ldd_bin = shutil.which("ldd")
        if not ldd_bin:
            ldd_res[target] = {"ok": False, "error": "ldd_not_found"}
            continue
        p_ld = subprocess.run([ldd_bin, target], env=ld_env, capture_output=True, text=True, timeout=15)
        missing_libs = [ln.strip() for ln in p_ld.stdout.splitlines() if "not found" in ln]
        ldd_res[target] = {"ok": p_ld.returncode == 0 and not missing_libs, "missing": missing_libs}
    out["checks"]["ldd"] = ldd_res

    files = {}
    for p in req.get("required_files", []):
        exists = os.path.isfile(p)
        if not exists:
            files[p] = {"exists": False, "readable": False, "ok": False, "error": "missing"}
        elif svc_uid is None or os.geteuid() != svc_uid:
            files[p] = {
                "exists": True,
                "readable": False,
                "ok": False,
                "error": f"preflight must run as service_user '{req['service_user']}' to verify file readability",
            }
        else:
            try:
                with open(p, "rb") as _rf:
                    _rf.read(1)
                files[p] = {"exists": True, "readable": True, "ok": True}
            except OSError as exc:
                files[p] = {"exists": True, "readable": False, "ok": False, "error": str(exc)}
    out["checks"]["required_files"] = files

    rank_envs = {}
    for re_spec in req.get("rank_env_files", []):
        ep = re_spec["path"]
        exp_map = re_spec.get("expected") or {}
        if svc_uid is None or os.geteuid() != svc_uid:
            rank_envs[ep] = {
                "exists": os.path.isfile(ep),
                "readable": False,
                "ok": False,
                "error": f"preflight must run as service_user '{req['service_user']}' to verify rank env file",
            }
            continue
        try:
            est = os.lstat(ep)
        except OSError as exc:
            rank_envs[ep] = {"exists": False, "readable": False, "ok": False, "error": str(exc)}
            continue
        if not stat.S_ISREG(est.st_mode):
            rank_envs[ep] = {"exists": False, "readable": False, "ok": False, "error": "not_a_regular_file_or_symlink"}
            continue
        try:
            with open(ep, "r", encoding="utf-8") as _ef:
                raw_e = _ef.read()
        except OSError as exc:
            rank_envs[ep] = {"exists": True, "readable": False, "ok": False, "error": str(exc)}
            continue
        pe = parse_env_filtered(raw_e, (), extra_known=set(exp_map.keys()), expected_values=exp_map)
        ok_env = (
            not pe["missing_keys"]
            and not pe["mismatched_keys"]
            and not pe["unexpected_keys"]
            and not pe["duplicate_keys"]
            and pe["malformed_lines"] == 0
        )
        rank_envs[ep] = {
            "exists": True,
            "readable": True,
            "ok": ok_env,
            "missing_keys": pe["missing_keys"],
            "mismatched_keys": pe["mismatched_keys"],
            "unexpected_keys": pe["unexpected_keys"],
            "duplicate_keys": pe["duplicate_keys"],
            "malformed_lines": pe["malformed_lines"],
        }
    out["checks"]["rank_env_files"] = rank_envs

    disks = {}
    for d in req.get("disk_checks", []):
        nvme_path = d["path"]
        cur = nvme_path
        while cur and cur != "/" and not os.path.lexists(cur):
            cur = os.path.dirname(cur)
        try:
            sv = os.statvfs(cur or "/")
            gib = 1024 ** 3
            free_bytes = int(sv.f_bavail) * int(sv.f_frsize)
            file_gib = int(d.get("file_gib", 0))
            min_free_gib = int(d.get("min_free_gib", 0))
            existing_bytes = 0
            nvme_err = None
            cfile = d.get("cache_file")
            if file_gib > 0:
                if not nvme_path.startswith("/") or ".." in nvme_path.split("/"):
                    nvme_err = f"NVMe dir must be an absolute path without '..': {nvme_path}"
                elif (getattr(sv, "f_flag", 0) & ST_RDONLY_FLAG) != 0:
                    nvme_err = f"NVMe filesystem is mounted read-only (ST_RDONLY): {cur}"
                elif svc_uid is None or os.geteuid() != svc_uid:
                    nvme_err = (
                        f"NVMe effective-access verification requires running preflight as service_user "
                        f"'{req['service_user']}' (uid={svc_uid}, current euid={os.geteuid()})"
                    )
                else:
                    # Kernel effective X_OK searchability check on every existing ancestor above nvme_path!
                    anc = os.path.dirname(nvme_path.rstrip("/") or "/")
                    while anc and anc != "/":
                        if os.path.lexists(anc):
                            try:
                                ast = os.stat(anc)
                                if not stat.S_ISDIR(ast.st_mode):
                                    nvme_err = f"NVMe ancestor path is not a directory: {anc}"
                                    break
                                if not os.access(anc, os.X_OK):
                                    nvme_err = f"NVMe ancestor {anc} is not effectively searchable (X_OK denied) by uid={svc_uid}"
                                    break
                            except OSError as exc:
                                nvme_err = f"stat failed on NVMe ancestor {anc}: {exc}"
                                break
                        anc = os.path.dirname(anc)
                if nvme_err is None:
                    try:
                        dst = os.lstat(nvme_path)
                    except FileNotFoundError:
                        dst = None
                    except OSError as exc:
                        dst = None
                        nvme_err = f"lstat failed on NVMe dir {nvme_path}: {exc}"
                    if dst is not None:
                        if stat.S_ISLNK(dst.st_mode):
                            nvme_err = f"refusing symlink NVMe dir: {nvme_path}"
                        elif not stat.S_ISDIR(dst.st_mode):
                            nvme_err = f"NVMe path is not a directory: {nvme_path}"
                        elif dst.st_uid != svc_uid:
                            nvme_err = f"NVMe dir not owned by service_user uid={svc_uid} (got uid={dst.st_uid}): {nvme_path}"
                        elif stat.S_IMODE(dst.st_mode) != 0o700:
                            nvme_err = (
                                f"NVMe dir mode {oct(stat.S_IMODE(dst.st_mode))} != expected private 0o700: {nvme_path}"
                            )
                        elif not os.access(nvme_path, os.R_OK | os.W_OK | os.X_OK):
                            nvme_err = f"NVMe dir effective R/W/X access denied for uid={svc_uid}: {nvme_path}"
                        elif (getattr(os.statvfs(nvme_path), "f_flag", 0) & ST_RDONLY_FLAG) != 0:
                            nvme_err = f"NVMe dir filesystem is mounted read-only (ST_RDONLY): {nvme_path}"
                    elif nvme_err is None:
                        # Missing NVMe directory: kernel effective W_OK|X_OK check on nearest existing ancestor!
                        try:
                            pst = os.stat(cur or "/")
                            pvfs = os.statvfs(cur or "/")
                            if not stat.S_ISDIR(pst.st_mode):
                                nvme_err = f"NVMe ancestor path is not a directory: {cur}"
                            elif (getattr(pvfs, "f_flag", 0) & ST_RDONLY_FLAG) != 0:
                                nvme_err = f"NVMe ancestor filesystem is mounted read-only (ST_RDONLY): {cur}"
                            elif not os.access(cur or "/", os.W_OK | os.X_OK):
                                nvme_err = f"NVMe ancestor {cur} effective creation access (W_OK|X_OK) denied for uid={svc_uid}"
                        except OSError as exc:
                            nvme_err = f"stat failed on NVMe ancestor {cur}: {exc}"
                if nvme_err is None and cfile:
                    try:
                        cst = os.lstat(cfile)
                    except FileNotFoundError:
                        cst = None
                    except OSError as exc:
                        cst = None
                        nvme_err = f"lstat failed on cache file {cfile}: {exc}"
                    if cst is not None:
                        if stat.S_ISLNK(cst.st_mode):
                            nvme_err = f"refusing symlink cache file: {cfile}"
                        elif not stat.S_ISREG(cst.st_mode):
                            nvme_err = f"cache file is not a regular file: {cfile}"
                        elif cst.st_uid != svc_uid:
                            nvme_err = f"cache file not owned by service_user uid={svc_uid} (got uid={cst.st_uid}): {cfile}"
                        elif cst.st_nlink != 1:
                            nvme_err = f"cache file has multiple hard links (nlink={cst.st_nlink} != 1): {cfile}"
                        else:
                            # Mirror include/ds41_nvme_kv_store.hpp:235-247: non-creating O_RDWR open + fstat/fstatvfs
                            # under service_user identity (enforces RO mounts, ACLs, LSM, and mode bits via kernel!).
                            fd = None
                            try:
                                open_flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                                fd = os.open(cfile, open_flags)
                                fst = os.fstat(fd)
                                fvfs = os.fstatvfs(fd)
                                if not stat.S_ISREG(fst.st_mode) or fst.st_uid != svc_uid or fst.st_nlink != 1:
                                    nvme_err = f"cache file failed private regular-file fstat check after O_RDWR open: {cfile}"
                                elif (getattr(fvfs, "f_flag", 0) & ST_RDONLY_FLAG) != 0:
                                    nvme_err = f"cache file filesystem is mounted read-only (ST_RDONLY): {cfile}"
                                else:
                                    existing_bytes = int(getattr(fst, "st_blocks", 0)) * 512
                            except OSError as exc:
                                nvme_err = f"cache file O_RDWR open failed under uid={svc_uid} ({exc}): {cfile}"
                            finally:
                                if fd is not None:
                                    try:
                                        os.close(fd)
                                    except OSError:
                                        pass
            file_bytes = file_gib * gib
            min_free_bytes = min_free_gib * gib
            avail_bytes = free_bytes + existing_bytes
            need_bytes = file_bytes + min_free_bytes
            entry = {
                "checked_path": cur,
                "cache_file": cfile,
                "free_gib": round(free_bytes / gib, 2),
                "existing_allocated_gib": round(existing_bytes / gib, 2),
                "effective_avail_gib": round(avail_bytes / gib, 2),
                "required_gib": round(need_bytes / gib, 2),
                "file_gib": file_gib,
                "min_free_gib": min_free_gib,
                "ok": (nvme_err is None) and (avail_bytes >= need_bytes),
            }
            if nvme_err is not None:
                entry["error"] = nvme_err
            disks[nvme_path] = entry
        except OSError as exc:
            disks[nvme_path] = {"ok": False, "error": str(exc)}
    out["checks"]["disks"] = disks

    rdma = {dev: os.path.isdir(f"/sys/class/infiniband/{dev}") for dev in req.get("rdma_devices", [])}
    out["checks"]["rdma"] = rdma

    hc_path = req.get("host_credit_env_file")
    if hc_path:
        try:
            hc_st = os.lstat(hc_path)
            if not stat.S_ISREG(hc_st.st_mode):
                out["checks"]["host_credit_env"] = {"exists": False, "error": "not_a_regular_file_or_symlink"}
            else:
                with open(hc_path, "r", encoding="utf-8") as _hcf:
                    parsed_hc = parse_env_filtered(_hcf.read(), HOST_CREDIT_ALLOWED_KEYS, schema="host_credit")
                out["checks"]["host_credit_env"] = {"exists": True, **parsed_hc}
        except OSError as exc:
            out["checks"]["host_credit_env"] = {"exists": False, "error": str(exc)}
    else:
        out["checks"]["host_credit_env"] = {"exists": False}

    out["checks"]["keys"] = [inspect_key_file(k["path"], k["kind"]) for k in req.get("keys", [])]

    rw_path = req.get("router_workers_env_file")
    if rw_path:
        if svc_uid is None or os.geteuid() != svc_uid:
            out["checks"]["router_workers_env"] = {
                "exists": os.path.isfile(rw_path),
                "readable": False,
                "error": f"preflight must run as service_user '{req['service_user']}' to verify router workers env file",
            }
        else:
            try:
                rw_st = os.lstat(rw_path)
                if not stat.S_ISREG(rw_st.st_mode):
                    out["checks"]["router_workers_env"] = {"exists": False, "readable": False, "error": "not_a_regular_file_or_symlink"}
                else:
                    with open(rw_path, "r", encoding="utf-8") as _rwf:
                        parsed_rw = parse_env_filtered(_rwf.read(), WORKERS_ENV_ALLOWED_KEYS, schema="workers_env")
                    out["checks"]["router_workers_env"] = {"exists": True, "readable": True, **parsed_rw}
            except OSError as exc:
                out["checks"]["router_workers_env"] = {"exists": os.path.isfile(rw_path), "readable": False, "error": str(exc)}

    imm_audit = {}
    for ipath in req.get("immutable_paths", []):
        try:
            real_p = os.path.realpath(ipath)
            ist = os.lstat(real_p)
            imode = stat.S_IMODE(ist.st_mode)
            is_root = (ist.st_uid == 0)
            not_gw_ww = (imode & 0o022) == 0
            svc_writable = bool(svc_uid is not None and (ist.st_uid == svc_uid or (os.geteuid() == svc_uid and os.access(real_p, os.W_OK))))
            ok_imm = is_root and not_gw_ww and (not svc_writable)
            err_imm = None
            if not is_root:
                err_imm = f"uid={ist.st_uid} != 0 (must be root-owned)"
            elif not not_gw_ww:
                err_imm = f"mode={oct(imode)} has group/world write bits (must not be writable by service_user)"
            elif svc_writable:
                err_imm = "path is writable by service_user (ACL or ownership violation)"
            imm_audit[ipath] = {"exists": True, "ok": ok_imm, "uid": ist.st_uid, "mode": oct(imode), "error": err_imm}
        except OSError as exc:
            imm_audit[ipath] = {"exists": False, "ok": False, "uid": None, "mode": None, "error": str(exc)}
    out["checks"]["immutable_paths"] = imm_audit

elif mode in ("status", "verify"):
    out["units"] = {u: systemd_unit_info(u) for u in req.get("units", [])}
    out["links"] = {
        lk: (os.path.realpath(lk) if os.path.exists(lk) else None)
        for lk in req.get("symlinks", [])
    }

    def verify_unit_listener(unit_name, bind_spec, cur_link, exe_suffix, expected_pid=None, expected_inodes=None, cached_u=None, cached_link=None):
        u_info = cached_u if cached_u is not None else systemd_unit_info(unit_name)
        pid_val = int(u_info.get("MainPID", "0") or "0") if str(u_info.get("MainPID", "")).isdigit() else 0
        lst_info = inspect_tcp_listener_owner(bind_spec["host"], bind_spec["port"], pid_val)
        cur_target = cached_link if cached_link is not None else (os.path.realpath(cur_link) if (cur_link and os.path.exists(cur_link)) else None)
        exe_val = u_info.get("proc_exe")
        exe_ok = (exe_val == f"{cur_target}{exe_suffix}") if cur_link else (isinstance(exe_val, str) and exe_val.endswith(exe_suffix))
        ok_gate = bool(
            u_info.get("ActiveState") == "active"
            and u_info.get("SubState") == "running"
            and pid_val > 0
            and exe_ok
            and lst_info.get("owned_by_pid") is True
        )
        inodes_val = tuple(lst_info.get("inodes") or ())
        if expected_pid is not None and pid_val != expected_pid:
            ok_gate = False
        if expected_inodes is not None and inodes_val != tuple(expected_inodes):
            ok_gate = False
        return ok_gate, pid_val, inodes_val, lst_info

    eb = req.get("engine_bind")
    listener_gate_ok = True
    eb_pre_pid = 0
    eb_pre_inodes = ()
    if isinstance(eb, dict):
        eb_u = (out.get("units") or {}).get(eb.get("unit", "")) or {}
        eb_link = (out.get("links") or {}).get(eb.get("current_link", "")) if eb.get("current_link") else None
        listener_gate_ok, eb_pre_pid, eb_pre_inodes, pre_l = verify_unit_listener(
            eb.get("unit", ""), eb, eb.get("current_link"), "/bin/ds41-serve",
            cached_u=eb_u, cached_link=eb_link,
        )
        out["pre_listener"] = pre_l

    def recheck_rank_listener_unchanged():
        if not isinstance(eb, dict):
            return True
        if not listener_gate_ok:
            return False
        ok_now, _, _, _ = verify_unit_listener(
            eb.get("unit", ""), eb, eb.get("current_link"), "/bin/ds41-serve",
            expected_pid=eb_pre_pid, expected_inodes=eb_pre_inodes,
        )
        return ok_now

    ak_check = None
    ak_token = None
    if req.get("api_key_file") and mode == "verify":
        ak_check = inspect_key_file(req["api_key_file"], "raw_lane")
        out["api_key_file_check"] = ak_check
        ak_token = extract_validated_raw_lane_token(req["api_key_file"], ak_check)
    auth_base = (req.get("engine_auth_url") or req.get("engine_url") or "").rstrip("/")
    if mode == "verify" and auth_base and req.get("api_key_file"):
        if not listener_gate_ok:
            out["engine_auth"] = {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "skipped_listener_ownership_failed"}
        elif ak_token is None:
            out["engine_auth"] = {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "invalid_api_key_file"}
        else:
            out["engine_auth"] = auth_http_get_models(
                auth_base,
                ak_token,
                expected_models=req.get("expected_models"),
                pre_auth_check=recheck_rank_listener_unchanged,
            )
    if req.get("engine_url"):
        base = req["engine_url"].rstrip("/")
        if not listener_gate_ok:
            out["engine_http"] = {
                "health": {"status": None, "error": "skipped_listener_ownership_failed"},
                "load": {"status": None, "error": "skipped_listener_ownership_failed"},
                "vision": {"status": None, "error": "skipped_listener_ownership_failed"},
            }
            if req.get("smoke"):
                out["smoke"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "skipped_listener_ownership_failed"}
        else:
            out["engine_http"] = {
                "health": http_get_json(f"{base}/health"),
                "load": http_get_json(f"{base}/health/load"),
                "vision": http_get_json(f"{base}/health/vision"),
            }
            if mode == "verify" and req.get("smoke"):
                sm = req["smoke"]
                sm_path = sm.get("api_key_file")
                if sm_path and sm_path == req.get("api_key_file") and ak_check is not None:
                    sm_tok = ak_token
                elif sm_path:
                    sm_info = inspect_key_file(sm_path, "raw_lane")
                    sm_tok = extract_validated_raw_lane_token(sm_path, sm_info)
                else:
                    sm_tok = None
                if sm_tok is None:
                    out["smoke"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "invalid_api_key_file"}
                elif not recheck_rank_listener_unchanged():
                    out["smoke"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "listener_ownership_changed_before_smoke"}
                else:
                    out["smoke"] = auth_http_smoke(base, sm_tok, sm["model"])
            if mode == "verify":
                # Full post-probe rank-0 serving, maintenance, freshness, credit, PID/exe, AND listener ownership recheck!
                post_ld = http_get_json(f"{base}/health/load")
                out["post_probe_unix_ts"] = time.time()
                out["post_load"] = post_ld
                out["post_units"] = {u: systemd_unit_info(u) for u in req.get("units", [])}
                if isinstance(eb, dict):
                    post_u = (out.get("post_units") or {}).get(eb.get("unit", "")) or {}
                    post_pid = int(post_u.get("MainPID", "0") or "0") if str(post_u.get("MainPID", "")).isdigit() else 0
                    out["post_listener"] = inspect_tcp_listener_owner(eb["host"], eb["port"], post_pid)
    elif mode == "verify" and isinstance(eb, dict):
        # Sibling auth-only probe: recheck unit PID/exe AND listener ownership AFTER authenticated /v1/models!
        out["post_units"] = {u: systemd_unit_info(u) for u in req.get("units", [])}
        post_u = (out.get("post_units") or {}).get(eb.get("unit", "")) or {}
        post_pid = int(post_u.get("MainPID", "0") or "0") if str(post_u.get("MainPID", "")).isdigit() else 0
        out["post_listener"] = inspect_tcp_listener_owner(eb["host"], eb["port"], post_pid)
    if req.get("router"):
        rinfo = req["router"]
        r_out = {}
        ru_info = (out.get("units") or {}).get("deepseek-router.service") or {}
        r_cur_link = (out.get("links") or {}).get(rinfo.get("current_link", "")) if rinfo.get("current_link") else None
        rpid = int(ru_info.get("MainPID", "0") or "0") if str(ru_info.get("MainPID", "")).isdigit() else 0
        data_gate_ok = True
        admin_gate_ok = True
        r_data_inodes = ()
        r_admin_inodes = ()
        # Enforce router listener ownership + executable gate in BOTH status AND verify modes!
        if isinstance(rinfo.get("data_bind"), dict):
            data_gate_ok, rpid, r_data_inodes, dl = verify_unit_listener(
                "deepseek-router.service", rinfo["data_bind"], rinfo.get("current_link"), "/bin/deepseek-router",
                cached_u=ru_info, cached_link=r_cur_link,
            )
            r_out["data_listener"] = dl
        if isinstance(rinfo.get("admin_bind"), dict):
            admin_gate_ok, rpid_a, r_admin_inodes, al = verify_unit_listener(
                "deepseek-router.service", rinfo["admin_bind"], rinfo.get("current_link"), "/bin/deepseek-router",
                cached_u=ru_info, cached_link=r_cur_link,
            )
            if rpid == 0:
                rpid = rpid_a
            r_out["admin_listener"] = al

        def recheck_router_listener(bind_key, want_inodes):
            bspec = rinfo.get(bind_key)
            if not isinstance(bspec, dict):
                return True
            ok_now, _, _, _ = verify_unit_listener(
                "deepseek-router.service", bspec, rinfo.get("current_link"), "/bin/deepseek-router",
                expected_pid=rpid, expected_inodes=want_inodes,
            )
            return ok_now

        if not data_gate_ok:
            r_out["readiness"] = {"status": None, "error": "skipped_data_listener_ownership_failed"}
        else:
            r_out["readiness"] = http_get_json(f"{rinfo['data_url'].rstrip('/')}/readiness")
        def sanitize_scalar(val, max_len=256):
            if val is None or isinstance(val, bool):
                return val
            if isinstance(val, int):
                return val
            if isinstance(val, float):
                return val if math.isfinite(val) else "<invalid_non_finite_float>"
            if isinstance(val, str):
                return val[:max_len]
            return "<invalid_non_scalar>"

        def sanitize_endpoint(val, max_len=256):
            if val is None:
                return None
            if not isinstance(val, str):
                return "<invalid_non_string_endpoint>"
            if len(val) > max_len:
                return f"<overlength_endpoint_len_{len(val)}>"
            return val

        def project_dict_list(raw_list, allowed_keys, endpoint_keys=("endpoint", "url")):
            if not isinstance(raw_list, list):
                return None
            proj = []
            for item in raw_list:
                if not isinstance(item, dict):
                    return None
                clean_it = {}
                for ak in allowed_keys:
                    if ak in item:
                        if ak in endpoint_keys:
                            clean_it[ak] = sanitize_endpoint(item[ak])
                        else:
                            clean_it[ak] = sanitize_scalar(item[ak])
                proj.append(clean_it)
            return proj

        def project_stop_fence_list(raw_list, include_clearing_by=False):
            # Type-checked projection matching router/src/store.rs:229-259 StopFenceRecord; never converts non-scalars to strings.
            if not isinstance(raw_list, list):
                return None
            str_keys = ("worker_id", "op_id", "auth_mode", "auth_source", "auth_drain_owner", "committed_run_id")
            if include_clearing_by:
                str_keys = str_keys + ("clearing_by",)
            u64_keys = ("fence_gen", "auth_drain_gen", "committed_reg_epoch")
            bool_keys = ("removal_committed", "coverage_verified", "active")
            ep_keys = ("endpoint", "url")
            proj = []
            for item in raw_list:
                if not isinstance(item, dict):
                    return None
                clean_it = {}
                for ek in ep_keys:
                    if ek in item:
                        clean_it[ek] = sanitize_endpoint(item[ek])
                for sk in str_keys:
                    if sk in item:
                        v = item[sk]
                        if v is None:
                            clean_it[sk] = None
                        elif isinstance(v, str):
                            clean_it[sk] = v[:256]
                        else:
                            clean_it[sk] = {"__invalid_type__": type(v).__name__}
                for ik in u64_keys:
                    if ik in item:
                        v = item[ik]
                        if v is None:
                            clean_it[ik] = None
                        elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= ((1 << 64) - 1):
                            clean_it[ik] = v
                        else:
                            clean_it[ik] = {"__invalid_type__": type(v).__name__}
                for bk in bool_keys:
                    if bk in item:
                        v = item[bk]
                        if v is None or isinstance(v, bool):
                            clean_it[bk] = v
                        else:
                            clean_it[bk] = {"__invalid_type__": type(v).__name__}
                proj.append(clean_it)
            return proj

        def sanitize_workers_doc(w_parsed, exp_wmods):
            if not (
                isinstance(w_parsed, dict)
                and isinstance(w_parsed.get("workers"), list)
                and all(isinstance(w_ent, dict) for w_ent in w_parsed["workers"])
            ):
                return None
            clean = {}
            for sk in (
                "router_run_id", "loaded_lane_key_sha256", "safety_store_id",
                "draining", "ephemeral_state", "safety_store_persistent",
                "safety_store_dirty", "clean_shutdown_allowed",
                "admit_generation", "inventory_epoch", "unclean_crash_epoch",
                "unclean_coverage_reconciled_epoch", "in_flight_admin_writes",
            ):
                if sk in w_parsed:
                    clean[sk] = sanitize_scalar(w_parsed[sk])
            for lk in ("allowed_worker_urls", "pending_add_endpoints"):
                if lk in w_parsed:
                    rv = w_parsed[lk]
                    if isinstance(rv, list):
                        clean[lk] = [sanitize_endpoint(x) for x in rv]
                    else:
                        clean[lk] = None
            for lk in ("pending_delete_workers", "pending_add_ids"):
                if lk in w_parsed:
                    rv = w_parsed[lk]
                    if isinstance(rv, list) and all(isinstance(x, str) for x in rv):
                        clean[lk] = [x[:256] for x in rv]
                    else:
                        clean[lk] = None
            if "endpoint_stop_fences" in w_parsed:
                clean["endpoint_stop_fences"] = project_stop_fence_list(
                    w_parsed["endpoint_stop_fences"], include_clearing_by=True
                )
            if "unsettled_worker_writes" in w_parsed:
                clean["unsettled_worker_writes"] = project_dict_list(
                    w_parsed["unsettled_worker_writes"],
                    ("kind", "reason", "worker_id", "id", "endpoint", "url", "op_id", "fence_gen"),
                )
            if "quarantined_startup_workers" in w_parsed:
                clean["quarantined_startup_workers"] = project_dict_list(
                    w_parsed["quarantined_startup_workers"],
                    ("worker_id", "id", "url", "endpoint", "committed_reg_epoch", "coverage_rev", "stale_pending_admit_op"),
                )
            clean_workers = []
            for w_ent in w_parsed["workers"]:
                cw = {}
                for w_ep_k in ("url", "endpoint"):
                    if w_ep_k in w_ent:
                        cw[w_ep_k] = sanitize_endpoint(w_ent[w_ep_k])
                for wk in (
                    "id", "state", "last_worker_instance_id", "admit_op_id",
                    "rdp_tiers_source", "v2_transport_verified_instance",
                ):
                    if wk in w_ent:
                        v_s = w_ent[wk]
                        cw[wk] = (v_s[:256] if isinstance(v_s, str) else None)
                for wk in (
                    "reg_gen", "delete_generation", "committed_reg_epoch", "coverage_rev",
                    "max_slots", "active_slots", "queued_reqs", "local_inflight",
                ):
                    if wk in w_ent:
                        v_u64 = w_ent[wk]
                        cw[wk] = (
                            v_u64
                            if (isinstance(v_u64, int) and not isinstance(v_u64, bool) and 0 <= v_u64 <= ((1 << 64) - 1))
                            else None
                        )
                for wk in ("rdp_selector_contract", "last_confirmed_rdp_selector_contract"):
                    if wk in w_ent:
                        v_u32 = w_ent[wk]
                        cw[wk] = (
                            v_u32
                            if (isinstance(v_u32, int) and not isinstance(v_u32, bool) and 0 <= v_u32 <= ((1 << 32) - 1))
                            else None
                        )
                for wk in (
                    "eligible", "routable_cold", "maint", "zero_capacity_latched",
                    "uncertain_safety", "uncertain_tier_safety", "load_endpoint_supported",
                    "has_seen_authoritative_rdp_allow", "load_stale",
                    "v2_transport_verified", "v2_handshake_transport_veto",
                    "removal_commit_in_flight", "membership_commit_pending", "publication_aborted",
                ):
                    if wk in w_ent:
                        v_b = w_ent[wk]
                        cw[wk] = (v_b if isinstance(v_b, bool) else None)
                if "expected_hosts" in w_ent:
                    eh = w_ent["expected_hosts"]
                    cw["expected_hosts"] = [h[:128] for h in eh] if (isinstance(eh, list) and all(isinstance(h, str) for h in eh)) else None
                if "pending_delete_op" in w_ent:
                    pdo = w_ent["pending_delete_op"]
                    if isinstance(pdo, dict):
                        cw["pending_delete_op"] = {
                            pk: sanitize_scalar(pdo[pk])
                            for pk in ("delete_op_id", "expected_delete_gen", "hold_stop_fence", "stop_fence_op_id")
                            if pk in pdo
                        }
                    elif pdo is None:
                        cw["pending_delete_op"] = None
                if "coverage_snapshot" in w_ent:
                    cs = w_ent["coverage_snapshot"]
                    if isinstance(cs, dict):
                        ccs = {}
                        for ck in ("is_eligible", "need_auth", "had_confirmed_v2"):
                            if ck in cs:
                                ccs[ck] = sanitize_scalar(cs[ck])
                        if "protected_tiers" in cs:
                            pt = cs["protected_tiers"]
                            if isinstance(pt, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in pt):
                                ccs["protected_tiers"] = [float(v) for v in pt]
                            else:
                                ccs["protected_tiers"] = None
                        cw["coverage_snapshot"] = ccs
                wid_k = cw.get("id")
                raw_m = w_ent.get("models")
                if isinstance(raw_m, list) and all(isinstance(x, str) for x in raw_m):
                    m_sha = hashlib.sha256(
                        json.dumps(sorted(raw_m), separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    dup_c = len(raw_m) - len(set(raw_m))
                    got_set = set(raw_m)
                    if isinstance(exp_wmods, dict) and isinstance(wid_k, str) and isinstance(exp_wmods.get(wid_k), list):
                        exp_set = set(exp_wmods[wid_k])
                        unexp_c = len(got_set - exp_set)
                        miss_c = len(exp_set - got_set)
                        cw["models"] = sorted(got_set & exp_set)
                        cw["models_match_expected"] = (unexp_c == 0 and miss_c == 0 and dup_c == 0 and len(raw_m) > 0)
                        cw["models_duplicate_count"] = dup_c
                        cw["models_unexpected_count"] = unexp_c
                        cw["models_missing_count"] = miss_c
                    else:
                        cw["models"] = []
                        cw["models_match_expected"] = False
                        cw["models_duplicate_count"] = dup_c
                        cw["models_unexpected_count"] = len(got_set)
                        cw["models_missing_count"] = 0
                    cw["models_sha256"] = m_sha
                else:
                    cw["models"] = []
                    cw["models_match_expected"] = False
                    cw["models_duplicate_count"] = 0
                    cw["models_unexpected_count"] = 0
                    cw["models_missing_count"] = 0
                    cw["models_sha256"] = None
                clean_workers.append(cw)
            clean["workers"] = clean_workers
            return clean

        def sanitize_safety_store_doc(s_parsed, expected_state_path):
            if not isinstance(s_parsed, dict):
                return None
            clean = {}
            for sk in (
                "db_exists", "safety_store_persistent", "active_run",
                "store_lock_uncontested", "unclean_crash_epoch",
                "unclean_coverage_reconciled_epoch",
            ):
                if sk in s_parsed:
                    clean[sk] = sanitize_scalar(s_parsed[sk])
            if "resolved_db_path" in s_parsed:
                rdb = s_parsed["resolved_db_path"]
                if isinstance(rdb, str) and rdb == expected_state_path:
                    clean["resolved_db_path"] = rdb
                elif rdb is None:
                    clean["resolved_db_path"] = None
                else:
                    clean["resolved_db_path"] = "<redacted_unexpected_db_path>"
            if "safety_store_id" in s_parsed:
                ssid = s_parsed["safety_store_id"]
                if isinstance(ssid, str) and HEX_32_RE.match(ssid):
                    clean["safety_store_id"] = ssid
                elif ssid is None:
                    clean["safety_store_id"] = None
                else:
                    clean["safety_store_id"] = "<redacted_invalid_safety_store_id>"
            if "active_stop_fences" in s_parsed:
                clean["active_stop_fences"] = project_stop_fence_list(
                    s_parsed["active_stop_fences"], include_clearing_by=False
                )
            if "pending_admit_records" in s_parsed:
                clean["pending_admit_records"] = project_dict_list(
                    s_parsed["pending_admit_records"],
                    ("worker_id", "id", "url", "endpoint", "admit_op_id", "pending_admit_op", "committed_reg_epoch", "coverage_rev"),
                )
            if "records" in s_parsed:
                clean["records"] = project_dict_list(
                    s_parsed["records"],
                    (
                        "worker_id", "url", "endpoint",
                        "committed_registered", "committed_reg_epoch", "coverage_rev",
                        "pending_admit_op", "pending_admit_run_id",
                        "uncertain_safety", "uncertain_tier_safety",
                    ),
                )
            return clean

        dr = rinfo["dr_admin"]
        if not admin_gate_ok:
            r_out["workers_error"] = "skipped_admin_listener_ownership_failed"
        elif not recheck_router_listener("admin_bind", r_admin_inodes):
            r_out["workers_error"] = "admin_listener_ownership_changed_before_workers"
        elif os.path.isfile(dr):
            p_w = subprocess.run(
                [sys.executable, dr, "--admin-url", rinfo["admin_url"], "--cp-key-file", rinfo["cp_keys"], "workers"],
                capture_output=True, text=True, timeout=15,
            )
            if p_w.returncode == 0:
                try:
                    w_parsed = json.loads(p_w.stdout)
                except Exception:
                    r_out["workers_error"] = "bad_json"
                else:
                    clean_w = sanitize_workers_doc(w_parsed, rinfo.get("expected_worker_models"))
                    if clean_w is None:
                        r_out["workers_error"] = "malformed_workers_envelope"
                    else:
                        r_out["workers"] = clean_w
            else:
                # Emit bounded exit code only — NEVER echo raw dr-admin.py stderr/stdout into status/verify JSON!
                r_out["workers_error"] = f"dr_admin_exit_{p_w.returncode}"
        else:
            r_out["workers_error"] = f"missing_dr_admin: {dr}"
        rbin = rinfo["router_bin"]
        if os.path.isfile(rbin) and os.access(rbin, os.X_OK):
            p_s = subprocess.run(
                [rbin, "--inspect-safety-store", rinfo["state_path"]],
                capture_output=True, text=True, timeout=15,
            )
            if p_s.returncode == 0:
                try:
                    s_parsed = json.loads(p_s.stdout)
                except Exception:
                    r_out["safety_store_error"] = "bad_json"
                else:
                    clean_s = sanitize_safety_store_doc(s_parsed, rinfo.get("state_path"))
                    if clean_s is not None:
                        r_out["safety_store"] = clean_s
                    else:
                        r_out["safety_store_error"] = "malformed_safety_store_envelope"
            else:
                r_out["safety_store_error"] = f"inspect_safety_store_exit_{p_s.returncode}"
        else:
            r_out["safety_store_error"] = f"missing_router_bin: {rbin}"
        wenv_path = rinfo.get("workers_env_file")
        if wenv_path:
            try:
                wst = os.lstat(wenv_path)
                if not stat.S_ISREG(wst.st_mode):
                    r_out["workers_env_error"] = "not_a_regular_file_or_symlink"
                else:
                    # Secret-safe remote filter: ONLY schema-validated ALLOWED_WORKER_URLS & WORKERS_JSON return values!
                    with open(wenv_path, "r", encoding="utf-8") as _wf:
                        parsed_w = parse_env_filtered(_wf.read(), WORKERS_ENV_ALLOWED_KEYS, schema="workers_env")
                    r_out["workers_env"] = parsed_w["values"]
                    r_out["workers_env_meta"] = {
                        "present_keys": parsed_w["present_keys"],
                        "unexpected_keys": parsed_w["unexpected_keys"],
                        "invalid_value_keys": parsed_w["invalid_value_keys"],
                        "duplicate_keys": parsed_w["duplicate_keys"],
                        "malformed_lines": parsed_w["malformed_lines"],
                    }
            except OSError as exc:
                r_out["workers_env_error"] = str(exc)
        hc_r_path = rinfo.get("host_credit_env_file")
        if hc_r_path:
            try:
                hst = os.lstat(hc_r_path)
                if not stat.S_ISREG(hst.st_mode):
                    r_out["host_credit_env"] = {"exists": False, "error": "not_a_regular_file_or_symlink"}
                else:
                    with open(hc_r_path, "r", encoding="utf-8") as _rhcf:
                        parsed_rhc = parse_env_filtered(_rhcf.read(), HOST_CREDIT_ALLOWED_KEYS, schema="host_credit")
                    r_out["host_credit_env"] = {"exists": True, **parsed_rhc}
            except OSError as exc:
                r_out["host_credit_env"] = {"exists": False, "error": str(exc)}
        if rinfo.get("lane_key_env"):
            r_out["lane_key_env_check"] = inspect_key_file(rinfo["lane_key_env"], "lane_env")
        if rinfo.get("client_keys"):
            r_out["client_keys_check"] = inspect_key_file(rinfo["client_keys"], "client_keys")
        if rinfo.get("cp_keys"):
            r_out["cp_keys_check"] = inspect_key_file(rinfo["cp_keys"], "cp_keys")
        # Non-secret diagnostic capture + complete systemd unit restart-safety inspection (never reads or emits secret values)
        diag_rt = {
            "cmdline_capture_dir": None,
            "cmdline_events_only": False,
            "cmdline_ttl_hours": None,
            "cmdline_max_mib": None,
            "env_diag": None,
            "env_diag_error": None,
            "env_diag_unknown_count": 0,
            "env_diag_invalid_count": 0,
            "unset_environment": [],
            "env_file_diag_keys": [],
        }
        startup_mem = {
            "fragment_path": None,
            "fragment_sha256": None,
            "fragment_error": None,
            "dropin_paths": [],
            "need_daemon_reload": None,
            "pass_environment": [],
            "unit_env_files": [],
            "unit_env_file_entries": [],
            "unset_env_names": [],
            "unset_env_assignment_count": 0,
            "unset_env_unknown_count": 0,
            "exec_start_count": 0,
            "exec_path_matches_expected": False,
            "exec_argv_matches_expected": False,
            "exec_argv_len": 0,
            "expected_exec_argv_len": len(rinfo.get("expected_exec_argv") or []),
            "exec_argv_mismatch_indices": [],
            "exec_argv_unexpected_flags": [],
            "exec_argv_unknown_flags": 0,
            "has_workers_json_arg": False,
            "has_allowed_urls_arg": False,
            "has_bootstrap_empty_arg": False,
            "has_ephemeral_state_arg": False,
            "state_path_matches_expected": False,
            "state_path_arg_count": 0,
            "safety_store_pin_args": [],
            "invalid_safety_store_pin_count": 0,
            "inline_env_keys": [],
            "inline_membership_keys": [],
            "other_env_file_membership_keys": [],
            "env_file_keys": {},
            "env_file_duplicate_keys": {},
            "env_file_malformed_lines": {},
            "unreadable_env_files": [],
            "env_files_parse_error": None,
        }
        sd_bin_r = shutil.which("systemctl")
        p_sd_r = (
            subprocess.run(
                [
                    sd_bin_r, "show", "-p",
                    "FragmentPath,DropInPaths,NeedDaemonReload,PassEnvironment,UnsetEnvironment,EnvironmentFiles,Environment,ExecStart",
                    "deepseek-router.service",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if sd_bin_r else None
        )
        expected_ef_set = {
            p for p in (rinfo.get("host_credit_env_file"), rinfo.get("lane_key_env"), wenv_path) if p
        }
        raw_unit_env_files = []
        if p_sd_r is not None and p_sd_r.returncode == 0:
            for ln in p_sd_r.stdout.splitlines():
                if ln.startswith("FragmentPath="):
                    fp = ln.split("=", 1)[1].strip()
                    fp_ok = (fp == "/etc/systemd/system/deepseek-router.service")
                    startup_mem["fragment_path"] = (fp if fp_ok else ("<redacted_unexpected_fragment_path>" if fp else None))
                    if fp:
                        try:
                            fst = os.lstat(fp)
                            if not stat.S_ISREG(fst.st_mode):
                                startup_mem["fragment_error"] = "not_a_regular_file_or_symlink"
                            else:
                                with open(fp, "rb") as _fpf:
                                    startup_mem["fragment_sha256"] = hashlib.sha256(_fpf.read()).hexdigest()
                        except OSError as exc:
                            startup_mem["fragment_error"] = (str(exc) if fp_ok else (exc.strerror or type(exc).__name__))
                elif ln.startswith("DropInPaths="):
                    dp_raw = ln.split("=", 1)[1].strip()
                    if dp_raw:
                        for t in dp_raw.split():
                            if t:
                                startup_mem["dropin_paths"].append("<redacted_dropin_path>")
                elif ln.startswith("NeedDaemonReload="):
                    startup_mem["need_daemon_reload"] = ln.split("=", 1)[1].strip()
                elif ln.startswith("PassEnvironment="):
                    pe_raw = ln.split("=", 1)[1].strip()
                    if pe_raw:
                        for t in pe_raw.split():
                            if t:
                                startup_mem["pass_environment"].append(
                                    t if t in KNOWN_INLINE_UNIT_ENV_KEYS else "<redacted_pass_env>"
                                )
                elif ln.startswith("UnsetEnvironment="):
                    u_raw = ln.split("=", 1)[1].strip()
                    try:
                        u_toks = shlex.split(u_raw)
                    except ValueError:
                        u_toks = [tok for tok in u_raw.split() if tok]
                    for ut in u_toks:
                        if not ut:
                            continue
                        if "=" in ut:
                            # Reject assignment-form UnsetEnvironment=NAME=VALUE masks without emitting value or name!
                            startup_mem["unset_env_assignment_count"] += 1
                            continue
                        if ut in KNOWN_FLEET_ENV_KEYS:
                            diag_rt["unset_environment"].append(ut)
                            startup_mem["unset_env_names"].append(ut)
                        else:
                            startup_mem["unset_env_unknown_count"] += 1
                elif ln.startswith("EnvironmentFiles="):
                    ef_raw = ln.split("=", 1)[1].strip()
                    if ef_raw:
                        toks = ef_raw.split()
                        ti = 0
                        while ti < len(toks):
                            tok = toks[ti]
                            if tok.startswith("(") and tok.endswith(")"):
                                ti += 1
                                continue
                            ign = tok.startswith("-")
                            p_clean = tok[1:] if ign else tok
                            if not p_clean.startswith("/"):
                                startup_mem["env_files_parse_error"] = "unexpected EnvironmentFiles token"
                                ti += 1
                                continue
                            if ti + 1 < len(toks) and toks[ti + 1].startswith("(ignore_errors="):
                                ign = ign or ("=yes" in toks[ti + 1])
                                ti += 1
                            # Preserve verbatim loaded path ONLY for manifest-expected env files; redact unexpected paths!
                            raw_unit_env_files.append(p_clean)
                            p_lbl = p_clean if p_clean in expected_ef_set else "<redacted_unexpected_env_file>"
                            startup_mem["unit_env_files"].append(p_lbl)
                            startup_mem["unit_env_file_entries"].append({"path": p_lbl, "ignore_errors": ign})
                            ti += 1
                elif ln.startswith("Environment="):
                    env_raw = ln.split("=", 1)[1].strip()
                    try:
                        etoks = shlex.split(env_raw)
                    except ValueError:
                        etoks = env_raw.split()
                    for et in etoks:
                        if "=" in et:
                            ek = et.split("=", 1)[0].strip()
                            ek_lbl = ek if ek in KNOWN_INLINE_UNIT_ENV_KEYS else "<redacted_inline_env_key>"
                            startup_mem["inline_env_keys"].append(ek_lbl)
                            if ek in ("ALLOWED_WORKER_URLS", "WORKERS_JSON"):
                                startup_mem["inline_membership_keys"].append(ek)
                            elif ek in KNOWN_FLEET_ENV_KEYS and ek.startswith("ROUTER_DIAG_"):
                                diag_rt["env_file_diag_keys"].append(ek)
                elif ln.startswith("ExecStart="):
                    startup_mem["exec_start_count"] += 1
                    ex_raw = ln.split("=", 1)[1]
                    got_epath = ex_raw.split("path=", 1)[1].split(" ; ", 1)[0].strip() if "path=" in ex_raw else ""
                    argv_txt = ex_raw.split("argv[]=", 1)[1].split(" ; ", 1)[0] if "argv[]=" in ex_raw else ex_raw
                    try:
                        u_argv = shlex.split(argv_txt)
                    except ValueError:
                        u_argv = argv_txt.split()
                    exp_argv = rinfo.get("expected_exec_argv") or []
                    startup_mem["exec_argv_len"] = len(u_argv)
                    startup_mem["exec_path_matches_expected"] = bool(exp_argv and got_epath == exp_argv[0])
                    if exp_argv:
                        mism = []
                        unexp_flags = []
                        unk_flags = 0
                        max_len = max(len(u_argv), len(exp_argv))
                        for idx in range(max_len):
                            got_a = u_argv[idx] if idx < len(u_argv) else None
                            exp_a = exp_argv[idx] if idx < len(exp_argv) else None
                            if exp_a == "<PINNED_SAFETY_STORE_ID>":
                                ok_slot = isinstance(got_a, str) and bool(HEX_32_RE.match(got_a))
                            else:
                                ok_slot = (got_a == exp_a)
                            if not ok_slot:
                                mism.append(idx)
                                if isinstance(got_a, str) and got_a.startswith("--"):
                                    fl_name = got_a.split("=", 1)[0]
                                    if fl_name in KNOWN_ROUTER_CLI_FLAGS:
                                        unexp_flags.append(fl_name)
                                    else:
                                        unk_flags += 1
                        startup_mem["exec_argv_mismatch_indices"] = mism[:32]
                        startup_mem["exec_argv_unexpected_flags"] = sorted(set(unexp_flags))
                        startup_mem["exec_argv_unknown_flags"] = unk_flags
                        startup_mem["exec_argv_matches_expected"] = (len(mism) == 0 and len(u_argv) == len(exp_argv))
                    got_sp_args = []
                    ui = 0
                    while ui < len(u_argv):
                        ua = u_argv[ui]
                        if ua == "--workers-json" or ua.startswith("--workers-json="):
                            startup_mem["has_workers_json_arg"] = True
                        elif ua == "--allowed-worker-urls" or ua.startswith("--allowed-worker-urls="):
                            startup_mem["has_allowed_urls_arg"] = True
                        elif ua == "--bootstrap-empty":
                            startup_mem["has_bootstrap_empty_arg"] = True
                        elif ua == "--allow-ephemeral-state":
                            startup_mem["has_ephemeral_state_arg"] = True
                        elif ua == "--state-path" and ui + 1 < len(u_argv):
                            got_sp_args.append(u_argv[ui + 1])
                            ui += 1
                        elif ua.startswith("--state-path="):
                            got_sp_args.append(ua.split("=", 1)[1])
                        elif ua == "--require-existing-safety-store-id" and ui + 1 < len(u_argv):
                            pin_v = u_argv[ui + 1]
                            if HEX_32_RE.match(pin_v):
                                startup_mem["safety_store_pin_args"].append(pin_v)
                            else:
                                startup_mem["invalid_safety_store_pin_count"] += 1
                            ui += 1
                        elif ua.startswith("--require-existing-safety-store-id="):
                            pin_v = ua.split("=", 1)[1]
                            if HEX_32_RE.match(pin_v):
                                startup_mem["safety_store_pin_args"].append(pin_v)
                            else:
                                startup_mem["invalid_safety_store_pin_count"] += 1
                        ui += 1
                    startup_mem["state_path_arg_count"] = len(got_sp_args)
                    startup_mem["state_path_matches_expected"] = (len(got_sp_args) == 1 and got_sp_args[0] == rinfo["state_path"])
        else:
            startup_mem["env_files_parse_error"] = "systemctl_show_failed"
        ss_resolved_db = (r_out.get("safety_store") or {}).get("resolved_db_path") if isinstance(r_out.get("safety_store"), dict) else None
        lock_target = f"{ss_resolved_db or rinfo['state_path']}.lock"
        if mode == "verify":
            r_out["safety_store_lock"] = inspect_safety_store_lock(lock_target, rpid)
        if rpid > 0:
            try:
                with open(f"/proc/{rpid}/cmdline", "rb") as _cmdf:
                    raw_cmd = _cmdf.read()
                argv = [a.decode("utf-8", errors="replace") for a in raw_cmd.split(b"\x00") if a]
                i = 0
                cmd_inv = 0
                while i < len(argv):
                    a = argv[i]
                    if a == "--diag-events-only":
                        diag_rt["cmdline_events_only"] = True
                    elif (a == "--diag-capture-dir" and i + 1 < len(argv)) or a.startswith("--diag-capture-dir="):
                        val_d = argv[i + 1] if a == "--diag-capture-dir" else a.split("=", 1)[1]
                        if a == "--diag-capture-dir":
                            i += 1
                        if DIAG_PATH_RE.match(val_d) and ".." not in val_d.split("/"):
                            diag_rt["cmdline_capture_dir"] = val_d
                        else:
                            cmd_inv += 1
                            diag_rt["cmdline_capture_dir"] = "<redacted_invalid_value>"
                    elif (a == "--diag-capture-ttl-hours" and i + 1 < len(argv)) or a.startswith("--diag-capture-ttl-hours="):
                        val_t = argv[i + 1] if a == "--diag-capture-ttl-hours" else a.split("=", 1)[1]
                        if a == "--diag-capture-ttl-hours":
                            i += 1
                        if DIAG_UINT_RE.match(val_t.strip()):
                            diag_rt["cmdline_ttl_hours"] = val_t.strip()
                        else:
                            cmd_inv += 1
                            diag_rt["cmdline_ttl_hours"] = "<redacted_invalid_value>"
                    elif (a == "--diag-capture-max-mib" and i + 1 < len(argv)) or a.startswith("--diag-capture-max-mib="):
                        val_m = argv[i + 1] if a == "--diag-capture-max-mib" else a.split("=", 1)[1]
                        if a == "--diag-capture-max-mib":
                            i += 1
                        if DIAG_UINT_RE.match(val_m.strip()):
                            diag_rt["cmdline_max_mib"] = val_m.strip()
                        else:
                            cmd_inv += 1
                            diag_rt["cmdline_max_mib"] = "<redacted_invalid_value>"
                    i += 1
                diag_rt["cmdline_invalid_count"] = cmd_inv
            except OSError as exc:
                diag_rt["cmdline_error"] = str(exc)
            try:
                raw_env = open(f"/proc/{rpid}/environ", "rb").read()
                ed = {}
                unk_diag = 0
                inv_diag = 0
                for entry in raw_env.split(b"\x00"):
                    if b"=" not in entry:
                        continue
                    k_b, v_b = entry.split(b"=", 1)
                    k_s = k_b.decode("utf-8", errors="replace")
                    if k_s in KNOWN_ROUTER_DIAG_ENV_KEYS:
                        v_s = v_b.decode("utf-8", errors="replace")
                        if v_s == "":
                            continue
                        if k_s in ("ROUTER_DIAG_CAPTURE_DIR", "ROUTER_DIAG_EXPIRE_DIR"):
                            if DIAG_PATH_RE.match(v_s) and ".." not in v_s.split("/"):
                                ed[k_s] = v_s
                            else:
                                inv_diag += 1
                                ed[k_s] = "<redacted_invalid_value>"
                        elif k_s in ("ROUTER_DIAG_CAPTURE_TTL_HOURS", "ROUTER_DIAG_EXPIRE_TTL_HOURS", "ROUTER_DIAG_CAPTURE_MAX_MIB"):
                            if DIAG_UINT_RE.match(v_s.strip()):
                                ed[k_s] = v_s.strip()
                            else:
                                inv_diag += 1
                                ed[k_s] = "<redacted_invalid_value>"
                        elif k_s == "ROUTER_DIAG_EVENTS_ONLY":
                            v_norm = v_s.strip().lower()
                            if v_norm in ("0", "1", "true", "false", "yes", "no", "on", "off"):
                                ed[k_s] = v_norm
                            else:
                                inv_diag += 1
                                ed[k_s] = "<redacted_invalid_value>"
                    elif k_s.startswith("ROUTER_DIAG_"):
                        # Unknown ROUTER_DIAG_* key: count only, NEVER emit key name or value!
                        unk_diag += 1
                diag_rt["env_diag"] = ed
                diag_rt["env_diag_unknown_count"] = unk_diag
                diag_rt["env_diag_invalid_count"] = inv_diag
            except OSError as exc:
                diag_rt["env_diag_error"] = str(exc)
        ef_diag_keys = set(diag_rt["env_file_diag_keys"])
        other_mem_keys = set()
        unreadable_efs = []
        ef_candidates = list(raw_unit_env_files)
        for extra_p in (rinfo.get("host_credit_env_file"), rinfo.get("lane_key_env"), wenv_path):
            if extra_p and extra_p not in ef_candidates:
                ef_candidates.append(extra_p)
        for ef_path in ef_candidates:
            ef_lbl = ef_path if ef_path in expected_ef_set else "<redacted_unexpected_env_file>"
            try:
                est = os.lstat(ef_path)
                if not stat.S_ISREG(est.st_mode):
                    unreadable_efs.append(f"{ef_lbl}:not_regular_file")
                    continue
                # Secret-safe: pass empty allowed_keys so NO values are ever captured here, only key names/duplicates!
                parsed_meta = parse_env_filtered(open(ef_path, "r", encoding="utf-8").read(), ())
                parsed_k = parsed_meta["present_keys"]
                startup_mem["env_file_keys"][ef_lbl] = parsed_k
                if parsed_meta["duplicate_keys"]:
                    startup_mem["env_file_duplicate_keys"][ef_lbl] = parsed_meta["duplicate_keys"]
                if parsed_meta["malformed_lines"]:
                    startup_mem["env_file_malformed_lines"][ef_lbl] = parsed_meta["malformed_lines"]
                for k_name in parsed_k:
                    if k_name.startswith("ROUTER_DIAG_"):
                        ef_diag_keys.add(k_name)
                    if wenv_path and ef_path != wenv_path and k_name in ("ALLOWED_WORKER_URLS", "WORKERS_JSON"):
                        other_mem_keys.add(f"{ef_lbl}:{k_name}")
            except OSError as exc:
                err_s = str(exc) if ef_path in expected_ef_set else (exc.strerror or type(exc).__name__)
                unreadable_efs.append(f"{ef_lbl}:{err_s}")
        diag_rt["env_file_diag_keys"] = sorted(ef_diag_keys)
        startup_mem["unset_env_names"] = sorted(set(startup_mem["unset_env_names"]))
        startup_mem["inline_env_keys"] = sorted(set(startup_mem["inline_env_keys"]))
        startup_mem["inline_membership_keys"] = sorted(set(startup_mem["inline_membership_keys"]))
        startup_mem["other_env_file_membership_keys"] = sorted(other_mem_keys)
        startup_mem["unreadable_env_files"] = sorted(unreadable_efs)
        r_out["diag_runtime"] = diag_rt
        r_out["startup_membership"] = startup_mem
        if rinfo.get("diag_expire_expected_argv"):
            def parse_sd_unix_ts(raw_ts):
                if raw_ts is None:
                    return None
                s = str(raw_ts).strip()
                if not s or s.lower() in ("0", "@0", "n/a", "infinity"):
                    return None
                if s.startswith("@"):
                    s = s[1:].strip()
                try:
                    v = float(s)
                except ValueError:
                    return None
                return v if (math.isfinite(v) and v > 0.0) else None

            de_exp_argv = list(rinfo["diag_expire_expected_argv"])
            de_audit = {
                "timer": {
                    "fragment_path": None, "fragment_sha256": None, "fragment_error": None,
                    "dropin_paths": [], "need_daemon_reload": None, "unit_file_state": None,
                    "active_state": None, "sub_state": None, "triggers": None,
                    "next_elapse_monotonic": None, "next_elapse_realtime": None,
                    "active_enter_unix_s": None, "show_error": None,
                },
                "service": {
                    "fragment_path": None, "fragment_sha256": None, "fragment_error": None,
                    "dropin_paths": [], "need_daemon_reload": None, "active_state": None,
                    "sub_state": None, "result": None, "exec_main_status": None,
                    "last_start_unix_s": None, "last_exit_unix_s": None,
                    "exec_start_count": 0, "exec_path_matches_expected": False,
                    "exec_argv_matches_expected": False, "show_error": None,
                },
            }
            if sd_bin_r:
                for de_kind, de_unit, de_want_fp, de_props in (
                    (
                        "timer",
                        "ds-diag-expire.timer",
                        "/etc/systemd/system/ds-diag-expire.timer",
                        "FragmentPath,DropInPaths,NeedDaemonReload,UnitFileState,ActiveState,SubState,Triggers,NextElapseUSecMonotonic,NextElapseUSecRealtime,ActiveEnterTimestamp",
                    ),
                    (
                        "service",
                        "ds-diag-expire.service",
                        "/etc/systemd/system/ds-diag-expire.service",
                        "FragmentPath,DropInPaths,NeedDaemonReload,ActiveState,SubState,Result,ExecMainStatus,ExecMainStartTimestamp,ExecMainExitTimestamp,ExecStart",
                    ),
                ):
                    p_de = subprocess.run(
                        [sd_bin_r, "show", "--timestamp=unix", "-p", de_props, de_unit],
                        capture_output=True, text=True, timeout=10,
                    )
                    slot = de_audit[de_kind]
                    if p_de.returncode != 0:
                        slot["show_error"] = f"systemctl_show_rc_{p_de.returncode}"
                        continue
                    for dln in p_de.stdout.splitlines():
                        if dln.startswith("FragmentPath="):
                            dfp = dln.split("=", 1)[1].strip()
                            dfp_ok = (dfp == de_want_fp)
                            slot["fragment_path"] = dfp if dfp_ok else ("<redacted_unexpected_fragment_path>" if dfp else None)
                            if dfp:
                                try:
                                    dfst = os.lstat(dfp)
                                    if not stat.S_ISREG(dfst.st_mode):
                                        slot["fragment_error"] = "not_a_regular_file_or_symlink"
                                    else:
                                        with open(dfp, "rb") as _dfpf:
                                            slot["fragment_sha256"] = hashlib.sha256(_dfpf.read()).hexdigest()
                                except OSError as exc:
                                    slot["fragment_error"] = str(exc) if dfp_ok else (exc.strerror or type(exc).__name__)
                        elif dln.startswith("DropInPaths="):
                            ddp = dln.split("=", 1)[1].strip()
                            if ddp:
                                for dt in ddp.split():
                                    if dt:
                                        slot["dropin_paths"].append("<redacted_dropin_path>")
                        elif dln.startswith("NeedDaemonReload="):
                            slot["need_daemon_reload"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("UnitFileState=") and de_kind == "timer":
                            slot["unit_file_state"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("ActiveState="):
                            slot["active_state"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("SubState="):
                            slot["sub_state"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("Triggers=") and de_kind == "timer":
                            slot["triggers"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("NextElapseUSecMonotonic=") and de_kind == "timer":
                            slot["next_elapse_monotonic"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("NextElapseUSecRealtime=") and de_kind == "timer":
                            slot["next_elapse_realtime"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("ActiveEnterTimestamp=") and de_kind == "timer":
                            slot["active_enter_unix_s"] = parse_sd_unix_ts(dln.split("=", 1)[1])
                        elif dln.startswith("Result=") and de_kind == "service":
                            slot["result"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("ExecMainStatus=") and de_kind == "service":
                            slot["exec_main_status"] = dln.split("=", 1)[1].strip()
                        elif dln.startswith("ExecMainStartTimestamp=") and de_kind == "service":
                            slot["last_start_unix_s"] = parse_sd_unix_ts(dln.split("=", 1)[1])
                        elif dln.startswith("ExecMainExitTimestamp=") and de_kind == "service":
                            slot["last_exit_unix_s"] = parse_sd_unix_ts(dln.split("=", 1)[1])
                        elif dln.startswith("ExecStart=") and de_kind == "service":
                            slot["exec_start_count"] += 1
                            dex_raw = dln.split("=", 1)[1]
                            d_ep = dex_raw.split("path=", 1)[1].split(" ; ", 1)[0].strip() if "path=" in dex_raw else ""
                            d_av_txt = dex_raw.split("argv[]=", 1)[1].split(" ; ", 1)[0] if "argv[]=" in dex_raw else dex_raw
                            try:
                                d_av = shlex.split(d_av_txt)
                            except ValueError:
                                d_av = d_av_txt.split()
                            slot["exec_path_matches_expected"] = bool(de_exp_argv and d_ep == de_exp_argv[0])
                            slot["exec_argv_matches_expected"] = (d_av == de_exp_argv)
            else:
                de_audit["timer"]["show_error"] = "systemctl_unavailable"
                de_audit["service"]["show_error"] = "systemctl_unavailable"
            r_out["diag_expire_audit"] = de_audit
        if mode == "verify" and rinfo.get("smoke"):
            if not data_gate_ok:
                r_out["smoke"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "skipped_data_listener_ownership_failed"}
            elif not recheck_router_listener("data_bind", r_data_inodes):
                r_out["smoke"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "data_listener_ownership_changed_before_smoke"}
            else:
                rsm = rinfo["smoke"]
                ck_path = rsm.get("client_keys")
                if ck_path and ck_path == rinfo.get("client_keys") and isinstance(r_out.get("client_keys_check"), dict):
                    ck_info = r_out["client_keys_check"]
                elif ck_path:
                    ck_info = inspect_key_file(ck_path, "client_keys")
                else:
                    ck_info = None
                ck_tok = extract_validated_client_token(ck_path, ck_info, model=rsm.get("model")) if (ck_path and ck_info is not None) else None
                if ck_tok is None:
                    r_out["smoke"] = {"status": None, "ok": False, "error": "invalid_client_keys_file"}
                else:
                    r_out["smoke"] = auth_http_smoke(rinfo["data_url"], ck_tok, rsm["model"])
        if mode == "verify" and rinfo.get("rdp_smoke"):
            if not data_gate_ok:
                r_out["smoke_rdp"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "skipped_data_listener_ownership_failed"}
            elif not recheck_router_listener("data_bind", r_data_inodes):
                r_out["smoke_rdp"] = {"status": None, "ok": False, "worker_instance_id": None, "error": "data_listener_ownership_changed_before_smoke"}
            else:
                rrsm = rinfo["rdp_smoke"]
                ck_path = rrsm.get("client_keys")
                if ck_path and ck_path == rinfo.get("client_keys") and isinstance(r_out.get("client_keys_check"), dict):
                    ck_info = r_out["client_keys_check"]
                elif ck_path:
                    ck_info = inspect_key_file(ck_path, "client_keys")
                else:
                    ck_info = None
                ck_tok = (
                    extract_validated_client_token(ck_path, ck_info, model=rrsm.get("model"), rdp_lambda=rrsm.get("rdp_lambda"))
                    if (ck_path and ck_info is not None) else None
                )
                if ck_tok is None:
                    r_out["smoke_rdp"] = {"status": None, "ok": False, "error": "no_client_key_allows_rdp_override"}
                else:
                    r_out["smoke_rdp"] = auth_http_smoke(rinfo["data_url"], ck_tok, rrsm["model"], rdp_lambda=rrsm.get("rdp_lambda"))
        out["router"] = r_out

print(json.dumps(out))
""".replace(
    "__HOST_CREDIT_ALLOWED_KEYS__",
    repr(tuple(sorted(fc.HOST_CREDIT_ENV_KEYS))),
).replace(
    "__KNOWN_ROUTER_DIAG_ENV_KEYS__",
    repr(_KNOWN_ROUTER_DIAG_ENV_KEYS),
).replace(
    "__KNOWN_FLEET_ENV_KEYS__",
    repr(_KNOWN_FLEET_ENV_KEYS),
)


class SshRunner:
    """Read-only SSH runner using BatchMode=yes, `--` target barrier, shell-quoted remote cmd, and JSON-over-stdin."""

    @staticmethod
    def build_remote_cmd() -> str:
        """Build one compact POSIX/csh/zsh-safe remote command string well below Linux MAX_ARG_STRLEN (131072 bytes)."""
        probe_z = zlib.compress(_REMOTE_PROBE_PY.encode("utf-8"), level=9)
        probe_b64 = base64.b64encode(probe_z).decode("ascii")
        bootstrap = f"import base64,zlib;exec(zlib.decompress(base64.b64decode({probe_b64!r})))"
        return shlex.join(["python3", "-c", bootstrap])

    @classmethod
    def build_ssh_argv(cls, ssh_target: str, *, timeout: int = 30) -> list[str]:
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={min(timeout, 15)}",
            "--", ssh_target,
            cls.build_remote_cmd(),
        ]

    def probe(self, ssh_target: str, payload: dict[str, Any], *, timeout: int = 30) -> dict[str, Any]:
        proc = subprocess.run(
            self.build_ssh_argv(ssh_target, timeout=timeout),
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise FleetError(
                f"SSH probe failed on {ssh_target} (rc={proc.returncode}, stderr_sha16={_redacted_digest(proc.stderr.strip())})"
            )
        try:
            doc = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise FleetError(f"SSH probe returned non-JSON on {ssh_target} (detail_sha16={_redacted_digest(str(exc))})") from exc
        if not isinstance(doc, dict):
            raise FleetError(f"SSH probe returned unexpected payload on {ssh_target}")
        return doc


# ============================================================================
# Subcommand Implementations
# ============================================================================


def _select_rings(cfg: dict[str, Any], ring_id: str | None) -> list[dict[str, Any]]:
    if ring_id is None:
        return list(cfg["rings"])
    matched = [r for r in cfg["rings"] if r["id"] == ring_id]
    if not matched:
        raise FleetError(f"unknown ring {ring_id!r} (configured: {[r['id'] for r in cfg['rings']]})")
    return matched


def cmd_validate(cfg: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    ring_summaries: list[dict[str, Any]] = []
    for ring in cfg["rings"]:
        specs = build_launch_specs(cfg, ring, "validate-dry", registry)
        ring_summaries.append({
            "id": ring["id"],
            "topology": ring["topology"],
            "profile": ring["profile"],
            "ranks": len(specs),
            "endpoint": _format_http_url(ring["bind_host"], ring["port"]),
            "expected_math_prov_sig": specs[0]["expected_math_prov_sig"],
            "expected_reuse_exact": specs[0]["expected_reuse_exact"],
            "nvme_kv_dir": specs[0]["nvme_kv_dir"],
        })
    return {
        "ok": True,
        "fleet": cfg["fleet"]["name"],
        "service_user": cfg["fleet"]["service_user"],
        "host_credit_env": build_host_credit_env(cfg, registry),
        "router_enabled": bool((cfg.get("router") or {}).get("enabled")),
        "rings": ring_summaries,
    }


_KEYS_BUNDLE_MARKER = "ds41-fast-fleet-keys-v1"
_ALLOWED_KEY_FILENAMES = frozenset({
    "lane.api-key",
    "router-lane-key.env",
    "router-client-keys",
    "router-cp-keys",
})


def _fsync_file(path: pathlib.Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: pathlib.Path) -> None:
    """Fsync directory metadata, propagating real I/O failures while tolerating only FSes lacking dir fsync."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            return
        raise
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
    finally:
        os.close(fd)


def _fsync_fd_strict(fd: int) -> None:
    """Propagate all real I/O fsync errors; tolerate only filesystem-unsupported fsync errnos."""
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise


def _fsync_tree_bottom_up(root: pathlib.Path) -> None:
    """Explicit descriptor-pinned post-order directory fsync (deepest nested dirs first, then root).

    Uses O_DIRECTORY|O_NOFOLLOW + os.listdir(dfd) rather than os.walk so NO scandir/enumeration error is ever
    silently ignored and NO symlink entry is ever skipped. Propagates all real I/O errors BEFORE displacing
    or retiring any previous generation.
    """
    open_d = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)

    def _walk_fd(dfd: int, path_hint: pathlib.Path) -> None:
        names = sorted(os.listdir(dfd))
        for name in names:
            ent_st = os.lstat(name, dir_fd=dfd)
            if stat.S_ISLNK(ent_st.st_mode):
                raise FleetError(f"refusing symlink entry during staging fsync: {path_hint / name}")
            if stat.S_ISDIR(ent_st.st_mode):
                child_fd = os.open(name, open_d, dir_fd=dfd)
                try:
                    cst = os.fstat(child_fd)
                    if not stat.S_ISDIR(cst.st_mode) or (cst.st_dev, cst.st_ino) != (ent_st.st_dev, ent_st.st_ino):
                        raise FleetError(f"staging directory replaced during fsync traversal: {path_hint / name}")
                    _walk_fd(child_fd, path_hint / name)
                finally:
                    os.close(child_fd)
        _fsync_fd_strict(dfd)

    try:
        root_lst = os.lstat(root)
    except OSError:
        raise
    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        raise FleetError(f"refusing to fsync non-directory/symlink staging root: {root}")
    root_fd = os.open(root, open_d)
    try:
        rst = os.fstat(root_fd)
        if not stat.S_ISDIR(rst.st_mode) or (rst.st_dev, rst.st_ino) != (root_lst.st_dev, root_lst.st_ino):
            raise FleetError(f"staging root replaced before fsync traversal: {root}")
        _walk_fd(root_fd, root)
    finally:
        os.close(root_fd)


def _atomic_noreplace_rename_dir(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Atomically rename directory `src` to absent `dst` without overwriting ANY existing entry (file/symlink/empty dir).

    Uses renamex_np(RENAME_EXCL) on macOS and renameat2(RENAME_NOREPLACE) on Linux.
    Raises FileExistsError if `dst` already exists, and FleetError (fail-closed) when unsupported by OS/filesystem.
    """
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            raise FleetError(
                f"OS does not support atomic no-replace directory rename (renamex_np RENAME_EXCL) for {dst}; "
                "refusing unsafe overwriting publish"
            )
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        rc = fn(src_b, dst_b, 0x00000004)  # RENAME_EXCL
        if rc == 0:
            return
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), str(dst))
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            raise FleetError(
                f"filesystem does not support atomic no-replace directory rename (RENAME_EXCL) for {dst}; "
                "refusing unsafe overwriting publish"
            )
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        AT_FDCWD = -100
        RENAME_NOREPLACE = 1
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            rc = fn(AT_FDCWD, src_b, AT_FDCWD, dst_b, RENAME_NOREPLACE)
        else:
            arch = platform.machine().lower()
            sysno = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}.get(arch)
            if sysno is None:
                raise FleetError(
                    f"platform {arch!r} does not support atomic no-replace directory rename (renameat2 RENAME_NOREPLACE) for {dst}; "
                    "refusing unsafe overwriting publish"
                )
            sc = libc.syscall
            sc.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            sc.restype = ctypes.c_long
            rc = sc(sysno, AT_FDCWD, src_b, AT_FDCWD, dst_b, RENAME_NOREPLACE)
        if rc == 0:
            return
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), str(dst))
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            raise FleetError(
                f"filesystem does not support atomic no-replace directory rename (RENAME_NOREPLACE) for {dst}; "
                "refusing unsafe overwriting publish"
            )
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    raise FleetError(
        f"platform {sys.platform!r} does not support atomic no-replace directory rename for {dst}; "
        "refusing unsafe overwriting publish"
    )


def _atomic_exchange_dirs(src: pathlib.Path, dst: pathlib.Path) -> bool:
    """Atomically exchange two existing directories in-place (zero missing-directory window).

    Uses renamex_np(RENAME_SWAP) on macOS and renameat2(RENAME_EXCHANGE) on Linux.
    Returns True when atomic exchange succeeded, False when the OS/FS reports ENOSYS/ENOTSUP/EINVAL.
    """
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            return False
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        rc = fn(src_b, dst_b, 0x00000002)  # RENAME_SWAP
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            return False
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        AT_FDCWD = -100
        RENAME_EXCHANGE = 2
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            rc = fn(AT_FDCWD, src_b, AT_FDCWD, dst_b, RENAME_EXCHANGE)
        else:
            arch = platform.machine().lower()
            sysno = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}.get(arch)
            if sysno is None:
                return False
            sc = libc.syscall
            sc.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            sc.restype = ctypes.c_long
            rc = sc(sysno, AT_FDCWD, src_b, AT_FDCWD, dst_b, RENAME_EXCHANGE)
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            return False
        raise OSError(err, os.strerror(err), str(src), None, str(dst))
    return False


def _assert_safe_keys_target(out_dir: pathlib.Path, *, force: bool, expected_fleet: str) -> None:
    _assert_no_symlink_in_tree(out_dir)
    resolved = out_dir.resolve()
    cwd = pathlib.Path.cwd().resolve()
    home = pathlib.Path.home().resolve()
    if resolved == pathlib.Path("/").resolve() or resolved == home or resolved == cwd or resolved in cwd.parents:
        raise FleetError(f"refusing unsafe keys destination (root, home, cwd, or cwd ancestor): {out_dir}")
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FleetError(f"--out {out_dir} exists and is not a directory")
    if not any(out_dir.iterdir()):
        return
    if not force:
        raise FleetError(f"key directory already populated (pass --force to regenerate): {out_dir}")
    manifest_p = out_dir / "keys-manifest.json"
    if not manifest_p.is_file() or manifest_p.is_symlink():
        raise FleetError(
            f"refusing --force on non-keys directory {out_dir} (missing regular keys-manifest.json)"
        )
    try:
        mdoc = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FleetError(f"refusing --force on {out_dir}: unreadable keys-manifest.json ({exc})") from exc
    if not isinstance(mdoc, dict) or mdoc.get("schema_version") != 1:
        raise FleetError(f"refusing --force on {out_dir}: invalid keys-manifest.json schema_version")
    if mdoc.get("keys_bundle_marker") != _KEYS_BUNDLE_MARKER:
        raise FleetError(
            f"refusing --force on {out_dir}: keys-manifest.json missing keys_bundle_marker={_KEYS_BUNDLE_MARKER!r}"
        )
    if mdoc.get("fleet") != expected_fleet:
        raise FleetError(
            f"refusing --force on {out_dir}: keys-manifest.json belongs to fleet {mdoc.get('fleet')!r}, not {expected_fleet!r}"
        )
    mfiles = mdoc.get("files")
    if not isinstance(mfiles, dict) or not mfiles:
        raise FleetError(f"refusing --force on {out_dir}: keys-manifest.json missing non-empty 'files' inventory")
    for fn, finfo in mfiles.items():
        if not isinstance(fn, str) or fn not in _ALLOWED_KEY_FILENAMES:
            raise FleetError(
                f"refusing --force on {out_dir}: keys-manifest.json lists unsupported filename {fn!r}"
            )
        if not isinstance(finfo, dict) or not isinstance(finfo.get("sha256"), str) or not fc.HEX_64_RE.match(finfo["sha256"]):
            raise FleetError(
                f"refusing --force on {out_dir}: keys-manifest.json entry for {fn!r} missing valid sha256"
            )
    recorded = {"keys-manifest.json"} | set(mfiles.keys())
    for child in out_dir.iterdir():
        if child.is_symlink():
            raise FleetError(f"refusing existing symlink in keys directory: {child}")
        if not child.is_file() or child.name not in recorded:
            raise FleetError(
                f"refusing --force on {out_dir}: contains unrelated entry not in keys-manifest.json: {child.name!r}"
            )


def _is_complete_verified_keys_dir(
    target_dir: pathlib.Path,
    *,
    expected_fleet: str,
    expected_filenames: set[str] | frozenset[str],
) -> bool:
    """Return True ONLY when target_dir is a 0700 non-symlink dir with the EXACT configured 0600 digest-verified key set."""
    try:
        st_d = os.lstat(target_dir)
    except OSError:
        return False
    if not stat.S_ISDIR(st_d.st_mode) or stat.S_ISLNK(st_d.st_mode) or stat.S_IMODE(st_d.st_mode) != 0o700:
        return False
    try:
        dfd = os.open(target_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        st_fd = os.fstat(dfd)
        if (st_fd.st_dev, st_fd.st_ino) != (st_d.st_dev, st_d.st_ino) or stat.S_IMODE(st_fd.st_mode) != 0o700:
            return False
        mfd = os.open("keys-manifest.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
        try:
            mst = os.fstat(mfd)
            if not stat.S_ISREG(mst.st_mode) or stat.S_IMODE(mst.st_mode) != 0o600:
                return False
            with os.fdopen(os.dup(mfd), "rb") as mf:
                mdoc = json.loads(mf.read().decode("utf-8"))
        finally:
            os.close(mfd)
        if (
            not isinstance(mdoc, dict)
            or mdoc.get("schema_version") != 1
            or mdoc.get("keys_bundle_marker") != _KEYS_BUNDLE_MARKER
            or mdoc.get("fleet") != expected_fleet
        ):
            return False
        mfiles = mdoc.get("files")
        if not isinstance(mfiles, dict) or set(mfiles.keys()) != set(expected_filenames):
            return False
        recorded = {"keys-manifest.json"}
        for fn, finfo in mfiles.items():
            if not isinstance(fn, str) or fn not in _ALLOWED_KEY_FILENAMES:
                return False
            if not isinstance(finfo, dict) or not isinstance(finfo.get("sha256"), str) or not fc.HEX_64_RE.match(finfo["sha256"]):
                return False
            recorded.add(fn)
            ffd = os.open(fn, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
            try:
                fst = os.fstat(ffd)
                if not stat.S_ISREG(fst.st_mode) or stat.S_IMODE(fst.st_mode) != 0o600:
                    return False
                with os.fdopen(os.dup(ffd), "rb") as ff:
                    got_sha = hashlib.sha256(ff.read()).hexdigest()
                if got_sha != finfo["sha256"]:
                    return False
            finally:
                os.close(ffd)
        actual_entries = set(os.listdir(dfd))
        return actual_entries == recorded
    except Exception:
        return False
    finally:
        os.close(dfd)


def _unlink_verified_file_fd(dir_fd: int, filename: str, expected_sha256: str, label: str) -> None:
    """Open filename via dir_fd + O_NOFOLLOW, verify regular file & exact SHA-256 content, verify same inode, then unlink."""
    ffd = os.open(filename, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
    try:
        fst = os.fstat(ffd)
        if not stat.S_ISREG(fst.st_mode):
            raise FleetError(f"refusing retirement of non-regular entry {filename!r} in {label}")
        with os.fdopen(os.dup(ffd), "rb") as ff:
            got_sha = hashlib.sha256(ff.read()).hexdigest()
        if got_sha != expected_sha256:
            raise FleetError(
                f"refusing retirement of modified/replaced file {filename!r} in {label} "
                f"(sha256={got_sha[:16]} != manifest {expected_sha256[:16]})"
            )
        cur_st = os.lstat(filename, dir_fd=dir_fd)
        if not stat.S_ISREG(cur_st.st_mode) or (cur_st.st_dev, cur_st.st_ino) != (fst.st_dev, fst.st_ino):
            raise FleetError(f"refusing retirement of concurrently replaced file {filename!r} in {label}")
        os.unlink(filename, dir_fd=dir_fd)
    finally:
        os.close(ffd)


def _safe_retire_keys_dir(
    target_dir: pathlib.Path,
    *,
    expected_dev_ino: tuple[int, int] | None,
    expected_fleet: str,
    allow_empty: bool = False,
) -> None:
    """Descriptor-pinned, content-digest-verified, non-recursive key directory retirement (ZERO shutil.rmtree!).

    Verifies EVERY retiring key file's actual SHA-256 against keys-manifest.json before unlinking via dir_fd,
    then removes the directory via os.rmdir() so ANY unexpected or replaced file survives untouched!
    """
    parent_fd = os.open(target_dir.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        dfd = os.open(target_dir.name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        try:
            st_fd = os.fstat(dfd)
            if expected_dev_ino is not None and (st_fd.st_dev, st_fd.st_ino) != expected_dev_ino:
                raise FleetError(f"refusing retirement of substituted directory {target_dir} (inode mismatch)")
            entries = set(os.listdir(dfd))
            if not entries:
                if not allow_empty:
                    raise FleetError(f"refusing retirement of unexpectedly empty directory {target_dir}")
            else:
                mfd = os.open("keys-manifest.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
                try:
                    mst = os.fstat(mfd)
                    if not stat.S_ISREG(mst.st_mode):
                        raise FleetError(f"refusing retirement: non-regular keys-manifest.json in {target_dir}")
                    with os.fdopen(os.dup(mfd), "rb") as mf:
                        raw_m = mf.read()
                    m_sha = hashlib.sha256(raw_m).hexdigest()
                    mdoc = json.loads(raw_m.decode("utf-8"))
                finally:
                    os.close(mfd)
                if (
                    not isinstance(mdoc, dict)
                    or mdoc.get("schema_version") != 1
                    or mdoc.get("keys_bundle_marker") != _KEYS_BUNDLE_MARKER
                    or mdoc.get("fleet") != expected_fleet
                    or not isinstance(mdoc.get("files"), dict)
                    or not mdoc["files"]
                ):
                    raise FleetError(f"refusing retirement: invalid keys-manifest.json in {target_dir}")
                mfiles = mdoc["files"]
                for fn, finfo in mfiles.items():
                    if not isinstance(fn, str) or fn not in _ALLOWED_KEY_FILENAMES:
                        raise FleetError(f"refusing retirement: unsupported manifest entry {fn!r} in {target_dir}")
                    if not isinstance(finfo, dict) or not isinstance(finfo.get("sha256"), str) or not fc.HEX_64_RE.match(finfo["sha256"]):
                        raise FleetError(f"refusing retirement: invalid manifest digest for {fn!r} in {target_dir}")
                recorded = {"keys-manifest.json"} | set(mfiles.keys())
                extra = sorted(entries - recorded)
                if extra:
                    raise FleetError(
                        f"refusing retirement of {target_dir}: contains unexpected entry not in keys-manifest.json: {extra[0]!r}"
                    )
                missing_k = sorted(set(mfiles.keys()) - entries)
                if missing_k:
                    raise FleetError(
                        f"refusing retirement of {target_dir}: missing expected key file from keys-manifest.json: {missing_k[0]!r}"
                    )
                # All-or-nothing pre-verification pass before unlinking ANY file so modified files leave entire dir intact
                for fn in sorted(mfiles.keys()):
                    pfd = os.open(fn, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
                    try:
                        pst = os.fstat(pfd)
                        if not stat.S_ISREG(pst.st_mode):
                            raise FleetError(f"refusing retirement of non-regular entry {fn!r} in {target_dir}")
                        with os.fdopen(os.dup(pfd), "rb") as pf:
                            got_sha = hashlib.sha256(pf.read()).hexdigest()
                        if got_sha != mfiles[fn]["sha256"]:
                            raise FleetError(
                                f"refusing retirement of modified/replaced file {fn!r} in {target_dir} "
                                f"(sha256={got_sha[:16]} != manifest {mfiles[fn]['sha256'][:16]})"
                            )
                    finally:
                        os.close(pfd)
                for fn in sorted(mfiles.keys()):
                    _unlink_verified_file_fd(dfd, fn, mfiles[fn]["sha256"], str(target_dir))
                _unlink_verified_file_fd(dfd, "keys-manifest.json", m_sha, str(target_dir))
        finally:
            os.close(dfd)
        cur_ent = os.lstat(target_dir.name, dir_fd=parent_fd)
        if expected_dev_ino is not None and (cur_ent.st_dev, cur_ent.st_ino) != expected_dev_ino:
            raise FleetError(f"refusing rmdir of concurrently replaced directory {target_dir}")
        os.rmdir(target_dir.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _safe_cleanup_own_stage_dir(
    stage_dir: pathlib.Path,
    staged_dev_ino: tuple[int, int],
    created_files: dict[str, tuple[int, int]],
) -> None:
    """Non-recursive dir_fd-pinned cleanup removing ONLY exact (filename, dev, ino) files created by this invocation."""
    parent_fd = os.open(stage_dir.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        dfd = os.open(stage_dir.name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        try:
            st_fd = os.fstat(dfd)
            if (st_fd.st_dev, st_fd.st_ino) != staged_dev_ino:
                return
            for rel, want_id in sorted(created_files.items()):
                if "/" in rel:
                    continue
                try:
                    lst = os.lstat(rel, dir_fd=dfd)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(lst.st_mode) and (lst.st_dev, lst.st_ino) == want_id:
                    os.unlink(rel, dir_fd=dfd)
        finally:
            os.close(dfd)
        cur_ent = os.lstat(stage_dir.name, dir_fd=parent_fd)
        if (cur_ent.st_dev, cur_ent.st_ino) == staged_dev_ino:
            os.rmdir(stage_dir.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _safe_retire_bundle_dir(
    target_dir: pathlib.Path,
    *,
    expected_dev_ino: tuple[int, int] | None,
    allow_empty: bool = False,
) -> None:
    """Descriptor-pinned, SHA256SUMS content-verified, bottom-up non-recursive render bundle retirement (ZERO shutil.rmtree!)."""
    open_d = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parent_fd = os.open(target_dir.parent, open_d)
    try:
        root_fd = os.open(target_dir.name, open_d, dir_fd=parent_fd)
        try:
            st_root = os.fstat(root_fd)
            if expected_dev_ino is not None and (st_root.st_dev, st_root.st_ino) != expected_dev_ino:
                raise FleetError(f"refusing bundle retirement of substituted directory {target_dir} (inode mismatch)")
            top_entries = set(os.listdir(root_fd))
            if not top_entries:
                if not allow_empty:
                    raise FleetError(f"refusing bundle retirement of unexpectedly empty directory {target_dir}")
            else:
                sfd = os.open("SHA256SUMS", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd)
                try:
                    sst = os.fstat(sfd)
                    if not stat.S_ISREG(sst.st_mode):
                        raise FleetError(f"refusing bundle retirement: non-regular SHA256SUMS in {target_dir}")
                    with os.fdopen(os.dup(sfd), "rb") as sf:
                        raw_sums = sf.read()
                    sums_sha = hashlib.sha256(raw_sums).hexdigest()
                finally:
                    os.close(sfd)
                mfd = os.open("manifest.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd)
                try:
                    mst = os.fstat(mfd)
                    if not stat.S_ISREG(mst.st_mode):
                        raise FleetError(f"refusing bundle retirement: non-regular manifest.json in {target_dir}")
                    with os.fdopen(os.dup(mfd), "rb") as mf:
                        mdoc = json.loads(mf.read().decode("utf-8"))
                finally:
                    os.close(mfd)
                if not isinstance(mdoc, dict) or mdoc.get("fleet_bundle_marker") != FLEET_BUNDLE_MARKER:
                    raise FleetError(f"refusing bundle retirement: invalid fleet_bundle_marker in {target_dir}")
                expected_files: dict[str, str] = {}
                for line in raw_sums.decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    if "  " not in line:
                        raise FleetError(f"refusing bundle retirement: malformed SHA256SUMS line in {target_dir}")
                    dig, rel = line.split("  ", 1)
                    if not fc.HEX_64_RE.match(dig) or rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts:
                        raise FleetError(f"refusing bundle retirement: invalid SHA256SUMS entry {rel!r} in {target_dir}")
                    expected_files[rel] = dig
                if "manifest.json" not in expected_files:
                    raise FleetError(f"refusing bundle retirement: manifest.json missing from SHA256SUMS in {target_dir}")

                # Pre-compute allowed relative directories and run a dir_fd-pinned recursive pre-walk verifying ZERO
                # symlinks, ZERO unexpected entries, and exact SHA-256 of EVERY file BEFORE unlinking anything!
                allowed_dirs: set[tuple[str, ...]] = set()
                for rel in expected_files:
                    parts = pathlib.PurePosixPath(rel).parts
                    for depth in range(1, len(parts)):
                        allowed_dirs.add(parts[:depth])

                visited_files: set[str] = set()

                def _preverify_bundle_tree(cur_fd: int, prefix: tuple[str, ...]) -> None:
                    for name in sorted(os.listdir(cur_fd)):
                        ent_parts = prefix + (name,)
                        rel_str = "/".join(ent_parts)
                        lst = os.lstat(name, dir_fd=cur_fd)
                        if stat.S_ISLNK(lst.st_mode):
                            raise FleetError(f"refusing bundle retirement: unexpected symlink {rel_str!r} in {target_dir}")
                        if stat.S_ISDIR(lst.st_mode):
                            if ent_parts not in allowed_dirs:
                                raise FleetError(
                                    f"refusing bundle retirement: unexpected directory {rel_str!r} in {target_dir}"
                                )
                            sub_fd = os.open(name, open_d, dir_fd=cur_fd)
                            try:
                                _preverify_bundle_tree(sub_fd, ent_parts)
                            finally:
                                os.close(sub_fd)
                        elif stat.S_ISREG(lst.st_mode):
                            if rel_str == "SHA256SUMS":
                                want_sha = sums_sha
                            elif rel_str in expected_files:
                                want_sha = expected_files[rel_str]
                            else:
                                raise FleetError(
                                    f"refusing bundle retirement: unexpected entry not in SHA256SUMS: {rel_str!r} in {target_dir}"
                                )
                            pfd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=cur_fd)
                            try:
                                pst = os.fstat(pfd)
                                if not stat.S_ISREG(pst.st_mode):
                                    raise FleetError(f"refusing bundle retirement of non-regular entry {rel_str!r} in {target_dir}")
                                with os.fdopen(os.dup(pfd), "rb") as pf:
                                    got_sha = hashlib.sha256(pf.read()).hexdigest()
                                if got_sha != want_sha:
                                    raise FleetError(
                                        f"refusing bundle retirement of modified/replaced file {rel_str!r} in {target_dir} "
                                        f"(sha256={got_sha[:16]} != manifest {want_sha[:16]})"
                                    )
                            finally:
                                os.close(pfd)
                            visited_files.add(rel_str)
                        else:
                            raise FleetError(f"refusing bundle retirement of special entry {rel_str!r} in {target_dir}")

                _preverify_bundle_tree(root_fd, ())
                missing_b = sorted((set(expected_files.keys()) | {"SHA256SUMS"}) - visited_files)
                if missing_b:
                    raise FleetError(
                        f"refusing bundle retirement: missing SHA256SUMS entry {missing_b[0]!r} in {target_dir}"
                    )

                # Open each file's parent dir chain via O_DIRECTORY|O_NOFOLLOW, re-verify SHA-256 + inode, then unlink!
                dirs_to_rmdir: set[tuple[str, ...]] = set()
                for rel in sorted(expected_files):
                    parts = pathlib.PurePosixPath(rel).parts
                    cur_fd = os.dup(root_fd)
                    try:
                        for depth, dpart in enumerate(parts[:-1], 1):
                            dirs_to_rmdir.add(parts[:depth])
                            nxt_fd = os.open(dpart, open_d, dir_fd=cur_fd)
                            os.close(cur_fd)
                            cur_fd = nxt_fd
                        _unlink_verified_file_fd(cur_fd, parts[-1], expected_files[rel], f"{target_dir}/{rel}")
                    finally:
                        os.close(cur_fd)
                _unlink_verified_file_fd(root_fd, "SHA256SUMS", sums_sha, str(target_dir))
                # Remove verified subdirectories strictly bottom-up via os.rmdir (preserves ANY unexpected file!)
                for dparts in sorted(dirs_to_rmdir, key=lambda t: (-len(t), t)):
                    cur_fd = os.dup(root_fd)
                    try:
                        for dpart in dparts[:-1]:
                            nxt_fd = os.open(dpart, open_d, dir_fd=cur_fd)
                            os.close(cur_fd)
                            cur_fd = nxt_fd
                        os.rmdir(dparts[-1], dir_fd=cur_fd)
                    finally:
                        os.close(cur_fd)
        finally:
            os.close(root_fd)
        cur_ent = os.lstat(target_dir.name, dir_fd=parent_fd)
        if expected_dev_ino is not None and (cur_ent.st_dev, cur_ent.st_ino) != expected_dev_ino:
            raise FleetError(f"refusing rmdir of concurrently replaced bundle directory {target_dir}")
        os.rmdir(target_dir.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _safe_cleanup_own_render_stage_dir(
    stage_dir: pathlib.Path,
    staged_dev_ino: tuple[int, int],
    created_files: dict[str, tuple[int, int]],
) -> None:
    """Non-recursive dir_fd-pinned cleanup for our own incomplete render staging directory (ZERO shutil.rmtree!)."""
    open_d = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parent_fd = os.open(stage_dir.parent, open_d)
    try:
        root_fd = os.open(stage_dir.name, open_d, dir_fd=parent_fd)
        try:
            st_root = os.fstat(root_fd)
            if (st_root.st_dev, st_root.st_ino) != staged_dev_ino:
                return
            dirs_to_rmdir: set[tuple[str, ...]] = set()
            for rel, want_id in sorted(created_files.items()):
                parts = pathlib.PurePosixPath(rel).parts
                cur_fd = os.dup(root_fd)
                try:
                    for depth, dpart in enumerate(parts[:-1], 1):
                        dirs_to_rmdir.add(parts[:depth])
                        nxt_fd = os.open(dpart, open_d, dir_fd=cur_fd)
                        os.close(cur_fd)
                        cur_fd = nxt_fd
                    try:
                        lst = os.lstat(parts[-1], dir_fd=cur_fd)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(lst.st_mode) and (lst.st_dev, lst.st_ino) == want_id:
                        os.unlink(parts[-1], dir_fd=cur_fd)
                except OSError:
                    pass
                finally:
                    os.close(cur_fd)
            for dparts in sorted(dirs_to_rmdir, key=lambda t: (-len(t), t)):
                cur_fd = os.dup(root_fd)
                try:
                    for dpart in dparts[:-1]:
                        nxt_fd = os.open(dpart, open_d, dir_fd=cur_fd)
                        os.close(cur_fd)
                        cur_fd = nxt_fd
                    os.rmdir(dparts[-1], dir_fd=cur_fd)
                except OSError:
                    pass
                finally:
                    os.close(cur_fd)
        finally:
            os.close(root_fd)
        cur_ent = os.lstat(stage_dir.name, dir_fd=parent_fd)
        if (cur_ent.st_dev, cur_ent.st_ino) == staged_dev_ino:
            os.rmdir(stage_dir.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _verify_staged_keys_dir(
    stage_dir: pathlib.Path,
    expected_files: dict[str, str],
    expected_manifest: dict[str, Any],
    *,
    expected_dev_ino: tuple[int, int] | None = None,
) -> None:
    """Descriptor-pinned exact-inventory + 0700/0600 + SHA-256 verification of staged/published keys dir."""
    open_d = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    dfd = os.open(stage_dir, open_d)
    try:
        st_dir = os.fstat(dfd)
        if not stat.S_ISDIR(st_dir.st_mode) or stat.S_IMODE(st_dir.st_mode) != 0o700:
            raise FleetError(f"staged keys directory mode {oct(stat.S_IMODE(st_dir.st_mode))} != 0o700")
        if expected_dev_ino is not None and (st_dir.st_dev, st_dir.st_ino) != expected_dev_ino:
            raise FleetError(f"keys directory identity mismatch during verification: {stage_dir}")
        actual_entries = set(os.listdir(dfd))
        want_entries = set(expected_files.keys()) | {"keys-manifest.json"}
        extra = sorted(actual_entries - want_entries)
        missing = sorted(want_entries - actual_entries)
        if extra or missing:
            raise FleetError(
                f"keys directory inventory mismatch in {stage_dir}: missing={missing}, extra={extra}"
            )
        for rel in sorted(expected_files):
            ffd = os.open(rel, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
            try:
                pst = os.fstat(ffd)
                if not stat.S_ISREG(pst.st_mode) or stat.S_IMODE(pst.st_mode) != 0o600:
                    raise FleetError(f"staged key file {rel!r} failed regular/0600 audit")
                with os.fdopen(os.dup(ffd), "rb") as pf:
                    got_sha = hashlib.sha256(pf.read()).hexdigest()
                want_sha = expected_manifest["files"][rel]["sha256"]
                if got_sha != want_sha:
                    raise FleetError(f"staged key file {rel!r} SHA-256 mismatch")
                try:
                    os.fsync(ffd)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                        raise
            finally:
                os.close(ffd)
        mfd = os.open("keys-manifest.json", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
        try:
            mst = os.fstat(mfd)
            if not stat.S_ISREG(mst.st_mode) or stat.S_IMODE(mst.st_mode) != 0o600:
                raise FleetError("staged keys-manifest.json failed regular/0600 audit")
            with os.fdopen(os.dup(mfd), "rb") as mf:
                parsed_m = json.loads(mf.read().decode("utf-8"))
            if parsed_m != expected_manifest:
                raise FleetError("staged keys-manifest.json content mismatch")
            _fsync_fd_strict(mfd)
        finally:
            os.close(mfd)
        # Fsync the pinned directory descriptor directly BEFORE closing it (zero pathname reopen race!)
        _fsync_fd_strict(dfd)
    finally:
        os.close(dfd)


def _verify_rendered_bundle_exact(
    target_dir: pathlib.Path,
    expected_dev_ino: tuple[int, int],
    expected_digests: dict[str, str],
    expected_sums_bytes: bytes,
) -> None:
    """Descriptor-pinned exact-inventory + exact SHA256SUMS bytes + exact digest verification of a rendered bundle."""
    open_d = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    root_fd = os.open(target_dir, open_d)
    try:
        st_root = os.fstat(root_fd)
        if not stat.S_ISDIR(st_root.st_mode) or (st_root.st_dev, st_root.st_ino) != expected_dev_ino:
            raise FleetError(f"published bundle directory identity mismatch during exact verification: {target_dir}")
        allowed_dirs: set[tuple[str, ...]] = set()
        for rel in expected_digests:
            parts = pathlib.PurePosixPath(rel).parts
            for depth in range(1, len(parts)):
                allowed_dirs.add(parts[:depth])
        visited_files: set[str] = set()

        def _walk_exact(cur_fd: int, prefix: tuple[str, ...]) -> None:
            for name in sorted(os.listdir(cur_fd)):
                ent_parts = prefix + (name,)
                rel_str = "/".join(ent_parts)
                lst = os.lstat(name, dir_fd=cur_fd)
                if stat.S_ISLNK(lst.st_mode):
                    raise FleetError(f"published bundle contains unexpected symlink {rel_str!r} in {target_dir}")
                if stat.S_ISDIR(lst.st_mode):
                    if ent_parts not in allowed_dirs:
                        raise FleetError(f"published bundle contains unexpected directory {rel_str!r} in {target_dir}")
                    sub_fd = os.open(name, open_d, dir_fd=cur_fd)
                    try:
                        _walk_exact(sub_fd, ent_parts)
                    finally:
                        os.close(sub_fd)
                elif stat.S_ISREG(lst.st_mode):
                    ffd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=cur_fd)
                    try:
                        fst = os.fstat(ffd)
                        if not stat.S_ISREG(fst.st_mode):
                            raise FleetError(f"published bundle non-regular entry {rel_str!r} in {target_dir}")
                        with os.fdopen(os.dup(ffd), "rb") as ff:
                            raw = ff.read()
                    finally:
                        os.close(ffd)
                    if rel_str == "SHA256SUMS":
                        if raw != expected_sums_bytes:
                            raise FleetError(f"published bundle SHA256SUMS bytes mismatch in {target_dir}")
                    elif rel_str in expected_digests:
                        got_sha = hashlib.sha256(raw).hexdigest()
                        if got_sha != expected_digests[rel_str]:
                            raise FleetError(
                                f"published bundle digest mismatch for {rel_str!r} in {target_dir} "
                                f"(got={got_sha[:16]} != expected={expected_digests[rel_str][:16]})"
                            )
                    else:
                        raise FleetError(f"published bundle contains unexpected file {rel_str!r} in {target_dir}")
                    visited_files.add(rel_str)
                else:
                    raise FleetError(f"published bundle contains special entry {rel_str!r} in {target_dir}")

        _walk_exact(root_fd, ())
        want_all = set(expected_digests.keys()) | {"SHA256SUMS"}
        missing = sorted(want_all - visited_files)
        if missing:
            raise FleetError(f"published bundle missing expected generated file {missing[0]!r} in {target_dir}")
    finally:
        os.close(root_fd)


def cmd_init_keys(cfg: dict[str, Any], out_dir: pathlib.Path, *, force: bool = False) -> dict[str, Any]:
    _assert_no_symlink_in_tree(out_dir)
    fleet_name = str(cfg["fleet"]["name"])

    lane_secret = secrets.token_urlsafe(32)
    lane_secret_sha16 = hashlib.sha256(lane_secret.encode("utf-8")).hexdigest()[:16]
    files_to_write: dict[str, str] = {"lane.api-key": lane_secret + "\n"}
    mappings: list[dict[str, Any]] = []

    for ring in cfg["rings"]:
        r0 = next(n for n in ring["nodes"] if int(n["rank"]) == 0)
        mappings.append({
            "local_relpath": "lane.api-key",
            "target_ssh": r0["ssh"],
            "target_path": ring["api_key_file"],
            "mode": "0600",
            "role": f"ring:{ring['id']}:api_key_file",
        })

    router = cfg.get("router") or {}
    if router.get("enabled"):
        files_to_write["router-lane-key.env"] = f"LANE_API_KEY={lane_secret}\n"
        all_tiers = sorted({
            0.0,
            *(t for r in cfg["rings"] if (r.get("rdp") or {}).get("enabled") for t in r["rdp"]["verified_tiers"]),
        })
        client_rec = {
            "id": "client-default",
            "consumer": "default",
            "key": secrets.token_urlsafe(32),
            "allowed_models": "*",
            "allowed_lambdas": all_tiers,
        }
        cp_rec = {
            "id": "admin-default",
            "name": "fleet-operator",
            "role": "admin",
            "key": secrets.token_urlsafe(32),
        }
        files_to_write["router-client-keys"] = json.dumps(client_rec, sort_keys=True) + "\n"
        files_to_write["router-cp-keys"] = json.dumps(cp_rec, sort_keys=True) + "\n"
        for rel, fld in (
            ("router-lane-key.env", "lane_key_env"),
            ("router-client-keys", "client_keys"),
            ("router-cp-keys", "cp_keys"),
        ):
            mappings.append({
                "local_relpath": rel,
                "target_ssh": router["ssh"],
                "target_path": router[fld],
                "mode": "0600",
                "role": f"router:{fld}",
            })

    expected_key_filenames = set(files_to_write.keys())

    # Pre-validate destination safety before creating parent dir or lock file (defer non-empty checks when a
    # deterministic recovery backup prev_dir is present so flock-serialized recovery classifies ambiguous states cleanly)
    prev_dir = out_dir.parent / f".{out_dir.name}.ds41-keys-prev"
    if not os.path.lexists(prev_dir):
        _assert_safe_keys_target(out_dir, force=force, expected_fleet=fleet_name)

    # Serialize per destination via flock, recover any interrupted fallback swap deterministically,
    # stage & fsync full 0600 key set in private 0700 temp dir, and publish via atomic kernel exchange
    # (RENAME_SWAP / RENAME_EXCHANGE — zero missing-directory window!) with crash-recoverable fallback.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir.parent / f".ds41-init-keys-{out_dir.name}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        # Deterministic crash recovery if a prior fallback swap was SIGKILL'd between displacement and publish:
        if not os.path.lexists(out_dir) and os.path.lexists(prev_dir):
            if prev_dir.is_symlink() or not prev_dir.is_dir():
                raise FleetError(f"corrupted recovery backup at {prev_dir}; manual inspection required")
            prev_is_empty = False
            p_dfd = os.open(prev_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            try:
                prev_is_empty = len(os.listdir(p_dfd)) == 0
            finally:
                os.close(p_dfd)
            if prev_is_empty:
                # Originally-empty destination was displaced right before crash -> restore empty out_dir cleanly!
                os.rename(prev_dir, out_dir)
                _fsync_dir(out_dir.parent)
            else:
                if not _is_complete_verified_keys_dir(prev_dir, expected_fleet=fleet_name, expected_filenames=expected_key_filenames):
                    raise FleetError(f"incomplete recovery backup at {prev_dir}; refusing automatic recovery")
                os.rename(prev_dir, out_dir)
                _fsync_dir(out_dir.parent)
        elif os.path.lexists(out_dir) and os.path.lexists(prev_dir):
            if prev_dir.is_symlink() or not prev_dir.is_dir():
                raise FleetError(f"corrupted recovery backup at {prev_dir}; manual inspection required")
            if _is_complete_verified_keys_dir(out_dir, expected_fleet=fleet_name, expected_filenames=expected_key_filenames):
                # Destination already holds the EXACT complete digest-verified generation -> safely retire backup
                # (including an originally-empty displaced directory)!
                prev_st = os.lstat(prev_dir)
                _safe_retire_keys_dir(
                    prev_dir,
                    expected_dev_ino=(prev_st.st_dev, prev_st.st_ino),
                    expected_fleet=fleet_name,
                    allow_empty=True,
                )
                _fsync_dir(out_dir.parent)
            elif not out_dir.is_symlink() and out_dir.is_dir() and not any(out_dir.iterdir()):
                # Destination is empty: if prev_dir is also empty, retire empty prev_dir; otherwise restore valid backup!
                prev_is_empty = False
                p_dfd = os.open(prev_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
                try:
                    prev_is_empty = len(os.listdir(p_dfd)) == 0
                finally:
                    os.close(p_dfd)
                if prev_is_empty:
                    prev_st = os.lstat(prev_dir)
                    _safe_retire_keys_dir(
                        prev_dir,
                        expected_dev_ino=(prev_st.st_dev, prev_st.st_ino),
                        expected_fleet=fleet_name,
                        allow_empty=True,
                    )
                    _fsync_dir(out_dir.parent)
                else:
                    if not _is_complete_verified_keys_dir(prev_dir, expected_fleet=fleet_name, expected_filenames=expected_key_filenames):
                        raise FleetError(f"incomplete recovery backup at {prev_dir}; refusing overwrite of empty {out_dir}")
                    os.rmdir(out_dir)
                    os.rename(prev_dir, out_dir)
                    _fsync_dir(out_dir.parent)
            else:
                raise FleetError(
                    f"ambiguous recovery state: {out_dir} is incomplete while backup {prev_dir} exists; preserving both"
                )

        _assert_safe_keys_target(out_dir, force=force, expected_fleet=fleet_name)
        orig_stat = os.lstat(out_dir) if os.path.lexists(out_dir) else None
        orig_was_empty = bool(orig_stat is not None and out_dir.is_dir() and not any(out_dir.iterdir()))

        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=".ds41-keys-", dir=str(out_dir.parent)))
        os.chmod(tmp_dir, 0o700)
        staged_stat = os.lstat(tmp_dir)
        created_stage_files: dict[str, tuple[int, int]] = {}
        cleanup_tmp = True
        try:
            digests: dict[str, str] = {}
            for rel, content in sorted(files_to_write.items()):
                dest_p = tmp_dir / rel
                digests[rel], created_stage_files[rel] = _write_file_secure_with_id(dest_p, content, mode=0o600, force=True)

            for m in mappings:
                m["file_sha256_16"] = digests[m["local_relpath"]][:16]

            manifest = {
                "schema_version": 1,
                "keys_bundle_marker": _KEYS_BUNDLE_MARKER,
                "fleet": fleet_name,
                "lane_secret_sha256_16": lane_secret_sha16,
                "files": {
                    rel: {"sha256": digests[rel], "sha256_16": digests[rel][:16], "mode": "0600"}
                    for rel in sorted(digests)
                },
                "install_map": mappings,
            }
            man_p = tmp_dir / "keys-manifest.json"
            _, created_stage_files["keys-manifest.json"] = _write_file_secure_with_id(
                man_p,
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                mode=0o600,
                force=True,
            )
            _verify_staged_keys_dir(tmp_dir, files_to_write, manifest, expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino))
            pre_exch_st = os.lstat(tmp_dir)
            if (pre_exch_st.st_dev, pre_exch_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                raise FleetError(f"staging directory was replaced before publication: {tmp_dir}")

            if orig_stat is None:
                if os.path.lexists(out_dir):
                    raise FleetError(f"concurrent creation detected at {out_dir}; refusing overwrite")
                try:
                    os.mkdir(out_dir, 0o700)
                except FileExistsError as exc:
                    raise FleetError(f"concurrent creation detected at {out_dir}; refusing overwrite") from exc
                created_st = os.lstat(out_dir)
                try:
                    cur_st = os.lstat(out_dir)
                    if (cur_st.st_dev, cur_st.st_ino) != (created_st.st_dev, created_st.st_ino) or any(out_dir.iterdir()):
                        raise FleetError(f"concurrent modification detected at {out_dir}; refusing overwrite")
                    os.rename(tmp_dir, out_dir)
                    cleanup_tmp = False
                    pub_st = os.lstat(out_dir)
                    if (pub_st.st_dev, pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(f"published keys directory identity mismatch at {out_dir}")
                    _fsync_dir(out_dir.parent)
                    _verify_staged_keys_dir(
                        out_dir,
                        files_to_write,
                        manifest,
                        expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino),
                    )
                    post_verify_pub = os.lstat(out_dir)
                    if (post_verify_pub.st_dev, post_verify_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(f"published keys directory was replaced after verification at {out_dir}")
                except Exception:
                    if cleanup_tmp:
                        try:
                            rem_st = os.lstat(out_dir)
                            if (rem_st.st_dev, rem_st.st_ino) == (created_st.st_dev, created_st.st_ino):
                                os.rmdir(out_dir)
                        except OSError:
                            pass
                    raise
            else:
                if not os.path.lexists(out_dir):
                    raise FleetError(f"keys target disappeared during staging: {out_dir}")
                cur_st = os.lstat(out_dir)
                if (cur_st.st_dev, cur_st.st_ino) != (orig_stat.st_dev, orig_stat.st_ino):
                    raise FleetError(f"keys target identity changed concurrently during staging: {out_dir}")
                _assert_safe_keys_target(out_dir, force=force, expected_fleet=fleet_name)
                if _atomic_exchange_dirs(tmp_dir, out_dir):
                    cleanup_tmp = False
                    pub_st = os.lstat(out_dir)
                    disp_st = os.lstat(tmp_dir)
                    if (pub_st.st_dev, pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"staging directory was replaced concurrently before atomic exchange "
                            f"(preserving both {out_dir} and displaced previous generation at {tmp_dir})"
                        )
                    if (disp_st.st_dev, disp_st.st_ino) != (orig_stat.st_dev, orig_stat.st_ino):
                        restored = False
                        try:
                            if _atomic_exchange_dirs(tmp_dir, out_dir):
                                _fsync_dir(out_dir.parent)
                                back_st = os.lstat(tmp_dir)
                                if (back_st.st_dev, back_st.st_ino) == (staged_stat.st_dev, staged_stat.st_ino):
                                    cleanup_tmp = True
                                    restored = True
                        except OSError:
                            restored = False
                        if restored:
                            raise FleetError(
                                f"keys target was replaced concurrently before atomic exchange; restored original {out_dir}"
                            )
                        raise FleetError(
                            f"keys target was replaced concurrently before atomic exchange (preserving displaced directory at {tmp_dir})"
                        )
                    _verify_staged_keys_dir(out_dir, files_to_write, manifest, expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino))
                    try:
                        _assert_safe_keys_target(tmp_dir, force=force, expected_fleet=fleet_name)
                    except Exception:
                        if _atomic_exchange_dirs(tmp_dir, out_dir):
                            _fsync_dir(out_dir.parent)
                            back_st = os.lstat(tmp_dir)
                            if (back_st.st_dev, back_st.st_ino) == (staged_stat.st_dev, staged_stat.st_ino):
                                cleanup_tmp = True
                        raise
                    _fsync_dir(out_dir.parent)
                    # Re-verify published out_dir identity & EXACT directory inventory IMMEDIATELY before destructive retirement!
                    post_fsync_pub = os.lstat(out_dir)
                    if (post_fsync_pub.st_dev, post_fsync_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"published keys directory was replaced before retiring previous generation "
                            f"(preserving displaced previous generation at {tmp_dir})"
                        )
                    _verify_staged_keys_dir(out_dir, files_to_write, manifest, expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino))
                    post_verify_pub = os.lstat(out_dir)
                    if (post_verify_pub.st_dev, post_verify_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"published keys directory was replaced before retiring previous generation "
                            f"(preserving displaced previous generation at {tmp_dir})"
                        )
                    _safe_retire_keys_dir(
                        tmp_dir,
                        expected_dev_ino=(orig_stat.st_dev, orig_stat.st_ino),
                        expected_fleet=fleet_name,
                        allow_empty=orig_was_empty,
                    )
                    _fsync_dir(out_dir.parent)
                else:
                    os.rename(out_dir, prev_dir)
                    _fsync_dir(out_dir.parent)
                    try:
                        bak_st = os.lstat(prev_dir)
                        if (bak_st.st_dev, bak_st.st_ino) != (orig_stat.st_dev, orig_stat.st_ino):
                            raise FleetError(
                                f"keys target was replaced concurrently before displacement (preserving {prev_dir})"
                            )
                        _assert_safe_keys_target(prev_dir, force=force, expected_fleet=fleet_name)
                        os.rename(tmp_dir, out_dir)
                        cleanup_tmp = False
                        pub_st = os.lstat(out_dir)
                        if (pub_st.st_dev, pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                            raise FleetError(
                                f"published keys directory identity mismatch at {out_dir} (preserving backup {prev_dir})"
                            )
                        _verify_staged_keys_dir(out_dir, files_to_write, manifest, expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino))
                        _fsync_dir(out_dir.parent)
                    except Exception:
                        if prev_dir.exists() and not os.path.lexists(out_dir):
                            os.rename(prev_dir, out_dir)
                            _fsync_dir(out_dir.parent)
                        raise
                    post_fsync_pub = os.lstat(out_dir)
                    if (post_fsync_pub.st_dev, post_fsync_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"published keys directory was replaced before retiring previous generation "
                            f"(preserving backup at {prev_dir})"
                        )
                    _verify_staged_keys_dir(out_dir, files_to_write, manifest, expected_dev_ino=(staged_stat.st_dev, staged_stat.st_ino))
                    post_verify_pub = os.lstat(out_dir)
                    if (post_verify_pub.st_dev, post_verify_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"published keys directory was replaced before retiring previous generation "
                            f"(preserving backup at {prev_dir})"
                        )
                    _safe_retire_keys_dir(
                        prev_dir,
                        expected_dev_ino=(orig_stat.st_dev, orig_stat.st_ino),
                        expected_fleet=fleet_name,
                        allow_empty=orig_was_empty,
                    )
                    _fsync_dir(out_dir.parent)
        finally:
            if cleanup_tmp and tmp_dir.exists():
                try:
                    _safe_cleanup_own_stage_dir(tmp_dir, (staged_stat.st_dev, staged_stat.st_ino), created_stage_files)
                except Exception:
                    pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)

    return {"ok": True, "out_dir": str(out_dir), **manifest}


def _assert_safe_render_target(out_dir: pathlib.Path, *, force: bool) -> None:
    _assert_no_symlink_in_tree(out_dir)
    resolved = out_dir.resolve()
    cwd = pathlib.Path.cwd().resolve()
    home = pathlib.Path.home().resolve()
    if resolved == pathlib.Path("/").resolve() or resolved == home or resolved == cwd or resolved in cwd.parents:
        raise FleetError(f"refusing unsafe render destination (root, home, cwd, or cwd ancestor): {out_dir}")
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise FleetError(f"--out {out_dir} exists and is not a directory")
    if not any(out_dir.iterdir()):
        return
    if not force:
        raise FleetError(f"--out {out_dir} is non-empty (pass --force to overwrite an existing fleet bundle)")
    # With --force, require an identifiable existing fleet bundle containing zero unrelated files
    manifest_p = out_dir / "manifest.json"
    sums_p = out_dir / "SHA256SUMS"
    if not (manifest_p.is_file() and sums_p.is_file()):
        raise FleetError(
            f"refusing --force on non-bundle directory {out_dir} (missing manifest.json or SHA256SUMS)"
        )
    try:
        mdoc = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FleetError(f"refusing --force on {out_dir}: unreadable manifest.json ({exc})") from exc
    if not isinstance(mdoc, dict) or mdoc.get("fleet_bundle_marker") != FLEET_BUNDLE_MARKER:
        raise FleetError(
            f"refusing --force on {out_dir}: manifest.json missing fleet_bundle_marker={FLEET_BUNDLE_MARKER!r}"
        )
    recorded: set[str] = {"SHA256SUMS"}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            raise FleetError(f"refusing --force on {out_dir}: malformed SHA256SUMS line")
        _, rel = line.split("  ", 1)
        recorded.add(rel)
    for p in out_dir.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel not in recorded:
            raise FleetError(
                f"refusing --force on {out_dir}: contains unrelated file not in SHA256SUMS: {rel!r}"
            )


def cmd_render(
    cfg: dict[str, Any],
    registry: dict[str, Any],
    out_dir: pathlib.Path,
    *,
    release_id: str = "v1.0.0",
    safety_store_id: str | None = None,
    bootstrap_empty: bool = False,
    exclude_rings: list[str] | set[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if not RELEASE_ID_RE.match(release_id):
        raise FleetError(f"invalid --release-id {release_id!r}")
    router = cfg.get("router") or {}
    excluded_set = set(exclude_rings or ())
    if safety_store_id is not None and not router.get("enabled"):
        raise FleetError("--safety-store-id requires router.enabled=true")
    if excluded_set and not router.get("enabled"):
        raise FleetError("--exclude-ring requires router.enabled=true")

    hc_env = build_host_credit_env(cfg, registry)
    hc_text = render_systemd_env_file(hc_env, header="# Host-wide UMA host-credit contract (install to host_credit_env_file)")
    files: dict[str, str] = {}
    install_map: list[dict[str, Any]] = []
    hosts_seen: dict[str, str] = {}  # host_key -> ssh

    for ring in cfg["rings"]:
        specs = build_launch_specs(cfg, ring, release_id, registry)
        for sp in specs:
            hk = sp["host_key"]
            hd = _host_dir_name(hk)
            hosts_seen[hk] = sp["ssh"]
            env_rel = f"hosts/{hd}/rings/{ring['id']}/rank{sp['rank']}/env.conf"
            spec_rel = f"hosts/{hd}/rings/{ring['id']}/rank{sp['rank']}/launch_spec.json"
            unit_rel = f"hosts/{hd}/systemd/{sp['service_name']}"
            files[env_rel] = render_systemd_env_file(sp["env"])
            files[spec_rel] = json.dumps(sp, indent=2, sort_keys=True) + "\n"
            files[unit_rel] = render_rank_systemd_unit(sp)
            install_map.extend([
                {"local_relpath": env_rel, "target_ssh": sp["ssh"], "target_path": sp["env_file_target"], "mode": "0644"},
                {"local_relpath": spec_rel, "target_ssh": sp["ssh"], "target_path": f"{sp['release_dir']}/env/rank{sp['rank']}.launch_spec.json", "mode": "0644"},
                {"local_relpath": unit_rel, "target_ssh": sp["ssh"], "target_path": f"/etc/systemd/system/{sp['service_name']}", "mode": "0644"},
            ])

    if router.get("enabled"):
        rhk = _host_key(router["ssh"])
        rhd = _host_dir_name(rhk)
        hosts_seen[rhk] = router["ssh"]
        allowed_csv, workers_list = build_router_workers(
            cfg, bootstrap_empty=bootstrap_empty, exclude_rings=excluded_set
        )
        wenv_rel = f"hosts/{rhd}/router/workers.env"
        wjson_rel = f"hosts/{rhd}/router/workers.json"
        runit_rel = f"hosts/{rhd}/systemd/deepseek-router.service"
        files[wenv_rel] = render_router_workers_env(allowed_csv, workers_list)
        files[wjson_rel] = json.dumps(workers_list, separators=(",", ":"), sort_keys=True) + "\n"
        files[runit_rel] = render_router_systemd_unit(cfg, bootstrap_empty=bootstrap_empty, safety_store_id=safety_store_id)
        install_map.extend([
            {"local_relpath": wenv_rel, "target_ssh": router["ssh"], "target_path": router["workers_env_file"], "mode": "0644"},
            {"local_relpath": runit_rel, "target_ssh": router["ssh"], "target_path": "/etc/systemd/system/deepseek-router.service", "mode": "0644"},
        ])
        if router.get("diag_capture_dir"):
            ds_rel = f"hosts/{rhd}/systemd/ds-diag-expire.service"
            dt_rel = f"hosts/{rhd}/systemd/ds-diag-expire.timer"
            files[ds_rel] = render_diag_expire_unit(cfg)
            files[dt_rel] = (SYSTEMD_DIR / "ds-diag-expire.timer").read_text(encoding="utf-8")
            install_map.extend([
                {"local_relpath": ds_rel, "target_ssh": router["ssh"], "target_path": "/etc/systemd/system/ds-diag-expire.service", "mode": "0644"},
                {"local_relpath": dt_rel, "target_ssh": router["ssh"], "target_path": "/etc/systemd/system/ds-diag-expire.timer", "mode": "0644"},
            ])

    for hk, ssh_t in sorted(hosts_seen.items()):
        hd = _host_dir_name(hk)
        hc_rel = f"hosts/{hd}/host-credit.env"
        files[hc_rel] = hc_text
        install_map.append({
            "local_relpath": hc_rel,
            "target_ssh": ssh_t,
            "target_path": cfg["fleet"]["host_credit_env_file"],
            "mode": "0644",
        })

    install_map.sort(key=lambda x: (x["local_relpath"], x["target_path"]))
    manifest_doc = {
        "schema_version": 1,
        "fleet_bundle_marker": FLEET_BUNDLE_MARKER,
        "fleet": cfg["fleet"]["name"],
        "release_id": release_id,
        "bootstrap_empty": bootstrap_empty,
        "excluded_rings": sorted(excluded_set),
        "safety_store_id": safety_store_id,
        "router_state_path": (router["state_path"] if router.get("enabled") else None),
        "host_credit_env": hc_env,
        "install_map": install_map,
    }
    files["manifest.json"] = json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"

    # Serialize per destination via flock, pin original dir identity, verify staging first,
    # never overwrite unexpectedly created targets, and retire displaced backups strictly via dir_fd + SHA256SUMS (ZERO shutil.rmtree!).
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir.parent / f".ds41-render-{out_dir.name}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _assert_safe_render_target(out_dir, force=force)
        orig_stat = os.lstat(out_dir) if os.path.lexists(out_dir) else None
        orig_was_empty = bool(orig_stat is not None and out_dir.is_dir() and not any(out_dir.iterdir()))

        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=".ds41-render-", dir=str(out_dir.parent)))
        staged_stat = os.lstat(tmp_dir)
        created_render_files: dict[str, tuple[int, int]] = {}
        cleanup_tmp = True
        backup_dir: pathlib.Path | None = None
        try:
            sum_lines: list[str] = []
            expected_render_digests: dict[str, str] = {}
            for rel in sorted(files):
                dest = tmp_dir / rel
                digest, created_render_files[rel] = _write_file_secure_with_id(dest, files[rel], mode=0o644, force=True)
                expected_render_digests[rel] = digest
                sum_lines.append(f"{digest}  {rel}\n")
            sums_text = "".join(sum_lines)
            sums_bytes = sums_text.encode("utf-8")
            sums_p = tmp_dir / "SHA256SUMS"
            _, created_render_files["SHA256SUMS"] = _write_file_secure_with_id(sums_p, sums_text, mode=0o644, force=True)
            verified = verify_rendered_bundle(tmp_dir)
            _verify_rendered_bundle_exact(
                tmp_dir, (staged_stat.st_dev, staged_stat.st_ino), expected_render_digests, sums_bytes
            )
            _fsync_tree_bottom_up(tmp_dir)
            pre_pub_st = os.lstat(tmp_dir)
            if (pre_pub_st.st_dev, pre_pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                raise FleetError(f"render staging directory was replaced before publication: {tmp_dir}")

            if orig_stat is None:
                if os.path.lexists(out_dir):
                    raise FleetError(f"concurrent creation detected at {out_dir}; refusing overwrite")
                try:
                    _atomic_noreplace_rename_dir(tmp_dir, out_dir)
                except FileExistsError as exc:
                    raise FleetError(f"concurrent creation detected at {out_dir}; refusing overwrite") from exc
                cleanup_tmp = False
                pub_st = os.lstat(out_dir)
                if (pub_st.st_dev, pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                    raise FleetError(f"published bundle directory identity mismatch at {out_dir}")
                _fsync_dir(out_dir.parent)
                _verify_rendered_bundle_exact(
                    out_dir, (staged_stat.st_dev, staged_stat.st_ino), expected_render_digests, sums_bytes
                )
            else:
                if not os.path.lexists(out_dir):
                    raise FleetError(f"render target disappeared during staging: {out_dir}")
                cur_st = os.lstat(out_dir)
                if (cur_st.st_dev, cur_st.st_ino) != (orig_stat.st_dev, orig_stat.st_ino):
                    raise FleetError(f"render target identity changed concurrently during staging: {out_dir}")
                # Crash-safe atomic swap via kernel RENAME_EXCHANGE / RENAME_SWAP: ZERO missing-destination window!
                exchanged = _atomic_exchange_dirs(tmp_dir, out_dir)
                if not exchanged:
                    raise FleetError(
                        f"filesystem does not support atomic directory exchange (RENAME_EXCHANGE/RENAME_SWAP) for "
                        f"crash-safe --force replacement at {out_dir}; render into a new --out directory instead"
                    )
                cleanup_tmp = False
                displaced_dir = tmp_dir

                def _try_swap_back(expected_disp_dev_ino: tuple[int, int]) -> tuple[bool, str]:
                    try:
                        restored_ok = _atomic_exchange_dirs(out_dir, displaced_dir)
                    except Exception as sb_exc:
                        return False, f"swap-back raised {sb_exc}"
                    if restored_ok is not True:
                        return False, "swap-back _atomic_exchange_dirs returned False (exchange unsupported or refused)"
                    try:
                        _fsync_dir(out_dir.parent)
                        rb_out_st = os.lstat(out_dir)
                        rb_tmp_st = os.lstat(displaced_dir)
                    except Exception as st_exc:
                        return False, f"post-swap-back identity check failed ({st_exc})"
                    if (rb_out_st.st_dev, rb_out_st.st_ino) != expected_disp_dev_ino:
                        return False, (
                            f"post-swap-back {out_dir} identity mismatch "
                            f"(got {(rb_out_st.st_dev, rb_out_st.st_ino)!r} != expected {expected_disp_dev_ino!r})"
                        )
                    if (rb_tmp_st.st_dev, rb_tmp_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        return False, (
                            f"post-swap-back staged directory {displaced_dir} identity mismatch "
                            f"(got {(rb_tmp_st.st_dev, rb_tmp_st.st_ino)!r} != expected {(staged_stat.st_dev, staged_stat.st_ino)!r})"
                        )
                    return True, ""

                try:
                    pub_st = os.lstat(out_dir)
                    disp_st = os.lstat(displaced_dir)
                    if (pub_st.st_dev, pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                        raise FleetError(
                            f"published bundle directory identity mismatch at {out_dir} after atomic exchange (preserving {displaced_dir})"
                        )
                    if (disp_st.st_dev, disp_st.st_ino) != (orig_stat.st_dev, orig_stat.st_ino):
                        sb_ok, sb_err = _try_swap_back((disp_st.st_dev, disp_st.st_ino))
                        if not sb_ok:
                            raise FleetError(
                                f"render target was replaced concurrently right before atomic exchange and swap-back failed ({sb_err}); "
                                f"publication outcome uncertain — displaced directory preserved at {displaced_dir}"
                            )
                        cleanup_tmp = True
                        raise FleetError(
                            f"render target was replaced concurrently before atomic exchange; restored original target at {out_dir}"
                        )
                    try:
                        _assert_safe_render_target(displaced_dir, force=force)
                    except Exception as safe_exc:
                        sb_ok, sb_err = _try_swap_back((disp_st.st_dev, disp_st.st_ino))
                        if not sb_ok:
                            raise FleetError(
                                f"{safe_exc}; swap-back restoration also failed ({sb_err}); "
                                f"publication outcome uncertain — displaced directory preserved at {displaced_dir}"
                            ) from safe_exc
                        cleanup_tmp = True
                        raise
                    _fsync_dir(out_dir.parent)
                except Exception:
                    raise
                # Re-verify published bundle against IN-MEMORY generated inventory & SHA256SUMS bytes via pinned dir_fd
                # BEFORE retiring the displaced generation at displaced_dir!
                post_pub_st = os.lstat(out_dir)
                if (post_pub_st.st_dev, post_pub_st.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                    raise FleetError(
                        f"published bundle directory was replaced before retiring displaced generation (preserving {displaced_dir})"
                    )
                _verify_rendered_bundle_exact(
                    out_dir, (staged_stat.st_dev, staged_stat.st_ino), expected_render_digests, sums_bytes
                )
                post_verify_pub = os.lstat(out_dir)
                if (post_verify_pub.st_dev, post_verify_pub.st_ino) != (staged_stat.st_dev, staged_stat.st_ino):
                    raise FleetError(
                        f"published bundle directory was replaced before retiring displaced generation (preserving {displaced_dir})"
                    )
                _safe_retire_bundle_dir(
                    displaced_dir,
                    expected_dev_ino=(orig_stat.st_dev, orig_stat.st_ino),
                    allow_empty=orig_was_empty,
                )
                _fsync_dir(out_dir.parent)
        finally:
            if cleanup_tmp and tmp_dir.exists():
                try:
                    _safe_cleanup_own_render_stage_dir(tmp_dir, (staged_stat.st_dev, staged_stat.st_ino), created_render_files)
                except Exception:
                    pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)

    return {
        "ok": True,
        "out_dir": str(out_dir),
        "release_id": release_id,
        "excluded_rings": sorted(excluded_set),
        "files_rendered": verified["files_verified"],
        "sha256sums": str(out_dir / "SHA256SUMS"),
    }


def _redacted_digest(val: Any) -> str:
    if val is None:
        return "none"
    raw = val if isinstance(val, str) else json.dumps(val, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def _extract_release_dir_id(path: Any, prefix: str) -> str | None:
    if not isinstance(path, str) or not path.startswith(prefix):
        return None
    tail = path[len(prefix):]
    if not tail or "/" in tail or not RELEASE_ID_RE.match(tail):
        return None
    return tail


def _verify_listener_ownership(
    label: str,
    l_doc: Any,
    *,
    want_host: str,
    want_port: int,
    want_pid: int | None,
    failures: list[str],
) -> tuple[str, ...] | None:
    if not isinstance(l_doc, dict):
        failures.append(f"{label}: missing TCP listener ownership telemetry ({_redact_diag_val(l_doc)!r})")
        return None
    if l_doc.get("owned_by_pid") is not True or l_doc.get("state") != "owned_by_pid":
        failures.append(f"{label}: TCP listener ownership not confirmed on verified systemd MainPID ({_redact_listener_doc(l_doc)!r})")
        return None
    if l_doc.get("host") != want_host or l_doc.get("port") != int(want_port):
        failures.append(
            f"{label}: TCP listener bind target mismatch ({_redact_diag_val(l_doc.get('host'))!r}:{_redact_diag_val(l_doc.get('port'))!r} != {want_host!r}:{want_port})"
        )
        return None
    if want_pid is None or l_doc.get("pid") != want_pid:
        failures.append(f"{label}: TCP listener PID={_redact_diag_val(l_doc.get('pid'))!r} != systemd MainPID={want_pid!r}")
        return None
    inodes = l_doc.get("inodes")
    if not isinstance(inodes, list) or not inodes or any(not isinstance(i, str) or not i.isdigit() for i in inodes):
        failures.append(f"{label}: TCP listener missing valid socket inodes ({_redact_diag_val(inodes)!r})")
        return None
    return tuple(sorted(inodes))


def cmd_preflight(
    cfg: dict[str, Any],
    registry: dict[str, Any],
    runner: Runner,
    *,
    ring_id: str | None = None,
    ssh_timeout: int = 30,
) -> dict[str, Any]:
    fleet = cfg["fleet"]
    router = cfg.get("router") or {}
    rings = _select_rings(cfg, ring_id)
    expected_hc = build_host_credit_env(cfg, registry)
    base_dir = fleet["base_dir"].rstrip("/")
    floor_mib = int(fleet["host_credit_floor_mib"])

    # Aggregate per-host checks (supports colocated router + rank host cleanly)
    host_reqs: dict[str, dict[str, Any]] = {}

    def ensure_host(ssh_t: str) -> dict[str, Any]:
        hk = _host_key(ssh_t)
        if hk not in host_reqs:
            hc_file = fleet["host_credit_env_file"]
            host_reqs[hk] = {
                "ssh": ssh_t,
                "mode": "preflight",
                "service_user": fleet["service_user"],
                "cuda_lib_dir": fleet["cuda_lib_dir"],
                "host_credit_env_file": hc_file,
                "binaries": [],
                "ldd_targets": [],
                "required_files": [],
                "rank_env_files": [],
                "disk_checks": [],
                "rdma_devices": [],
                "keys": [],
                "immutable_paths": [hc_file, os.path.dirname(hc_file) or "/"],
            }
        return host_reqs[hk]

    for ring in rings:
        world = len(ring["nodes"])
        ring_base = f"{base_dir}/rings/{ring['id']}"
        ring_cur = f"{ring_base}/current"
        specs = build_launch_specs(cfg, ring, "preflight-check", registry)
        prof = registry["profiles"][ring["profile"]]
        compat_ns = prof["cache_compat_namespace"]
        nvme_dir = f"{ring['nvme_kv_root'].rstrip('/')}/{compat_ns}"
        merged_env = {str(k): str(v) for k, v in prof["env"].items()}
        merged_env.update({str(k): str(v) for k, v in (ring.get("env_overrides") or {}).items()})
        nvme_file_gib = int(ring["nvme_kv_gib"]) if merged_env.get("DS41_NVME_KV", "0") == "1" else 0
        rdma_devs = sorted({e.split(":", 1)[0] for e in ring.get("verbs", "").split(",") if ":" in e}) if world > 1 else []
        for sp in specs:
            hr = ensure_host(sp["ssh"])
            rk = int(sp["rank"])
            serve_bin = f"{ring_cur}/bin/ds41-serve"
            lib_so = f"{ring_cur}/lib/libds41_fast.so"
            hr["binaries"].append(serve_bin)
            hr["ldd_targets"].extend([serve_bin, lib_so])
            hr["required_files"].extend([lib_so, f"{ring['pack_dir'].rstrip('/')}/rank{rk}.ds41"])
            hr["rank_env_files"].append({"path": sp["env_file_current"], "expected": dict(sp["env"])})
            hr["immutable_paths"].extend([
                ring_base,
                ring_cur,
                f"{ring_cur}/bin",
                f"{ring_cur}/lib",
                f"{ring_cur}/env",
                serve_bin,
                lib_so,
                sp["env_file_current"],
            ])
            if (ring.get("rdp") or {}).get("enabled"):
                hr["required_files"].append(ring["rdp"]["pack_path"])
            hr["disk_checks"].append({
                "path": nvme_dir,
                "cache_file": f"{nvme_dir}/rank{rk}.kv",
                "file_gib": nvme_file_gib,
                "min_free_gib": int(ring["nvme_kv_min_free_gib"]),
            })
            hr["rdma_devices"].extend(rdma_devs)
            if rk == 0:
                hr["required_files"].append(ring["tokenizer_path"])
                hr["keys"].append({"path": ring["api_key_file"], "kind": "raw_lane", "role": f"ring:{ring['id']}"})
                hr["immutable_paths"].append(os.path.dirname(ring["api_key_file"]) or "/")

    if router.get("enabled"):
        hr = ensure_host(router["ssh"])
        rbase = f"{base_dir}/router"
        rcur = f"{rbase}/current"
        rbin = f"{rcur}/bin/deepseek-router"
        dr_py = f"{rcur}/scripts/dr-admin.py"
        hr["binaries"].append(rbin)
        hr["ldd_targets"].append(rbin)
        hr["required_files"].append(dr_py)
        hr["router_workers_env_file"] = router["workers_env_file"]
        hr["immutable_paths"].extend([
            rbase,
            rcur,
            f"{rcur}/bin",
            f"{rcur}/scripts",
            rbin,
            dr_py,
            router["workers_env_file"],
            os.path.dirname(router["workers_env_file"]) or "/",
            os.path.dirname(router["lane_key_env"]) or "/",
            os.path.dirname(router["client_keys"]) or "/",
            os.path.dirname(router["cp_keys"]) or "/",
        ])
        hr["keys"].extend([
            {"path": router["lane_key_env"], "kind": "lane_env", "role": "router:lane_key_env"},
            {"path": router["client_keys"], "kind": "client_keys", "role": "router:client_keys"},
            {"path": router["cp_keys"], "kind": "cp_keys", "role": "router:cp_keys"},
        ])

    want_router_allowed_csv, want_router_workers_list = (
        build_router_workers(cfg) if router.get("enabled") else ("", [])
    )

    results: dict[str, Any] = {}
    failures: list[str] = []
    lane_hashes: dict[str, str] = {}

    for hk in sorted(host_reqs):
        req = host_reqs[hk]
        req["binaries"] = sorted(set(req["binaries"]))
        req["ldd_targets"] = sorted(set(req["ldd_targets"]))
        req["required_files"] = sorted(set(req["required_files"]))
        req["rdma_devices"] = sorted(set(req["rdma_devices"]))
        req["immutable_paths"] = sorted(set(req["immutable_paths"]))
        try:
            res = runner.probe(req["ssh"], req, timeout=ssh_timeout)
        except Exception as exc:
            exc_disp = _format_probe_exception(exc)
            failures.append(f"{hk}: {exc_disp}")
            results[hk] = {"ok": False, "error": exc_disp}
            continue
        results[hk] = res
        if not isinstance(res, dict) or res.get("error") or res.get("ok") is not True:
            failures.append(
                f"{hk}: preflight probe returned error/unsuccessful envelope ({_format_failed_probe_envelope(res)})"
            )
            continue
        checks = res.get("checks")
        if not isinstance(checks, dict):
            failures.append(f"{hk}: preflight probe missing checks object")
            continue
        su = checks.get("service_user")
        if not isinstance(su, dict) or not (su.get("exists") and su.get("non_root")):
            failures.append(f"{hk}: service_user {fleet['service_user']!r} missing or root")
        sd_c = checks.get("systemd")
        if not isinstance(sd_c, dict) or sd_c.get("ok") is not True:
            failures.append(f"{hk}: systemctl unavailable")
        mem = res.get("mem_avail_mib")
        if not _is_finite_json_number(mem) or float(mem) < float(floor_mib):
            failures.append(f"{hk}: MemAvailable={_redact_diag_val(mem)!r} MiB invalid or < floor {floor_mib} MiB")
        bins_map = checks.get("binaries")
        if not isinstance(bins_map, dict):
            failures.append(f"{hk}: preflight probe missing binaries map")
        else:
            for b in req["binaries"]:
                st = bins_map.get(b)
                if not isinstance(st, dict) or not (st.get("exists") and st.get("executable")):
                    failures.append(f"{hk}: binary missing/not executable: {b}")
        ldd_map = checks.get("ldd")
        if not isinstance(ldd_map, dict):
            failures.append(f"{hk}: preflight probe missing ldd map")
        else:
            for t in req["ldd_targets"]:
                st = ldd_map.get(t)
                if not isinstance(st, dict) or st.get("ok") is not True:
                    failures.append(f"{hk}: ldd failed or omitted for {t}: {_redact_preflight_entry(st)}")
        rf_map = checks.get("required_files")
        if not isinstance(rf_map, dict):
            failures.append(f"{hk}: preflight probe missing required_files map")
        else:
            for fp in req["required_files"]:
                r_ent = rf_map.get(fp)
                rf_ok = isinstance(r_ent, dict) and r_ent.get("ok") is True and r_ent.get("exists") is True and r_ent.get("readable") is True
                if not rf_ok:
                    failures.append(f"{hk}: required file missing or unreadable under service_user: {fp} ({_redact_preflight_entry(r_ent)})")
        if req["rank_env_files"]:
            re_map = checks.get("rank_env_files")
            if not isinstance(re_map, dict):
                failures.append(f"{hk}: preflight probe missing rank_env_files map")
            else:
                for respec in req["rank_env_files"]:
                    ep = respec["path"]
                    re_ent = re_map.get(ep)
                    if not isinstance(re_ent, dict) or re_ent.get("ok") is not True:
                        failures.append(f"{hk}: mandatory rank env file missing, unreadable, or drifted: {ep} ({_redact_preflight_entry(re_ent)})")
        disks_map = checks.get("disks")
        if not isinstance(disks_map, dict):
            failures.append(f"{hk}: preflight probe missing disks map")
        else:
            for dspec in req["disk_checks"]:
                dp = dspec["path"]
                st = disks_map.get(dp)
                if not isinstance(st, dict) or st.get("ok") is not True:
                    failures.append(f"{hk}: disk check failed or omitted for {dp}: {_redact_preflight_entry(st)}")
        rdma_map = checks.get("rdma")
        if not isinstance(rdma_map, dict):
            failures.append(f"{hk}: preflight probe missing rdma map")
        else:
            for dev in req["rdma_devices"]:
                if rdma_map.get(dev) is not True:
                    failures.append(f"{hk}: RDMA device missing in /sys/class/infiniband: {dev}")
        hc = checks.get("host_credit_env")
        if not isinstance(hc, dict) or not hc.get("exists"):
            failures.append(f"{hk}: missing {fleet['host_credit_env_file']} ({_redact_diag_val(hc.get('error')) if isinstance(hc, dict) else _redact_diag_val(hc)!r})")
        else:
            if hc.get("unexpected_keys"):
                failures.append(f"{hk}: host-credit.env has unexpected keys {_redact_env_key_list(hc['unexpected_keys'])!r}")
            if hc.get("invalid_value_keys"):
                failures.append(f"{hk}: host-credit.env has invalid/redacted values for key(s) {_redact_env_key_list(hc['invalid_value_keys'])!r}")
            if hc.get("duplicate_keys"):
                failures.append(f"{hk}: host-credit.env has duplicate keys {_redact_env_key_list(hc['duplicate_keys'])!r}")
            if hc.get("malformed_lines"):
                failures.append(f"{hk}: host-credit.env has {_redact_diag_val(hc['malformed_lines'])} malformed line(s)")
            got_hc = hc.get("values") if isinstance(hc.get("values"), dict) else {}
            for k, want in expected_hc.items():
                if got_hc.get(k) != want:
                    failures.append(
                        f"{hk}: host-credit.env key {k!r} mismatch (expected {want!r}, actual_sha16={_redacted_digest(got_hc.get(k))})"
                    )
        if req.get("router_workers_env_file"):
            rwe = checks.get("router_workers_env")
            if not isinstance(rwe, dict) or rwe.get("exists") is not True or rwe.get("readable") is not True:
                failures.append(
                    f"{hk}: mandatory router workers_env_file missing or unreadable under service_user: "
                    f"{req['router_workers_env_file']} ({_redact_diag_val(rwe.get('error')) if isinstance(rwe, dict) else _redact_diag_val(rwe)!r})"
                )
            else:
                if rwe.get("unexpected_keys"):
                    failures.append(f"{hk}: router workers.env has unexpected keys {_redact_env_key_list(rwe['unexpected_keys'])!r}")
                if rwe.get("invalid_value_keys"):
                    failures.append(f"{hk}: router workers.env has invalid/redacted values for key(s) {_redact_env_key_list(rwe['invalid_value_keys'])!r}")
                if rwe.get("duplicate_keys"):
                    failures.append(f"{hk}: router workers.env has duplicate keys {_redact_env_key_list(rwe['duplicate_keys'])!r}")
                if rwe.get("malformed_lines"):
                    failures.append(f"{hk}: router workers.env has {_redact_diag_val(rwe['malformed_lines'])} malformed line(s)")
                rw_vals = rwe.get("values") if isinstance(rwe.get("values"), dict) else {}
                got_rwa = sorted(u.strip() for u in str(rw_vals.get("ALLOWED_WORKER_URLS", "")).split(",") if u.strip())
                want_rwa = sorted(u.strip() for u in want_router_allowed_csv.split(",") if u.strip())
                if got_rwa != want_rwa:
                    failures.append(
                        f"{hk}: router workers.env ALLOWED_WORKER_URLS mismatch "
                        f"(expected_count={len(want_rwa)}, actual_count={len(got_rwa)}, actual_sha16={_redacted_digest(rw_vals.get('ALLOWED_WORKER_URLS'))})"
                    )
                raw_rwj = rw_vals.get("WORKERS_JSON")
                if not isinstance(raw_rwj, str):
                    failures.append(f"{hk}: router workers.env missing WORKERS_JSON")
                elif raw_rwj == "<redacted_invalid_value>":
                    failures.append(f"{hk}: router workers.env WORKERS_JSON failed remote schema validation (value redacted)")
                else:
                    try:
                        got_rwj = json.loads(raw_rwj)
                    except Exception:
                        failures.append(
                            f"{hk}: router workers.env WORKERS_JSON invalid JSON (actual_sha16={_redacted_digest(raw_rwj)})"
                        )
                    else:
                        rw_type_err = _validate_strict_workers_json_types(got_rwj)
                        if rw_type_err:
                            failures.append(f"{hk}: router workers.env {rw_type_err}")
                        elif got_rwj != want_router_workers_list:
                            failures.append(
                                f"{hk}: router workers.env WORKERS_JSON mismatch "
                                f"(expected_ids={[w['id'] for w in want_router_workers_list]!r}, actual_sha16={_redacted_digest(raw_rwj)})"
                            )
        key_results = checks.get("keys")
        if not isinstance(key_results, list) or len(key_results) != len(req["keys"]):
            failures.append(
                f"{hk}: key probe count mismatch ({len(key_results) if isinstance(key_results, list) else None!r} != {len(req['keys'])})"
            )
            key_results = []
        router_lane_hash: str | None = None
        router_client_hashes: set[str] | None = None
        router_cp_meta: list[dict[str, Any]] | None = None
        for kinfo, kspec in zip(key_results, req["keys"]):
            if not isinstance(kinfo, dict) or kinfo.get("path") != kspec["path"] or not (
                kinfo.get("exists") and kinfo.get("mode_ok") and kinfo.get("valid")
            ):
                failures.append(f"{hk}: key {kspec['path']} invalid: {_redact_key_check_summary(kinfo)}")
            else:
                ksha = kinfo.get("secret_sha256")
                if kspec["kind"] in ("raw_lane", "lane_env"):
                    if not isinstance(ksha, str) or not fc.HEX_64_RE.match(ksha):
                        failures.append(f"{hk}: key {kspec['path']} missing valid 64-hex secret_sha256")
                    else:
                        lane_hashes[f"{hk}:{kspec['role']}"] = ksha
                if kspec["kind"] == "lane_env":
                    router_lane_hash = ksha if isinstance(ksha, str) and fc.HEX_64_RE.match(ksha) else None
                elif kspec["kind"] == "client_keys":
                    router_client_hashes = set(kinfo.get("entry_key_sha256s") or [])
                elif kspec["kind"] == "cp_keys":
                    router_cp_meta = list(kinfo.get("cp_entries_meta") or [])

        # Verify release artifacts, scripts, static config files, and parent dirs are root-owned & non-service-writable!
        imm_map = checks.get("immutable_paths")
        if not isinstance(imm_map, dict):
            failures.append(f"{hk}: preflight probe missing immutable_paths ownership/permission audit")
        else:
            for ipath in req["immutable_paths"]:
                ient = imm_map.get(ipath)
                if not isinstance(ient, dict) or ient.get("ok") is not True:
                    failures.append(
                        f"{hk}: immutable release/config path failed root-ownership/non-service-writable audit: {ipath} ({_redact_preflight_entry(ient)})"
                    )

        # Mirror BOTH router/src/auth.rs:has_usable_admin_cp_key AND router/scripts/dr-admin.py:80-85
        # (dr-admin.py always selects the FIRST role=='admin' entry, so that first admin MUST be usable!).
        if router_cp_meta is not None:
            forbidden_admin_hashes = set(router_client_hashes or ())
            if router_lane_hash:
                forbidden_admin_hashes.add(router_lane_hash)
            first_admin_idx: int | None = None
            for idx, entry in enumerate(router_cp_meta):
                if _is_admin_cp_entry(entry):
                    first_admin_idx = idx
                    break
            if first_admin_idx is None:
                failures.append(f"{hk}: router cp_keys has zero role='admin' entries")
            else:
                first_sh = router_cp_meta[first_admin_idx].get("secret_sha256")
                first_collides = (not isinstance(first_sh, str)) or (first_sh in forbidden_admin_hashes)
                first_shadowed = any(
                    (not _is_admin_cp_entry(prev)) and prev.get("secret_sha256") == first_sh
                    for prev in router_cp_meta[:first_admin_idx]
                )
                if first_collides or first_shadowed:
                    failures.append(
                        f"{hk}: router cp_keys first role='admin' entry (selected by dr-admin.py) is unusable "
                        "(collides with client_keys/LANE_API_KEY or is shadowed by an earlier non-admin key)"
                    )

    if len(set(lane_hashes.values())) > 1:
        short = {k: v[:16] for k, v in sorted(lane_hashes.items())}
        failures.append(f"lane API key SHA-256 mismatch across hosts: {short}")

    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "hosts": _sanitize_returned_hosts(results, cfg, expected_hc=expected_hc),
    }


def _configured_ring_allowsets(cfg: dict[str, Any]) -> tuple[set[str], set[str]]:
    known_ids = {r["id"] for r in cfg["rings"]}
    known_eps = {
        _canonical_endpoint_key(_format_http_url(r["bind_host"], r["port"]))
        for r in cfg["rings"]
    }
    return known_ids, known_eps


def _configured_load_keys(cfg: dict[str, Any]) -> set[str]:
    return {str(n["load_key"]) for r in cfg["rings"] for n in r["nodes"]}


def _configured_model_ids(cfg: dict[str, Any]) -> set[str]:
    out_m: set[str] = set()
    for r in cfg["rings"]:
        out_m.update(_expected_ring_model_ids(r))
    return out_m


def _redact_unconfigured_id(raw_val: Any, known_ids: set[str]) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        if raw_val in known_ids:
            return raw_val
        return f"<unconfigured_id_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_id:{type(raw_val).__name__}>"


def _redact_unconfigured_load_key(raw_val: Any, known_load_keys: set[str]) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        if raw_val in known_load_keys:
            return raw_val
        return f"<unconfigured_host_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_host:{type(raw_val).__name__}>"


def _redact_unexpected_path(raw_val: Any, expected_path: str | None) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        if expected_path and raw_val == expected_path:
            return raw_val
        return f"<redacted_unexpected_path_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_path:{type(raw_val).__name__}>"


def _redact_env_key_list(raw_keys: Any, *, extra_known: set[str] | None = None) -> Any:
    if not isinstance(raw_keys, list):
        return raw_keys
    allowed = set(_KNOWN_FLEET_ENV_KEYS) | {"<redacted_unexpected_key>"}
    if extra_known:
        allowed |= extra_known
    return [
        k if (isinstance(k, str) and k in allowed) else "<redacted_unexpected_key>"
        for k in raw_keys
    ]


_HTTP_AUTHORITY_REG_NAME_RE = re.compile(r"^(?:[A-Za-z0-9._~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})+$")


def _validate_strict_worker_url(raw_url: Any) -> str | None:
    """Mirror router/src/auth.rs:596-669 (http::uri::Authority + trim_end_matches('/') + u16 port incl. :0, <=256 telemetry bound)."""
    if not isinstance(raw_url, str):
        return None
    trimmed = raw_url.strip()
    if not trimmed or len(trimmed) > 256:
        return None
    u = trimmed.rstrip("/")
    scheme_pos = u.find("://")
    if scheme_pos < 0:
        return None
    if u[:scheme_pos].lower() != "http":
        return None
    rest = u[scheme_pos + 3:]
    if not rest or any(ord(ch) <= 32 or ord(ch) >= 127 for ch in rest) or any(ch in rest for ch in ("?", "#", "/", "\\", "@")):
        return None
    if rest.startswith("["):
        end_b = rest.find("]")
        if end_b < 0 or end_b + 1 >= len(rest) or rest[end_b + 1] != ":":
            return None
        inner = rest[1:end_b]
        port_str = rest[end_b + 2:]
        if "%" in inner:
            return None
        try:
            ip6 = ipaddress.IPv6Address(inner)
            if getattr(ip6, "scope_id", None) is not None:
                return None
            canon_host = str(ip6.ipv4_mapped) if ip6.ipv4_mapped is not None else str(ip6)
        except ValueError:
            return None
    else:
        if rest.count(":") != 1:
            return None
        host, port_str = rest.split(":", 1)
        if not host or not _HTTP_AUTHORITY_REG_NAME_RE.match(host):
            return None
        h_low = host.lower()
        try:
            canon_host = str(ipaddress.IPv4Address(h_low))
        except ValueError:
            canon_host = h_low
    if not port_str or not all("0" <= c <= "9" for c in port_str):
        return None
    port_val = int(port_str)
    if not (0 <= port_val <= 65535):
        return None
    return f"http://{_format_host_port(canon_host, port_val)}"


def _redact_unconfigured_ep(raw_val: Any, known_eps: set[str]) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        c_v = _validate_strict_worker_url(raw_val)
        if c_v in known_eps:
            return c_v
        return f"<unconfigured_ep_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_ep:{type(raw_val).__name__}>"


def _redact_guard_entry(
    ent: Any,
    known_ids: set[str],
    known_eps: set[str],
    known_load_keys: set[str] | None = None,
    known_models: set[str] | None = None,
) -> Any:
    """Zero-passthrough allowlist projector for router worker, fence, unsettled, quarantine, and safety-store records."""
    if not isinstance(ent, dict):
        return f"<redacted_non_object_entry:{type(ent).__name__}>"
    out_e: dict[str, Any] = {}
    for ik in ("worker_id", "id"):
        if ik in ent:
            out_e[ik] = _redact_unconfigured_id(ent[ik], known_ids)
    for ek in ("url", "endpoint"):
        if ek in ent:
            out_e[ek] = _redact_unconfigured_ep(ent[ek], known_eps)
    if "expected_hosts" in ent and known_load_keys is not None:
        eh = ent["expected_hosts"]
        if isinstance(eh, list):
            out_e["expected_hosts"] = [_redact_unconfigured_load_key(h, known_load_keys) for h in eh]
        elif eh is None:
            out_e["expected_hosts"] = None
        else:
            out_e["expected_hosts"] = f"<redacted_non_list_hosts:{type(eh).__name__}>"
    if "models" in ent and known_models is not None:
        ms = ent["models"]
        if isinstance(ms, list):
            out_e["models"] = [
                m if (isinstance(m, str) and m in known_models) else "<redacted_unconfigured_model>"
                for m in ms
            ]
        elif ms is None:
            out_e["models"] = None
        else:
            out_e["models"] = []
    if "kind" in ent:
        kv = ent["kind"]
        out_e["kind"] = kv if (kv is None or (isinstance(kv, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", kv))) else _redact_diag_val(kv)
    if "reason" in ent:
        rv = ent["reason"]
        if rv is None:
            out_e["reason"] = None
        elif isinstance(rv, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", rv) and "://" not in rv:
            out_e["reason"] = rv
        elif isinstance(rv, str):
            out_e["reason"] = f"<redacted_reason_sha16:{hashlib.sha256(rv.encode('utf-8')).hexdigest()[:16]}>"
        else:
            out_e["reason"] = _redact_diag_val(rv)
    for ik_hex in ("last_worker_instance_id", "v2_transport_verified_instance", "models_sha256"):
        if ik_hex in ent:
            out_e[ik_hex] = _redact_diag_val(ent[ik_hex])
    for int_k in (
        "reg_gen", "delete_generation", "committed_reg_epoch", "coverage_rev",
        "max_slots", "active_slots", "queued_reqs", "local_inflight",
        "rdp_selector_contract", "last_confirmed_rdp_selector_contract",
        "fence_gen", "auth_drain_gen",
        "models_duplicate_count", "models_unexpected_count", "models_missing_count",
    ):
        if int_k in ent:
            iv = ent[int_k]
            out_e[int_k] = iv if (iv is None or _is_strict_int(iv)) else _redact_diag_val(iv)
    for dk in (
        "eligible", "routable_cold", "maint", "zero_capacity_latched",
        "uncertain_safety", "uncertain_tier_safety", "load_endpoint_supported",
        "has_seen_authoritative_rdp_allow", "load_stale",
        "v2_transport_verified", "v2_handshake_transport_veto",
        "removal_commit_in_flight", "membership_commit_pending", "publication_aborted",
        "removal_committed", "coverage_verified", "active", "committed_registered",
        "models_match_expected",
        "state", "auth_mode", "auth_source", "rdp_tiers_source",
    ):
        if dk in ent:
            out_e[dk] = _redact_diag_val(ent[dk])
    for tok_k in (
        "op_id", "admit_op_id", "pending_admit_op", "pending_admit_run_id",
        "stale_pending_admit_op", "auth_drain_owner", "committed_run_id", "clearing_by",
    ):
        if tok_k in ent:
            tv = ent[tok_k]
            if tv is None:
                out_e[tok_k] = None
            elif isinstance(tv, str) and re.fullmatch(r"[A-Za-z0-9._:@/-]{1,128}", tv):
                out_e[tok_k] = tv
            else:
                out_e[tok_k] = _redact_diag_val(tv)
    if "pending_delete_op" in ent:
        pdo = ent["pending_delete_op"]
        if pdo is None:
            out_e["pending_delete_op"] = None
        elif isinstance(pdo, dict):
            clean_pdo: dict[str, Any] = {}
            for pk in ("delete_op_id", "stop_fence_op_id"):
                if pk in pdo:
                    pv = pdo[pk]
                    clean_pdo[pk] = (
                        pv if (pv is None or (isinstance(pv, str) and re.fullmatch(r"[A-Za-z0-9._:@/-]{1,128}", pv)))
                        else _redact_diag_val(pv)
                    )
            if "expected_delete_gen" in pdo:
                ev = pdo["expected_delete_gen"]
                clean_pdo["expected_delete_gen"] = ev if (ev is None or _is_strict_int(ev)) else _redact_diag_val(ev)
            if "hold_stop_fence" in pdo:
                hv = pdo["hold_stop_fence"]
                clean_pdo["hold_stop_fence"] = hv if (hv is None or isinstance(hv, bool)) else _redact_diag_val(hv)
            out_e["pending_delete_op"] = clean_pdo
        else:
            out_e["pending_delete_op"] = _redact_diag_val(pdo)
    if "coverage_snapshot" in ent:
        cs = ent["coverage_snapshot"]
        if cs is None:
            out_e["coverage_snapshot"] = None
        elif isinstance(cs, dict):
            clean_cs: dict[str, Any] = {}
            for ck in ("is_eligible", "need_auth", "had_confirmed_v2"):
                if ck in cs:
                    cv = cs[ck]
                    clean_cs[ck] = cv if (cv is None or isinstance(cv, bool)) else _redact_diag_val(cv)
            if "protected_tiers" in cs:
                pt = cs["protected_tiers"]
                if pt is None:
                    clean_cs["protected_tiers"] = None
                elif isinstance(pt, list):
                    clean_cs["protected_tiers"] = [
                        float(v) if _is_finite_json_number(v) else f"<redacted_tier:{type(v).__name__}>"
                        for v in pt
                    ]
                else:
                    clean_cs["protected_tiers"] = _redact_diag_val(pt)
            out_e["coverage_snapshot"] = clean_cs
        else:
            out_e["coverage_snapshot"] = _redact_diag_val(cs)
    return out_e


def _is_valid_nonempty_fence_str(val: Any) -> bool:
    return (
        isinstance(val, str)
        and bool(val.strip())
        and not (val.startswith("<") and val.endswith(">"))
    )


def _redact_listener_doc(l_doc: Any) -> Any:
    if not isinstance(l_doc, dict):
        return _redact_diag_val(l_doc)
    out_l: dict[str, Any] = {}
    for lk in ("state", "owned_by_pid", "pid", "port", "host"):
        if lk in l_doc:
            out_l[lk] = _redact_diag_val(l_doc[lk])
    if "inodes" in l_doc:
        ins = l_doc["inodes"]
        if isinstance(ins, list) and all(isinstance(i, str) and i.isdigit() for i in ins):
            out_l["inodes"] = ins
        else:
            out_l["inodes"] = _redact_diag_val(ins)
    if "error" in l_doc:
        out_l["error"] = _redact_diag_val(l_doc["error"])
    return out_l


def _redact_key_check_summary(
    chk: Any,
    *,
    preserve_digests: bool = False,
    allowed_paths: set[str] | None = None,
) -> Any:
    if not isinstance(chk, dict):
        return _redact_diag_val(chk)
    out_k: dict[str, Any] = {}
    for bk in ("exists", "mode_ok", "valid", "mode", "entry_count", "malformed_lines"):
        if bk in chk:
            out_k[bk] = _redact_diag_val(chk[bk])
    for lk in ("unexpected_keys", "duplicate_keys", "invalid_value_keys"):
        if lk in chk:
            out_k[lk] = _redact_env_key_list(chk[lk])
    if "error" in chk:
        out_k["error"] = _redact_diag_val(chk["error"])
    if preserve_digests:
        if "path" in chk:
            pv = chk["path"]
            if pv is None:
                out_k["path"] = None
            elif isinstance(pv, str) and (allowed_paths is None or pv in allowed_paths):
                out_k["path"] = pv
            else:
                out_k["path"] = _redact_diag_val(pv)
        for dk in ("secret_sha256",):
            if dk in chk:
                sv = chk[dk]
                out_k[dk] = sv if (isinstance(sv, str) and fc.HEX_64_RE.match(sv)) else _redact_diag_val(sv)
        if isinstance(chk.get("entry_key_sha256s"), list):
            out_k["entry_key_sha256s"] = [
                h if (isinstance(h, str) and fc.HEX_64_RE.match(h)) else _redact_diag_val(h)
                for h in chk["entry_key_sha256s"]
            ]
        if isinstance(chk.get("cp_entries_meta"), list):
            out_k["cp_entries_meta"] = [
                {
                    mk: (mv if (mk == "secret_sha256" and isinstance(mv, str) and fc.HEX_64_RE.match(mv)) else _redact_diag_val(mv))
                    for mk, mv in ent.items()
                    if mk in ("role", "is_admin", "secret_sha256")
                }
                if isinstance(ent, dict) else _redact_diag_val(ent)
                for ent in chk["cp_entries_meta"]
            ]
    return out_k


def _redact_lock_summary(lock_obj: Any) -> Any:
    if not isinstance(lock_obj, dict):
        return _redact_diag_val(lock_obj)
    return {
        lk: _redact_diag_val(lock_obj[lk])
        for lk in ("state", "held_by_router_pid", "pid", "inode", "error")
        if lk in lock_obj
    }


def _redact_preflight_entry(ent: Any) -> Any:
    if not isinstance(ent, dict):
        return _redact_diag_val(ent)
    out_p: dict[str, Any] = {}
    for pk in (
        "ok", "exists", "readable", "executable", "is_file", "is_dir",
        "uid", "gid", "mode", "free_gib", "required_gib", "file_gib",
        "missing_count", "rc", "malformed_lines",
    ):
        if pk in ent:
            out_p[pk] = _redact_diag_val(ent[pk])
    for lk in ("unexpected_keys", "duplicate_keys", "invalid_value_keys", "missing_keys", "mismatched_keys"):
        if lk in ent:
            out_p[lk] = _redact_env_key_list(ent[lk])
    if "error" in ent:
        out_p["error"] = _redact_diag_val(ent["error"])
    return out_p


def _configured_release_prefixes(cfg: dict[str, Any]) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    base_dir = cfg["fleet"]["base_dir"].rstrip("/")
    ring_pfxs = tuple(f"{base_dir}/rings/{r['id']}/releases/" for r in cfg["rings"])
    router_pfx = (f"{base_dir}/router/releases/",) if (cfg.get("router") or {}).get("enabled") else ()
    all_link_pfxs = ring_pfxs + router_pfx
    exe_specs = tuple((p, "/bin/ds41-serve") for p in ring_pfxs) + tuple((p, "/bin/deepseek-router") for p in router_pfx)
    return all_link_pfxs, exe_specs


def _redact_release_link(raw_val: Any, allowed_prefixes: tuple[str, ...]) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        for pfx in allowed_prefixes:
            if _extract_release_dir_id(raw_val, pfx) is not None:
                return raw_val
        return f"<redacted_unexpected_link_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_link:{type(raw_val).__name__}>"


def _redact_release_exe(raw_val: Any, exe_specs: tuple[tuple[str, str], ...]) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        for pfx, suffix in exe_specs:
            if raw_val.endswith(suffix):
                rel_dir = raw_val[:-len(suffix)]
                if _extract_release_dir_id(rel_dir, pfx) is not None:
                    return raw_val
        return f"<redacted_unexpected_exe_sha16:{hashlib.sha256(raw_val.encode('utf-8')).hexdigest()[:16]}>"
    return f"<redacted_non_string_exe:{type(raw_val).__name__}>"


def _redact_unit_dict(u_obj: Any, exe_specs: tuple[tuple[str, str], ...]) -> Any:
    if not isinstance(u_obj, dict):
        return f"<redacted_non_object_unit:{type(u_obj).__name__}>" if u_obj is not None else None
    out_u: dict[str, Any] = {}
    if "unit" in u_obj:
        uv = u_obj["unit"]
        out_u["unit"] = uv if (uv is None or (isinstance(uv, str) and re.fullmatch(r"[A-Za-z0-9._@-]{1,128}", uv))) else _redact_diag_val(uv)
    if "rc" in u_obj:
        rv = u_obj["rc"]
        out_u["rc"] = rv if (rv is None or _is_strict_int(rv)) else _redact_diag_val(rv)
    for uk in ("ActiveState", "SubState", "UnitFileState"):
        if uk in u_obj:
            out_u[uk] = _redact_diag_val(u_obj[uk])
    if "MainPID" in u_obj:
        mp = u_obj["MainPID"]
        if mp is None or _is_strict_int(mp) or (isinstance(mp, str) and mp.isdigit() and len(mp) <= 16):
            out_u["MainPID"] = mp
        else:
            out_u["MainPID"] = _redact_diag_val(mp)
    if "proc_exe" in u_obj:
        out_u["proc_exe"] = _redact_release_exe(u_obj["proc_exe"], exe_specs)
    if "proc_exe_error" in u_obj:
        pe = u_obj["proc_exe_error"]
        if isinstance(pe, str) and len(pe) <= 64 and "/" not in pe:
            out_u["proc_exe_error"] = pe
        elif pe is not None:
            out_u["proc_exe_error"] = "<redacted_proc_exe_error>"
    if "error" in u_obj:
        ue = u_obj["error"]
        if isinstance(ue, str) and len(ue) <= 64 and "/" not in ue:
            out_u["error"] = ue
        elif ue is not None:
            out_u["error"] = "<redacted_unit_error>"
    return out_u


_SAFE_DIAG_TOKENS = frozenset({
    "live", "stale", "unavailable", "init", "healthy", "unhealthy", "ready", "not_ready",
    "draining", "starting", "error", "ok", "degraded", "offline", "quarantined",
    "coverage_verified", "maintenance_force_lease", "allow_maintenance_drain",
    "delete_terminal_removed_200",
    "authoritative_load", "ds41-serve", "dsfront", "yes", "no", "true", "false", "active",
    "inactive", "activating", "running", "waiting", "enabled", "disabled",
    "static", "success", "failed", "owned_by_pid", "held_by_router",
    "uncontested", "admin", "read", "readonly",
    "skipped_data_listener_ownership_failed", "skipped_admin_listener_ownership_failed",
    "skipped_listener_ownership_failed", "probe_failed", "timeout", "missing",
    "permission_denied", "not_found", "not_owned", "not_listening",
})


def _redact_diag_val(val: Any) -> Any:
    """Safely format an untrusted remote field for diagnostic failures without disclosing arbitrary remote strings/objects."""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else "<non_finite_float>"
    if isinstance(val, str):
        if (
            val in _SAFE_DIAG_TOKENS
            or fc.HEX_32_RE.match(val)
            or fc.HEX_64_RE.match(val)
            or re.fullmatch(r"0x[0-9a-fA-F]{1,16}", val)
        ):
            return val
        return f"<redacted_str_sha16:{hashlib.sha256(val.encode('utf-8', errors='replace')).hexdigest()[:16]}>"
    if isinstance(val, list):
        if all(_is_finite_json_number(x) for x in val):
            return [float(x) for x in val]
        return f"<redacted_list_len:{len(val)}>"
    return f"<redacted_{type(val).__name__}>"


_SAFE_SSH_ERR_RE = re.compile(
    r"^SSH probe (?:failed on [A-Za-z0-9._:@\[\]-]+ \(rc=-?\d+, stderr_sha16=[0-9a-f]{16}\)|"
    r"returned non-JSON on [A-Za-z0-9._:@\[\]-]+ \(detail_sha16=[0-9a-f]{16}\)|"
    r"returned unexpected payload on [A-Za-z0-9._:@\[\]-]+)$"
)


def _format_probe_exception(exc: Exception) -> str:
    """Allowlisted transport-exception formatter: never exposes raw SSH stderr or arbitrary exception text."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return "SSH probe timed out"
    msg = str(exc)
    if isinstance(exc, FleetError) and _SAFE_SSH_ERR_RE.fullmatch(msg):
        return msg
    return f"{type(exc).__name__} (detail_sha16={_redacted_digest(msg)})"


def _format_failed_probe_envelope(doc: Any) -> str:
    """Shared allowlisted formatter for unsuccessful/malformed probe envelopes across preflight, status, and verify."""
    if isinstance(doc, dict):
        return f"ok={_redact_diag_val(doc.get('ok'))!r}, error={_redact_diag_val(doc.get('error'))!r}"
    return f"ok=None, error={_redact_diag_val(doc)!r}"


_ALLOWED_HOST_PROBE_TOP_KEYS = frozenset({
    "ok", "error", "mode", "probe_unix_ts", "post_probe_unix_ts", "mem_avail_mib",
    "checks", "units", "post_units", "links", "pre_listener", "post_listener",
    "api_key_file_check", "engine_auth", "engine_http", "smoke", "post_load", "router",
})

_ALLOWED_CHECKS_KEYS = frozenset({
    "service_user", "systemd", "binaries", "ldd", "required_files", "rank_env_files",
    "disks", "rdma", "host_credit_env", "keys", "router_workers_env", "immutable_paths",
})

_ALLOWED_ROUTER_KEYS = frozenset({
    "data_listener", "admin_listener", "readiness", "workers", "workers_error",
    "safety_store", "safety_store_error", "safety_store_lock", "workers_env",
    "workers_env_meta", "workers_env_error", "host_credit_env",
    "lane_key_env_check", "client_keys_check", "cp_keys_check",
    "startup_membership", "diag_runtime", "diag_expire_audit", "smoke", "smoke_rdp",
})


def _redact_auth_smoke_summary(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {"redacted_non_object": type(obj).__name__}
    out_s: dict[str, Any] = {}
    for k in ("status", "ok", "duplicate_model_count", "unexpected_model_count", "missing_model_count", "models_match_expected"):
        if k in obj:
            out_s[k] = _redact_diag_val(obj[k])
    if "worker_instance_id" in obj:
        out_s["worker_instance_id"] = _redact_diag_val(obj["worker_instance_id"])
    if "error" in obj:
        er = obj["error"]
        out_s["error"] = (
            er if (er is None or (isinstance(er, str) and re.fullmatch(r"[a-z0-9_]{1,48}", er)))
            else "<redacted_error>"
        )
    return out_s


def _redacted_body_digest(raw_body: Any) -> dict[str, Any]:
    try:
        ser = json.dumps(raw_body, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        ser = repr(raw_body)
    return {
        "redacted_unexpected_body": True,
        "type": type(raw_body).__name__,
        "len": len(ser),
        "sha16": hashlib.sha256(ser.encode("utf-8", errors="replace")).hexdigest()[:16],
    }


def _project_safe_readiness_body(raw_body: Any) -> Any:
    if raw_body is None:
        return None
    if isinstance(raw_body, dict):
        safe_b: dict[str, Any] = {}
        for rk in ("status", "eligible", "total", "draining", "host_credit_live", "schema_version"):
            if rk in raw_body:
                rv = raw_body[rk]
                if rv is None or isinstance(rv, (bool, int)):
                    safe_b[rk] = rv
                elif rk == "status" and isinstance(rv, str) and rv in ("ready", "not_ready", "draining", "starting", "error"):
                    safe_b[rk] = rv
                else:
                    safe_b[rk] = f"<redacted_field:{type(rv).__name__}>"
        return safe_b
    return _redacted_body_digest(raw_body)


def _project_safe_health_body(raw_body: Any) -> Any:
    if raw_body is None:
        return None
    if isinstance(raw_body, dict):
        safe_b: dict[str, Any] = {}
        for rk in ("status", "ok", "ready", "worker_instance_id", "engine_gen", "frontend"):
            if rk not in raw_body:
                continue
            rv = raw_body[rk]
            if rk in ("ok", "ready") and (rv is None or isinstance(rv, bool)):
                safe_b[rk] = rv
            elif rk == "status" and isinstance(rv, str) and rv in ("ok", "ready", "healthy", "not_ready", "starting", "error"):
                safe_b[rk] = rv
            elif rk == "worker_instance_id" and isinstance(rv, str) and fc.HEX_32_RE.match(rv):
                safe_b[rk] = rv
            elif rk == "engine_gen" and _parse_engine_gen(rv) is not None:
                safe_b[rk] = rv
            elif rk == "frontend" and isinstance(rv, str) and rv in ("ds41-serve", "dsfront"):
                safe_b[rk] = rv
            elif rv is None:
                safe_b[rk] = None
            else:
                safe_b[rk] = f"<redacted_field:{type(rv).__name__}>"
        return safe_b
    return _redacted_body_digest(raw_body)


def _project_safe_vision_body(raw_body: Any) -> Any:
    if raw_body is None:
        return None
    if isinstance(raw_body, dict):
        safe_b: dict[str, Any] = {}
        for rk in ("status", "ready", "vision_enabled", "external_vision", "mode"):
            if rk not in raw_body:
                continue
            rv = raw_body[rk]
            if rk in ("ready", "vision_enabled", "external_vision") and (rv is None or isinstance(rv, bool)):
                safe_b[rk] = rv
            elif rk == "status" and isinstance(rv, str) and rv in ("ok", "ready", "disabled", "unavailable", "error"):
                safe_b[rk] = rv
            elif rk == "mode" and isinstance(rv, str) and rv in ("builtin", "external", "off"):
                safe_b[rk] = rv
            elif rv is None:
                safe_b[rk] = None
            else:
                safe_b[rk] = f"<redacted_field:{type(rv).__name__}>"
        return safe_b
    return _redacted_body_digest(raw_body)


_KNOWN_LOAD_SCHED_KEYS = frozenset({
    "early_done", "late_pause", "pf_merge_held", "nested_prefill_enabled", "copy",
    "admit_k", "admit_ms", "pf_yield_new", "pf_merge", "slice", "reuse_exact",
    "bgate_a", "bgate_b", "pf_yield_ms",
})


def _project_safe_load_host_entry(h_ent: Any, k_hosts: set[str]) -> Any:
    if not isinstance(h_ent, dict):
        return f"<redacted_non_object_host:{type(h_ent).__name__}>"
    out_h: dict[str, Any] = {}
    if "host" in h_ent:
        out_h["host"] = _redact_unconfigured_load_key(h_ent["host"], k_hosts)
    if "fresh" in h_ent:
        fv = h_ent["fresh"]
        out_h["fresh"] = fv if (fv is None or isinstance(fv, bool)) else f"<redacted_field:{type(fv).__name__}>"
    if "at" in h_ent:
        av = h_ent["at"]
        if av is None or _parse_rank_at_unix_s(av) is not None:
            out_h["at"] = av
        else:
            out_h["at"] = f"<redacted_field:{type(av).__name__}>"
    for nk in ("mem_avail_gib", "mem_credit_gib"):
        if nk in h_ent:
            nv = h_ent[nk]
            out_h[nk] = nv if (nv is None or _is_finite_json_number(nv)) else f"<redacted_field:{type(nv).__name__}>"
    return out_h


def _project_safe_load_body(raw_body: Any, k_hosts: set[str]) -> Any:
    if raw_body is None:
        return None
    if not isinstance(raw_body, dict):
        return _redacted_body_digest(raw_body)
    safe_b: dict[str, Any] = {}
    for bk in ("engine_load_supported", "maint", "credit_unverified", "disk_tier_active"):
        if bk in raw_body:
            bv = raw_body[bk]
            safe_b[bk] = bv if (bv is None or isinstance(bv, bool)) else f"<redacted_field:{type(bv).__name__}>"
    for ik in ("schema_version", "max_slots", "active_slots", "queued_reqs", "disk_tier_used_bytes", "rdp_selector_contract"):
        if ik in raw_body:
            iv = raw_body[ik]
            safe_b[ik] = iv if (iv is None or _is_strict_int(iv)) else f"<redacted_field:{type(iv).__name__}>"
    if "min_mem_credit_gib" in raw_body:
        mv = raw_body["min_mem_credit_gib"]
        safe_b["min_mem_credit_gib"] = mv if (mv is None or _is_finite_json_number(mv)) else f"<redacted_field:{type(mv).__name__}>"
    if "engine_stats" in raw_body:
        es = raw_body["engine_stats"]
        safe_b["engine_stats"] = es if (es is None or (isinstance(es, str) and es in ("live", "stale", "unavailable", "init"))) else f"<redacted_field:{type(es).__name__}>"
    if "worker_instance_id" in raw_body:
        wi = raw_body["worker_instance_id"]
        safe_b["worker_instance_id"] = wi if (wi is None or (isinstance(wi, str) and fc.HEX_32_RE.match(wi))) else f"<redacted_field:{type(wi).__name__}>"
    if "engine_gen" in raw_body:
        eg = raw_body["engine_gen"]
        safe_b["engine_gen"] = eg if (eg is None or _parse_engine_gen(eg) is not None) else f"<redacted_field:{type(eg).__name__}>"
    if "frontend" in raw_body:
        fe = raw_body["frontend"]
        safe_b["frontend"] = fe if (fe is None or (isinstance(fe, str) and fe in ("ds41-serve", "dsfront"))) else f"<redacted_field:{type(fe).__name__}>"
    if "math_prov_sig" in raw_body:
        mp = raw_body["math_prov_sig"]
        safe_b["math_prov_sig"] = (
            mp if (mp is None or (isinstance(mp, str) and re.fullmatch(r"0x[0-9a-fA-F]{1,16}", mp)))
            else f"<redacted_field:{type(mp).__name__}>"
        )
    if "rdp_allow" in raw_body:
        ra = raw_body["rdp_allow"]
        if ra is None:
            safe_b["rdp_allow"] = None
        elif isinstance(ra, list):
            safe_b["rdp_allow"] = [
                float(x) if _is_finite_json_number(x) else f"<redacted_tier:{type(x).__name__}>"
                for x in ra
            ]
        else:
            safe_b["rdp_allow"] = f"<redacted_field:{type(ra).__name__}>"
    if "sched_switches" in raw_body:
        ss = raw_body["sched_switches"]
        if ss is None:
            safe_b["sched_switches"] = None
        elif isinstance(ss, dict):
            safe_b["sched_switches"] = {
                sk: (sv if (sv is None or isinstance(sv, bool) or _is_finite_json_number(sv)) else f"<redacted_field:{type(sv).__name__}>")
                for sk, sv in ss.items()
                if sk in _KNOWN_LOAD_SCHED_KEYS
            }
        else:
            safe_b["sched_switches"] = f"<redacted_field:{type(ss).__name__}>"
    if "hosts" in raw_body:
        rh = raw_body["hosts"]
        if rh is None:
            safe_b["hosts"] = None
        elif isinstance(rh, list):
            safe_b["hosts"] = [_project_safe_load_host_entry(h_ent, k_hosts) for h_ent in rh]
        elif isinstance(rh, dict):
            safe_b["hosts"] = {
                str(_redact_unconfigured_load_key(hk_i, k_hosts)): _project_safe_load_host_entry(hv_i, k_hosts)
                for hk_i, hv_i in rh.items()
            }
        else:
            safe_b["hosts"] = f"<redacted_unexpected_hosts:{type(rh).__name__}>"
    return safe_b


def _sanitize_returned_hosts(
    raw_hosts: dict[str, Any],
    cfg: dict[str, Any],
    *,
    expected_hc: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Zero-passthrough recursive allowlist projector for all host probe envelopes across preflight, status, and verify."""
    k_ids, k_eps = _configured_ring_allowsets(cfg)
    k_hosts = _configured_load_keys(cfg)
    k_models = _configured_model_ids(cfg)
    link_pfxs, exe_specs = _configured_release_prefixes(cfg)
    fleet_c = cfg.get("fleet") or {}
    router_c = cfg.get("router") or {}
    base_dir = str(fleet_c.get("base_dir") or "").rstrip("/")
    want_shm = str(fleet_c.get("host_credit_shm") or "")
    want_hc_file = str(fleet_c.get("host_credit_env_file") or "")
    want_state_path = str(router_c.get("state_path") or "")
    want_diag_dir = str(router_c.get("diag_capture_dir") or "")
    want_floor_s = str(int(fleet_c["host_credit_floor_mib"])) if "host_credit_floor_mib" in fleet_c else ""

    # Compute configured path/device/unit/symlink allowsets from cfg so arbitrary remote map keys never leak verbatim.
    k_key_paths: set[str] = set()
    k_units: set[str] = set()
    k_symlinks: set[str] = set()
    k_preflight_paths: set[str] = set()
    k_rdma_devs: set[str] = set()
    k_router_env_files: set[str] = set()
    if want_hc_file:
        k_preflight_paths.add(want_hc_file)
        k_preflight_paths.add(os.path.dirname(want_hc_file) or "/")
        k_router_env_files.add(want_hc_file)
    for ring in cfg.get("rings") or []:
        rid = str(ring.get("id") or "")
        ring_base = f"{base_dir}/rings/{rid}"
        ring_cur = f"{ring_base}/current"
        k_symlinks.add(ring_cur)
        k_preflight_paths.update({
            ring_base, ring_cur,
            f"{ring_cur}/bin", f"{ring_cur}/lib", f"{ring_cur}/env",
            f"{ring_cur}/bin/ds41-serve", f"{ring_cur}/lib/libds41_fast.so",
        })
        if ring.get("api_key_file"):
            ak = str(ring["api_key_file"])
            k_key_paths.add(ak)
            k_preflight_paths.add(ak)
            k_preflight_paths.add(os.path.dirname(ak) or "/")
        if ring.get("tokenizer_path"):
            k_preflight_paths.add(str(ring["tokenizer_path"]))
        if (ring.get("rdp") or {}).get("pack_path"):
            k_preflight_paths.add(str(ring["rdp"]["pack_path"]))
        pack_dir = str(ring.get("pack_dir") or "").rstrip("/")
        nvme_root = str(ring.get("nvme_kv_root") or "").rstrip("/")
        for e in str(ring.get("verbs") or "").split(","):
            if ":" in e:
                k_rdma_devs.add(e.split(":", 1)[0])
        for n in ring.get("nodes") or []:
            rk = int(n.get("rank", 0))
            k_units.add(f"ds41-rank-{rid}-rank{rk}.service")
            k_preflight_paths.add(f"{ring_cur}/env/rank{rk}.env")
            if pack_dir:
                k_preflight_paths.add(f"{pack_dir}/rank{rk}.ds41")
            if nvme_root:
                k_preflight_paths.add(nvme_root)
    if router_c.get("enabled"):
        rbase = f"{base_dir}/router"
        rcur = f"{rbase}/current"
        k_symlinks.add(rcur)
        k_units.update({"deepseek-router.service", "ds-diag-expire.timer", "ds-diag-expire.service"})
        k_preflight_paths.update({
            rbase, rcur,
            f"{rcur}/bin", f"{rcur}/scripts",
            f"{rcur}/bin/deepseek-router", f"{rcur}/scripts/dr-admin.py",
        })
        for rk_fld in ("lane_key_env", "client_keys", "cp_keys"):
            if router_c.get(rk_fld):
                kp = str(router_c[rk_fld])
                k_key_paths.add(kp)
                k_preflight_paths.add(kp)
                k_preflight_paths.add(os.path.dirname(kp) or "/")
        if router_c.get("lane_key_env"):
            k_router_env_files.add(str(router_c["lane_key_env"]))
        if router_c.get("workers_env_file"):
            wef = str(router_c["workers_env_file"])
            k_preflight_paths.add(wef)
            k_preflight_paths.add(os.path.dirname(wef) or "/")
            k_router_env_files.add(wef)
        if want_diag_dir:
            k_preflight_paths.add(want_diag_dir)
    # Allow expected NVMe subdirs/cache files under configured ring nvme_kv_root prefixes.
    k_nvme_prefixes = tuple(
        str(r.get("nvme_kv_root") or "").rstrip("/") + "/"
        for r in (cfg.get("rings") or [])
        if r.get("nvme_kv_root")
    )

    def _safe_map_path_key(raw_k: Any, *, allow_nvme_sub: bool = False) -> str:
        if isinstance(raw_k, str):
            if raw_k in k_preflight_paths:
                return raw_k
            if allow_nvme_sub and any(raw_k.startswith(pfx) for pfx in k_nvme_prefixes) and ".." not in raw_k.split("/"):
                return raw_k
        return f"<redacted_unexpected_path_sha16:{_redacted_digest(raw_k)}>"

    def _safe_env_file_label(raw_k: Any) -> str:
        if isinstance(raw_k, str) and (raw_k in k_router_env_files or raw_k == "<redacted_unexpected_env_file>"):
            return raw_k
        return "<redacted_unexpected_env_file>"

    def _scrub_obj_list(items: Any) -> Any:
        if not isinstance(items, list):
            return _redact_diag_val(items)
        return [_redact_guard_entry(it, k_ids, k_eps, k_hosts, k_models) for it in items]

    def _scrub_env_map(env_map: Any) -> Any:
        if not isinstance(env_map, dict):
            return {"redacted": True, "present": env_map is not None}
        red_we: dict[str, Any] = {}
        allowed_k = set(_KNOWN_FLEET_ENV_KEYS)
        for we_k, we_v in env_map.items():
            sk = we_k if (isinstance(we_k, str) and we_k in allowed_k) else "<redacted_unexpected_key>"
            if isinstance(we_v, str):
                red_we[sk] = {
                    "redacted": True,
                    "sha16": hashlib.sha256(we_v.encode("utf-8")).hexdigest()[:16],
                    "len": len(we_v),
                }
            else:
                red_we[sk] = {"redacted": True, "present": we_v is not None}
        return red_we

    def _scrub_host_credit_block(hc_obj: Any) -> Any:
        if not isinstance(hc_obj, dict):
            return _redact_diag_val(hc_obj)
        hcc: dict[str, Any] = {}
        extra_hc_keys = set(expected_hc.keys()) if expected_hc is not None else None
        for bk in ("exists", "readable", "malformed_lines"):
            if bk in hc_obj:
                hcc[bk] = _redact_diag_val(hc_obj[bk])
        for kl in ("present_keys", "unexpected_keys", "invalid_value_keys", "duplicate_keys"):
            if kl in hc_obj:
                hcc[kl] = _redact_env_key_list(hc_obj[kl], extra_known=extra_hc_keys) if isinstance(hc_obj[kl], list) else _redact_diag_val(hc_obj[kl])
        if "error" in hc_obj:
            hcc["error"] = _redact_diag_val(hc_obj["error"])
        if isinstance(hc_obj.get("values"), dict):
            clean_vals: dict[str, Any] = {}
            allowed_hc_k = set(_KNOWN_FLEET_ENV_KEYS) | (extra_hc_keys or set())
            for vk, vv in hc_obj["values"].items():
                sk = vk if (isinstance(vk, str) and vk in allowed_hc_k) else "<redacted_unexpected_key>"
                if expected_hc is not None and vk in expected_hc and isinstance(vv, str) and vv == expected_hc[vk]:
                    clean_vals[sk] = vv
                elif expected_hc is None and vk == "DS41_HOST_CREDIT_SHM" and isinstance(vv, str) and vv == want_shm:
                    clean_vals[sk] = vv
                elif expected_hc is None and vk in ("DS41_HOST_CREDIT_FLOOR_MIB", "DSGB10_HOST_CREDIT_FLOOR_MIB") and isinstance(vv, str) and vv == want_floor_s:
                    clean_vals[sk] = vv
                elif isinstance(vv, str):
                    clean_vals[sk] = f"<redacted_hc_val_sha16:{hashlib.sha256(vv.encode('utf-8')).hexdigest()[:16]}>"
                else:
                    clean_vals[sk] = f"<redacted_hc_val:{type(vv).__name__}>"
            hcc["values"] = clean_vals
        elif "values" in hc_obj and hc_obj["values"] is not None:
            hcc["values"] = {"redacted": True}
        return hcc

    def _scrub_http_probe(http_obj: Any, *, kind: str) -> Any:
        if http_obj is None:
            return None
        if not isinstance(http_obj, dict):
            return _redact_diag_val(http_obj)
        out_h: dict[str, Any] = {}
        if "status" in http_obj:
            sv = http_obj["status"]
            out_h["status"] = sv if (sv is None or _is_strict_int(sv)) else _redact_diag_val(sv)
        if "worker_instance_id" in http_obj:
            wi = http_obj["worker_instance_id"]
            out_h["worker_instance_id"] = (
                wi if (wi is None or (isinstance(wi, str) and fc.HEX_32_RE.match(wi)))
                else f"<redacted_field:{type(wi).__name__}>"
            )
        if "error" in http_obj:
            er = http_obj["error"]
            out_h["error"] = (
                er if (er is None or (isinstance(er, str) and len(er) <= 64 and "://" not in er and "/" not in er))
                else "<redacted_http_error>"
            )
        if "body" in http_obj:
            b = http_obj["body"]
            if kind == "readiness":
                out_h["body"] = _project_safe_readiness_body(b)
            elif kind == "health":
                out_h["body"] = _project_safe_health_body(b)
            elif kind == "vision":
                out_h["body"] = _project_safe_vision_body(b)
            elif kind == "load":
                out_h["body"] = _project_safe_load_body(b, k_hosts)
            else:
                out_h["body"] = _redacted_body_digest(b)
        return out_h

    def _project_checks_block(raw_chk: Any) -> Any:
        if not isinstance(raw_chk, dict):
            return _redact_diag_val(raw_chk)
        chc: dict[str, Any] = {}
        if "service_user" in raw_chk:
            su = raw_chk["service_user"]
            if isinstance(su, dict):
                chc["service_user"] = {
                    k: _redact_diag_val(su[k])
                    for k in ("exists", "uid", "non_root", "error")
                    if k in su
                }
            else:
                chc["service_user"] = _redact_diag_val(su)
        if "systemd" in raw_chk:
            sd = raw_chk["systemd"]
            if isinstance(sd, dict):
                chc["systemd"] = {k: _redact_diag_val(sd[k]) for k in ("ok", "error") if k in sd}
            else:
                chc["systemd"] = _redact_diag_val(sd)
        if "binaries" in raw_chk:
            bm = raw_chk["binaries"]
            if isinstance(bm, dict):
                chc["binaries"] = {
                    _safe_map_path_key(bk): (
                        {fk: _redact_diag_val(bv[fk]) for fk in ("exists", "executable", "error") if fk in bv}
                        if isinstance(bv, dict) else _redact_diag_val(bv)
                    )
                    for bk, bv in bm.items()
                }
            else:
                chc["binaries"] = _redact_diag_val(bm)
        if "ldd" in raw_chk:
            lm = raw_chk["ldd"]
            if isinstance(lm, dict):
                clean_ldd: dict[str, Any] = {}
                for lk, lv in lm.items():
                    sk = _safe_map_path_key(lk)
                    if isinstance(lv, dict):
                        ent_l: dict[str, Any] = {}
                        for fk in ("ok", "error"):
                            if fk in lv:
                                ent_l[fk] = _redact_diag_val(lv[fk])
                        if "missing" in lv:
                            mv = lv["missing"]
                            ent_l["missing"] = (
                                [
                                    m if (isinstance(m, str) and re.fullmatch(r"[A-Za-z0-9._+-]{1,96} => not found", m))
                                    else _redact_diag_val(m)
                                    for m in mv
                                ]
                                if isinstance(mv, list) else _redact_diag_val(mv)
                            )
                        clean_ldd[sk] = ent_l
                    else:
                        clean_ldd[sk] = _redact_diag_val(lv)
                chc["ldd"] = clean_ldd
            else:
                chc["ldd"] = _redact_diag_val(lm)
        for map_k in ("required_files", "rank_env_files", "immutable_paths"):
            if map_k in raw_chk:
                mm = raw_chk[map_k]
                if isinstance(mm, dict):
                    chc[map_k] = {
                        _safe_map_path_key(mk): _redact_preflight_entry(mv)
                        for mk, mv in mm.items()
                    }
                else:
                    chc[map_k] = _redact_diag_val(mm)
        if "disks" in raw_chk:
            dm = raw_chk["disks"]
            if isinstance(dm, dict):
                clean_disks: dict[str, Any] = {}
                for dk, dv in dm.items():
                    sk = _safe_map_path_key(dk, allow_nvme_sub=True)
                    if isinstance(dv, dict):
                        de: dict[str, Any] = {}
                        for pk in ("checked_path", "cache_file"):
                            if pk in dv:
                                pv = dv[pk]
                                de[pk] = None if pv is None else _safe_map_path_key(pv, allow_nvme_sub=True)
                        for nk in ("free_gib", "existing_allocated_gib", "effective_avail_gib", "required_gib", "file_gib", "min_free_gib", "ok", "error"):
                            if nk in dv:
                                de[nk] = _redact_diag_val(dv[nk])
                        clean_disks[sk] = de
                    else:
                        clean_disks[sk] = _redact_diag_val(dv)
                chc["disks"] = clean_disks
            else:
                chc["disks"] = _redact_diag_val(dm)
        if "rdma" in raw_chk:
            rm = raw_chk["rdma"]
            if isinstance(rm, dict):
                chc["rdma"] = {
                    (rk if (isinstance(rk, str) and rk in k_rdma_devs) else f"<redacted_rdma_dev_sha16:{_redacted_digest(rk)}>"): _redact_diag_val(rv)
                    for rk, rv in rm.items()
                }
            else:
                chc["rdma"] = _redact_diag_val(rm)
        if "host_credit_env" in raw_chk:
            chc["host_credit_env"] = _scrub_host_credit_block(raw_chk["host_credit_env"])
        if "keys" in raw_chk:
            kl_raw = raw_chk["keys"]
            if isinstance(kl_raw, list):
                chc["keys"] = [
                    _redact_key_check_summary(it, preserve_digests=True, allowed_paths=k_key_paths)
                    for it in kl_raw
                ]
            else:
                chc["keys"] = _redact_diag_val(kl_raw)
        if "router_workers_env" in raw_chk:
            rwe = raw_chk["router_workers_env"]
            if isinstance(rwe, dict):
                rwe_c: dict[str, Any] = {}
                for bk in ("exists", "readable", "malformed_lines", "error"):
                    if bk in rwe:
                        rwe_c[bk] = _redact_diag_val(rwe[bk])
                for kl in ("present_keys", "unexpected_keys", "invalid_value_keys", "duplicate_keys"):
                    if kl in rwe:
                        rwe_c[kl] = _redact_env_key_list(rwe[kl]) if isinstance(rwe[kl], list) else _redact_diag_val(rwe[kl])
                if "values" in rwe:
                    rwe_c["values"] = None if rwe["values"] is None else _scrub_env_map(rwe["values"])
                chc["router_workers_env"] = rwe_c
            else:
                chc["router_workers_env"] = _redact_diag_val(rwe)
        return chc

    def _project_diag_runtime(raw_dr: Any) -> Any:
        if not isinstance(raw_dr, dict):
            return _redact_diag_val(raw_dr)
        drc: dict[str, Any] = {}
        for bk in ("cmdline_events_only", "cmdline_invalid_count", "env_diag_unknown_count", "env_diag_invalid_count", "cmdline_error", "env_diag_error"):
            if bk in raw_dr:
                drc[bk] = _redact_diag_val(raw_dr[bk])
        for uk in ("cmdline_ttl_hours", "cmdline_max_mib"):
            if uk in raw_dr:
                uv = raw_dr[uk]
                drc[uk] = uv if (uv is None or (isinstance(uv, str) and uv.isdigit() and len(uv) <= 12)) else _redact_diag_val(uv)
        if "cmdline_capture_dir" in raw_dr:
            cd = raw_dr["cmdline_capture_dir"]
            drc["cmdline_capture_dir"] = None if cd is None else _redact_unexpected_path(cd, want_diag_dir or None)
        if "env_diag" in raw_dr:
            ed = raw_dr["env_diag"]
            if isinstance(ed, dict):
                edc: dict[str, Any] = {}
                for dk, dv in ed.items():
                    if not isinstance(dk, str) or dk not in _KNOWN_ROUTER_DIAG_ENV_KEYS:
                        continue
                    if dk in ("ROUTER_DIAG_CAPTURE_DIR", "ROUTER_DIAG_EXPIRE_DIR"):
                        edc[dk] = None if dv is None else _redact_unexpected_path(dv, want_diag_dir or None)
                    elif dk in ("ROUTER_DIAG_CAPTURE_TTL_HOURS", "ROUTER_DIAG_EXPIRE_TTL_HOURS", "ROUTER_DIAG_CAPTURE_MAX_MIB"):
                        edc[dk] = dv if (dv is None or (isinstance(dv, str) and dv.isdigit() and len(dv) <= 12)) else _redact_diag_val(dv)
                    else:
                        edc[dk] = _redact_diag_val(dv)
                drc["env_diag"] = edc
            else:
                drc["env_diag"] = _redact_diag_val(ed)
        for lk in ("env_file_diag_keys", "unset_environment"):
            if lk in raw_dr:
                drc[lk] = _redact_env_key_list(raw_dr[lk]) if isinstance(raw_dr[lk], list) else _redact_diag_val(raw_dr[lk])
        return drc

    def _project_startup_membership(raw_sm: Any) -> Any:
        if not isinstance(raw_sm, dict):
            return _redact_diag_val(raw_sm)
        sm: dict[str, Any] = {}
        if "fragment_path" in raw_sm:
            fp = raw_sm["fragment_path"]
            sm["fragment_path"] = (
                fp if (fp is None or fp in ("/etc/systemd/system/deepseek-router.service", "<redacted_unexpected_fragment_path>"))
                else "<redacted_unexpected_fragment_path>"
            )
        for sk in (
            "fragment_sha256", "fragment_error", "need_daemon_reload",
            "unset_env_assignment_count", "unset_env_unknown_count",
            "exec_start_count", "exec_path_matches_expected", "exec_argv_matches_expected",
            "exec_argv_len", "expected_exec_argv_len", "exec_argv_unknown_flags",
            "has_workers_json_arg", "has_allowed_urls_arg", "has_bootstrap_empty_arg",
            "has_ephemeral_state_arg", "state_path_matches_expected", "state_path_arg_count",
            "invalid_safety_store_pin_count", "env_files_parse_error",
        ):
            if sk in raw_sm:
                sm[sk] = _redact_diag_val(raw_sm[sk])
        if "dropin_paths" in raw_sm:
            dp = raw_sm["dropin_paths"]
            sm["dropin_paths"] = ["<redacted_dropin_path>" for _ in dp] if isinstance(dp, list) else _redact_diag_val(dp)
        if "pass_environment" in raw_sm:
            pe = raw_sm["pass_environment"]
            sm["pass_environment"] = (
                [x if (isinstance(x, str) and (x in _KNOWN_INLINE_UNIT_ENV_KEYS or x == "<redacted_pass_env>")) else "<redacted_pass_env>" for x in pe]
                if isinstance(pe, list) else _redact_diag_val(pe)
            )
        if "unit_env_files" in raw_sm:
            uef = raw_sm["unit_env_files"]
            sm["unit_env_files"] = [_safe_env_file_label(x) for x in uef] if isinstance(uef, list) else _redact_diag_val(uef)
        if "unit_env_file_entries" in raw_sm:
            uefe = raw_sm["unit_env_file_entries"]
            sm["unit_env_file_entries"] = (
                [
                    {
                        "path": _safe_env_file_label(it.get("path")),
                        "ignore_errors": _redact_diag_val(it.get("ignore_errors")),
                    }
                    if isinstance(it, dict) else _redact_diag_val(it)
                    for it in uefe
                ]
                if isinstance(uefe, list) else _redact_diag_val(uefe)
            )
        for ekl in ("unset_env_names", "inline_env_keys", "inline_membership_keys"):
            if ekl in raw_sm:
                sm[ekl] = _redact_env_key_list(raw_sm[ekl], extra_known=set(_KNOWN_INLINE_UNIT_ENV_KEYS) | {"<redacted_inline_env_key>"}) if isinstance(raw_sm[ekl], list) else _redact_diag_val(raw_sm[ekl])
        if "exec_argv_mismatch_indices" in raw_sm:
            mi = raw_sm["exec_argv_mismatch_indices"]
            sm["exec_argv_mismatch_indices"] = [x if _is_strict_int(x) else _redact_diag_val(x) for x in mi] if isinstance(mi, list) else _redact_diag_val(mi)
        if "exec_argv_unexpected_flags" in raw_sm:
            uf = raw_sm["exec_argv_unexpected_flags"]
            sm["exec_argv_unexpected_flags"] = (
                [x if (isinstance(x, str) and x in _KNOWN_ROUTER_CLI_FLAGS) else "<redacted_flag>" for x in uf]
                if isinstance(uf, list) else _redact_diag_val(uf)
            )
        if "safety_store_pin_args" in raw_sm:
            sp = raw_sm["safety_store_pin_args"]
            sm["safety_store_pin_args"] = (
                [x if (isinstance(x, str) and fc.HEX_32_RE.match(x)) else _redact_diag_val(x) for x in sp]
                if isinstance(sp, list) else _redact_diag_val(sp)
            )
        for lk in ("other_env_file_membership_keys", "unreadable_env_files"):
            if lk in raw_sm:
                lv = raw_sm[lk]
                sm[lk] = [_redact_diag_val(x) for x in lv] if isinstance(lv, list) else _redact_diag_val(lv)
        for mk_env in ("env_file_keys", "env_file_duplicate_keys"):
            if mk_env in raw_sm:
                mv = raw_sm[mk_env]
                sm[mk_env] = (
                    {
                        _safe_env_file_label(k): (_redact_env_key_list(v) if isinstance(v, list) else _redact_diag_val(v))
                        for k, v in mv.items()
                    }
                    if isinstance(mv, dict) else _redact_diag_val(mv)
                )
        if "env_file_malformed_lines" in raw_sm:
            ml = raw_sm["env_file_malformed_lines"]
            sm["env_file_malformed_lines"] = (
                {_safe_env_file_label(k): _redact_diag_val(v) for k, v in ml.items()}
                if isinstance(ml, dict) else _redact_diag_val(ml)
            )
        return sm

    def _project_diag_expire_audit(raw_de: Any) -> Any:
        if not isinstance(raw_de, dict):
            return _redact_diag_val(raw_de)
        out_de: dict[str, Any] = {}
        for kind, want_fp, allowed_fields in (
            (
                "timer",
                "/etc/systemd/system/ds-diag-expire.timer",
                (
                    "fragment_sha256", "fragment_error", "need_daemon_reload", "unit_file_state",
                    "active_state", "sub_state", "triggers", "next_elapse_monotonic",
                    "next_elapse_realtime", "active_enter_unix_s", "show_error",
                ),
            ),
            (
                "service",
                "/etc/systemd/system/ds-diag-expire.service",
                (
                    "fragment_sha256", "fragment_error", "need_daemon_reload", "active_state",
                    "sub_state", "result", "exec_main_status", "last_start_unix_s",
                    "last_exit_unix_s", "exec_start_count", "exec_path_matches_expected",
                    "exec_argv_matches_expected", "show_error",
                ),
            ),
        ):
            if kind not in raw_de:
                continue
            slot = raw_de[kind]
            if not isinstance(slot, dict):
                out_de[kind] = _redact_diag_val(slot)
                continue
            cs: dict[str, Any] = {}
            if "fragment_path" in slot:
                fp = slot["fragment_path"]
                cs["fragment_path"] = (
                    fp if (fp is None or fp in (want_fp, "<redacted_unexpected_fragment_path>"))
                    else "<redacted_unexpected_fragment_path>"
                )
            if "dropin_paths" in slot:
                dp = slot["dropin_paths"]
                cs["dropin_paths"] = ["<redacted_dropin_path>" for _ in dp] if isinstance(dp, list) else _redact_diag_val(dp)
            for fk in allowed_fields:
                if fk not in slot:
                    continue
                fv = slot[fk]
                if fk == "triggers" and fv == "ds-diag-expire.service":
                    cs[fk] = fv
                elif fk in ("next_elapse_monotonic", "next_elapse_realtime") and (
                    fv is None or (isinstance(fv, str) and re.fullmatch(r"[A-Za-z0-9 @.:+-]{1,64}", fv))
                ):
                    cs[fk] = fv
                elif fk == "exec_main_status" and (fv is None or (isinstance(fv, str) and fv.isdigit() and len(fv) <= 6)):
                    cs[fk] = fv
                else:
                    cs[fk] = _redact_diag_val(fv)
            out_de[kind] = cs
        return out_de

    def _project_router_workers_doc(raw_w: Any) -> Any:
        if not isinstance(raw_w, dict):
            return _redact_diag_val(raw_w)
        wc: dict[str, Any] = {}
        for wk_sc in (
            "draining", "ephemeral_state", "safety_store_persistent",
            "safety_store_dirty", "clean_shutdown_allowed",
            "admit_generation", "inventory_epoch", "unclean_crash_epoch",
            "unclean_coverage_reconciled_epoch", "in_flight_admin_writes",
            "loaded_lane_key_sha256", "safety_store_id",
        ):
            if wk_sc in raw_w:
                wc[wk_sc] = _redact_diag_val(raw_w[wk_sc])
        if "router_run_id" in raw_w:
            rr = raw_w["router_run_id"]
            if rr is None or (isinstance(rr, str) and re.fullmatch(r"[A-Za-z0-9._:@/-]{1,128}", rr)):
                wc["router_run_id"] = rr
            else:
                wc["router_run_id"] = _redact_diag_val(rr)
        for ep_lk in ("allowed_worker_urls", "pending_add_endpoints"):
            if ep_lk in raw_w:
                lv = raw_w[ep_lk]
                wc[ep_lk] = [_redact_unconfigured_ep(u, k_eps) for u in lv] if isinstance(lv, list) else _redact_diag_val(lv)
        for id_lk in ("pending_add_ids", "pending_delete_workers"):
            if id_lk in raw_w:
                lv = raw_w[id_lk]
                wc[id_lk] = [_redact_unconfigured_id(x, k_ids) for x in lv] if isinstance(lv, list) else _redact_diag_val(lv)
        for lk in ("workers", "endpoint_stop_fences", "unsettled_worker_writes", "quarantined_startup_workers"):
            if lk in raw_w:
                wc[lk] = _scrub_obj_list(raw_w[lk])
        return wc

    def _project_safety_store_doc(raw_s: Any) -> Any:
        if not isinstance(raw_s, dict):
            return _redact_diag_val(raw_s)
        sc: dict[str, Any] = {}
        for sk_sc in (
            "db_exists", "safety_store_persistent", "active_run",
            "store_lock_uncontested", "unclean_crash_epoch",
            "unclean_coverage_reconciled_epoch", "safety_store_id",
        ):
            if sk_sc in raw_s:
                sc[sk_sc] = _redact_diag_val(raw_s[sk_sc])
        if "resolved_db_path" in raw_s:
            rdb = raw_s["resolved_db_path"]
            sc["resolved_db_path"] = None if rdb is None else _redact_unexpected_path(rdb, want_state_path or None)
        for lk in ("active_stop_fences", "pending_admit_records", "records"):
            if lk in raw_s:
                sc[lk] = _scrub_obj_list(raw_s[lk])
        return sc

    def _project_router_block(raw_r: Any) -> Any:
        if not isinstance(raw_r, dict):
            return _redact_diag_val(raw_r)
        rc: dict[str, Any] = {}
        for r_err_k in ("workers_error", "safety_store_error", "workers_env_error"):
            if r_err_k in raw_r:
                rc[r_err_k] = None if raw_r[r_err_k] is None else _redact_diag_val(raw_r[r_err_k])
        for rl_k in ("data_listener", "admin_listener"):
            if rl_k in raw_r:
                rc[rl_k] = _redact_listener_doc(raw_r[rl_k])
        if "safety_store_lock" in raw_r:
            rc["safety_store_lock"] = _redact_lock_summary(raw_r["safety_store_lock"])
        for rk_k in ("lane_key_env_check", "client_keys_check", "cp_keys_check"):
            if rk_k in raw_r:
                rc[rk_k] = _redact_key_check_summary(raw_r[rk_k], preserve_digests=True, allowed_paths=k_key_paths)
        if "workers_env" in raw_r:
            rc["workers_env"] = None if raw_r["workers_env"] is None else _scrub_env_map(raw_r["workers_env"])
        if "workers_env_meta" in raw_r:
            wem_raw = raw_r["workers_env_meta"]
            if isinstance(wem_raw, dict):
                wem: dict[str, Any] = {}
                for kl in ("present_keys", "unexpected_keys", "invalid_value_keys", "duplicate_keys"):
                    if kl in wem_raw:
                        wem[kl] = _redact_env_key_list(wem_raw[kl]) if isinstance(wem_raw[kl], list) else _redact_diag_val(wem_raw[kl])
                if "malformed_lines" in wem_raw:
                    wem["malformed_lines"] = _redact_diag_val(wem_raw["malformed_lines"])
                rc["workers_env_meta"] = wem
            else:
                rc["workers_env_meta"] = _redact_diag_val(wem_raw)
        if "host_credit_env" in raw_r:
            rc["host_credit_env"] = _scrub_host_credit_block(raw_r["host_credit_env"])
        if "readiness" in raw_r:
            rc["readiness"] = _scrub_http_probe(raw_r["readiness"], kind="readiness")
        for rsm_k in ("smoke", "smoke_rdp"):
            if rsm_k in raw_r:
                rc[rsm_k] = _redact_auth_smoke_summary(raw_r[rsm_k])
        if "diag_runtime" in raw_r:
            rc["diag_runtime"] = _project_diag_runtime(raw_r["diag_runtime"])
        if "startup_membership" in raw_r:
            rc["startup_membership"] = _project_startup_membership(raw_r["startup_membership"])
        if "diag_expire_audit" in raw_r:
            rc["diag_expire_audit"] = _project_diag_expire_audit(raw_r["diag_expire_audit"])
        if "workers" in raw_r:
            rc["workers"] = _project_router_workers_doc(raw_r["workers"])
        if "safety_store" in raw_r:
            rc["safety_store"] = _project_safety_store_doc(raw_r["safety_store"])
        return rc

    cleaned: dict[str, Any] = {}
    for h_k, h_v in raw_hosts.items():
        if not isinstance(h_v, dict):
            cleaned[h_k] = {"ok": False, "redacted_non_object": _redact_diag_val(h_v)}
            continue
        raw_err = h_v.get("error")
        if raw_err is None:
            safe_err = None
        elif isinstance(raw_err, str) and (
            _SAFE_SSH_ERR_RE.fullmatch(raw_err)
            or raw_err == "SSH probe timed out"
            or re.fullmatch(r"[A-Za-z0-9_]+ \(detail_sha16=[0-9a-f]{16}\)", raw_err)
        ):
            safe_err = raw_err
        else:
            safe_err = _redact_diag_val(raw_err)
        # Short-circuit unsuccessful probe envelopes to a minimal sanitized failure object (NEVER retain nested containers!).
        if h_v.get("ok") is not True or bool(raw_err):
            cleaned[h_k] = {
                "ok": (h_v["ok"] if isinstance(h_v.get("ok"), bool) else _redact_diag_val(h_v.get("ok"))),
                "error": safe_err,
            }
            continue
        # Construct successful probe envelope strictly from explicit allowlists (ZERO passthrough!).
        hc: dict[str, Any] = {"ok": True}
        if "error" in h_v:
            hc["error"] = None
        if "mode" in h_v:
            mv = h_v["mode"]
            hc["mode"] = mv if (isinstance(mv, str) and mv in ("preflight", "status", "verify")) else _redact_diag_val(mv)
        for num_k in ("probe_unix_ts", "post_probe_unix_ts", "mem_avail_mib"):
            if num_k in h_v:
                nv = h_v[num_k]
                hc[num_k] = nv if (nv is None or _is_finite_json_number(nv)) else _redact_diag_val(nv)
        for l_k in ("pre_listener", "post_listener"):
            if l_k in h_v:
                hc[l_k] = _redact_listener_doc(h_v[l_k])
        if "api_key_file_check" in h_v:
            hc["api_key_file_check"] = _redact_key_check_summary(
                h_v["api_key_file_check"], preserve_digests=True, allowed_paths=k_key_paths
            )
        if "links" in h_v:
            lv = h_v["links"]
            hc["links"] = (
                {
                    (lk_k if (isinstance(lk_k, str) and lk_k in k_symlinks) else f"<redacted_link_key_sha16:{_redacted_digest(lk_k)}>"): _redact_release_link(lk_v, link_pfxs)
                    for lk_k, lk_v in lv.items()
                }
                if isinstance(lv, dict) else _redact_diag_val(lv)
            )
        for u_map_k in ("units", "post_units"):
            if u_map_k in h_v:
                um = h_v[u_map_k]
                hc[u_map_k] = (
                    {
                        (uk_name if (isinstance(uk_name, str) and uk_name in k_units) else f"<redacted_unit_key_sha16:{_redacted_digest(uk_name)}>"): _redact_unit_dict(uv_obj, exe_specs)
                        for uk_name, uv_obj in um.items()
                    }
                    if isinstance(um, dict) else _redact_diag_val(um)
                )
        if "checks" in h_v:
            hc["checks"] = _project_checks_block(h_v["checks"])
        if "engine_http" in h_v:
            eh_raw = h_v["engine_http"]
            if isinstance(eh_raw, dict):
                ehc: dict[str, Any] = {}
                for ek in ("health", "vision", "load"):
                    if ek in eh_raw:
                        ehc[ek] = _scrub_http_probe(eh_raw[ek], kind=ek)
                hc["engine_http"] = ehc
            else:
                hc["engine_http"] = _redact_diag_val(eh_raw)
        if "post_load" in h_v:
            hc["post_load"] = _scrub_http_probe(h_v["post_load"], kind="load")
        if "engine_auth" in h_v:
            ea_raw = h_v["engine_auth"]
            if isinstance(ea_raw, dict):
                ea_c: dict[str, Any] = {}
                if "status" in ea_raw:
                    sv = ea_raw["status"]
                    ea_c["status"] = sv if (sv is None or _is_strict_int(sv)) else _redact_diag_val(sv)
                if "ok" in ea_raw:
                    ea_c["ok"] = _redact_diag_val(ea_raw["ok"])
                if "worker_instance_id" in ea_raw:
                    ea_c["worker_instance_id"] = _redact_diag_val(ea_raw["worker_instance_id"])
                if "error" in ea_raw:
                    er = ea_raw["error"]
                    ea_c["error"] = (
                        er if (er is None or (isinstance(er, str) and re.fullmatch(r"[a-z0-9_]{1,48}", er)))
                        else "<redacted_error>"
                    )
                if "models" in ea_raw:
                    ms = ea_raw["models"]
                    ea_c["models"] = (
                        [
                            m if (isinstance(m, str) and m in k_models) else "<redacted_unconfigured_model>"
                            for m in ms
                        ]
                        if isinstance(ms, list) else _redact_diag_val(ms)
                    )
                hc["engine_auth"] = ea_c
            else:
                hc["engine_auth"] = _redact_diag_val(ea_raw)
        if "smoke" in h_v:
            hc["smoke"] = _redact_auth_smoke_summary(h_v["smoke"])
        if "router" in h_v:
            hc["router"] = _project_router_block(h_v["router"])
        cleaned[h_k] = hc
    return cleaned


def _is_admin_cp_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if "is_admin" in entry:
        return entry["is_admin"] is True
    return entry.get("role") == "admin"


def _select_rdp_smoke_target(rings: list[dict[str, Any]]) -> tuple[str, float] | None:
    for r in rings:
        rdp = r.get("rdp") or {}
        if rdp.get("enabled"):
            tiers = [float(t) for t in (rdp.get("verified_tiers") or []) if float(t) != 0.0]
            if tiers:
                return (str(r["model_name"]), tiers[0])
    return None


def _build_router_probe_req(
    cfg: dict[str, Any],
    *,
    mode: str,
    smoke_model: str | None = None,
    rdp_smoke: tuple[str, float] | None = None,
    bootstrap_empty: bool = False,
    expected_safety_store_id: str | None = None,
) -> dict[str, Any]:
    fleet = cfg["fleet"]
    router = cfg["router"]
    base_dir = fleet["base_dir"].rstrip("/")
    rcur = f"{base_dir}/router/current"
    units = ["deepseek-router.service"]
    if router.get("diag_capture_dir"):
        units.extend(["ds-diag-expire.timer", "ds-diag-expire.service"])
    pin_placeholder = expected_safety_store_id or ("0" * 32)
    exp_exec_argv = build_router_args(cfg, bootstrap_empty=bootstrap_empty, safety_store_id=pin_placeholder)
    if expected_safety_store_id is None:
        pin_idx = exp_exec_argv.index("--require-existing-safety-store-id") + 1
        exp_exec_argv[pin_idx] = "<PINNED_SAFETY_STORE_ID>"
    router_payload: dict[str, Any] = {
        "data_url": _local_probe_url(router["data_host"], router["data_port"]),
        "admin_url": _format_http_url(router["admin_host"], router["admin_port"]),
        "data_bind": {"host": router["data_host"], "port": int(router["data_port"])},
        "admin_bind": {"host": router["admin_host"], "port": int(router["admin_port"])},
        "current_link": rcur,
        "expected_exec_argv": exp_exec_argv,
        "expected_worker_models": {r["id"]: _expected_ring_model_ids(r) for r in cfg["rings"]},
        "client_keys": router["client_keys"],
        "cp_keys": router["cp_keys"],
        "dr_admin": f"{rcur}/scripts/dr-admin.py",
        "router_bin": f"{rcur}/bin/deepseek-router",
        "state_path": router["state_path"],
        "workers_env_file": router["workers_env_file"],
        "host_credit_env_file": fleet["host_credit_env_file"],
        "lane_key_env": router["lane_key_env"],
    }
    if router.get("diag_capture_dir"):
        router_payload["diag_expire_expected_argv"] = build_diag_expire_args(cfg)
    if mode == "verify" and smoke_model:
        router_payload["smoke"] = {"client_keys": router["client_keys"], "model": smoke_model}
    if mode == "verify" and rdp_smoke is not None:
        router_payload["rdp_smoke"] = {
            "client_keys": router["client_keys"],
            "model": rdp_smoke[0],
            "rdp_lambda": float(rdp_smoke[1]),
        }
    return {
        "ssh": router["ssh"],
        "mode": mode,
        "units": sorted(units),
        "symlinks": [rcur],
        "router": router_payload,
    }


def _collect_live_state(
    cfg: dict[str, Any],
    runner: Runner,
    *,
    mode: str,
    ring_id: str | None = None,
    smoke: bool = False,
    off_pool: bool = False,
    include_router: bool = True,
    expected_safety_store_id: str | None = None,
    ssh_timeout: int = 30,
) -> tuple[dict[str, Any], list[str]]:
    fleet = cfg["fleet"]
    router = cfg.get("router") or {}
    rings = _select_rings(cfg, ring_id)
    base_dir = fleet["base_dir"].rstrip("/")
    host_reqs: dict[str, dict[str, Any]] = {}

    def ensure_host(ssh_t: str) -> dict[str, Any]:
        hk = _host_key(ssh_t)
        if hk not in host_reqs:
            host_reqs[hk] = {"ssh": ssh_t, "mode": mode, "units": [], "symlinks": []}
        return host_reqs[hk]

    for ring in rings:
        ring_cur = f"{base_dir}/rings/{ring['id']}/current"
        for n in sorted(ring["nodes"], key=lambda x: int(x["rank"])):
            hr = ensure_host(n["ssh"])
            rk = int(n["rank"])
            hr["units"].append(f"ds41-rank-{ring['id']}-rank{rk}.service")
            hr["symlinks"].append(ring_cur)
            if rk == 0:
                hr["engine_url"] = _local_probe_url(ring["bind_host"], ring["port"])
                hr["engine_bind"] = {
                    "host": ring["bind_host"],
                    "port": int(ring["port"]),
                    "unit": f"ds41-rank-{ring['id']}-rank0.service",
                    "current_link": ring_cur,
                }
                if mode == "verify":
                    hr["api_key_file"] = ring["api_key_file"]
                    hr["expected_models"] = _expected_ring_model_ids(ring)
                if smoke:
                    hr["smoke"] = {"api_key_file": ring["api_key_file"], "model": ring["model_name"]}

    if include_router and router.get("enabled"):
        router_smoke_model = rings[0]["model_name"] if (smoke and not off_pool and rings) else None
        router_rdp_smoke = _select_rdp_smoke_target(rings) if (smoke and not off_pool and rings) else None
        rreq = _build_router_probe_req(
            cfg,
            mode=mode,
            smoke_model=router_smoke_model,
            rdp_smoke=router_rdp_smoke,
            bootstrap_empty=False,
            expected_safety_store_id=expected_safety_store_id,
        )
        hr = ensure_host(router["ssh"])
        hr["units"].extend(rreq["units"])
        hr["symlinks"].extend(rreq["symlinks"])
        hr["router"] = rreq["router"]

    results: dict[str, Any] = {}
    errors: list[str] = []
    for hk in sorted(host_reqs):
        req = host_reqs[hk]
        req["units"] = sorted(set(req["units"]))
        req["symlinks"] = sorted(set(req["symlinks"]))
        try:
            doc = runner.probe(req["ssh"], req, timeout=ssh_timeout)
        except Exception as exc:
            exc_disp = _format_probe_exception(exc)
            errors.append(f"{hk}: {exc_disp}")
            results[hk] = {"ok": False, "error": exc_disp}
        else:
            if not isinstance(doc, dict) or doc.get("error") or doc.get("ok") is not True:
                errors.append(f"{hk}: host probe returned error/unsuccessful envelope ({_format_failed_probe_envelope(doc)})")
            results[hk] = doc
    return results, errors


def cmd_status(
    cfg: dict[str, Any],
    runner: Runner,
    *,
    ring_id: str | None = None,
    ssh_timeout: int = 30,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hosts, errors = _collect_live_state(cfg, runner, mode="status", ring_id=ring_id, ssh_timeout=ssh_timeout)
    reg = registry if registry is not None else load_registry()
    exp_hc = build_host_credit_env(cfg, reg)
    return {"ok": len(errors) == 0, "errors": errors, "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=exp_hc)}


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_json_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_strict_json_float_list(raw: Any) -> list[float] | None:
    if not isinstance(raw, list):
        return None
    out: list[float] = []
    for item in raw:
        if not _is_finite_json_number(item):
            return None
        out.append(float(item))
    return out


DEFAULT_LOAD_STALE_S = 10.0  # Matches router/src/engine.rs:DEFAULT_LOAD_STALE_S
MAX_LOAD_FUTURE_SKEW_S = 30.0  # Matches router/src/engine.rs:7514 (-30.0..=stale_s)
DEFAULT_DIAG_TTL_HOURS = 72  # Matches router/src/diag.rs:DEFAULT_DIAG_TTL_HOURS
DEFAULT_DIAG_MAX_MIB = 2048  # Matches router/src/diag.rs:DEFAULT_DIAG_MAX_MIB
DIAG_EXPIRE_FIRST_RUN_GRACE_S = 180.0  # OnBootSec=2m + RandomizedDelaySec=15s + 45s safety margin
DIAG_EXPIRE_MAX_SWEEP_AGE_S = 900.0  # 3x OnUnitActiveSec=5m cadence
DIAG_EXPIRE_MAX_FUTURE_SKEW_S = 30.0


def _parse_engine_gen(val: Any) -> int | None:
    """Exact mirror of router/src/engine.rs:parse_engine_gen (non-zero u64 or 1..16 hex string)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val if 1 <= val <= ((1 << 64) - 1) else None
    if isinstance(val, str) and 1 <= len(val) <= 16 and all(c in "0123456789abcdefABCDEF" for c in val):
        n = int(val, 16)
        return n if n != 0 else None
    return None


def _is_scheduled_elapse(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip()) and val.strip().lower() not in ("0", "@0", "n/a", "infinity", "0s")


def _parse_rank_at_unix_s(val: Any) -> float | None:
    if _is_finite_json_number(val):
        return float(val)
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return None
        ts = dt.timestamp()
        return ts if math.isfinite(ts) else None
    return None


def _verify_load_hosts_and_credit(
    rid: str,
    ring: dict[str, Any],
    lbody: dict[str, Any],
    floor_mib: int,
    failures: list[str],
    *,
    probe_unix_ts: Any,
    load_stale_secs: float = DEFAULT_LOAD_STALE_S,
) -> None:
    want_keys = [n["load_key"] for n in sorted(ring["nodes"], key=lambda x: int(x["rank"]))]
    hosts_list = lbody.get("hosts")
    if not isinstance(hosts_list, list) or len(hosts_list) != len(want_keys):
        failures.append(f"{rid}: /health/load hosts missing or wrong count (expected {len(want_keys)} ranks)")
        return
    wall_ts = float(probe_unix_ts) if _is_finite_json_number(probe_unix_ts) else None
    if wall_ts is None:
        failures.append(f"{rid}: missing/invalid probe_unix_ts ({_redact_diag_val(probe_unix_ts)!r}) for rank freshness verification")
    floor_gib = float(floor_mib) / 1024.0
    want_key_set = set(want_keys)
    seen_keys: list[str] = []
    host_credits: list[float] = []
    for entry in hosts_list:
        if not isinstance(entry, dict) or not isinstance(entry.get("host"), str):
            failures.append(f"{rid}: /health/load malformed host snapshot entry ({type(entry).__name__})")
            return
        hk = entry["host"]
        hk_disp = _redact_unconfigured_load_key(hk, want_key_set)
        seen_keys.append(hk)
        if entry.get("fresh") is not True:
            failures.append(f"{rid}: /health/load rank '{hk_disp}' snapshot not fresh ({_redact_diag_val(entry.get('fresh'))!r})")
        at_s = _parse_rank_at_unix_s(entry.get("at"))
        if at_s is None:
            failures.append(f"{rid}: /health/load rank '{hk_disp}' missing or malformed 'at' timestamp ({_redact_diag_val(entry.get('at'))!r})")
        elif wall_ts is not None:
            age_s = wall_ts - at_s
            if age_s > load_stale_secs:
                failures.append(
                    f"{rid}: /health/load rank '{hk_disp}' timestamp stale (age={age_s:.2f}s > load_stale_secs={load_stale_secs:.2f}s)"
                )
            elif age_s < -MAX_LOAD_FUTURE_SKEW_S:
                failures.append(
                    f"{rid}: /health/load rank '{hk_disp}' timestamp skewed into future (age={age_s:.2f}s < -{MAX_LOAD_FUTURE_SKEW_S:.1f}s)"
                )
        avail = entry.get("mem_avail_gib")
        credit = entry.get("mem_credit_gib")
        if not _is_finite_json_number(avail) or not _is_finite_json_number(credit):
            failures.append(
                f"{rid}: /health/load rank '{hk_disp}' non-numeric/missing memory or credit "
                f"({_redact_diag_val(avail)!r}, {_redact_diag_val(credit)!r})"
            )
            continue
        avail_f = float(avail)
        credit_f = float(credit)
        if avail_f < floor_gib:
            failures.append(f"{rid}: /health/load rank '{hk_disp}' mem_avail_gib={avail_f:.3f} < floor {floor_gib:.3f}")
        if credit_f < MIN_COLD_CREDIT_GIB:
            failures.append(
                f"{rid}: /health/load rank '{hk_disp}' mem_credit_gib={credit_f:.4f} < minimum cold request headroom {MIN_COLD_CREDIT_GIB:.4f}"
            )
        host_credits.append(credit_f)
    if seen_keys != want_keys or len(set(seen_keys)) != len(want_keys):
        seen_disp = [_redact_unconfigured_load_key(k, want_key_set) for k in seen_keys]
        failures.append(f"{rid}: /health/load rank keys {seen_disp!r} != rank-ordered configured {want_keys!r}")
    min_c = lbody.get("min_mem_credit_gib")
    if not _is_finite_json_number(min_c):
        failures.append(f"{rid}: min_mem_credit_gib={_redact_diag_val(min_c)!r} is null or non-numeric")
    else:
        min_cf = float(min_c)
        if min_cf < MIN_COLD_CREDIT_GIB:
            failures.append(
                f"{rid}: min_mem_credit_gib={min_cf:.4f} < minimum cold request headroom {MIN_COLD_CREDIT_GIB:.4f}"
            )
        if host_credits and abs(min_cf - min(host_credits)) > 1e-4:
            failures.append(f"{rid}: min_mem_credit_gib={min_cf} disagrees with hosts minimum {min(host_credits)}")


def _verify_vision_response(rid: str, vmode: str, vis_r: dict[str, Any], failures: list[str]) -> None:
    status = vis_r.get("status")
    body = vis_r.get("body")
    body_safe = _project_safe_vision_body(body)
    if status != 200 or not isinstance(body, dict):
        failures.append(f"{rid}: /health/vision invalid for vision.mode={vmode!r} (status={status!r}, body={body_safe!r})")
        return
    if vmode == "external":
        if body.get("external_vision") is not True or body.get("ready") is not True or body.get("vision_enabled") is not True:
            failures.append(
                f"{rid}: external /health/vision requires external_vision=true, ready=true, vision_enabled=true; got {body_safe!r}"
            )
    elif vmode == "builtin":
        if body.get("external_vision") is not False or body.get("ready") is not True or body.get("vision_enabled") is not True:
            failures.append(
                f"{rid}: builtin /health/vision requires external_vision=false, ready=true, vision_enabled=true; got {body_safe!r}"
            )
    elif vmode == "off":
        if body.get("external_vision") is not False or body.get("ready") is not False or body.get("vision_enabled") is not False:
            failures.append(
                f"{rid}: off /health/vision requires external_vision=false, ready=false, vision_enabled=false; got {body_safe!r}"
            )


def _validate_strict_workers_json_types(got_wj: Any) -> str | None:
    """Enforce strict JSON types matching router/src/server.rs:11005-11036 (reject bools in verified_rdp_tiers!)."""
    if not isinstance(got_wj, list):
        return "WORKERS_JSON must be a JSON array"
    for idx, item in enumerate(got_wj):
        if not isinstance(item, dict):
            return f"WORKERS_JSON[{idx}] must be a JSON object"
        if not isinstance(item.get("id"), str) or not isinstance(item.get("url"), str):
            return f"WORKERS_JSON[{idx}] requires string 'id' and 'url'"
        eh = item.get("expected_hosts")
        if eh is not None and (not isinstance(eh, list) or not all(isinstance(h, str) for h in eh)):
            return f"WORKERS_JSON[{idx}].expected_hosts must be a list of strings"
        if "verified_rdp_tiers" in item and item["verified_rdp_tiers"] is not None:
            if _parse_strict_json_float_list(item["verified_rdp_tiers"]) is None:
                return f"WORKERS_JSON[{idx}].verified_rdp_tiers must be a list of finite numbers (booleans forbidden)"
    return None


def _verify_engine_auth_models(label: str, eauth: dict[str, Any], want_models: list[str], failures: list[str]) -> bool:
    dup_cnt = eauth.get("duplicate_model_count")
    if isinstance(dup_cnt, int) and dup_cnt > 0:
        failures.append(f"{label}: /v1/models returned {dup_cnt} duplicate model ID(s)")
        return False
    if "models_match_expected" in eauth and eauth.get("models_match_expected") is not True:
        failures.append(
            f"{label}: /v1/models catalog mismatch "
            f"(missing={eauth.get('missing_model_count')!r}, unexpected={eauth.get('unexpected_model_count')!r}, duplicates={dup_cnt!r})"
        )
        return False
    got_mods = eauth.get("models")
    if (
        not isinstance(got_mods, list)
        or not all(isinstance(m, str) for m in got_mods)
        or len(got_mods) != len(set(got_mods))
        or sorted(got_mods) != want_models
    ):
        failures.append(
            f"{label}: authenticated /v1/models catalog mismatch (expected_count={len(want_models)}, got_count={len(got_mods) if isinstance(got_mods, list) else None!r})"
        )
        return False
    return True


def _check_worker_telemetry_types(
    pfx: str,
    ring: dict[str, Any],
    w: dict[str, Any],
    failures: list[str],
) -> bool:
    """Validate router worker integer counters & contract types independently of RDP enablement (router/src/engine.rs:3625-3627, 3709-3710)."""
    rid = ring["id"]
    ok_tel = True
    for cname in ("active_slots", "queued_reqs"):
        cv = w.get(cname)
        if not _is_strict_int(cv) or cv < 0 or cv > ((1 << 64) - 1):
            failures.append(f"{pfx}: ring '{rid}' /workers.{cname}={_redact_diag_val(cv)!r} is missing or not a valid u64 integer")
            ok_tel = False
    want_ms = int(ring["max_slots"])
    got_ms = w.get("max_slots")
    if not _is_strict_int(got_ms) or got_ms != want_ms:
        failures.append(f"{pfx}: ring '{rid}' /workers.max_slots={_redact_diag_val(got_ms)!r} != configured integer {want_ms}")
        ok_tel = False
    for rname in ("rdp_selector_contract", "last_confirmed_rdp_selector_contract"):
        rv = w.get(rname)
        if not _is_strict_int(rv) or rv < 0 or rv > ((1 << 32) - 1):
            failures.append(f"{pfx}: ring '{rid}' /workers.{rname}={_redact_diag_val(rv)!r} is missing or not a valid u32 integer")
            ok_tel = False
    return ok_tel


def _check_worker_rdp_v2_transport(
    pfx: str,
    ring: dict[str, Any],
    w: dict[str, Any],
    w_inst: str | None,
    failures: list[str],
) -> bool:
    ok_tel = _check_worker_telemetry_types(pfx, ring, w, failures)
    if not (ring.get("rdp") or {}).get("enabled"):
        return ok_tel
    rid = ring["id"]
    ok_rdp = ok_tel
    if w.get("v2_transport_verified") is not True:
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' router v2_transport_verified={_redact_diag_val(w.get('v2_transport_verified'))!r} != true "
            "(explicit RDP overrides cannot route without verified v2 transport)"
        )
        ok_rdp = False
    if w_inst and w.get("v2_transport_verified_instance") != w_inst:
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' v2_transport_verified_instance={_redact_diag_val(w.get('v2_transport_verified_instance'))!r} "
            f"!= current instance {w_inst!r}"
        )
        ok_rdp = False
    if w.get("v2_handshake_transport_veto") is not False:
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' has active v2_handshake_transport_veto={_redact_diag_val(w.get('v2_handshake_transport_veto'))!r}"
        )
        ok_rdp = False
    w_rsc = w.get("rdp_selector_contract")
    w_lrsc = w.get("last_confirmed_rdp_selector_contract")
    if (
        not _is_strict_int(w_rsc)
        or w_rsc != fc.RDP_SELECTOR_CONTRACT
        or not _is_strict_int(w_lrsc)
        or w_lrsc != fc.RDP_SELECTOR_CONTRACT
    ):
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' router rdp_selector_contract={_redact_diag_val(w_rsc)!r}/"
            f"last_confirmed={_redact_diag_val(w_lrsc)!r} != integer 2"
        )
        ok_rdp = False
    if w.get("has_seen_authoritative_rdp_allow") is not True or w.get("rdp_tiers_source") != "authoritative_load":
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' lacks authoritative RDP load telemetry "
            f"(has_seen_authoritative_rdp_allow={_redact_diag_val(w.get('has_seen_authoritative_rdp_allow'))!r}, rdp_tiers_source={_redact_diag_val(w.get('rdp_tiers_source'))!r})"
        )
        ok_rdp = False
    if w.get("uncertain_safety") is not False or w.get("uncertain_tier_safety") is not False:
        failures.append(
            f"{pfx}: RDP-enabled ring '{rid}' has unresolved safety uncertainty "
            f"(uncertain_safety={_redact_diag_val(w.get('uncertain_safety'))!r}, uncertain_tier_safety={_redact_diag_val(w.get('uncertain_tier_safety'))!r})"
        )
        ok_rdp = False
    want_nz_tiers = sorted({float(t) for t in ((ring.get("rdp") or {}).get("verified_tiers") or []) if float(t) != 0.0})
    cov = w.get("coverage_snapshot") if isinstance(w.get("coverage_snapshot"), dict) else {}
    if want_nz_tiers:
        if cov.get("had_confirmed_v2") is not True:
            failures.append(f"{pfx}: RDP-enabled ring '{rid}' coverage_snapshot.had_confirmed_v2={_redact_diag_val(cov.get('had_confirmed_v2'))!r} != true")
            ok_rdp = False
        got_prot = _parse_strict_json_float_list(cov.get("protected_tiers"))
        if got_prot is None or not all(t in got_prot for t in want_nz_tiers):
            failures.append(
                f"{pfx}: RDP-enabled ring '{rid}' router coverage_snapshot.protected_tiers={_redact_diag_val(cov.get('protected_tiers'))!r} "
                f"does not cover configured verified_tiers {want_nz_tiers!r}"
            )
            ok_rdp = False
    return ok_rdp


def cmd_verify(
    cfg: dict[str, Any],
    registry: dict[str, Any],
    runner: Runner,
    *,
    ring_id: str | None = None,
    expected_release_id: str | None = None,
    expected_router_release_id: str | None = None,
    expected_safety_store_id: str | None = None,
    off_pool: bool = False,
    also_excluded_rings: list[str] | tuple[str, ...] | set[str] | None = None,
    expected_stop_fence_op_id: str | None = None,
    allow_maintenance_fence: bool = False,
    allow_stale_quarantine: bool = False,
    smoke: bool = False,
    ssh_timeout: int = 30,
) -> dict[str, Any]:
    if expected_release_id is not None and not RELEASE_ID_RE.match(expected_release_id):
        raise FleetError(f"invalid --expected-release-id {expected_release_id!r}")
    if expected_router_release_id is not None and not RELEASE_ID_RE.match(expected_router_release_id):
        raise FleetError(f"invalid --expected-router-release-id {expected_router_release_id!r}")
    if expected_safety_store_id is not None and not fc.HEX_32_RE.match(expected_safety_store_id):
        raise FleetError(f"invalid --expected-safety-store-id {expected_safety_store_id!r}: expected 32 lowercase hex chars")
    router = cfg.get("router") or {}
    extra_excl = list(dict.fromkeys(also_excluded_rings or ()))
    if extra_excl:
        if not off_pool:
            raise FleetError("--also-excluded-ring requires --off-pool")
        known_ids = {r["id"] for r in cfg["rings"]}
        for ex_id in extra_excl:
            if ex_id not in known_ids:
                raise FleetError(f"--also-excluded-ring unknown ring id {ex_id!r} (known: {sorted(known_ids)!r})")
            if ex_id == ring_id:
                raise FleetError(f"--also-excluded-ring {ex_id!r} duplicates --ring {ring_id!r}")
    if off_pool:
        if not ring_id:
            raise FleetError("--off-pool requires --ring <id>")
        if not router.get("enabled"):
            raise FleetError("--off-pool requires router.enabled=true")
    if expected_stop_fence_op_id is not None:
        if not off_pool:
            raise FleetError("--expected-stop-fence-op-id requires --off-pool")
        if not STOP_FENCE_OP_RE.match(expected_stop_fence_op_id):
            raise FleetError(f"invalid --expected-stop-fence-op-id {expected_stop_fence_op_id!r}")
    if allow_maintenance_fence:
        if not off_pool or not expected_stop_fence_op_id:
            raise FleetError("--allow-maintenance-fence requires both --off-pool and --expected-stop-fence-op-id")
    if allow_stale_quarantine:
        if not off_pool or not expected_stop_fence_op_id:
            raise FleetError("--allow-stale-quarantine requires both --off-pool and --expected-stop-fence-op-id")
        if not expected_router_release_id:
            raise FleetError("--allow-stale-quarantine requires --expected-router-release-id")
        if smoke:
            raise FleetError("--allow-stale-quarantine is a pre-restart router gate and cannot be combined with --smoke")

    base_dir = cfg["fleet"]["base_dir"].rstrip("/")
    verify_expected_hc = build_host_credit_env(cfg, registry)
    verify_link_pfxs, verify_exe_specs = _configured_release_prefixes(cfg)
    rings = _select_rings(cfg, ring_id)
    hosts: dict[str, Any] = {}
    failures: list[str] = []

    rhk = _host_key(router["ssh"]) if router.get("enabled") else ""
    excluded_ring_ids = ({ring_id} | set(extra_excl)) if (off_pool and ring_id) else set()
    also_excluded_ring_objs = [r for r in cfg["rings"] if r["id"] in set(extra_excl)] if (off_pool and router.get("enabled")) else []
    sibling_rings = [r for r in cfg["rings"] if r["id"] not in excluded_ring_ids] if (off_pool and router.get("enabled")) else []
    want_allowed_csv, want_startup_workers = (
        build_router_workers(
            cfg,
            bootstrap_empty=(off_pool and not sibling_rings),
            exclude_rings=(excluded_ring_ids if (off_pool and excluded_ring_ids and sibling_rings) else None),
        )
        if router.get("enabled")
        else ("", [])
    )

    def _entry_matches_target(item: Any, tid: str, want_ep: str) -> bool:
        if not isinstance(item, dict):
            return False
        wid = item.get("worker_id") or item.get("id")
        if wid == tid:
            return True
        raw_u = item.get("url") or item.get("endpoint")
        if isinstance(raw_u, str) and raw_u.strip():
            try:
                if _canonical_endpoint_key(raw_u) == want_ep:
                    return True
            except Exception:
                pass
        return False

    def _parse_nonneg_epoch(val: Any) -> int | None:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return None
        return val

    def _parse_positive_reg_gen(val: Any) -> int | None:
        """Mirror router/src/engine.rs:9061, 11280-11281 (registrations allocate positive reg_gen >= 1)."""
        if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > ((1 << 64) - 1):
            return None
        return val

    def _check_router_snapshot(
        rres_snap: dict[str, Any], *, label: str = ""
    ) -> tuple[str | None, str | None, Any, str | None, Any, dict[str, str], set[str], set[str]]:
        pfx = f"router{label} ({rhk})"
        if not isinstance(rres_snap, dict):
            failures.append(f"{pfx}: malformed router probe envelope ({_redact_diag_val(rres_snap)!r})")
            return (None, None, None, None, None, {}, set(), set())
        if rres_snap.get("error") or rres_snap.get("ok") is not True:
            failures.append(
                f"{pfx}: router probe returned error/unsuccessful envelope "
                f"(ok={_redact_diag_val(rres_snap.get('ok'))!r}, error={_redact_diag_val(rres_snap.get('error'))!r})"
            )
            return (None, None, None, None, None, {}, set(), set())
        ru = (rres_snap.get("units") or {}).get("deepseek-router.service") or {}
        if ru.get("ActiveState") != "active" or ru.get("SubState") != "running":
            failures.append(f"{pfx}: deepseek-router.service not active/running ({_redact_unit_dict(ru, verify_exe_specs)})")
        diag_expire_sig: Any = None
        if router.get("diag_capture_dir"):
            dtu = (rres_snap.get("units") or {}).get("ds-diag-expire.timer") or {}
            if dtu.get("ActiveState") != "active" or dtu.get("SubState") not in ("waiting", "running"):
                failures.append(f"{pfx}: diag_capture_dir enabled but ds-diag-expire.timer not active/scheduled ({_redact_unit_dict(dtu, verify_exe_specs)})")
            if dtu.get("UnitFileState") not in ("enabled", "static"):
                failures.append(
                    f"{pfx}: diag_capture_dir enabled but ds-diag-expire.timer UnitFileState={_redact_diag_val(dtu.get('UnitFileState'))!r} "
                    "(must be enabled/static so timer survives reboot)"
                )
            dsu = (rres_snap.get("units") or {}).get("ds-diag-expire.service") or {}
            if dsu.get("ActiveState") not in ("inactive", "activating", "active"):
                failures.append(f"{pfx}: ds-diag-expire.service unexpected ActiveState ({_redact_unit_dict(dsu, verify_exe_specs)})")
            de_aud = (rres_snap.get("router") or {}).get("diag_expire_audit")
            if not isinstance(de_aud, dict):
                failures.append(f"{pfx}: diag_capture_dir enabled but missing diag_expire_audit for ds-diag-expire.{{timer,service}}")
            else:
                want_dt_sha = hashlib.sha256(render_diag_expire_timer().encode("utf-8")).hexdigest()
                want_ds_sha = hashlib.sha256(render_diag_expire_unit(cfg).encode("utf-8")).hexdigest()
                de_t = de_aud.get("timer") if isinstance(de_aud.get("timer"), dict) else {}
                de_s = de_aud.get("service") if isinstance(de_aud.get("service"), dict) else {}
                if de_t.get("show_error") or de_t.get("fragment_error"):
                    failures.append(f"{pfx}: ds-diag-expire.timer audit error (show={de_t.get('show_error')!r}, fragment={de_t.get('fragment_error')!r})")
                if de_t.get("fragment_path") != "/etc/systemd/system/ds-diag-expire.timer":
                    failures.append(f"{pfx}: ds-diag-expire.timer FragmentPath={de_t.get('fragment_path')!r} != '/etc/systemd/system/ds-diag-expire.timer'")
                if de_t.get("fragment_sha256") != want_dt_sha:
                    failures.append(f"{pfx}: ds-diag-expire.timer unit content drifted from rendered timer")
                if de_t.get("dropin_paths"):
                    failures.append(f"{pfx}: ds-diag-expire.timer has {len(de_t['dropin_paths'])} unmanaged drop-in override(s)")
                if de_t.get("need_daemon_reload") != "no":
                    failures.append(f"{pfx}: ds-diag-expire.timer NeedDaemonReload={de_t.get('need_daemon_reload')!r} != 'no'")
                if de_t.get("unit_file_state") not in ("enabled", "static"):
                    failures.append(
                        f"{pfx}: ds-diag-expire.timer UnitFileState={de_t.get('unit_file_state')!r} != 'enabled'/'static'"
                    )
                if de_t.get("active_state") != "active" or de_t.get("sub_state") not in ("waiting", "running"):
                    failures.append(
                        f"{pfx}: ds-diag-expire.timer ActiveState/SubState={de_t.get('active_state')!r}/{de_t.get('sub_state')!r} != active/(waiting|running)"
                    )
                if de_t.get("triggers") != "ds-diag-expire.service":
                    failures.append(f"{pfx}: ds-diag-expire.timer Triggers={de_t.get('triggers')!r} != 'ds-diag-expire.service'")
                timer_has_next_elapse = _is_scheduled_elapse(de_t.get("next_elapse_monotonic")) or _is_scheduled_elapse(
                    de_t.get("next_elapse_realtime")
                )
                if not timer_has_next_elapse:
                    failures.append(
                        f"{pfx}: ds-diag-expire.timer has no scheduled next elapse "
                        f"(NextElapseUSecMonotonic={de_t.get('next_elapse_monotonic')!r}, NextElapseUSecRealtime={de_t.get('next_elapse_realtime')!r})"
                    )
                if de_s.get("show_error") or de_s.get("fragment_error"):
                    failures.append(f"{pfx}: ds-diag-expire.service audit error (show={de_s.get('show_error')!r}, fragment={de_s.get('fragment_error')!r})")
                if de_s.get("fragment_path") != "/etc/systemd/system/ds-diag-expire.service":
                    failures.append(f"{pfx}: ds-diag-expire.service FragmentPath={de_s.get('fragment_path')!r} != '/etc/systemd/system/ds-diag-expire.service'")
                if de_s.get("fragment_sha256") != want_ds_sha:
                    failures.append(f"{pfx}: ds-diag-expire.service unit content drifted from rendered service (stale dir/TTL?)")
                if de_s.get("dropin_paths"):
                    failures.append(f"{pfx}: ds-diag-expire.service has {len(de_s['dropin_paths'])} unmanaged drop-in override(s)")
                if de_s.get("need_daemon_reload") != "no":
                    failures.append(f"{pfx}: ds-diag-expire.service NeedDaemonReload={de_s.get('need_daemon_reload')!r} != 'no'")
                if de_s.get("exec_start_count") != 1 or de_s.get("exec_path_matches_expected") is not True or de_s.get("exec_argv_matches_expected") is not True:
                    failures.append(
                        f"{pfx}: ds-diag-expire.service loaded ExecStart drifted from rendered --diag-sweep-once args "
                        f"(count={de_s.get('exec_start_count')!r}, path_ok={de_s.get('exec_path_matches_expected')!r}, argv_ok={de_s.get('exec_argv_matches_expected')!r})"
                    )
                svc_active = de_s.get("active_state")
                if svc_active not in ("inactive", "activating", "active") or de_s.get("result") != "success" or de_s.get("exec_main_status") != "0":
                    failures.append(
                        f"{pfx}: ds-diag-expire.service most recent sweep failed or lacks explicit success status "
                        f"(ActiveState={svc_active!r}, Result={de_s.get('result')!r}, ExecMainStatus={de_s.get('exec_main_status')!r})"
                    )
                probe_ts = rres_snap.get("probe_unix_ts")
                wall_r_ts = float(probe_ts) if _is_finite_json_number(probe_ts) else None
                if wall_r_ts is None:
                    failures.append(f"{pfx}: missing/invalid probe_unix_ts ({probe_ts!r}) for ds-diag-expire recency check")
                else:
                    last_exit_s = de_s.get("last_exit_unix_s")
                    last_start_s = de_s.get("last_start_unix_s")
                    active_enter_s = de_t.get("active_enter_unix_s")
                    has_exit = _is_finite_json_number(last_exit_s) and float(last_exit_s) > 0.0
                    has_start = _is_finite_json_number(last_start_s) and float(last_start_s) > 0.0
                    has_enter = _is_finite_json_number(active_enter_s) and float(active_enter_s) > 0.0
                    if has_exit:
                        sweep_age = wall_r_ts - float(last_exit_s)
                        if sweep_age > DIAG_EXPIRE_MAX_SWEEP_AGE_S:
                            failures.append(
                                f"{pfx}: ds-diag-expire.service last completed sweep is stale "
                                f"(age={sweep_age:.1f}s > max={DIAG_EXPIRE_MAX_SWEEP_AGE_S:.0f}s)"
                            )
                        elif sweep_age < -DIAG_EXPIRE_MAX_FUTURE_SKEW_S:
                            failures.append(
                                f"{pfx}: ds-diag-expire.service ExecMainExitTimestamp skewed into future "
                                f"(age={sweep_age:.1f}s < -{DIAG_EXPIRE_MAX_FUTURE_SKEW_S:.0f}s)"
                            )
                    elif svc_active in ("activating", "active") and has_start:
                        run_age = wall_r_ts - float(last_start_s)
                        if run_age > DIAG_EXPIRE_MAX_SWEEP_AGE_S or run_age < -DIAG_EXPIRE_MAX_FUTURE_SKEW_S:
                            failures.append(
                                f"{pfx}: ds-diag-expire.service in-flight sweep timestamp out of bounds (age={run_age:.1f}s)"
                            )
                    elif has_enter:
                        enter_age = wall_r_ts - float(active_enter_s)
                        if enter_age > DIAG_EXPIRE_FIRST_RUN_GRACE_S:
                            failures.append(
                                f"{pfx}: ds-diag-expire.service has never completed a sweep after timer activation "
                                f"(timer_age={enter_age:.1f}s > grace={DIAG_EXPIRE_FIRST_RUN_GRACE_S:.0f}s)"
                            )
                        elif enter_age < -DIAG_EXPIRE_MAX_FUTURE_SKEW_S:
                            failures.append(
                                f"{pfx}: ds-diag-expire.timer ActiveEnterTimestamp skewed into future (age={enter_age:.1f}s)"
                            )
                    else:
                        failures.append(
                            f"{pfx}: ds-diag-expire.service has no completed sweep timestamp and timer lacks valid ActiveEnterTimestamp"
                        )
                diag_expire_sig = (
                    de_t.get("fragment_sha256"),
                    de_t.get("unit_file_state"),
                    de_t.get("active_state"),
                    de_t.get("sub_state"),
                    bool(timer_has_next_elapse),
                    de_s.get("fragment_sha256"),
                    de_s.get("result"),
                    de_s.get("exec_main_status"),
                )
        router_cur = f"{base_dir}/router/current"
        router_rel_prefix = f"{base_dir}/router/releases/"
        got_r_link = (rres_snap.get("links") or {}).get(router_cur)
        got_r_exe = ru.get("proc_exe")
        got_r_link_disp = _redact_release_link(got_r_link, verify_link_pfxs)
        got_r_exe_disp = _redact_release_exe(got_r_exe, verify_exe_specs)
        if expected_router_release_id:
            want_r_dir = f"{router_rel_prefix}{expected_router_release_id}"
            if got_r_link != want_r_dir:
                failures.append(f"{pfx}: current symlink={got_r_link_disp!r} != {want_r_dir!r}")
            want_r_exe = f"{want_r_dir}/bin/deepseek-router"
            if got_r_exe != want_r_exe:
                failures.append(f"{pfx}: /proc/pid/exe={got_r_exe_disp!r} != {want_r_exe!r}")
        else:
            if _extract_release_dir_id(got_r_link, router_rel_prefix) is None:
                failures.append(
                    f"{pfx}: current symlink={got_r_link_disp!r} is missing or not a valid release under {router_rel_prefix!r}"
                )
            elif got_r_exe != f"{got_r_link}/bin/deepseek-router":
                failures.append(
                    f"{pfx}: running /proc/pid/exe={got_r_exe_disp!r} != resolved current executable {got_r_link + '/bin/deepseek-router'!r} "
                    "(restart would launch a different unverified router binary)"
                )

        r_out = rres_snap.get("router") or {}
        raw_rpid = ru.get("MainPID")
        rpid_int = int(raw_rpid) if isinstance(raw_rpid, str) and raw_rpid.isdigit() and int(raw_rpid) > 0 else None
        data_inodes = _verify_listener_ownership(
            f"{pfx} data port",
            r_out.get("data_listener"),
            want_host=router["data_host"],
            want_port=int(router["data_port"]),
            want_pid=rpid_int,
            failures=failures,
        )
        admin_inodes = _verify_listener_ownership(
            f"{pfx} admin port",
            r_out.get("admin_listener"),
            want_host=router["admin_host"],
            want_port=int(router["admin_port"]),
            want_pid=rpid_int,
            failures=failures,
        )

        # Verify installed startup workers.env, host-credit.env, router-lane-key.env, client_keys, and cp_keys
        # (exact key sets, duplicate/invalid-value rejection, zero raw value echoing in failures)!
        parsed_startup_workers: list[dict[str, Any]] | None = None
        wenv = r_out.get("workers_env")
        wenv_meta = r_out.get("workers_env_meta")
        if not isinstance(wenv, dict) or r_out.get("workers_env_error"):
            failures.append(f"{pfx}: failed to read installed workers_env_file ({_redact_diag_val(r_out.get('workers_env_error'))})")
        else:
            if not isinstance(wenv_meta, dict):
                failures.append(f"{pfx}: missing workers_env_meta for duplicate/unexpected key audit")
            else:
                if wenv_meta.get("unexpected_keys"):
                    failures.append(f"{pfx}: installed workers.env sets unexpected keys {_redact_env_key_list(wenv_meta['unexpected_keys'])!r}")
                if wenv_meta.get("invalid_value_keys"):
                    failures.append(f"{pfx}: installed workers.env has invalid/redacted values for key(s) {_redact_env_key_list(wenv_meta['invalid_value_keys'])!r}")
                if wenv_meta.get("duplicate_keys"):
                    failures.append(f"{pfx}: installed workers.env has duplicate assignments {_redact_env_key_list(wenv_meta['duplicate_keys'])!r}")
                if wenv_meta.get("malformed_lines"):
                    failures.append(f"{pfx}: installed workers.env has {_redact_diag_val(wenv_meta['malformed_lines'])} malformed line(s)")
            raw_allowed = wenv.get("ALLOWED_WORKER_URLS", "")
            got_allowed = sorted(u.strip() for u in str(raw_allowed).split(",") if u.strip())
            want_allowed = sorted(u.strip() for u in want_allowed_csv.split(",") if u.strip())
            if got_allowed != want_allowed:
                failures.append(
                    f"{pfx}: installed workers.env ALLOWED_WORKER_URLS mismatch "
                    f"(expected_count={len(want_allowed)}, actual_count={len(got_allowed)}, actual_sha16={_redacted_digest(raw_allowed)})"
                )
            raw_wj = wenv.get("WORKERS_JSON")
            if not isinstance(raw_wj, str):
                failures.append(f"{pfx}: installed workers.env missing WORKERS_JSON")
            elif raw_wj == "<redacted_invalid_value>":
                failures.append(f"{pfx}: installed workers.env WORKERS_JSON failed remote schema validation (value redacted)")
            else:
                try:
                    got_wj = json.loads(raw_wj)
                except Exception:
                    failures.append(
                        f"{pfx}: installed workers.env WORKERS_JSON invalid JSON (actual_sha16={_redacted_digest(raw_wj)})"
                    )
                else:
                    type_err = _validate_strict_workers_json_types(got_wj)
                    if type_err:
                        failures.append(f"{pfx}: installed workers.env {type_err}")
                    else:
                        parsed_startup_workers = got_wj
                        if got_wj != want_startup_workers:
                            failures.append(
                                f"{pfx}: installed workers.env WORKERS_JSON mismatch "
                                f"(expected_ids={[w['id'] for w in want_startup_workers]!r}, actual_sha16={_redacted_digest(raw_wj)})"
                            )
            if not router.get("diag_capture_dir"):
                bad_diag_keys = sorted(k for k in wenv if k.startswith("ROUTER_DIAG_"))
                if isinstance(wenv_meta, dict):
                    bad_diag_keys = sorted(
                        set(bad_diag_keys) | {k for k in (wenv_meta.get("unexpected_keys") or []) if str(k).startswith("ROUTER_DIAG_")}
                    )
                if bad_diag_keys:
                    failures.append(f"{pfx}: installed workers.env sets forbidden diagnostic vars {_redact_env_key_list(bad_diag_keys)!r}")

        expected_hc = build_host_credit_env(cfg, registry)
        extra_hc_known = set(expected_hc.keys())
        rhc = r_out.get("host_credit_env")
        if not isinstance(rhc, dict) or not rhc.get("exists"):
            failures.append(f"{pfx}: missing or unreadable host-credit.env ({_redact_diag_val(rhc.get('error')) if isinstance(rhc, dict) else None!r})")
        else:
            if rhc.get("unexpected_keys"):
                failures.append(f"{pfx}: router host-credit.env sets unexpected keys {_redact_env_key_list(rhc['unexpected_keys'], extra_known=extra_hc_known)!r}")
            if rhc.get("invalid_value_keys"):
                failures.append(f"{pfx}: router host-credit.env has invalid/redacted values for key(s) {_redact_env_key_list(rhc['invalid_value_keys'], extra_known=extra_hc_known)!r}")
            if rhc.get("duplicate_keys"):
                failures.append(f"{pfx}: router host-credit.env has duplicate assignments {_redact_env_key_list(rhc['duplicate_keys'], extra_known=extra_hc_known)!r}")
            if rhc.get("malformed_lines"):
                failures.append(f"{pfx}: router host-credit.env has {_redact_diag_val(rhc['malformed_lines'])} malformed line(s)")
            got_rhc = rhc.get("values") if isinstance(rhc.get("values"), dict) else {}
            if got_rhc != expected_hc:
                diff_ks = sorted(k for k in (set(expected_hc) | set(got_rhc)) if got_rhc.get(k) != expected_hc.get(k))
                failures.append(
                    f"{pfx}: router host-credit.env values mismatch on key(s) {_redact_env_key_list(diff_ks, extra_known=extra_hc_known)!r} (expected {expected_hc!r})"
                )

        snap_lane_sha: str | None = None
        lk_chk = r_out.get("lane_key_env_check")
        if not isinstance(lk_chk, dict) or not (lk_chk.get("exists") and lk_chk.get("mode_ok") and lk_chk.get("valid")):
            failures.append(f"{pfx}: router lane_key_env invalid for restart ({_redact_key_check_summary(lk_chk)})")
        else:
            if lk_chk.get("unexpected_keys"):
                failures.append(f"{pfx}: router lane_key_env sets unexpected keys {_redact_env_key_list(lk_chk['unexpected_keys'])!r}")
            if lk_chk.get("duplicate_keys"):
                failures.append(f"{pfx}: router lane_key_env has duplicate keys {_redact_env_key_list(lk_chk['duplicate_keys'])!r}")
            raw_lsha = lk_chk.get("secret_sha256")
            if isinstance(raw_lsha, str) and fc.HEX_64_RE.match(raw_lsha):
                snap_lane_sha = raw_lsha
            else:
                failures.append(f"{pfx}: router lane_key_env missing valid 64-hex secret_sha256 ({_redact_diag_val(raw_lsha)!r})")

        ck_chk = r_out.get("client_keys_check")
        if not isinstance(ck_chk, dict) or not (ck_chk.get("exists") and ck_chk.get("mode_ok") and ck_chk.get("valid")):
            failures.append(f"{pfx}: router client_keys invalid for restart ({_redact_key_check_summary(ck_chk)})")
        cp_chk = r_out.get("cp_keys_check")
        if not isinstance(cp_chk, dict) or not (cp_chk.get("exists") and cp_chk.get("mode_ok") and cp_chk.get("valid")):
            failures.append(f"{pfx}: router cp_keys invalid for restart ({_redact_key_check_summary(cp_chk)})")
        elif isinstance(lk_chk, dict) and isinstance(ck_chk, dict):
            forb_adm = set(ck_chk.get("entry_key_sha256s") or [])
            if lk_chk.get("secret_sha256"):
                forb_adm.add(lk_chk["secret_sha256"])
            cp_meta = list(cp_chk.get("cp_entries_meta") or [])
            adm_idx = next((idx for idx, ent in enumerate(cp_meta) if _is_admin_cp_entry(ent)), None)
            if adm_idx is None:
                failures.append(f"{pfx}: router cp_keys has zero role='admin' entries")
            else:
                adm_sh = cp_meta[adm_idx].get("secret_sha256")
                if (not isinstance(adm_sh, str)) or (adm_sh in forb_adm) or any(
                    (not _is_admin_cp_entry(prev)) and prev.get("secret_sha256") == adm_sh for prev in cp_meta[:adm_idx]
                ):
                    failures.append(f"{pfx}: router cp_keys first role='admin' entry is unusable (collides or shadowed)")

        # Verify loaded systemd unit matches rendered unit byte-for-byte with ZERO drop-ins, ZERO PassEnvironment,
        # unconditional UnsetEnvironment masks, verbatim ExecStart path/argv (NO normpath), and exact EnvironmentFiles!
        want_bootstrap_empty = bool(off_pool and not sibling_rings)
        want_hc_path = cfg["fleet"]["host_credit_env_file"]
        want_lane_path = router["lane_key_env"]
        want_wenv_path = router["workers_env_file"]
        want_env_seq = [want_hc_path, want_lane_path, want_wenv_path]
        exact_ef_keys_by_path = {
            want_hc_path: sorted(expected_hc.keys()),
            want_lane_path: ["LANE_API_KEY"],
            want_wenv_path: ["ALLOWED_WORKER_URLS", "WORKERS_JSON"],
        }
        smem = r_out.get("startup_membership")
        if not isinstance(smem, dict):
            failures.append(f"{pfx}: missing startup_membership telemetry for unit restart-safety verification")
        else:
            known_ef_paths = set(want_env_seq)
            if smem.get("env_files_parse_error"):
                failures.append(f"{pfx}: failed to parse loaded unit EnvironmentFiles ({_redact_diag_val(smem['env_files_parse_error'])})")
            if smem.get("need_daemon_reload") != "no":
                failures.append(
                    f"{pfx}: loaded deepseek-router.service NeedDaemonReload={_redact_diag_val(smem.get('need_daemon_reload'))!r} != 'no'"
                )
            dropins = list(smem.get("dropin_paths") or [])
            if dropins:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service has {len(dropins)} unmanaged systemd drop-in override(s)"
                )
            pass_env = list(smem.get("pass_environment") or [])
            if pass_env:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service PassEnvironment={_redact_env_key_list(pass_env, extra_known=extra_hc_known)!r} permits inherited manager overrides"
                )
            if smem.get("has_workers_json_arg") or smem.get("has_allowed_urls_arg"):
                failures.append(
                    f"{pfx}: loaded deepseek-router.service ExecStart passes overriding --workers-json/--allowed-worker-urls CLI args"
                )
            if smem.get("unset_env_assignment_count", 0) != 0:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service UnsetEnvironment contains {_redact_diag_val(smem.get('unset_env_assignment_count'))!r} forbidden assignment-form entry/entries"
                )
            if smem.get("unset_env_unknown_count", 0) != 0:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service UnsetEnvironment contains {_redact_diag_val(smem.get('unset_env_unknown_count'))!r} unknown variable name(s)"
                )
            unset_names = {str(u) for u in (smem.get("unset_env_names") or []) if "=" not in str(u)}
            unset_names.update(
                str(u) for u in ((r_out.get("diag_runtime") or {}).get("unset_environment") or []) if "=" not in str(u)
            )
            req_unset_masks = set(_MANDATORY_ROUTER_UNSET_ENV)
            if not router.get("diag_capture_dir"):
                req_unset_masks.update(_DIAG_ROUTER_UNSET_ENV)
            missing_unset = sorted(req_unset_masks - unset_names)
            if missing_unset:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service UnsetEnvironment missing mandatory startup-mode/diag masks {missing_unset!r}"
                )
            req_startup_vars = {"WORKERS_JSON", "ALLOWED_WORKER_URLS", "LANE_API_KEY"} | set(expected_hc.keys())
            bad_unset_mem = sorted(unset_names & req_startup_vars)
            if bad_unset_mem:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service UnsetEnvironment removes required startup membership/env vars {bad_unset_mem!r}"
                )
            unit_efs = [str(p) for p in (smem.get("unit_env_files") or [])]
            if unit_efs != want_env_seq:
                red_uefs = [p if p in known_ef_paths else _redact_unexpected_path(p, None) for p in unit_efs]
                failures.append(
                    f"{pfx}: loaded deepseek-router.service EnvironmentFiles={red_uefs!r} != expected exact verbatim sequence {want_env_seq!r}"
                )
            ef_entries = list(smem.get("unit_env_file_entries") or [])
            if len(ef_entries) != len(want_env_seq):
                failures.append(
                    f"{pfx}: loaded deepseek-router.service unit_env_file_entries count={len(ef_entries)} != {len(want_env_seq)}"
                )
            for entry in ef_entries:
                if isinstance(entry, dict) and entry.get("ignore_errors") is True:
                    ep_p = entry.get("path")
                    ep_p_disp = ep_p if (isinstance(ep_p, str) and ep_p in known_ef_paths) else _redact_unexpected_path(ep_p, None)
                    failures.append(
                        f"{pfx}: loaded deepseek-router.service marks required EnvironmentFile {ep_p_disp!r} optional (ignore_errors=yes)"
                    )
            unreadable_efs = list(smem.get("unreadable_env_files") or [])
            if unreadable_efs:
                red_unr = [p if (isinstance(p, str) and p in known_ef_paths) else _redact_unexpected_path(p, None) for p in unreadable_efs]
                failures.append(
                    f"{pfx}: unreadable or non-regular EnvironmentFile(s) cannot be audited for overrides: {red_unr!r}"
                )
            inline_m = list(smem.get("inline_membership_keys") or [])
            if inline_m:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service Environment= overrides startup membership keys {_redact_env_key_list(inline_m, extra_known=extra_hc_known)!r}"
                )
            bad_inline_env = sorted(
                str(k) for k in (smem.get("inline_env_keys") or []) if str(k) not in _ALLOWED_ROUTER_INLINE_ENV_KEYS
            )
            if bad_inline_env:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service Environment= sets unconfigured override keys {_redact_env_key_list(bad_inline_env, extra_known=extra_hc_known)!r}"
                )
            other_ef_m = list(smem.get("other_env_file_membership_keys") or [])
            if other_ef_m:
                failures.append(
                    f"{pfx}: other EnvironmentFile(s) override startup membership keys {_redact_env_key_list(other_ef_m, extra_known=extra_hc_known)!r}"
                )
            ef_keys_map = smem.get("env_file_keys")
            ef_dups_map = smem.get("env_file_duplicate_keys") or {}
            ef_mal_map = smem.get("env_file_malformed_lines") or {}
            if not isinstance(ef_keys_map, dict):
                failures.append(f"{pfx}: missing env_file_keys audit map for EnvironmentFile override verification")
            else:
                for req_ef, want_ks in sorted(exact_ef_keys_by_path.items()):
                    ef_ks = ef_keys_map.get(req_ef)
                    if not isinstance(ef_ks, list):
                        failures.append(f"{pfx}: missing env_file_keys audit entry for EnvironmentFile {req_ef!r}")
                    elif sorted(str(k) for k in ef_ks) != want_ks:
                        failures.append(
                            f"{pfx}: EnvironmentFile {req_ef!r} keys={_redact_env_key_list(sorted(str(k) for k in ef_ks), extra_known=extra_hc_known)!r} != exact required {want_ks!r}"
                        )
                    dups_here = ef_dups_map.get(req_ef) if isinstance(ef_dups_map, dict) else None
                    if dups_here:
                        failures.append(
                            f"{pfx}: EnvironmentFile {req_ef!r} contains duplicate key assignments {_redact_env_key_list(dups_here, extra_known=extra_hc_known)!r}"
                        )
                if isinstance(ef_mal_map, dict) and ef_mal_map:
                    red_mal_map = {
                        (k if (isinstance(k, str) and k in known_ef_paths) else _redact_unexpected_path(k, None)): _redact_diag_val(v)
                        for k, v in ef_mal_map.items()
                    }
                    failures.append(
                        f"{pfx}: loaded router EnvironmentFile(s) contain malformed lines {red_mal_map!r}"
                    )
            got_be = bool(smem.get("has_bootstrap_empty_arg", False))
            if got_be != want_bootstrap_empty:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service --bootstrap-empty={got_be!r} != expected {want_bootstrap_empty!r}"
                )
            if smem.get("has_ephemeral_state_arg"):
                failures.append(f"{pfx}: loaded deepseek-router.service ExecStart enables forbidden --allow-ephemeral-state")
            if smem.get("state_path_arg_count") != 1 or smem.get("state_path_matches_expected") is not True:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service ExecStart --state-path mismatch "
                    f"(count={smem.get('state_path_arg_count')!r}, matches_expected={smem.get('state_path_matches_expected')!r})"
                )
            pin_args = list(smem.get("safety_store_pin_args") or [])
            resolved_pin_ssid: str | None = None
            if (
                smem.get("invalid_safety_store_pin_count", 0) != 0
                or len(pin_args) != 1
                or not isinstance(pin_args[0], str)
                or not fc.HEX_32_RE.match(pin_args[0])
            ):
                failures.append(
                    f"{pfx}: loaded deepseek-router.service ExecStart missing, invalid, or ambiguous --require-existing-safety-store-id "
                    f"(valid_count={len(pin_args)}, invalid_count={smem.get('invalid_safety_store_pin_count', 0)})"
                )
            else:
                resolved_pin_ssid = pin_args[0]
                if expected_safety_store_id and resolved_pin_ssid != expected_safety_store_id:
                    failures.append(
                        f"{pfx}: loaded ExecStart --require-existing-safety-store-id={resolved_pin_ssid!r} != expected {expected_safety_store_id!r}"
                    )
            exec_cnt = smem.get("exec_start_count")
            if exec_cnt != 1:
                failures.append(f"{pfx}: loaded deepseek-router.service expected 1 ExecStart= entry, found {exec_cnt!r}")
            if smem.get("exec_path_matches_expected") is not True:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service ExecStart executable path does not match exact rendered launch spec"
                )
            if smem.get("exec_argv_matches_expected") is not True:
                failures.append(
                    f"{pfx}: loaded deepseek-router.service ExecStart argv != exact rendered launch spec "
                    f"(len={smem.get('exec_argv_len')!r}/{smem.get('expected_exec_argv_len')!r}, "
                    f"mismatch_indices={smem.get('exec_argv_mismatch_indices')!r}, "
                    f"unexpected_flags={smem.get('exec_argv_unexpected_flags')!r}, "
                    f"unknown_flags={smem.get('exec_argv_unknown_flags', 0)!r})"
                )
            pin_for_spec = expected_safety_store_id or resolved_pin_ssid
            if pin_for_spec and fc.HEX_32_RE.match(pin_for_spec):
                want_unit_sha = hashlib.sha256(
                    render_router_systemd_unit(cfg, bootstrap_empty=want_bootstrap_empty, safety_store_id=pin_for_spec).encode("utf-8")
                ).hexdigest()
                got_frag_sha = smem.get("fragment_sha256")
                if smem.get("fragment_error") or not isinstance(got_frag_sha, str) or got_frag_sha != want_unit_sha:
                    failures.append(
                        f"{pfx}: loaded deepseek-router.service FragmentPath SHA-256={got_frag_sha!r} "
                        f"(err={smem.get('fragment_error')!r}) != rendered unit SHA-256={want_unit_sha!r}"
                    )

        # Verify effective diagnostic capture settings match manifest privacy, TTL, and size limits
        diag_rt = r_out.get("diag_runtime")
        if not isinstance(diag_rt, dict):
            failures.append(f"{pfx}: missing diag_runtime telemetry for diagnostic capture verification")
        else:
            want_diag_dir = str(router.get("diag_capture_dir") or "")
            want_bodies = bool(router.get("diag_capture_bodies", False))
            cmd_dir = diag_rt.get("cmdline_capture_dir") or ""
            cmd_ev_only = bool(diag_rt.get("cmdline_events_only", False))
            cmd_ttl = diag_rt.get("cmdline_ttl_hours")
            cmd_max = diag_rt.get("cmdline_max_mib")
            env_diag = diag_rt.get("env_diag")
            unset_env = set(diag_rt.get("unset_environment") or [])
            ef_diag = list(diag_rt.get("env_file_diag_keys") or [])
            if diag_rt.get("env_diag_unknown_count", 0) != 0:
                failures.append(
                    f"{pfx}: live router process environment contains {diag_rt.get('env_diag_unknown_count')!r} unknown ROUTER_DIAG_* variable(s)"
                )
            if diag_rt.get("env_diag_invalid_count", 0) != 0:
                failures.append(
                    f"{pfx}: live router process environment contains {diag_rt.get('env_diag_invalid_count')!r} invalid/malformed ROUTER_DIAG_* value(s)"
                )
            if diag_rt.get("cmdline_invalid_count", 0) != 0:
                failures.append(
                    f"{pfx}: live router cmdline contains {diag_rt.get('cmdline_invalid_count')!r} invalid/malformed diagnostic flag value(s)"
                )
            if not want_diag_dir:
                if cmd_dir:
                    failures.append(f"{pfx}: manifest disables diag_capture_dir but live cmdline sets --diag-capture-dir={_redact_unexpected_path(cmd_dir, None)!r}")
                if not cmd_ev_only:
                    failures.append(f"{pfx}: manifest disables body capture but live cmdline omits --diag-events-only")
                if "ROUTER_DIAG_CAPTURE_DIR" in ef_diag or "ROUTER_DIAG_EXPIRE_DIR" in ef_diag:
                    failures.append(f"{pfx}: env files contain forbidden diagnostic dir keys {ef_diag!r}")
                if isinstance(env_diag, dict):
                    if env_diag.get("ROUTER_DIAG_CAPTURE_DIR") or env_diag.get("ROUTER_DIAG_EXPIRE_DIR"):
                        failures.append(
                            f"{pfx}: manifest disables diag_capture_dir but live process env enables diagnostic dir ({sorted(env_diag)})"
                        )
                elif "ROUTER_DIAG_CAPTURE_DIR" not in unset_env:
                    failures.append(
                        f"{pfx}: cannot inspect live process env ({diag_rt.get('env_diag_error')}) and unit UnsetEnvironment omits ROUTER_DIAG_CAPTURE_DIR"
                    )
            else:
                eff_dir = cmd_dir or (env_diag.get("ROUTER_DIAG_CAPTURE_DIR", "") if isinstance(env_diag, dict) else "")
                if eff_dir != want_diag_dir:
                    failures.append(f"{pfx}: effective diag_capture_dir={_redact_unexpected_path(eff_dir, want_diag_dir)!r} != manifest {want_diag_dir!r}")
                env_ev_flag = (
                    isinstance(env_diag, dict)
                    and str(env_diag.get("ROUTER_DIAG_EVENTS_ONLY", "")).lower() in ("1", "true", "yes")
                )
                eff_ev_only = cmd_ev_only or env_ev_flag
                if not want_bodies:
                    if not cmd_ev_only and not isinstance(env_diag, dict):
                        failures.append(
                            f"{pfx}: manifest requires diag_capture_bodies=false, live cmdline omits --diag-events-only, and process env is unreadable"
                        )
                    elif not eff_ev_only:
                        failures.append(f"{pfx}: manifest requires diag_capture_bodies=false but live router lacks effective events-only mode")
                elif eff_ev_only:
                    failures.append(f"{pfx}: manifest enables diag_capture_bodies=true but live router has events-only enabled")

                want_ttl = int(router.get("diag_capture_ttl_hours", DEFAULT_DIAG_TTL_HOURS))
                want_max = int(router.get("diag_capture_max_mib", DEFAULT_DIAG_MAX_MIB))
                if cmd_ttl is None and not isinstance(env_diag, dict):
                    failures.append(f"{pfx}: cannot determine effective diag_capture_ttl_hours (no CLI flag and process env unreadable)")
                else:
                    raw_ttl = cmd_ttl if cmd_ttl is not None else env_diag.get("ROUTER_DIAG_CAPTURE_TTL_HOURS")
                    try:
                        eff_ttl = int(str(raw_ttl).strip(), 10) if raw_ttl is not None else DEFAULT_DIAG_TTL_HOURS
                    except ValueError:
                        eff_ttl = -1
                    if eff_ttl != want_ttl:
                        failures.append(f"{pfx}: effective diag_capture_ttl_hours={eff_ttl!r} != manifest {want_ttl!r}")
                if cmd_max is None and not isinstance(env_diag, dict):
                    failures.append(f"{pfx}: cannot determine effective diag_capture_max_mib (no CLI flag and process env unreadable)")
                else:
                    raw_max = cmd_max if cmd_max is not None else env_diag.get("ROUTER_DIAG_CAPTURE_MAX_MIB")
                    try:
                        eff_max = int(str(raw_max).strip(), 10) if raw_max is not None else DEFAULT_DIAG_MAX_MIB
                    except ValueError:
                        eff_max = -1
                    if eff_max != want_max:
                        failures.append(f"{pfx}: effective diag_capture_max_mib={eff_max!r} != manifest {want_max!r}")

        if smoke and not off_pool and not label:
            rsm_res = r_out.get("smoke") or {}
            if not rsm_res.get("ok"):
                failures.append(
                    f"{pfx}: routed data-plane --smoke failed (check client_keys & LANE_API_KEY parity): {_redact_auth_smoke_summary(rsm_res)}"
                )
            if _select_rdp_smoke_target(rings) is not None:
                rsm_rdp = r_out.get("smoke_rdp") or {}
                if not rsm_rdp.get("ok"):
                    failures.append(
                        f"{pfx}: routed RDP v2 override --smoke failed (check v2 transport verification & client_keys ACL): {_redact_auth_smoke_summary(rsm_rdp)}"
                    )

        ss_doc = r_out.get("safety_store")
        if not isinstance(ss_doc, dict) or r_out.get("safety_store_error"):
            failures.append(f"{pfx}: --inspect-safety-store failed ({_redact_diag_val(r_out.get('safety_store_error'))})")
        else:
            if ss_doc.get("db_exists") is not True or ss_doc.get("safety_store_persistent") is not True:
                failures.append(
                    f"{pfx}: safety store not persistent/present (db_exists={_redact_diag_val(ss_doc.get('db_exists'))!r}, "
                    f"persistent={_redact_diag_val(ss_doc.get('safety_store_persistent'))!r})"
                )
            if ss_doc.get("active_run") is not True:
                failures.append(f"{pfx}: safety store active_run={_redact_diag_val(ss_doc.get('active_run'))!r} != true for running router")
            if ss_doc.get("store_lock_uncontested") is not False:
                failures.append(
                    f"{pfx}: safety store lock is uncontested/unknown ({_redact_diag_val(ss_doc.get('store_lock_uncontested'))!r}); "
                    "running router does not hold exclusive ownership of configured state_path"
                )
            ss_lock = r_out.get("safety_store_lock")
            if not isinstance(ss_lock, dict) or ss_lock.get("state") != "held_by_router" or ss_lock.get("held_by_router_pid") is not True:
                failures.append(
                    f"{pfx}: safety store lock inode ownership not confirmed on router MainPID ({_redact_lock_summary(ss_lock)!r}); "
                    "lock file may be missing, unreadable, uncontested, or replaced"
                )
            resolved_db = ss_doc.get("resolved_db_path")
            if not isinstance(resolved_db, str) or resolved_db != router["state_path"]:
                failures.append(
                    f"{pfx}: safety store resolved_db_path={_redact_unexpected_path(resolved_db, router['state_path'])!r} != exact configured {router['state_path']!r}"
                )
            ss_id = ss_doc.get("safety_store_id")
            if not isinstance(ss_id, str) or not fc.HEX_32_RE.match(ss_id):
                failures.append(f"{pfx}: --inspect-safety-store invalid safety_store_id={_redact_diag_val(ss_id)!r}")
            elif expected_safety_store_id and ss_id != expected_safety_store_id:
                failures.append(f"{pfx}: disk safety_store_id={ss_id!r} != expected {expected_safety_store_id!r}")

        rd = r_out.get("readiness") or {}
        rd_body_top = rd.get("body") if isinstance(rd.get("body"), dict) else None
        rd_body_safe = _project_safe_readiness_body(rd.get("body"))
        if rd_body_top is None:
            failures.append(f"{pfx}: /readiness missing or non-JSON body (status={_redact_diag_val(rd.get('status'))!r}, body={rd_body_safe!r})")
            rd_body_top = {}
        if rd_body_top.get("host_credit_live") is False:
            failures.append(
                f"{pfx}: /readiness reports host_credit_live=false (shared UMA credit ledger unavailable; router cannot serve)"
            )
        if not off_pool or sibling_rings:
            if rd.get("status") != 200 or rd_body_top.get("status") != "ready":
                failures.append(f"{pfx}: /readiness status={_redact_diag_val(rd.get('status'))!r} body={rd_body_safe!r} (expected 200 ready)")
        else:
            # Single-ring off-pool: accept ONLY the documented empty-pool 503 readiness payload (router/src/server.rs:3631-3641)
            rd_elig = rd_body_top.get("eligible")
            rd_tot = rd_body_top.get("total")
            if (
                rd.get("status") != 503
                or rd_body_top.get("status") != "not_ready"
                or isinstance(rd_elig, bool) or rd_elig != 0
                or isinstance(rd_tot, bool) or rd_tot != 0
            ):
                failures.append(
                    f"{pfx}: single-ring --off-pool /readiness expected 503 empty-pool not_ready (eligible=0, total=0, host_credit_live!=false), "
                    f"got status={_redact_diag_val(rd.get('status'))!r} body={rd_body_safe!r}"
                )
        if rd_body_top.get("draining") is not False:
            rd_draining_disp = rd_body_safe.get("draining") if isinstance(rd_body_safe, dict) else _redact_diag_val(rd_body_top.get("draining"))
            failures.append(
                f"{pfx}: /readiness draining={rd_draining_disp!r} != false (router must not be draining)"
            )

        snap_run_id: str | None = None
        snap_fence_op: str | None = None
        snap_fence_gen: Any = None
        snap_state_sig: Any = None
        snap_worker_instances: dict[str, str] = {}
        snap_live_sib_ids: set[str] = set()
        snap_registered_ids: set[str] = set()
        loaded_lsha: str | None = None
        wdoc = r_out.get("workers")
        if not isinstance(wdoc, dict) or not isinstance(wdoc.get("workers"), list):
            failures.append(f"{pfx}: failed to read /workers ({_redact_diag_val(r_out.get('workers_error'))})")
        else:
            raw_rid = wdoc.get("router_run_id")
            if isinstance(raw_rid, str) and raw_rid.strip():
                snap_run_id = raw_rid
            else:
                failures.append(f"{pfx}: /workers missing or empty router_run_id ({_redact_diag_val(raw_rid)!r})")
            raw_loaded_lsha = wdoc.get("loaded_lane_key_sha256")
            if not isinstance(raw_loaded_lsha, str) or not fc.HEX_64_RE.match(raw_loaded_lsha):
                failures.append(
                    f"{pfx}: /workers missing valid 64-hex loaded_lane_key_sha256 from router keystore ({_redact_diag_val(raw_loaded_lsha)!r})"
                )
            else:
                loaded_lsha = raw_loaded_lsha
                if snap_lane_sha and loaded_lsha != snap_lane_sha:
                    failures.append(
                        f"{pfx}: running router keystore loaded_lane_key_sha256={loaded_lsha[:16]} != "
                        f"on-disk lane_key_env SHA-256={snap_lane_sha[:16]} (partial key rotation / stale router keystore)"
                    )
            snap_admit_gen = _parse_nonneg_epoch(wdoc.get("admit_generation"))
            snap_inv_epoch = _parse_nonneg_epoch(wdoc.get("inventory_epoch"))
            if snap_admit_gen is None:
                failures.append(f"{pfx}: /workers missing or malformed admit_generation ({_redact_diag_val(wdoc.get('admit_generation'))!r})")
            if snap_inv_epoch is None:
                failures.append(f"{pfx}: /workers missing or malformed inventory_epoch ({_redact_diag_val(wdoc.get('inventory_epoch'))!r})")
            if wdoc.get("draining") is not False:
                failures.append(
                    f"{pfx}: /workers draining={_redact_diag_val(wdoc.get('draining'))!r} != false (active drain lease blocks verification/re-admission)"
                )
            if wdoc.get("ephemeral_state") is not False or wdoc.get("safety_store_persistent") is not True:
                failures.append(
                    f"{pfx}: live router not using persistent safety store "
                    f"(ephemeral_state={_redact_diag_val(wdoc.get('ephemeral_state'))!r}, persistent={_redact_diag_val(wdoc.get('safety_store_persistent'))!r})"
                )
            if wdoc.get("safety_store_dirty") is not False:
                failures.append(
                    f"{pfx}: live router safety_store_dirty={_redact_diag_val(wdoc.get('safety_store_dirty'))!r} != false"
                )
            live_ssid = wdoc.get("safety_store_id")
            if not isinstance(live_ssid, str) or not fc.HEX_32_RE.match(live_ssid):
                failures.append(f"{pfx}: live /workers invalid safety_store_id={_redact_diag_val(live_ssid)!r}")
            else:
                if isinstance(ss_doc, dict) and isinstance(ss_doc.get("safety_store_id"), str) and live_ssid != ss_doc.get("safety_store_id"):
                    failures.append(
                        f"{pfx}: live safety_store_id={live_ssid!r} != disk safety_store_id={_redact_diag_val(ss_doc.get('safety_store_id'))!r}"
                    )
                if expected_safety_store_id and live_ssid != expected_safety_store_id:
                    failures.append(f"{pfx}: live safety_store_id={live_ssid!r} != expected {expected_safety_store_id!r}")
                if isinstance(smem, dict):
                    pin_args = list(smem.get("safety_store_pin_args") or [])
                    if len(pin_args) == 1 and pin_args[0] != live_ssid:
                        failures.append(
                            f"{pfx}: loaded ExecStart --require-existing-safety-store-id={_redact_diag_val(pin_args[0])!r} != live safety_store_id={live_ssid!r}"
                        )

            # Shared crash-epoch reconciliation & parity gate for BOTH in-pool and off-pool certification!
            live_uce = _parse_nonneg_epoch(wdoc.get("unclean_crash_epoch"))
            live_ure = _parse_nonneg_epoch(wdoc.get("unclean_coverage_reconciled_epoch"))
            if live_uce is None or live_ure is None:
                failures.append(
                    f"{pfx}: /workers missing or malformed crash epochs "
                    f"(unclean_crash_epoch={_redact_diag_val(wdoc.get('unclean_crash_epoch'))!r}, "
                    f"unclean_coverage_reconciled_epoch={_redact_diag_val(wdoc.get('unclean_coverage_reconciled_epoch'))!r})"
                )
            elif live_uce != live_ure:
                failures.append(
                    f"{pfx}: /workers reports unreconciled or inconsistent crash epochs "
                    f"(unclean_crash_epoch={live_uce} != unclean_coverage_reconciled_epoch={live_ure})"
                )
            if isinstance(ss_doc, dict):
                disk_uce = _parse_nonneg_epoch(ss_doc.get("unclean_crash_epoch"))
                disk_ure = _parse_nonneg_epoch(ss_doc.get("unclean_coverage_reconciled_epoch"))
                if disk_uce is None or disk_ure is None:
                    failures.append(
                        f"{pfx}: --inspect-safety-store missing or malformed crash epochs "
                        f"(unclean_crash_epoch={_redact_diag_val(ss_doc.get('unclean_crash_epoch'))!r}, "
                        f"unclean_coverage_reconciled_epoch={_redact_diag_val(ss_doc.get('unclean_coverage_reconciled_epoch'))!r})"
                    )
                elif disk_uce != disk_ure:
                    failures.append(
                        f"{pfx}: --inspect-safety-store reports unreconciled or inconsistent crash epochs "
                        f"(unclean_crash_epoch={disk_uce} != unclean_coverage_reconciled_epoch={disk_ure})"
                    )
                elif live_uce is not None and live_ure is not None and (disk_uce != live_uce or disk_ure != live_ure):
                    failures.append(
                        f"{pfx}: live /workers crash epochs ({live_uce}/{live_ure}) != "
                        f"disk --inspect-safety-store crash epochs ({disk_uce}/{disk_ure})"
                    )

            # Shared identifier / endpoint / guard-entry redactors (NEVER disclose unconfigured IDs/URLs/hosts in failures!)
            known_ring_ids, known_ring_eps = _configured_ring_allowsets(cfg)
            known_load_keys = _configured_load_keys(cfg)
            known_model_ids = _configured_model_ids(cfg)

            def _redact_id(raw_val: Any) -> Any:
                return _redact_unconfigured_id(raw_val, known_ring_ids)

            def _redact_ep(raw_val: Any) -> Any:
                return _redact_unconfigured_ep(raw_val, known_ring_eps)

            def _redact_entry(ent: Any) -> Any:
                return _redact_guard_entry(ent, known_ring_ids, known_ring_eps, known_load_keys, known_model_ids)

            def _redact_hosts_list(raw_eh: Any) -> Any:
                if isinstance(raw_eh, list):
                    return [_redact_unconfigured_load_key(h, known_load_keys) for h in raw_eh]
                return f"<redacted_non_list_hosts:{type(raw_eh).__name__}>" if raw_eh is not None else None

            # Verify live /workers.allowed_worker_urls matches expected exact normalized URL set
            want_allowed_exact = sorted({_normalize_exact_worker_url(u) for u in want_allowed_csv.split(",") if u.strip()})
            live_allowed_raw = wdoc.get("allowed_worker_urls")
            if not isinstance(live_allowed_raw, list) or any(not isinstance(u, str) for u in live_allowed_raw):
                failures.append(f"{pfx}: /workers missing or malformed allowed_worker_urls list")
            else:
                got_allowed_exact = sorted(live_allowed_raw)
                if got_allowed_exact != want_allowed_exact:
                    red_got_allowed = [_redact_ep(u) for u in got_allowed_exact]
                    failures.append(
                        f"{pfx}: live /workers allowed_worker_urls={red_got_allowed!r} != expected exact normalized "
                        f"{want_allowed_exact!r} (restart router after updating workers.env so add/re-admission allowlist matches)"
                    )

            by_id = {w.get("id"): w for w in wdoc["workers"] if isinstance(w, dict)}

            raw_pending_deletes = wdoc.get("pending_delete_workers")
            if not isinstance(raw_pending_deletes, list) or any(not isinstance(x, str) for x in raw_pending_deletes):
                failures.append(f"{pfx}: /workers missing or malformed pending_delete_workers list for restart-safety audit")
                raw_pending_deletes = []
            pending_delete_ids: set[str] = {x for x in raw_pending_deletes if isinstance(x, str) and x}
            pending_delete_eps: set[str] = set()
            for lw in wdoc["workers"]:
                if not isinstance(lw, dict):
                    continue
                lwid = lw.get("id")
                is_deleting = (
                    (isinstance(lwid, str) and lwid in pending_delete_ids)
                    or lw.get("state") == "draining"
                    or lw.get("pending_delete_op") is not None
                    or lw.get("removal_commit_in_flight") is True
                )
                if is_deleting:
                    if isinstance(lwid, str) and lwid:
                        pending_delete_ids.add(lwid)
                    raw_u = lw.get("url")
                    if isinstance(raw_u, str) and raw_u.strip():
                        try:
                            pending_delete_eps.add(_canonical_endpoint_key(raw_u))
                        except Exception:
                            pass

            # Validate ALL projected guard-collection endpoints strictly BEFORE target matching so absent, explicit null,
            # conflicting, overlength, or malformed endpoint fields on ANY worker ID can never silently become non-matches!
            if wdoc.get("clean_shutdown_allowed") is not True:
                failures.append(
                    f"{pfx}: /workers requires clean_shutdown_allowed=true "
                    f"(got {_redact_diag_val(wdoc.get('clean_shutdown_allowed'))!r}; unresolved or uncommitted router safety state)"
                )

            def _validate_guard_collection_endpoints(
                coll_name: str,
                items: Any,
                *,
                required_key: str | None = None,
                require_any_of: tuple[str, ...] = (),
                unsettled_mode: bool = False,
            ) -> None:
                if not isinstance(items, list):
                    return
                for g_ent in items:
                    if not isinstance(g_ent, dict):
                        failures.append(f"{pfx}: {coll_name} contains non-object entry ({type(g_ent).__name__})")
                        continue
                    wid_hint = g_ent.get("worker_id") or g_ent.get("id")
                    wid_disp = _redact_id(wid_hint)
                    ukind = g_ent.get("kind") if unsettled_mode else None
                    allow_null_url = bool(
                        unsettled_mode and ukind in ("safety_store_error", "admin_write_in_flight", "retired_worker_gate_uncommitted")
                    )
                    allow_null_ep = bool(
                        unsettled_mode and ukind in ("safety_store_error", "admin_write_in_flight")
                    )
                    parsed_eps: dict[str, str] = {}
                    had_malformed = False
                    for ep_k in ("endpoint", "url"):
                        if ep_k in g_ent:
                            raw_val = g_ent[ep_k]
                            if raw_val is None:
                                if (ep_k == "url" and allow_null_url) or (ep_k == "endpoint" and allow_null_ep):
                                    continue
                                had_malformed = True
                                failures.append(
                                    f"{pfx}: {coll_name} contains explicit null {ep_k} (worker_id={wid_disp!r})"
                                )
                                continue
                            c_ep = _validate_strict_worker_url(raw_val)
                            if c_ep is None:
                                had_malformed = True
                                failures.append(
                                    f"{pfx}: {coll_name} contains malformed {ep_k} {_redact_ep(raw_val)!r} "
                                    f"(worker_id={wid_disp!r})"
                                )
                            else:
                                parsed_eps[ep_k] = c_ep
                    if len(parsed_eps) == 2 and parsed_eps["endpoint"] != parsed_eps["url"]:
                        failures.append(
                            f"{pfx}: {coll_name} contains conflicting endpoint={_redact_ep(parsed_eps['endpoint'])!r} vs "
                            f"url={_redact_ep(parsed_eps['url'])!r} (worker_id={wid_disp!r})"
                        )
                    if had_malformed:
                        continue
                    if required_key is not None:
                        if required_key not in parsed_eps:
                            failures.append(
                                f"{pfx}: {coll_name} entry missing required non-null {required_key} "
                                f"(got {_redact_ep(g_ent.get(required_key))!r}, worker_id={wid_disp!r})"
                            )
                    elif require_any_of:
                        if not any(rk in parsed_eps for rk in require_any_of):
                            failures.append(
                                f"{pfx}: {coll_name} entry missing required non-null {'/'.join(require_any_of)} "
                                f"(worker_id={wid_disp!r})"
                            )
                    elif unsettled_mode:
                        if ukind == "safety_store_error":
                            pass
                        elif ukind == "admin_write_in_flight":
                            if wid_hint is not None or parsed_eps:
                                failures.append(
                                    f"{pfx}: {coll_name} admin_write_in_flight has unexpected scoped fields ({_redact_entry(g_ent)!r})"
                                )
                        elif ukind == "retired_worker_gate_uncommitted":
                            if not parsed_eps and not (isinstance(g_ent.get("worker_id"), str) and g_ent["worker_id"].strip()):
                                failures.append(
                                    f"{pfx}: {coll_name} retired_worker_gate_uncommitted missing both endpoint and worker_id ({_redact_entry(g_ent)!r})"
                                )
                        else:
                            if not parsed_eps:
                                failures.append(
                                    f"{pfx}: {coll_name} scoped entry (kind={ukind!r}) missing required non-null url/endpoint "
                                    f"(worker_id={wid_disp!r})"
                                )

            _validate_guard_collection_endpoints("/workers.workers", wdoc.get("workers"), required_key="url")
            _validate_guard_collection_endpoints("/workers.endpoint_stop_fences", wdoc.get("endpoint_stop_fences"), required_key="endpoint")
            _validate_guard_collection_endpoints("/workers.unsettled_worker_writes", wdoc.get("unsettled_worker_writes"), unsettled_mode=True)
            _validate_guard_collection_endpoints("/workers.quarantined_startup_workers", wdoc.get("quarantined_startup_workers"), require_any_of=("url", "endpoint"))
            if isinstance(ss_doc, dict):
                _validate_guard_collection_endpoints("--inspect-safety-store active_stop_fences", ss_doc.get("active_stop_fences"), required_key="endpoint")
                _validate_guard_collection_endpoints("--inspect-safety-store pending_admit_records", ss_doc.get("pending_admit_records"), require_any_of=("url", "endpoint"))

            # Validate pending_add_ids and pending_add_endpoints unconditionally in BOTH in-pool and off-pool modes!
            pend_ids = wdoc.get("pending_add_ids")
            pend_eps = wdoc.get("pending_add_endpoints")
            pend_ids_set: set[str] = set()
            pend_canons: set[str] = set()
            if not isinstance(pend_ids, list) or not all(isinstance(x, str) for x in pend_ids):
                failures.append(f"{pfx}: /workers missing or malformed pending_add_ids field")
            else:
                pend_ids_set = set(pend_ids)
            if not isinstance(pend_eps, list):
                failures.append(f"{pfx}: /workers missing or malformed pending_add_endpoints field")
            else:
                for u in pend_eps:
                    cu = _validate_strict_worker_url(u)
                    if cu is None:
                        failures.append(
                            f"{pfx}: /workers.pending_add_endpoints contains malformed endpoint URL {_redact_ep(u)!r}"
                        )
                    else:
                        pend_canons.add(cu)

            # Build validated live-worker canonical endpoint inventory (matching router/src/server.rs:21700-21707)
            # so different-ID canonical endpoint aliases are caught on BOTH --ring and --also-excluded-ring!
            by_ep: dict[str, list[dict[str, Any]]] = {}
            for lw in wdoc["workers"]:
                if not isinstance(lw, dict):
                    continue
                lw_ep = _validate_strict_worker_url(lw.get("url"))
                if lw_ep is not None:
                    by_ep.setdefault(lw_ep, []).append(lw)

            if parsed_startup_workers is not None:
                live_fences = wdoc.get("endpoint_stop_fences")
                live_unsettled = wdoc.get("unsettled_worker_writes")
                live_quarantined = wdoc.get("quarantined_startup_workers")
                if not isinstance(live_fences, list):
                    failures.append(f"{pfx}: /workers missing endpoint_stop_fences list for startup restart-safety audit")
                    live_fences = []
                if not isinstance(live_unsettled, list):
                    failures.append(f"{pfx}: /workers missing unsettled_worker_writes list for startup restart-safety audit")
                    live_unsettled = []
                if not isinstance(live_quarantined, list):
                    failures.append(f"{pfx}: /workers missing quarantined_startup_workers list for startup restart-safety audit")
                    live_quarantined = []
                disk_fences: list[Any] = []
                disk_par: list[Any] = []
                disk_records: list[Any] = []
                if isinstance(ss_doc, dict):
                    raw_df = ss_doc.get("active_stop_fences")
                    raw_par = ss_doc.get("pending_admit_records")
                    raw_drec = ss_doc.get("records")
                    if not isinstance(raw_df, list):
                        failures.append(f"{pfx}: --inspect-safety-store missing active_stop_fences list")
                    else:
                        disk_fences = raw_df
                    if not isinstance(raw_par, list):
                        failures.append(f"{pfx}: --inspect-safety-store missing pending_admit_records list")
                    else:
                        disk_par = raw_par
                    if not isinstance(raw_drec, list):
                        failures.append(f"{pfx}: --inspect-safety-store missing records list")
                    else:
                        disk_records = raw_drec
                disk_rec_by_key: dict[tuple[str, str], dict[str, Any]] = {}
                for d_rec in disk_records:
                    if not isinstance(d_rec, dict):
                        failures.append(f"{pfx}: --inspect-safety-store records contains non-object entry ({type(d_rec).__name__})")
                        continue
                    d_wid = d_rec.get("worker_id")
                    if not isinstance(d_wid, str) or not d_wid:
                        failures.append(f"{pfx}: --inspect-safety-store records entry missing valid worker_id ({_redact_entry(d_rec)!r})")
                        continue
                    d_wid_disp = _redact_id(d_wid)
                    if "url" in d_rec and d_rec["url"] is None:
                        failures.append(f"{pfx}: --inspect-safety-store records contains explicit null url (worker_id={d_wid_disp!r})")
                        continue
                    if "endpoint" in d_rec and d_rec["endpoint"] is None:
                        failures.append(f"{pfx}: --inspect-safety-store records contains explicit null endpoint (worker_id={d_wid_disp!r})")
                        continue
                    raw_du = d_rec.get("url")
                    raw_de = d_rec.get("endpoint")
                    du_c = _validate_strict_worker_url(raw_du) if raw_du is not None else None
                    de_c = _validate_strict_worker_url(raw_de) if raw_de is not None else None
                    if (raw_du is not None and du_c is None) or (raw_de is not None and de_c is None):
                        failures.append(f"{pfx}: --inspect-safety-store records contains malformed url/endpoint (worker_id={d_wid_disp!r})")
                        continue
                    if du_c is not None and de_c is not None and du_c != de_c:
                        failures.append(
                            f"{pfx}: --inspect-safety-store records contains conflicting endpoint={_redact_ep(de_c)!r} != url={_redact_ep(du_c)!r} (worker_id={d_wid_disp!r})"
                        )
                        continue
                    d_ep = du_c or de_c
                    if d_ep is None:
                        failures.append(f"{pfx}: --inspect-safety-store records entry missing required non-null url/endpoint (worker_id={d_wid_disp!r})")
                        continue
                    rec_k = (d_wid, d_ep)
                    if rec_k in disk_rec_by_key:
                        failures.append(f"{pfx}: --inspect-safety-store records contains duplicate entry for {(d_wid_disp, _redact_ep(d_ep))!r}")
                    else:
                        disk_rec_by_key[rec_k] = d_rec
                for u_ent in live_unsettled:
                    if isinstance(u_ent, dict) and u_ent.get("kind") in ("safety_store_error", "admin_write_in_flight"):
                        failures.append(f"{pfx}: /workers reports unscoped {u_ent.get('kind')} ({_redact_entry(u_ent)!r})")
                for sw_item in parsed_startup_workers:
                    sw_id = sw_item["id"]
                    sw_ep = _canonical_endpoint_key(sw_item["url"])
                    sw_id_disp = _redact_id(sw_id)
                    sw_ep_disp = _redact_ep(sw_ep)
                    if sw_id in pend_ids_set or sw_ep in pend_canons:
                        failures.append(
                            f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) with concurrent pending admission "
                            "(pending_add_ids / pending_add_endpoints)"
                        )
                    if sw_id in pending_delete_ids or sw_ep in pending_delete_eps:
                        failures.append(
                            f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) which is draining or has a "
                            "deferred pending deletion (pending_delete_workers / pending_delete_op); router restart will "
                            "exit EX_CONFIG once its stop fence commits"
                        )
                    for f_ent in live_fences:
                        if _entry_matches_target(f_ent, sw_id, sw_ep):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) which matches live stop fence "
                                f"({_redact_entry(f_ent)!r}); router restart will exit EX_CONFIG"
                            )
                    for df_ent in disk_fences:
                        if _entry_matches_target(df_ent, sw_id, sw_ep):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) which matches durable active_stop_fences "
                                f"({_redact_entry(df_ent)!r}); router restart will exit EX_CONFIG"
                            )
                    for q_ent in live_quarantined:
                        if _entry_matches_target(q_ent, sw_id, sw_ep):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON includes quarantined startup worker '{sw_id_disp}' ({sw_ep_disp})"
                            )
                    for p_ent in disk_par:
                        if _entry_matches_target(p_ent, sw_id, sw_ep):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) with conflicting durable pending_admit_records ({_redact_entry(p_ent)!r})"
                            )
                    for u_ent in live_unsettled:
                        if isinstance(u_ent, dict) and _entry_matches_target(u_ent, sw_id, sw_ep):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON includes ring '{sw_id_disp}' ({sw_ep_disp}) with unsettled write ({_redact_entry(u_ent)!r})"
                            )
                    # Positive live + durable registration verification for EVERY startup member in WORKERS_JSON!
                    live_sw = by_id.get(sw_id)
                    live_cre: int | None = None
                    if not isinstance(live_sw, dict):
                        failures.append(
                            f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) is missing from live /workers"
                        )
                    else:
                        got_sw_ep = _validate_strict_worker_url(live_sw.get("url"))
                        if got_sw_ep != sw_ep:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' live url={_redact_ep(live_sw.get('url'))!r} invalid or != expected {sw_ep_disp!r}"
                            )
                        if "expected_hosts" in sw_item and live_sw.get("expected_hosts") != sw_item["expected_hosts"]:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' live expected_hosts mismatch"
                            )
                        if _parse_positive_reg_gen(live_sw.get("reg_gen")) is None:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' missing valid positive reg_gen (>=1) in live /workers ({_redact_diag_val(live_sw.get('reg_gen'))!r})"
                            )
                        live_cre = _parse_positive_reg_gen(live_sw.get("committed_reg_epoch"))
                        if live_cre is None:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' missing valid positive committed_reg_epoch (>=1) in live /workers ({_redact_diag_val(live_sw.get('committed_reg_epoch'))!r})"
                            )
                        live_sw_inst = live_sw.get("last_worker_instance_id")
                        if not (isinstance(live_sw_inst, str) and fc.HEX_32_RE.match(live_sw_inst)):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' missing valid 32-hex last_worker_instance_id in live /workers ({_redact_diag_val(live_sw_inst)!r})"
                            )
                        if live_sw.get("eligible") is not True or live_sw.get("routable_cold") is not True:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' not eligible/routable_cold "
                                f"(eligible={_redact_diag_val(live_sw.get('eligible'))!r}, routable_cold={_redact_diag_val(live_sw.get('routable_cold'))!r}, "
                                f"state={_redact_diag_val(live_sw.get('state'))!r}, maint={_redact_diag_val(live_sw.get('maint'))!r})"
                            )
                        if (
                            live_sw.get("membership_commit_pending") is True
                            or live_sw.get("publication_aborted") is True
                            or live_sw.get("removal_commit_in_flight") is True
                        ):
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' has unsettled live commit/removal flags "
                                f"(membership_commit_pending={_redact_diag_val(live_sw.get('membership_commit_pending'))!r}, "
                                f"publication_aborted={_redact_diag_val(live_sw.get('publication_aborted'))!r}, "
                                f"removal_commit_in_flight={_redact_diag_val(live_sw.get('removal_commit_in_flight'))!r})"
                            )
                    d_sw_rec = disk_rec_by_key.get((sw_id, sw_ep))
                    if d_sw_rec is None:
                        failures.append(
                            f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) missing committed durable registration record in --inspect-safety-store records"
                        )
                    else:
                        if d_sw_rec.get("committed_registered") is not True:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) durable records committed_registered={_redact_diag_val(d_sw_rec.get('committed_registered'))!r} != true"
                            )
                        if "pending_admit_op" not in d_sw_rec or d_sw_rec["pending_admit_op"] is not None:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) durable records "
                                f"missing explicit null pending_admit_op (present={'pending_admit_op' in d_sw_rec}, value={_redact_diag_val(d_sw_rec.get('pending_admit_op'))!r})"
                            )
                        disk_cre = _parse_positive_reg_gen(d_sw_rec.get("committed_reg_epoch"))
                        if disk_cre is None:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) durable records missing valid positive committed_reg_epoch ({_redact_diag_val(d_sw_rec.get('committed_reg_epoch'))!r})"
                            )
                        elif live_cre is not None and disk_cre != live_cre:
                            failures.append(
                                f"{pfx}: startup WORKERS_JSON member '{sw_id_disp}' ({sw_ep_disp}) durable committed_reg_epoch={disk_cre} != live committed_reg_epoch={live_cre}"
                            )

                # Full in-pool certification (off_pool=False) requires GLOBAL emptiness of all pending admissions,
                # unsettled writes, quarantine entries, pending deletions, and live/durable stop fences (docs/recovery.md §0 Rule 0.2)!
                if not off_pool:
                    if live_fences:
                        failures.append(
                            f"{pfx}: full in-pool verification requires empty endpoint_stop_fences "
                            f"(found {[_redact_entry(f) for f in live_fences]!r})"
                        )
                    if disk_fences:
                        failures.append(
                            f"{pfx}: full in-pool verification requires empty durable active_stop_fences "
                            f"(found {[_redact_entry(f) for f in disk_fences]!r})"
                        )
                    if live_unsettled:
                        failures.append(
                            f"{pfx}: full in-pool verification requires empty unsettled_worker_writes "
                            f"(found {[_redact_entry(u) for u in live_unsettled]!r})"
                        )
                    if live_quarantined:
                        failures.append(
                            f"{pfx}: full in-pool verification requires empty quarantined_startup_workers "
                            f"(found {[_redact_entry(q) for q in live_quarantined]!r})"
                        )
                    if disk_par:
                        failures.append(
                            f"{pfx}: full in-pool verification requires empty durable pending_admit_records "
                            f"(found {[_redact_entry(p) for p in disk_par]!r})"
                        )
                    if pend_ids_set or pend_canons:
                        failures.append(
                            f"{pfx}: full in-pool verification requires zero pending admissions "
                            f"(ids={[_redact_id(x) for x in sorted(pend_ids_set)]!r}, eps={[_redact_ep(x) for x in sorted(pend_canons)]!r})"
                        )
                    if pending_delete_ids or pending_delete_eps:
                        failures.append(
                            f"{pfx}: full in-pool verification requires zero draining/pending deletions "
                            f"(ids={[_redact_id(x) for x in sorted(pending_delete_ids)]!r}, eps={[_redact_ep(x) for x in sorted(pending_delete_eps)]!r})"
                        )
                    startup_keys_set = {(sw["id"], _canonical_endpoint_key(sw["url"])) for sw in parsed_startup_workers}
                    orphan_committed = [
                        r for rk, r in disk_rec_by_key.items()
                        if rk not in startup_keys_set and (r.get("committed_registered") is True or r.get("pending_admit_op") is not None)
                    ]
                    if orphan_committed:
                        failures.append(
                            f"{pfx}: full in-pool verification found unaccounted durable safety_store.records entries "
                            f"({[_redact_entry(r) for r in orphan_committed]!r})"
                        )

                # For EVERY committed-fenced off-pool exclusion (target + --also-excluded-ring), require matching
                # durable safety_store.records entry with committed_registered == False and EXPLICIT null pending_admit_op!
                if off_pool:
                    for ex_r in [rings[0], *also_excluded_ring_objs]:
                        ex_rid = ex_r["id"]
                        ex_rep = _canonical_endpoint_key(_format_http_url(ex_r["bind_host"], ex_r["port"]))
                        d_ex_rec = disk_rec_by_key.get((ex_rid, ex_rep))
                        if d_ex_rec is None:
                            failures.append(
                                f"{pfx}: --off-pool excluded ring '{ex_rid}' ({ex_rep}) missing durable record in --inspect-safety-store records"
                            )
                        else:
                            if d_ex_rec.get("committed_registered") is not False:
                                failures.append(
                                    f"{pfx}: --off-pool excluded ring '{ex_rid}' ({ex_rep}) still durably registered in --inspect-safety-store records "
                                    f"(committed_registered={_redact_diag_val(d_ex_rec.get('committed_registered'))!r} != false)"
                                )
                            if "pending_admit_op" not in d_ex_rec or d_ex_rec["pending_admit_op"] is not None:
                                failures.append(
                                    f"{pfx}: --off-pool excluded ring '{ex_rid}' ({ex_rep}) durable record "
                                    f"missing explicit null pending_admit_op (present={'pending_admit_op' in d_ex_rec}, value={_redact_diag_val(d_ex_rec.get('pending_admit_op'))!r})"
                                )

            if off_pool:
                target_ring = rings[0]
                tid = target_ring["id"]
                want_ep = _canonical_endpoint_key(_format_http_url(target_ring["bind_host"], target_ring["port"]))
                if tid in by_id:
                    failures.append(f"{pfx}: --off-pool ring '{tid}' is still registered in /workers")
                if want_ep in by_ep:
                    ep_ids = [_redact_id(str(w.get("id"))) for w in by_ep[want_ep] if w.get("id") != tid]
                    if ep_ids:
                        failures.append(
                            f"{pfx}: --off-pool ring '{tid}' endpoint {want_ep!r} is still registered in /workers under alias worker_id(s) {ep_ids!r}"
                        )
                if tid in pending_delete_ids or want_ep in pending_delete_eps:
                    failures.append(
                        f"{pfx}: --off-pool ring '{tid}' ({want_ep}) still has a deferred pending deletion in /workers"
                    )
                if tid in pend_ids_set:
                    failures.append(f"{pfx}: --off-pool ring '{tid}' has concurrent pending admission in pending_add_ids")
                if want_ep in pend_canons:
                    failures.append(f"{pfx}: --off-pool endpoint {want_ep!r} has concurrent pending admission")

                unsettled = wdoc.get("unsettled_worker_writes")
                if not isinstance(unsettled, list):
                    failures.append(f"{pfx}: /workers missing unsettled_worker_writes field")
                else:
                    for uitem in unsettled:
                        if isinstance(uitem, dict) and (
                            uitem.get("kind") in ("safety_store_error", "admin_write_in_flight")
                            or _entry_matches_target(uitem, tid, want_ep)
                        ):
                            failures.append(
                                f"{pfx}: --off-pool ring '{tid}' has unresolved unsettled_worker_writes entry ({_redact_entry(uitem)!r}); reconcile before re-admission"
                            )
                quarantined = wdoc.get("quarantined_startup_workers")
                if not isinstance(quarantined, list):
                    failures.append(f"{pfx}: /workers missing quarantined_startup_workers field")
                else:
                    for qitem in quarantined:
                        if _entry_matches_target(qitem, tid, want_ep):
                            if not allow_stale_quarantine:
                                failures.append(
                                    f"{pfx}: --off-pool ring '{tid}' is in quarantined_startup_workers ({_redact_entry(qitem)!r}); reconcile before re-admission"
                                )
                        elif allow_stale_quarantine:
                            matched_extra_q = any(
                                _entry_matches_target(
                                    qitem,
                                    exr["id"],
                                    _canonical_endpoint_key(_format_http_url(exr["bind_host"], exr["port"])),
                                )
                                for exr in also_excluded_ring_objs
                            )
                            if not matched_extra_q:
                                failures.append(
                                    f"{pfx}: --allow-stale-quarantine permits only excluded ring(s) {sorted(excluded_ring_ids)!r}, "
                                    f"found unrelated quarantined_startup_workers entry ({_redact_entry(qitem)!r})"
                                )
                if allow_stale_quarantine:
                    if wdoc.get("clean_shutdown_allowed") is not True:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires clean_shutdown_allowed=true "
                            f"(got {_redact_diag_val(wdoc.get('clean_shutdown_allowed'))!r})"
                        )
                    ifaw = wdoc.get("in_flight_admin_writes")
                    if isinstance(ifaw, bool) or not isinstance(ifaw, int) or ifaw != 0:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires integer in_flight_admin_writes=0 "
                            f"(got {_redact_diag_val(ifaw)!r})"
                        )
                    if wdoc.get("draining") is not False:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires /workers draining=false "
                            f"(got {_redact_diag_val(wdoc.get('draining'))!r})"
                        )
                    rd_body_q = rd.get("body") if isinstance(rd.get("body"), dict) else {}
                    if rd_body_q.get("draining") is not False:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires /readiness draining=false "
                            f"(got {_redact_diag_val(rd_body_q.get('draining'))!r})"
                        )
                    if isinstance(unsettled, list) and unsettled:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires empty unsettled_worker_writes "
                            f"(got {[_redact_entry(u) for u in unsettled]!r})"
                        )
                    if isinstance(pend_ids, list) and pend_ids:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires empty pending_add_ids "
                            f"(got {[_redact_id(x) for x in pend_ids]!r})"
                        )
                    if isinstance(pend_eps, list) and pend_eps:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires empty pending_add_endpoints "
                            f"(got {[_redact_ep(x) for x in pend_eps]!r})"
                        )
                    if pending_delete_ids or pending_delete_eps:
                        failures.append(
                            f"{pfx}: --allow-stale-quarantine pre-restart gate requires zero pending deletions "
                            f"(ids={[_redact_id(x) for x in sorted(pending_delete_ids)]!r}, eps={[_redact_ep(x) for x in sorted(pending_delete_eps)]!r})"
                        )
                if isinstance(ss_doc, dict):
                    par = ss_doc.get("pending_admit_records")
                    if not isinstance(par, list):
                        failures.append(f"{pfx}: --inspect-safety-store missing pending_admit_records field")
                    else:
                        for pitem in par:
                            if _entry_matches_target(pitem, tid, want_ep):
                                failures.append(
                                    f"{pfx}: --off-pool ring '{tid}' has durable pending_admit_records entry ({_redact_entry(pitem)!r}); reconcile before re-admission"
                                )

                fences = wdoc.get("endpoint_stop_fences") if isinstance(wdoc.get("endpoint_stop_fences"), list) else []
                for fe_any in fences:
                    if isinstance(fe_any, dict) and _validate_strict_worker_url(fe_any.get("endpoint")) is None:
                        failures.append(
                            f"{pfx}: /workers.endpoint_stop_fences contains malformed endpoint {_redact_ep(fe_any.get('endpoint'))!r} "
                            f"(worker_id={_redact_id(fe_any.get('worker_id'))!r})"
                        )
                _FENCE_PARITY_FIELDS = (
                    "worker_id", "op_id", "fence_gen", "removal_committed",
                    "coverage_verified", "auth_mode", "auth_source",
                    "auth_drain_owner", "auth_drain_gen",
                    "committed_reg_epoch", "committed_run_id",
                )

                def _validate_committed_fence_auth_and_reg(
                    f_obj: dict[str, Any],
                    *,
                    lbl_prefix: str,
                    ring_id_lbl: str,
                    ring_ep_lbl: str,
                ) -> None:
                    missing_req = [rk for rk in _FENCE_PARITY_FIELDS if rk not in f_obj]
                    if missing_req:
                        failures.append(f"{lbl_prefix} missing required StopFenceRecord field(s) {missing_req!r}")
                    c_rid = f_obj.get("committed_run_id")
                    if not _is_valid_nonempty_fence_str(c_rid):
                        failures.append(f"{lbl_prefix} missing valid non-empty committed_run_id ({_redact_diag_val(c_rid)!r})")
                    c_re = _parse_positive_reg_gen(f_obj.get("committed_reg_epoch"))
                    if c_re is None:
                        failures.append(
                            f"{lbl_prefix} missing valid positive committed_reg_epoch ({_redact_diag_val(f_obj.get('committed_reg_epoch'))!r})"
                        )
                    else:
                        d_match_rec = disk_rec_by_key.get((ring_id_lbl, ring_ep_lbl)) if parsed_startup_workers is not None else None
                        if isinstance(d_match_rec, dict):
                            rec_re = _parse_positive_reg_gen(d_match_rec.get("committed_reg_epoch"))
                            if rec_re is None or c_re != rec_re:
                                failures.append(
                                    f"{lbl_prefix} committed_reg_epoch={c_re!r} != durable safety_store.records committed_reg_epoch={_redact_diag_val(d_match_rec.get('committed_reg_epoch'))!r}"
                                )
                    if "coverage_verified" not in f_obj or not isinstance(f_obj["coverage_verified"], bool):
                        failures.append(
                            f"{lbl_prefix} missing or non-boolean coverage_verified "
                            f"(present={'coverage_verified' in f_obj}, value={_redact_diag_val(f_obj.get('coverage_verified'))!r})"
                        )
                        return
                    cov_ver = f_obj["coverage_verified"]
                    if cov_ver is True:
                        if f_obj.get("auth_mode") != "coverage_verified":
                            failures.append(
                                f"{lbl_prefix} coverage-verified stop fence has unexpected auth_mode={_redact_diag_val(f_obj.get('auth_mode'))!r} "
                                "(expected 'coverage_verified')"
                            )
                        if f_obj.get("auth_source") != "coverage_verified":
                            failures.append(
                                f"{lbl_prefix} coverage-verified stop fence has unexpected auth_source={_redact_diag_val(f_obj.get('auth_source'))!r} "
                                "(expected 'coverage_verified')"
                            )
                        if "auth_drain_owner" not in f_obj or f_obj["auth_drain_owner"] is not None or "auth_drain_gen" not in f_obj or f_obj["auth_drain_gen"] is not None:
                            failures.append(
                                f"{lbl_prefix} coverage-verified stop fence has unexpected or missing null maintenance lease fields "
                                f"(auth_drain_owner={_redact_diag_val(f_obj.get('auth_drain_owner'))!r}, auth_drain_gen={_redact_diag_val(f_obj.get('auth_drain_gen'))!r})"
                            )
                    else:
                        if allow_maintenance_fence:
                            if f_obj.get("auth_mode") != "maintenance_force_lease":
                                failures.append(
                                    f"{lbl_prefix} --allow-maintenance-fence requires auth_mode='maintenance_force_lease' "
                                    f"(got {_redact_diag_val(f_obj.get('auth_mode'))!r})"
                                )
                            if f_obj.get("auth_source") not in ("allow_maintenance_drain", "delete_terminal_removed_200"):
                                failures.append(
                                    f"{lbl_prefix} --allow-maintenance-fence requires auth_source in ('allow_maintenance_drain', 'delete_terminal_removed_200') "
                                    f"(got {_redact_diag_val(f_obj.get('auth_source'))!r})"
                                )
                            a_own = f_obj.get("auth_drain_owner")
                            a_gen = _parse_positive_reg_gen(f_obj.get("auth_drain_gen"))
                            if not _is_valid_nonempty_fence_str(a_own) or a_gen is None:
                                failures.append(
                                    f"{lbl_prefix} --allow-maintenance-fence requires valid non-empty auth_drain_owner and positive integer auth_drain_gen "
                                    f"(owner={_redact_diag_val(a_own)!r}, gen={_redact_diag_val(f_obj.get('auth_drain_gen'))!r})"
                                )
                            rd_body_m = rd.get("body") if isinstance(rd.get("body"), dict) else {}
                            if rd_body_m.get("draining") is not False or wdoc.get("draining") is not False:
                                failures.append(
                                    f"{lbl_prefix} --allow-maintenance-fence requires maintenance drain lease released "
                                    f"(readiness.draining={_redact_diag_val(rd_body_m.get('draining'))!r}, workers.draining={_redact_diag_val(wdoc.get('draining'))!r})"
                                )
                        else:
                            failures.append(
                                f"{lbl_prefix} stop fence not coverage-verified "
                                f"(coverage_verified={_redact_diag_val(cov_ver)!r}, auth_mode={_redact_diag_val(f_obj.get('auth_mode'))!r}; "
                                "pass --allow-maintenance-fence ONLY for an explicitly authorized Path-B maintenance_force_lease fence)"
                            )

                matching = [f for f in fences if _entry_matches_target(f, tid, want_ep)]
                f0: dict[str, Any] | None = None
                if len(matching) != 1:
                    failures.append(
                        f"{pfx}: --off-pool ring '{tid}' expected 1 active stop fence for {want_ep!r}, found {len(matching)}"
                    )
                else:
                    f0 = matching[0]
                    live_f0_ep = _validate_strict_worker_url(f0.get("endpoint"))
                    if live_f0_ep != want_ep:
                        failures.append(
                            f"{pfx}: stop fence endpoint={_redact_ep(f0.get('endpoint'))!r} invalid or != expected {want_ep!r}"
                        )
                    snap_fence_op = f0.get("op_id") if _is_valid_nonempty_fence_str(f0.get("op_id")) else None
                    raw_fgen = f0.get("fence_gen")
                    snap_fence_gen = _parse_positive_reg_gen(raw_fgen)
                    if snap_fence_op is None:
                        failures.append(f"{pfx}: stop fence for '{tid}' missing valid op_id ({_redact_diag_val(f0.get('op_id'))!r})")
                    if snap_fence_gen is None:
                        failures.append(f"{pfx}: stop fence for '{tid}' has missing or non-positive fence_gen={_redact_diag_val(raw_fgen)!r} (must be integer >= 1)")
                    if f0.get("worker_id") != tid:
                        failures.append(
                            f"{pfx}: stop fence worker_id={_redact_id(f0.get('worker_id'))!r} != expected {tid!r}"
                        )
                    if "clearing_by" not in f0 or f0["clearing_by"] is not None:
                        failures.append(
                            f"{pfx}: stop fence for '{tid}' missing explicit null clearing_by or actively being cleared "
                            f"(present={'clearing_by' in f0}, clearing_by={_redact_diag_val(f0.get('clearing_by'))!r})"
                        )
                    if f0.get("removal_committed") is not True:
                        failures.append(
                            f"{pfx}: stop fence for '{tid}' not committed (removal_committed={_redact_diag_val(f0.get('removal_committed'))!r})"
                        )
                    else:
                        _validate_committed_fence_auth_and_reg(
                            f0,
                            lbl_prefix=f"{pfx}: stop fence for '{tid}'",
                            ring_id_lbl=tid,
                            ring_ep_lbl=want_ep,
                        )
                    if expected_stop_fence_op_id and f0.get("op_id") != expected_stop_fence_op_id:
                        failures.append(
                            f"{pfx}: stop fence op_id={_redact_diag_val(f0.get('op_id'))!r} != expected {expected_stop_fence_op_id!r}"
                        )

                if isinstance(ss_doc, dict):
                    raw_disk_fences = ss_doc.get("active_stop_fences")
                    if not isinstance(raw_disk_fences, list):
                        failures.append(
                            f"{pfx}: --inspect-safety-store missing active_stop_fences list for off-pool target verification"
                        )
                    else:
                        for dfe_any in raw_disk_fences:
                            if isinstance(dfe_any, dict) and _validate_strict_worker_url(dfe_any.get("endpoint")) is None:
                                failures.append(
                                    f"{pfx}: --inspect-safety-store active_stop_fences contains malformed endpoint "
                                    f"{_redact_ep(dfe_any.get('endpoint'))!r} (worker_id={_redact_id(dfe_any.get('worker_id'))!r})"
                                )
                        disk_matching = [df for df in raw_disk_fences if _entry_matches_target(df, tid, want_ep)]
                        if len(disk_matching) != 1:
                            failures.append(
                                f"{pfx}: --off-pool ring '{tid}' expected 1 durable active_stop_fences entry for {want_ep!r}, "
                                f"found {len(disk_matching)}"
                            )
                        else:
                            df0 = disk_matching[0]
                            disk_f0_ep = _validate_strict_worker_url(df0.get("endpoint"))
                            if disk_f0_ep != want_ep:
                                failures.append(
                                    f"{pfx}: durable stop fence endpoint={_redact_ep(df0.get('endpoint'))!r} invalid or != expected {want_ep!r}"
                                )
                            if df0.get("active") is not True:
                                failures.append(
                                    f"{pfx}: durable stop fence for '{tid}' is not active (active={_redact_diag_val(df0.get('active'))!r})"
                                )
                            if df0.get("worker_id") != tid:
                                failures.append(
                                    f"{pfx}: durable stop fence worker_id={_redact_id(df0.get('worker_id'))!r} != expected {tid!r}"
                                )
                            if df0.get("removal_committed") is not True:
                                failures.append(
                                    f"{pfx}: durable stop fence for '{tid}' not committed (removal_committed={_redact_diag_val(df0.get('removal_committed'))!r})"
                                )
                            else:
                                _validate_committed_fence_auth_and_reg(
                                    df0,
                                    lbl_prefix=f"{pfx}: durable stop fence for '{tid}'",
                                    ring_id_lbl=tid,
                                    ring_ep_lbl=want_ep,
                                )
                            if _parse_positive_reg_gen(df0.get("fence_gen")) is None:
                                failures.append(
                                    f"{pfx}: durable stop fence for '{tid}' has missing or non-positive fence_gen={_redact_diag_val(df0.get('fence_gen'))!r} (must be integer >= 1)"
                                )
                            if f0 is not None:
                                for field in _FENCE_PARITY_FIELDS:
                                    if field not in f0 or field not in df0:
                                        failures.append(
                                            f"{pfx}: live/durable stop fence parity missing required field {field!r} "
                                            f"(live_present={field in f0}, disk_present={field in df0})"
                                        )
                                        continue
                                    lv = f0[field]
                                    dv = df0[field]
                                    if type(lv) is not type(dv) or lv != dv:
                                        lv_d = _redact_id(lv) if field == "worker_id" else _redact_diag_val(lv)
                                        dv_d = _redact_id(dv) if field == "worker_id" else _redact_diag_val(dv)
                                        failures.append(
                                            f"{pfx}: durable stop fence {field}={dv_d!r} != live /workers stop fence {field}={lv_d!r}"
                                        )
                for ex_ring in also_excluded_ring_objs:
                    ex_id = ex_ring["id"]
                    ex_ep = _canonical_endpoint_key(_format_http_url(ex_ring["bind_host"], ex_ring["port"]))
                    if ex_id in by_id:
                        failures.append(f"{pfx}: --also-excluded-ring '{ex_id}' is still registered in /workers")
                    if ex_ep in by_ep:
                        ex_ep_ids = [_redact_id(str(w.get("id"))) for w in by_ep[ex_ep] if w.get("id") != ex_id]
                        if ex_ep_ids:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' endpoint {ex_ep!r} is still registered in /workers under alias worker_id(s) {ex_ep_ids!r}"
                            )
                    if ex_id in pending_delete_ids or ex_ep in pending_delete_eps:
                        failures.append(
                            f"{pfx}: --also-excluded-ring '{ex_id}' ({ex_ep}) still has a deferred pending deletion in /workers"
                        )
                    if isinstance(pend_ids, list) and ex_id in pend_ids:
                        failures.append(f"{pfx}: --also-excluded-ring '{ex_id}' has concurrent pending admission in pending_add_ids")
                    if ex_ep in pend_canons:
                        failures.append(f"{pfx}: --also-excluded-ring endpoint {ex_ep!r} has concurrent pending admission")
                    if isinstance(unsettled, list):
                        for uitem in unsettled:
                            if isinstance(uitem, dict) and _entry_matches_target(uitem, ex_id, ex_ep):
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' has unresolved unsettled_worker_writes entry ({_redact_entry(uitem)!r})"
                                )
                    if isinstance(quarantined, list) and not allow_stale_quarantine:
                        for qitem in quarantined:
                            if _entry_matches_target(qitem, ex_id, ex_ep):
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' is in quarantined_startup_workers ({_redact_entry(qitem)!r})"
                                )
                    if isinstance(ss_doc, dict) and isinstance(ss_doc.get("pending_admit_records"), list):
                        for pitem in ss_doc["pending_admit_records"]:
                            if _entry_matches_target(pitem, ex_id, ex_ep):
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' has durable pending_admit_records entry ({_redact_entry(pitem)!r})"
                                )
                    ex_live_m = [f for f in fences if _entry_matches_target(f, ex_id, ex_ep)]
                    ex_f0: dict[str, Any] | None = None
                    if len(ex_live_m) != 1:
                        failures.append(
                            f"{pfx}: --also-excluded-ring '{ex_id}' expected 1 active committed stop fence for {ex_ep!r}, "
                            f"found {len(ex_live_m)}"
                        )
                    else:
                        ex_f0 = ex_live_m[0]
                        if _validate_strict_worker_url(ex_f0.get("endpoint")) != ex_ep:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' stop fence endpoint={_redact_ep(ex_f0.get('endpoint'))!r} invalid or != {ex_ep!r}"
                            )
                        if ex_f0.get("worker_id") != ex_id:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' stop fence worker_id={_redact_id(ex_f0.get('worker_id'))!r} != {ex_id!r}"
                            )
                        if not _is_valid_nonempty_fence_str(ex_f0.get("op_id")):
                            failures.append(f"{pfx}: --also-excluded-ring '{ex_id}' stop fence missing valid op_id ({_redact_diag_val(ex_f0.get('op_id'))!r})")
                        if _parse_positive_reg_gen(ex_f0.get("fence_gen")) is None:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' stop fence has missing or non-positive fence_gen={_redact_diag_val(ex_f0.get('fence_gen'))!r} (must be integer >= 1)"
                            )
                        if "clearing_by" not in ex_f0 or ex_f0["clearing_by"] is not None:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' stop fence missing explicit null clearing_by or actively being cleared "
                                f"(present={'clearing_by' in ex_f0}, clearing_by={_redact_diag_val(ex_f0.get('clearing_by'))!r})"
                            )
                        if ex_f0.get("removal_committed") is not True:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' stop fence not committed (removal_committed={_redact_diag_val(ex_f0.get('removal_committed'))!r})"
                            )
                        else:
                            _validate_committed_fence_auth_and_reg(
                                ex_f0,
                                lbl_prefix=f"{pfx}: --also-excluded-ring '{ex_id}'",
                                ring_id_lbl=ex_id,
                                ring_ep_lbl=ex_ep,
                            )
                    if isinstance(ss_doc, dict) and isinstance(ss_doc.get("active_stop_fences"), list):
                        ex_disk_m = [df for df in ss_doc["active_stop_fences"] if _entry_matches_target(df, ex_id, ex_ep)]
                        if len(ex_disk_m) != 1:
                            failures.append(
                                f"{pfx}: --also-excluded-ring '{ex_id}' expected 1 durable active_stop_fences entry for {ex_ep!r}, "
                                f"found {len(ex_disk_m)}"
                            )
                        else:
                            ex_df0 = ex_disk_m[0]
                            if _validate_strict_worker_url(ex_df0.get("endpoint")) != ex_ep:
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' durable stop fence endpoint={_redact_ep(ex_df0.get('endpoint'))!r} invalid or != {ex_ep!r}"
                                )
                            if ex_df0.get("active") is not True or ex_df0.get("removal_committed") is not True:
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' durable stop fence not active/committed"
                                )
                            else:
                                _validate_committed_fence_auth_and_reg(
                                    ex_df0,
                                    lbl_prefix=f"{pfx}: --also-excluded-ring '{ex_id}' durable",
                                    ring_id_lbl=ex_id,
                                    ring_ep_lbl=ex_ep,
                                )
                            if _parse_positive_reg_gen(ex_df0.get("fence_gen")) is None:
                                failures.append(
                                    f"{pfx}: --also-excluded-ring '{ex_id}' durable stop fence has missing or non-positive fence_gen={_redact_diag_val(ex_df0.get('fence_gen'))!r} (must be integer >= 1)"
                                )
                            if ex_f0 is not None:
                                for field in _FENCE_PARITY_FIELDS:
                                    if field not in ex_f0 or field not in ex_df0:
                                        failures.append(
                                            f"{pfx}: --also-excluded-ring '{ex_id}' live/durable stop fence parity missing required field {field!r} "
                                            f"(live_present={field in ex_f0}, disk_present={field in ex_df0})"
                                        )
                                        continue
                                    lv, dv = ex_f0[field], ex_df0[field]
                                    if type(lv) is not type(dv) or lv != dv:
                                        lv_d = _redact_id(lv) if field == "worker_id" else _redact_diag_val(lv)
                                        dv_d = _redact_id(dv) if field == "worker_id" else _redact_diag_val(dv)
                                        failures.append(
                                            f"{pfx}: --also-excluded-ring '{ex_id}' durable stop fence {field}={dv_d!r} != live {lv_d!r}"
                                        )

                if sibling_rings:
                    live_sibs: list[str] = []
                    for s in sibling_rings:
                        sw = by_id.get(s["id"])
                        if not isinstance(sw, dict):
                            failures.append(
                                f"{pfx}: expected surviving sibling ring '{s['id']}' not registered in /workers"
                            )
                            continue
                        snap_registered_ids.add(s["id"])
                        sw_inst = sw.get("last_worker_instance_id")
                        sw_inst_ok = isinstance(sw_inst, str) and bool(fc.HEX_32_RE.match(sw_inst))
                        if sw_inst_ok:
                            snap_worker_instances[s["id"]] = sw_inst
                        else:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' missing valid 32-hex last_worker_instance_id in /workers ({_redact_diag_val(sw_inst)!r})"
                            )
                        sw_reg_gen_ok = _parse_positive_reg_gen(sw.get("reg_gen")) is not None
                        if not sw_reg_gen_ok:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' missing valid positive reg_gen (>=1) in /workers ({_redact_diag_val(sw.get('reg_gen'))!r})"
                            )
                        want_sib_ep = _canonical_endpoint_key(_format_http_url(s["bind_host"], s["port"]))
                        got_sib_ep = _validate_strict_worker_url(sw.get("url"))
                        if got_sib_ep != want_sib_ep:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' url={_redact_ep(sw.get('url'))!r} invalid or != expected {want_sib_ep!r}"
                            )
                        want_sib_hosts = [n["load_key"] for n in sorted(s["nodes"], key=lambda x: int(x["rank"]))]
                        if sw.get("expected_hosts") != want_sib_hosts:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' expected_hosts={_redact_hosts_list(sw.get('expected_hosts'))!r} != {want_sib_hosts!r}"
                            )
                        if sw.get("eligible") is not True or sw.get("routable_cold") is not True:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' not eligible/routable_cold ({_redact_diag_val(sw.get('state'))}, maint={_redact_diag_val(sw.get('maint'))})"
                            )
                        want_sib_models = _expected_ring_model_ids(s)
                        raw_sm = sw.get("models")
                        sm_dup = sw.get("models_duplicate_count", 0)
                        sm_unexp = sw.get("models_unexpected_count", 0)
                        sm_miss = sw.get("models_missing_count", 0)
                        sm_match_flag = sw.get("models_match_expected")
                        sib_models_ok = (
                            isinstance(raw_sm, list)
                            and len(raw_sm) > 0
                            and all(isinstance(m, str) for m in raw_sm)
                            and len(raw_sm) == len(set(raw_sm))
                            and sorted(raw_sm) == want_sib_models
                            and (sm_match_flag is None or sm_match_flag is True)
                            and sm_dup == 0
                            and sm_unexp == 0
                            and sm_miss == 0
                        )
                        if not sib_models_ok:
                            failures.append(
                                f"{pfx}: registered sibling ring '{s['id']}' /workers.models mismatch or duplicate entries "
                                f"(expected_count={len(want_sib_models)}, matched_count={len(raw_sm) if isinstance(raw_sm, list) else None!r}, "
                                f"missing={sm_miss!r}, unexpected={sm_unexp!r}, duplicates={sm_dup!r}, sha16={str(sw.get('models_sha256') or '')[:16]!r})"
                            )
                        sib_rdp_ok = _check_worker_rdp_v2_transport(pfx, s, sw, sw_inst if sw_inst_ok else None, failures)
                        if (
                            got_sib_ep == want_sib_ep
                            and sw.get("expected_hosts") == want_sib_hosts
                            and sw.get("eligible") is True
                            and sw.get("routable_cold") is True
                            and sib_models_ok
                            and sib_rdp_ok
                            and sw_inst_ok
                            and sw_reg_gen_ok
                        ):
                            live_sibs.append(s["id"])
                            snap_live_sib_ids.add(s["id"])
                    if not live_sibs:
                        failures.append(
                            f"{pfx}: --off-pool verification found zero eligible sibling rings with authenticated models matching manifest catalog and valid 32-hex instance/reg_gen matching configured url and expected_hosts"
                        )
            else:
                for ring in rings:
                    rid = ring["id"]
                    w = by_id.get(rid)
                    if not w:
                        failures.append(f"{pfx}: ring '{rid}' not registered in /workers")
                        continue
                    snap_registered_ids.add(rid)
                    w_inst = w.get("last_worker_instance_id")
                    if isinstance(w_inst, str) and fc.HEX_32_RE.match(w_inst):
                        snap_worker_instances[rid] = w_inst
                    else:
                        failures.append(f"{pfx}: ring '{rid}' missing valid 32-hex last_worker_instance_id in /workers ({_redact_diag_val(w_inst)!r})")
                        w_inst = None
                    if _parse_positive_reg_gen(w.get("reg_gen")) is None:
                        failures.append(f"{pfx}: ring '{rid}' missing valid positive reg_gen (>=1) in /workers ({_redact_diag_val(w.get('reg_gen'))!r})")
                    want_ep = _canonical_endpoint_key(_format_http_url(ring["bind_host"], ring["port"]))
                    got_ep = _validate_strict_worker_url(w.get("url"))
                    if got_ep != want_ep:
                        failures.append(f"{pfx}: ring '{rid}' url={_redact_ep(w.get('url'))!r} invalid or != expected {want_ep!r}")
                    want_hosts = [n["load_key"] for n in sorted(ring["nodes"], key=lambda x: int(x["rank"]))]
                    if w.get("expected_hosts") != want_hosts:
                        failures.append(f"{pfx}: ring '{rid}' expected_hosts={_redact_hosts_list(w.get('expected_hosts'))!r} != {want_hosts!r}")
                    if w.get("eligible") is not True or w.get("routable_cold") is not True:
                        failures.append(f"{pfx}: ring '{rid}' not eligible/routable_cold ({_redact_diag_val(w.get('state'))}, maint={_redact_diag_val(w.get('maint'))})")
                    want_models = _expected_ring_model_ids(ring)
                    raw_wm = w.get("models")
                    wm_dup = w.get("models_duplicate_count", 0)
                    wm_unexp = w.get("models_unexpected_count", 0)
                    wm_miss = w.get("models_missing_count", 0)
                    wm_match_flag = w.get("models_match_expected")
                    if (
                        (not isinstance(raw_wm, list) or len(raw_wm) == 0)
                        and wm_unexp == 0
                        and wm_dup == 0
                    ):
                        failures.append(
                            f"{pfx}: ring '{rid}' has empty /workers.models (running router failed authenticated /v1/models probe — check loaded LANE_API_KEY parity)"
                        )
                    elif (
                        not isinstance(raw_wm, list)
                        or not all(isinstance(m, str) for m in raw_wm)
                        or len(raw_wm) != len(set(raw_wm))
                        or sorted(raw_wm) != want_models
                        or (wm_match_flag is not None and wm_match_flag is not True)
                        or wm_dup != 0
                        or wm_unexp != 0
                        or wm_miss != 0
                    ):
                        failures.append(
                            f"{pfx}: ring '{rid}' /workers.models mismatch against expected manifest model catalog "
                            f"(expected_count={len(want_models)}, matched_count={len(raw_wm) if isinstance(raw_wm, list) else None!r}, "
                            f"missing={wm_miss!r}, unexpected={wm_unexp!r}, duplicates={wm_dup!r}, sha16={str(w.get('models_sha256') or '')[:16]!r})"
                        )
                    _check_worker_rdp_v2_transport(pfx, ring, w, w_inst, failures)
            w_sig = tuple(sorted(
                (
                    str(w.get("id", "")),
                    str(w.get("url", "")),
                    w.get("reg_gen"),
                    w.get("last_worker_instance_id"),
                    w.get("admit_op_id"),
                    w.get("delete_generation"),
                    w.get("committed_reg_epoch"),
                    w.get("coverage_rev"),
                    bool(w.get("eligible")),
                    bool(w.get("routable_cold")),
                    str(w.get("state", "")),
                    w.get("models_sha256"),
                    w.get("models_match_expected"),
                    w.get("models_duplicate_count"),
                    w.get("models_unexpected_count"),
                    w.get("models_missing_count"),
                    tuple(sorted(str(m) for m in (w.get("models") or []))) if isinstance(w.get("models"), list) else (),
                    w.get("v2_transport_verified"),
                    w.get("v2_transport_verified_instance"),
                    w.get("v2_handshake_transport_veto"),
                    w.get("rdp_selector_contract"),
                    w.get("last_confirmed_rdp_selector_contract"),
                    w.get("has_seen_authoritative_rdp_allow"),
                    w.get("rdp_tiers_source"),
                    w.get("uncertain_safety"),
                    w.get("uncertain_tier_safety"),
                )
                for w in wdoc["workers"]
                if isinstance(w, dict)
            ))
            f_sig = tuple(sorted(
                (
                    str(fe.get("worker_id", "")),
                    str(fe.get("endpoint", "")),
                    str(fe.get("op_id", "")),
                    fe.get("fence_gen"),
                    bool(fe.get("removal_committed")),
                    ("clearing_by" in fe),
                    fe.get("clearing_by"),
                    fe.get("coverage_verified"),
                    fe.get("auth_mode"),
                    fe.get("auth_source"),
                    fe.get("auth_drain_owner"),
                    fe.get("auth_drain_gen"),
                    fe.get("committed_reg_epoch"),
                    fe.get("committed_run_id"),
                )
                for fe in (wdoc.get("endpoint_stop_fences") or [])
                if isinstance(fe, dict)
            ))
            snap_state_sig = (
                loaded_lsha if isinstance(loaded_lsha, str) else None,
                live_ssid if isinstance(live_ssid, str) else None,
                got_r_link,
                got_r_exe,
                ru.get("MainPID"),
                data_inodes,
                admin_inodes,
                rd.get("status"),
                rd_body_top.get("status"),
                rd_body_top.get("host_credit_live"),
                rd_body_top.get("eligible"),
                rd_body_top.get("total"),
                wdoc.get("draining"),
                rd_body_top.get("draining"),
                snap_admit_gen,
                snap_inv_epoch,
                live_uce,
                live_ure,
                w_sig,
                f_sig,
                tuple(sorted(u for u in (wdoc.get("allowed_worker_urls") or []) if isinstance(u, str))),
                (smem.get("fragment_sha256") if isinstance(smem, dict) else None),
                json.dumps(parsed_startup_workers, separators=(",", ":"), sort_keys=True) if parsed_startup_workers is not None else None,
                diag_expire_sig,
            )
        return (
            snap_run_id, snap_fence_op, snap_fence_gen, snap_lane_sha,
            snap_state_sig, snap_worker_instances, snap_live_sib_ids, snap_registered_ids,
        )

    def _verify_rank0_load_doc(
        rid: str,
        ring: dict[str, Any],
        sp: dict[str, Any],
        ld: Any,
        *,
        auth_wi: str | None,
        probe_unix_ts: Any,
        expected_engine_gen: int | None = None,
        label: str,
    ) -> int | None:
        if not isinstance(ld, dict) or ld.get("status") != 200:
            failures.append(
                f"{rid}: {label}/health/load status={_redact_diag_val(ld.get('status') if isinstance(ld, dict) else None)!r} != 200"
            )
            return None
        lbody = ld.get("body") if isinstance(ld.get("body"), dict) else {}
        raw_lwi = lbody.get("worker_instance_id")
        if not isinstance(raw_lwi, str) or not fc.HEX_32_RE.match(raw_lwi):
            failures.append(
                f"{rid}: {label}/health/load missing canonical 32-hex worker_instance_id ({_redact_diag_val(raw_lwi)!r})"
            )
        else:
            ld_hdr_wi = ld.get("worker_instance_id")
            if not isinstance(ld_hdr_wi, str) or not fc.HEX_32_RE.match(ld_hdr_wi) or ld_hdr_wi != raw_lwi:
                failures.append(
                    f"{rid}: {label}/health/load X-DS-Worker-Instance header={_redact_diag_val(ld_hdr_wi)!r} != body worker_instance_id={raw_lwi!r}"
                )
            if auth_wi and raw_lwi != auth_wi:
                failures.append(
                    f"{rid}: {label}/health/load worker_instance_id={raw_lwi!r} != authenticated /v1/models worker_instance_id={auth_wi!r} (rank 0 restarted mid-verify)"
                )
        sv = lbody.get("schema_version")
        if not _is_strict_int(sv) or sv != 2:
            failures.append(f"{rid}: {label}/health/load schema_version={_redact_diag_val(sv)!r} != integer 2")
        if lbody.get("engine_load_supported") is not True:
            failures.append(f"{rid}: {label}/health/load engine_load_supported != true")
        if lbody.get("maint") is not False:
            failures.append(f"{rid}: {label}/health/load maint={_redact_diag_val(lbody.get('maint'))!r} != false")
        if lbody.get("engine_stats") != "live":
            failures.append(
                f"{rid}: {label}/health/load engine_stats={_redact_diag_val(lbody.get('engine_stats'))!r} != 'live' "
                "(rank-0 engine telemetry unavailable or stale)"
            )
        want_max_slots = int(ring["max_slots"])
        got_max_slots = lbody.get("max_slots")
        if (
            not isinstance(got_max_slots, int)
            or isinstance(got_max_slots, bool)
            or got_max_slots <= 0
            or got_max_slots != want_max_slots
        ):
            failures.append(
                f"{rid}: {label}/health/load max_slots={_redact_diag_val(got_max_slots)!r} != configured manifest max_slots={want_max_slots}"
            )
        for ctr_name in ("active_slots", "queued_reqs"):
            ctr_val = lbody.get(ctr_name)
            if (
                not isinstance(ctr_val, int)
                or isinstance(ctr_val, bool)
                or ctr_val < 0
                or ctr_val > ((1 << 64) - 1)
            ):
                failures.append(
                    f"{rid}: {label}/health/load {ctr_name}={_redact_diag_val(ctr_val)!r} is missing or not a valid unsigned integer"
                )
        parsed_gen = _parse_engine_gen(lbody.get("engine_gen"))
        if parsed_gen is None:
            failures.append(
                f"{rid}: {label}/health/load engine_gen={_redact_diag_val(lbody.get('engine_gen'))!r} is missing, zero, or malformed"
            )
        elif expected_engine_gen is not None and parsed_gen != expected_engine_gen:
            failures.append(
                f"{rid}: {label}/health/load engine_gen={parsed_gen:#x} != pre-probe engine_gen={expected_engine_gen:#x} "
                "(rank-0 engine generation changed mid-verify)"
            )
        rsc = lbody.get("rdp_selector_contract")
        if not _is_strict_int(rsc) or rsc != fc.RDP_SELECTOR_CONTRACT:
            failures.append(f"{rid}: {label}rdp_selector_contract={_redact_diag_val(rsc)!r} != integer 2")
        if str(lbody.get("math_prov_sig", "")).lower() != sp["expected_math_prov_sig"].lower():
            failures.append(
                f"{rid}: {label}math_prov_sig={_redact_diag_val(lbody.get('math_prov_sig'))!r} != expected {sp['expected_math_prov_sig']!r}"
            )
        ss = lbody.get("sched_switches") if isinstance(lbody.get("sched_switches"), dict) else {}
        re_val = ss.get("reuse_exact")
        if not _is_strict_int(re_val) or re_val != sp["expected_reuse_exact"]:
            failures.append(
                f"{rid}: {label}sched_switches.reuse_exact={_redact_diag_val(re_val)!r} != expected integer {sp['expected_reuse_exact']!r}"
            )
        if sp["env"].get("DS41_NVME_KV") == "1" and lbody.get("disk_tier_active") is not True:
            failures.append(f"{rid}: {label}DS41_NVME_KV=1 but disk_tier_active={_redact_diag_val(lbody.get('disk_tier_active'))!r}")
        _verify_load_hosts_and_credit(
            f"{rid}{(' ' + label.strip()) if label else ''}",
            ring,
            lbody,
            int(cfg["fleet"]["host_credit_floor_mib"]),
            failures,
            probe_unix_ts=probe_unix_ts,
            load_stale_secs=float(router.get("load_stale_secs", DEFAULT_LOAD_STALE_S)),
        )
        want_rdp_allow = list(ring["rdp"]["verified_tiers"]) if (ring.get("rdp") or {}).get("enabled") else [0.0]
        got_rdp_allow = _parse_strict_json_float_list(lbody.get("rdp_allow"))
        if got_rdp_allow is None or sorted(got_rdp_allow) != sorted(want_rdp_allow):
            failures.append(
                f"{rid}: {label}/health/load rdp_allow={_redact_diag_val(lbody.get('rdp_allow'))!r} != expected {want_rdp_allow!r}"
            )
        return parsed_gen

    def _verify_sibling_live_auth(
        target_rings: list[dict[str, Any]],
        *,
        check_live_auth: bool,
        want_lane_sha: str,
        expected_instances: dict[str, str],
        tag: str,
    ) -> set[str]:
        passed_ids: set[str] = set()
        for kr in target_rings:
            krid = kr["id"]
            r0_node = next(n for n in kr["nodes"] if int(n["rank"]) == 0)
            r0_hk = _host_key(r0_node["ssh"])
            r0_svc = f"ds41-rank-{krid}-rank0.service"
            r0_cur = f"{base_dir}/rings/{krid}/current"
            kreq: dict[str, Any] = {
                "ssh": r0_node["ssh"],
                "mode": "verify",
                "units": [r0_svc] if check_live_auth else [],
                "symlinks": [r0_cur] if check_live_auth else [],
                "api_key_file": kr["api_key_file"],
            }
            if check_live_auth:
                local_ep = _local_probe_url(kr["bind_host"], kr["port"])
                kreq["engine_auth_url"] = local_ep
                kreq["engine_url"] = local_ep
                kreq["expected_models"] = _expected_ring_model_ids(kr)
                kreq["engine_bind"] = {
                    "host": kr["bind_host"],
                    "port": int(kr["port"]),
                    "unit": r0_svc,
                    "current_link": r0_cur,
                }
            try:
                kres = runner.probe(r0_node["ssh"], kreq, timeout=ssh_timeout)
            except Exception as exc:
                exc_disp = _format_probe_exception(exc)
                failures.append(f"{krid} rank 0 ({r0_hk}): {tag} lane-key probe failed: {exc_disp}")
                continue
            hosts[f"{r0_hk}#key_check:{krid}"] = kres
            if not isinstance(kres, dict) or kres.get("error") or kres.get("ok") is not True:
                failures.append(
                    f"{krid} rank 0 ({r0_hk}): {tag} lane-key probe returned error envelope ({_format_failed_probe_envelope(kres)})"
                )
                continue
            ring_ok = True
            ak = kres.get("api_key_file_check")
            if not isinstance(ak, dict) or not (ak.get("exists") and ak.get("mode_ok") and ak.get("valid")):
                failures.append(f"{krid} rank 0 ({r0_hk}): api_key_file invalid ({_redact_key_check_summary(ak)})")
                ring_ok = False
            elif not isinstance(ak.get("secret_sha256"), str) or not fc.HEX_64_RE.match(ak["secret_sha256"]):
                failures.append(f"{krid} rank 0 ({r0_hk}): api_key_file missing valid secret_sha256")
                ring_ok = False
            elif ak["secret_sha256"] != want_lane_sha:
                failures.append(
                    f"{krid} rank 0 ({r0_hk}): lane API key SHA-256={ak['secret_sha256'][:16]} != "
                    f"router lane_key_env SHA-256={want_lane_sha[:16]}"
                )
                ring_ok = False
            if check_live_auth:
                su_pre = (kres.get("units") or {}).get(r0_svc) or {}
                su_post = (kres.get("post_units") or {}).get(r0_svc) or {}
                s_pid_raw = su_pre.get("MainPID")
                s_pid = int(s_pid_raw) if isinstance(s_pid_raw, str) and s_pid_raw.isdigit() and int(s_pid_raw) > 0 else None
                s_exe = su_pre.get("proc_exe")
                s_rel_prefix = f"{base_dir}/rings/{krid}/releases/"
                s_link = (kres.get("links") or {}).get(r0_cur)
                if su_pre.get("ActiveState") != "active" or su_pre.get("SubState") != "running" or s_pid is None:
                    failures.append(f"{krid} rank 0 ({r0_hk}): sibling unit {r0_svc} not active/running ({_redact_unit_dict(su_pre, verify_exe_specs)!r})")
                    ring_ok = False
                if _extract_release_dir_id(s_link, s_rel_prefix) is None or s_exe != f"{s_link}/bin/ds41-serve":
                    failures.append(
                        f"{krid} rank 0 ({r0_hk}): sibling /proc/pid/exe={_redact_release_exe(s_exe, verify_exe_specs)!r} != "
                        f"current {_redact_release_link(s_link, verify_link_pfxs)!r}/bin/ds41-serve"
                    )
                    ring_ok = False
                if (
                    su_post.get("ActiveState") != "active"
                    or su_post.get("SubState") != "running"
                    or su_post.get("MainPID") != s_pid_raw
                    or su_post.get("proc_exe") != s_exe
                ):
                    failures.append(
                        f"{krid} rank 0 ({r0_hk}): sibling unit process identity changed during probe "
                        f"({_redact_unit_dict(su_pre, verify_exe_specs)!r} -> {_redact_unit_dict(su_post, verify_exe_specs)!r})"
                    )
                    ring_ok = False
                pre_fl_cnt = len(failures)
                pre_s_inodes = _verify_listener_ownership(
                    f"{krid} rank 0 ({r0_hk}) pre-probe",
                    kres.get("pre_listener"),
                    want_host=kr["bind_host"],
                    want_port=int(kr["port"]),
                    want_pid=s_pid,
                    failures=failures,
                )
                post_s_inodes = _verify_listener_ownership(
                    f"{krid} rank 0 ({r0_hk}) post-probe",
                    kres.get("post_listener"),
                    want_host=kr["bind_host"],
                    want_port=int(kr["port"]),
                    want_pid=s_pid,
                    failures=failures,
                )
                if pre_s_inodes is not None and post_s_inodes is not None and pre_s_inodes != post_s_inodes:
                    failures.append(
                        f"{krid} rank 0 ({r0_hk}): sibling TCP listener socket inodes changed during probe ({pre_s_inodes!r} -> {post_s_inodes!r})"
                    )
                if len(failures) != pre_fl_cnt:
                    ring_ok = False
                eauth = kres.get("engine_auth")
                sib_auth_wi: str | None = None
                if not isinstance(eauth, dict) or eauth.get("ok") is not True:
                    failures.append(
                        f"{krid} rank 0 ({r0_hk}): live surviving ds41-serve rejected authenticated /v1/models "
                        f"with configured lane key ({_redact_auth_smoke_summary(eauth)!r}); sibling traffic would fail authentication"
                    )
                    ring_ok = False
                else:
                    got_inst = eauth.get("worker_instance_id")
                    want_inst = expected_instances.get(krid)
                    if not (isinstance(want_inst, str) and fc.HEX_32_RE.match(want_inst)):
                        failures.append(
                            f"{krid} rank 0 ({r0_hk}): router /workers missing valid 32-hex last_worker_instance_id for sibling correlation"
                        )
                        ring_ok = False
                    elif not isinstance(got_inst, str) or not fc.HEX_32_RE.match(got_inst):
                        failures.append(
                            f"{krid} rank 0 ({r0_hk}): live authenticated /v1/models missing canonical 32-hex X-DS-Worker-Instance header ({_redact_auth_smoke_summary(eauth)!r})"
                        )
                        ring_ok = False
                    elif got_inst != want_inst:
                        failures.append(
                            f"{krid} rank 0 ({r0_hk}): live authenticated /v1/models worker_instance_id={got_inst!r} != "
                            f"router /workers last_worker_instance_id={want_inst!r} (sibling restarted or replaced)"
                        )
                        ring_ok = False
                    else:
                        sib_auth_wi = got_inst
                    want_sib_mods = _expected_ring_model_ids(kr)
                    if not _verify_engine_auth_models(f"{krid} rank 0 ({r0_hk})", eauth, want_sib_mods, failures):
                        ring_ok = False
                # Verify live sibling /health/load (current rdp_allow, rank freshness, credit, engine_gen continuity)
                # rather than relying on historical coverage_snapshot.protected_tiers!
                sib_sp = build_launch_specs(cfg, kr, expected_release_id or "verify-check", registry)[0]
                sib_fl_before = len(failures)
                sib_http = kres.get("engine_http") or {}
                sib_pre_gen = _verify_rank0_load_doc(
                    krid, kr, sib_sp, sib_http.get("load"),
                    auth_wi=sib_auth_wi or expected_instances.get(krid),
                    probe_unix_ts=kres.get("probe_unix_ts"),
                    label="sibling ",
                )
                _verify_rank0_load_doc(
                    krid, kr, sib_sp, kres.get("post_load"),
                    auth_wi=sib_auth_wi or expected_instances.get(krid),
                    probe_unix_ts=kres.get("post_probe_unix_ts"),
                    expected_engine_gen=sib_pre_gen,
                    label="sibling post-probe ",
                )
                if len(failures) != sib_fl_before:
                    ring_ok = False
            if ring_ok:
                passed_ids.add(krid)
        return passed_ids

    # Phase 1 (BOTH in-pool AND --off-pool): Capture AND validate dedicated PRE-RANK router snapshot BEFORE ANY rank probe or smoke!
    pre_run_id: str | None = None
    pre_fence_op: str | None = None
    pre_fence_gen: Any = None
    pre_lane_sha: str | None = None
    pre_state_sig: Any = None
    pre_worker_instances: dict[str, str] = {}
    pre_live_sib_ids: set[str] = set()
    pre_registered_ids: set[str] = set()
    router_pre_req: dict[str, Any] | None = None
    if router.get("enabled"):
        router_pre_req = _build_router_probe_req(
            cfg,
            mode="verify",
            smoke_model=None,
            bootstrap_empty=(off_pool and not sibling_rings),
            expected_safety_store_id=expected_safety_store_id,
        )
        try:
            pre_router_res = runner.probe(router["ssh"], router_pre_req, timeout=ssh_timeout)
        except Exception as exc:
            exc_disp = _format_probe_exception(exc)
            failures.append(f"router (pre-verify) ({rhk}): {exc_disp}")
            hosts[f"{rhk}#pre_verify"] = {"ok": False, "error": exc_disp}
            res_fail: dict[str, Any] = {"ok": False, "failures": failures, "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=verify_expected_hc)}
            if allow_stale_quarantine:
                res_fail["pre_restart_quarantine_only"] = True
            return res_fail
        hosts[f"{rhk}#pre_verify"] = pre_router_res
        if not off_pool:
            hosts[rhk] = pre_router_res
        (
            pre_run_id, pre_fence_op, pre_fence_gen, pre_lane_sha,
            pre_state_sig, pre_worker_instances, pre_live_sib_ids, pre_registered_ids,
        ) = _check_router_snapshot(pre_router_res, label=" (pre-verify)")
        if not pre_run_id:
            failures.append(f"router (pre-verify) ({rhk}): missing valid router_run_id before rank probes")
        if not pre_lane_sha:
            failures.append(f"router (pre-verify) ({rhk}): missing valid lane_key_env SHA-256 before rank probes")
        if off_pool and (not pre_fence_op or pre_fence_gen is None):
            failures.append(f"router (pre-verify) ({rhk}): missing valid stop fence identity before rank probes")
        # Abort IMMEDIATELY if the pre-rank router snapshot failed — NEVER issue rank/sibling probes or smoke!
        if failures:
            res_early: dict[str, Any] = {"ok": False, "failures": failures, "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=verify_expected_hc)}
            if allow_stale_quarantine:
                res_early["pre_restart_quarantine_only"] = True
            return res_early

        assert pre_lane_sha is not None
        # Phase 1.5 (--off-pool): Direct sibling live authentication & lane-key parity!
        if off_pool and allow_stale_quarantine:
            key_check_rings = sibling_rings if sibling_rings else rings
            _verify_sibling_live_auth(
                key_check_rings,
                check_live_auth=bool(sibling_rings),
                want_lane_sha=pre_lane_sha,
                expected_instances=pre_worker_instances,
                tag="pre-restart",
            )
            try:
                post_q_rres = runner.probe(router["ssh"], router_pre_req, timeout=ssh_timeout)
            except Exception as exc:
                failures.append(f"router (post-verify) ({rhk}): {_format_probe_exception(exc)}")
            else:
                hosts[f"{rhk}#post_verify"] = post_q_rres
                (
                    post_run_id, post_fence_op, post_fence_gen, post_lane_sha,
                    post_state_sig, _pwi, _plsi, _pri,
                ) = _check_router_snapshot(post_q_rres, label=" (post-verify)")
                if not post_run_id or pre_run_id != post_run_id:
                    failures.append(
                        f"router ({rhk}): router_run_id changed during --allow-stale-quarantine verification ({pre_run_id!r} -> {post_run_id!r})"
                    )
                if pre_fence_op != post_fence_op or pre_fence_gen != post_fence_gen:
                    failures.append(
                        f"router ({rhk}): stop fence changed during --allow-stale-quarantine verification "
                        f"(op={pre_fence_op!r}->{post_fence_op!r}, gen={pre_fence_gen!r}->{post_fence_gen!r})"
                    )
                if not post_lane_sha or pre_lane_sha != post_lane_sha:
                    failures.append(
                        f"router ({rhk}): lane_key_env SHA-256 changed during --allow-stale-quarantine verification "
                        f"({pre_lane_sha[:16]!r} -> {(post_lane_sha or '')[:16]!r})"
                    )
                if pre_state_sig != post_state_sig:
                    failures.append(
                        f"router ({rhk}): router membership, worker instance/reg_gen, topology generations, fences, unit, or loaded key changed during --allow-stale-quarantine verification"
                    )
            return {
                "ok": len(failures) == 0,
                "failures": failures,
                "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=verify_expected_hc),
                "pre_restart_quarantine_only": True,
            }
        elif off_pool and sibling_rings:
            sibs_to_verify = [s for s in sibling_rings if s["id"] in pre_registered_ids]
            verified_sibs = _verify_sibling_live_auth(
                sibs_to_verify,
                check_live_auth=True,
                want_lane_sha=pre_lane_sha,
                expected_instances=pre_worker_instances,
                tag="off-pool sibling",
            )
            if not (verified_sibs & pre_live_sib_ids):
                failures.append(
                    f"router (pre-verify) ({rhk}): zero surviving sibling rings passed live authenticated /v1/models and lane-key parity"
                )
            # Abort IMMEDIATELY if ANY sibling authentication, listener ownership, or lane-key check failed!
            if failures:
                return {"ok": False, "failures": failures, "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=verify_expected_hc)}

    # Phase 2: Collect rank (and for in-pool --smoke ONLY, routed smoke) live state AFTER Phase 1 router guard validation passed!
    rank_hosts, rank_errors = _collect_live_state(
        cfg,
        runner,
        mode="verify",
        ring_id=ring_id,
        smoke=smoke,
        off_pool=off_pool,
        include_router=bool(not off_pool and smoke and router.get("enabled")),
        expected_safety_store_id=expected_safety_store_id,
        ssh_timeout=ssh_timeout,
    )
    hosts.update(rank_hosts)
    failures.extend(rank_errors)

    rank0_lane_hashes: dict[str, str] = {}
    rank0_worker_instances: dict[str, str] = {}
    for ring in rings:
        rid = ring["id"]
        specs = build_launch_specs(cfg, ring, expected_release_id or "verify-check", registry)
        ring_cur = f"{base_dir}/rings/{rid}/current"
        ring_rel_prefix = f"{base_dir}/rings/{rid}/releases/"
        want_rel_dir = f"{ring_rel_prefix}{expected_release_id}" if expected_release_id else None
        ring_observed_releases: dict[int, str] = {}
        for sp in specs:
            hk = sp["host_key"]
            hres = hosts.get(hk)
            if not isinstance(hres, dict) or hres.get("error") or hres.get("ok") is not True:
                failures.append(
                    f"{rid} rank {sp['rank']} ({hk}): host probe returned error/unsuccessful envelope ({_format_failed_probe_envelope(hres)})"
                )
                continue
            u = (hres.get("units") or {}).get(sp["service_name"]) or {}
            if u.get("ActiveState") != "active" or u.get("SubState") != "running":
                failures.append(
                    f"{rid} rank {sp['rank']} ({hk}): unit {sp['service_name']} not active/running "
                    f"({_redact_unit_dict(u, verify_exe_specs)})"
                )
            got_link = (hres.get("links") or {}).get(ring_cur)
            got_link_disp = _redact_release_link(got_link, verify_link_pfxs)
            got_exe_disp = _redact_release_exe(u.get("proc_exe"), verify_exe_specs)
            if want_rel_dir:
                if got_link != want_rel_dir:
                    failures.append(f"{rid} rank {sp['rank']} ({hk}): current symlink={got_link_disp!r} != {want_rel_dir!r}")
                want_exe = f"{want_rel_dir}/bin/ds41-serve"
                if u.get("proc_exe") != want_exe:
                    failures.append(f"{rid} rank {sp['rank']} ({hk}): /proc/pid/exe={got_exe_disp!r} != {want_exe!r}")
            else:
                got_rel_id = _extract_release_dir_id(got_link, ring_rel_prefix)
                if got_rel_id is None:
                    failures.append(
                        f"{rid} rank {sp['rank']} ({hk}): current symlink={got_link_disp!r} is missing or not a valid release under {ring_rel_prefix!r}"
                    )
                else:
                    ring_observed_releases[int(sp["rank"])] = got_rel_id
                    if u.get("proc_exe") != f"{got_link}/bin/ds41-serve":
                        failures.append(
                            f"{rid} rank {sp['rank']} ({hk}): running /proc/pid/exe={got_exe_disp!r} != current {got_link + '/bin/ds41-serve'!r}"
                        )

            if sp["rank"] == 0:
                pre_pid = u.get("MainPID")
                pre_pid_int = int(pre_pid) if isinstance(pre_pid, str) and pre_pid.isdigit() and int(pre_pid) > 0 else None
                pre_inodes = _verify_listener_ownership(
                    f"{rid} rank 0 ({hk}) pre-probe",
                    hres.get("pre_listener"),
                    want_host=ring["bind_host"],
                    want_port=int(ring["port"]),
                    want_pid=pre_pid_int,
                    failures=failures,
                )
                ak = hres.get("api_key_file_check")
                if not isinstance(ak, dict) or not (ak.get("exists") and ak.get("mode_ok") and ak.get("valid")):
                    failures.append(f"{rid} rank 0 ({hk}): api_key_file invalid for verify ({_redact_key_check_summary(ak)})")
                elif not isinstance(ak.get("secret_sha256"), str) or not fc.HEX_64_RE.match(ak["secret_sha256"]):
                    failures.append(f"{rid} rank 0 ({hk}): api_key_file missing valid 64-hex secret_sha256")
                else:
                    rank0_lane_hashes[rid] = ak["secret_sha256"]
                eauth = hres.get("engine_auth")
                auth_wi: str | None = None
                if not isinstance(eauth, dict) or eauth.get("ok") is not True:
                    failures.append(
                        f"{rid} rank 0 ({hk}): running ds41-serve rejected authenticated /v1/models with on-disk api_key_file "
                        f"({_redact_auth_smoke_summary(eauth)!r}); restart rank 0 or reconcile rotated lane key"
                    )
                else:
                    raw_awi = eauth.get("worker_instance_id")
                    if isinstance(raw_awi, str) and fc.HEX_32_RE.match(raw_awi):
                        auth_wi = raw_awi
                        rank0_worker_instances[rid] = auth_wi
                    else:
                        failures.append(
                            f"{rid} rank 0 ({hk}): authenticated /v1/models missing canonical 32-hex X-DS-Worker-Instance header ({_redact_auth_smoke_summary(eauth)!r})"
                        )
                    want_mods = _expected_ring_model_ids(ring)
                    _verify_engine_auth_models(f"{rid} rank 0 ({hk})", eauth, want_mods, failures)
                http = hres.get("engine_http") or {}
                hlth = http.get("health") or {}
                if hlth.get("status") != 200:
                    failures.append(f"{rid}: /health status={_redact_diag_val(hlth.get('status'))!r} != 200")
                else:
                    hlth_wi = hlth.get("worker_instance_id")
                    if not isinstance(hlth_wi, str) or not fc.HEX_32_RE.match(hlth_wi):
                        failures.append(f"{rid}: /health missing canonical 32-hex X-DS-Worker-Instance header ({_redact_diag_val(hlth_wi)!r})")
                    elif auth_wi and hlth_wi != auth_wi:
                        failures.append(
                            f"{rid}: /health X-DS-Worker-Instance header={hlth_wi!r} != authenticated /v1/models worker_instance_id={auth_wi!r} (rank 0 restarted mid-verify)"
                        )
                pre_engine_gen = _verify_rank0_load_doc(
                    rid, ring, sp, http.get("load"),
                    auth_wi=auth_wi,
                    probe_unix_ts=hres.get("probe_unix_ts"),
                    label="",
                )
                vmode = str((ring.get("vision") or {}).get("mode", "builtin"))
                vis_res = http.get("vision") or {}
                _verify_vision_response(rid, vmode, vis_res, failures)
                if vis_res.get("status") == 200:
                    vis_wi = vis_res.get("worker_instance_id")
                    if not isinstance(vis_wi, str) or not fc.HEX_32_RE.match(vis_wi):
                        failures.append(f"{rid}: /health/vision missing canonical 32-hex X-DS-Worker-Instance header ({_redact_diag_val(vis_wi)!r})")
                    elif auth_wi and vis_wi != auth_wi:
                        failures.append(
                            f"{rid}: /health/vision X-DS-Worker-Instance header={vis_wi!r} != authenticated /v1/models worker_instance_id={auth_wi!r} (rank 0 restarted mid-verify)"
                        )
                if smoke:
                    sm = hres.get("smoke") or {}
                    if not sm.get("ok"):
                        failures.append(f"{rid}: --smoke failed: {_redact_auth_smoke_summary(sm)}")
                    else:
                        sm_wi = sm.get("worker_instance_id")
                        if not isinstance(sm_wi, str) or not fc.HEX_32_RE.match(sm_wi):
                            failures.append(f"{rid}: --smoke missing canonical 32-hex X-DS-Worker-Instance header ({_redact_auth_smoke_summary(sm)!r})")
                        elif auth_wi and sm_wi != auth_wi:
                            failures.append(
                                f"{rid}: --smoke worker_instance_id={sm_wi!r} != authenticated /v1/models worker_instance_id={auth_wi!r} (rank 0 restarted mid-verify)"
                            )
                # Full post-probe rank-0 serving, maintenance, freshness, credit, PID/exe, AND TCP listener ownership recheck!
                _verify_rank0_load_doc(
                    rid, ring, sp, hres.get("post_load"),
                    auth_wi=auth_wi,
                    probe_unix_ts=hres.get("post_probe_unix_ts"),
                    expected_engine_gen=pre_engine_gen,
                    label="post-probe ",
                )
                post_u = (hres.get("post_units") or {}).get(sp["service_name"])
                pre_exe = u.get("proc_exe")
                if (
                    not isinstance(post_u, dict)
                    or pre_pid_int is None
                    or not isinstance(pre_exe, str) or not pre_exe
                    or post_u.get("ActiveState") != "active"
                    or post_u.get("SubState") != "running"
                    or post_u.get("MainPID") != pre_pid
                    or post_u.get("proc_exe") != pre_exe
                ):
                    failures.append(
                        f"{rid} rank 0 ({hk}): post-probe unit process identity changed "
                        f"({pre_pid!r}/{_redact_release_exe(pre_exe, verify_exe_specs)!r} -> {_redact_unit_dict(post_u, verify_exe_specs)!r})"
                    )
                post_inodes = _verify_listener_ownership(
                    f"{rid} rank 0 ({hk}) post-probe",
                    hres.get("post_listener"),
                    want_host=ring["bind_host"],
                    want_port=int(ring["port"]),
                    want_pid=pre_pid_int,
                    failures=failures,
                )
                if pre_inodes is not None and post_inodes is not None and pre_inodes != post_inodes:
                    failures.append(
                        f"{rid} rank 0 ({hk}): TCP listener socket inodes changed during verification ({pre_inodes!r} -> {post_inodes!r})"
                    )
        if not want_rel_dir and len(set(ring_observed_releases.values())) > 1:
            rank_rel_summary = ", ".join(f"rank{rk}={rel}" for rk, rel in sorted(ring_observed_releases.items()))
            failures.append(
                f"{rid}: mixed release IDs across ranks ({rank_rel_summary}); all ranks in a TP ring must run the same release"
            )

    if len(set(rank0_lane_hashes.values())) > 1:
        short = {k: v[:16] for k, v in sorted(rank0_lane_hashes.items())}
        failures.append(f"rank-0 lane API key SHA-256 mismatch across rings: {short}")

    # Phase 3: Post-rank router continuity & smoke verification (BOTH in-pool AND --off-pool)
    if router.get("enabled"):
        assert router_pre_req is not None
        if not off_pool:
            if smoke:
                rres_smoke = hosts.get(rhk) or {}
                (
                    in_run_id, _f_op, _f_gen, router_lane_sha, in_state_sig,
                    r_worker_instances, _r_lsi, _r_reg,
                ) = _check_router_snapshot(rres_smoke)
                if not pre_run_id or pre_run_id != in_run_id:
                    failures.append(
                        f"router ({rhk}): router_run_id changed between pre-verify and routed --smoke ({pre_run_id!r} -> {in_run_id!r})"
                    )
                if not pre_lane_sha or pre_lane_sha != router_lane_sha:
                    failures.append(
                        f"router ({rhk}): lane_key_env SHA-256 changed between pre-verify and routed --smoke "
                        f"({(pre_lane_sha or '')[:16]!r} -> {(router_lane_sha or '')[:16]!r})"
                    )
                if pre_state_sig != in_state_sig:
                    failures.append(
                        f"router ({rhk}): router identity, listeners, readiness/drain state, keystore digest, persistent store, or membership changed between pre-verify and routed --smoke"
                    )
            else:
                in_run_id, router_lane_sha, in_state_sig, r_worker_instances = (
                    pre_run_id, pre_lane_sha, pre_state_sig, pre_worker_instances
                )
            if router_lane_sha:
                for rid, r0_sha in sorted(rank0_lane_hashes.items()):
                    if r0_sha != router_lane_sha:
                        failures.append(
                            f"router ({rhk}): lane_key_env SHA-256={router_lane_sha[:16]} != "
                            f"ring '{rid}' rank-0 api_key_file SHA-256={r0_sha[:16]}"
                        )
            for rid, r0_wi in sorted(rank0_worker_instances.items()):
                want_wi = r_worker_instances.get(rid)
                if want_wi and r0_wi != want_wi:
                    failures.append(
                        f"router ({rhk}): ring '{rid}' live authenticated worker_instance_id={r0_wi!r} != "
                        f"/workers last_worker_instance_id={want_wi!r}"
                    )
            post_lbl = " (post-smoke)" if smoke else " (post-verify)"
            post_key = f"{rhk}#post_smoke" if smoke else f"{rhk}#post_verify"
            phase_desc = "after routed --smoke" if smoke else "after verification"
            try:
                post_in_rres = runner.probe(router["ssh"], router_pre_req, timeout=ssh_timeout)
            except Exception as exc:
                failures.append(f"router{post_lbl} ({rhk}): {_format_probe_exception(exc)}")
            else:
                hosts[post_key] = post_in_rres
                (
                    post_in_run_id, _pf_op, _pf_gen, post_in_lane_sha,
                    post_in_sig, _pwi_in, _plsi_in, _pri_in,
                ) = _check_router_snapshot(post_in_rres, label=post_lbl)
                if not in_run_id or in_run_id != post_in_run_id:
                    failures.append(
                        f"router ({rhk}): router_run_id changed {phase_desc} ({in_run_id!r} -> {post_in_run_id!r})"
                    )
                if not router_lane_sha or router_lane_sha != post_in_lane_sha:
                    failures.append(
                        f"router ({rhk}): lane_key_env SHA-256 changed {phase_desc} "
                        f"({(router_lane_sha or '')[:16]!r} -> {(post_in_lane_sha or '')[:16]!r})"
                    )
                if in_state_sig != post_in_sig:
                    failures.append(
                        f"router ({rhk}): router identity, listeners, readiness/drain state, keystore digest, persistent store, or membership changed {phase_desc}"
                    )
        else:
            if pre_lane_sha:
                for rid, r0_sha in sorted(rank0_lane_hashes.items()):
                    if r0_sha != pre_lane_sha:
                        failures.append(
                            f"router (pre-verify) ({rhk}): lane_key_env SHA-256={pre_lane_sha[:16]} != "
                            f"ring '{rid}' rank-0 api_key_file SHA-256={r0_sha[:16]}"
                        )
            try:
                post_rres = runner.probe(router["ssh"], router_pre_req, timeout=ssh_timeout)
            except Exception as exc:
                failures.append(f"router (post-verify) ({rhk}): {_format_probe_exception(exc)}")
            else:
                hosts[f"{rhk}#post_verify"] = post_rres
                (
                    post_run_id, post_fence_op, post_fence_gen, post_lane_sha,
                    post_state_sig, _pwi2, _plsi2, _pri2,
                ) = _check_router_snapshot(post_rres, label=" (post-verify)")
                if not pre_run_id or pre_run_id != post_run_id:
                    failures.append(
                        f"router ({rhk}): router_run_id changed during --off-pool verification ({pre_run_id!r} -> {post_run_id!r})"
                    )
                if pre_fence_op != post_fence_op or pre_fence_gen != post_fence_gen:
                    failures.append(
                        f"router ({rhk}): stop fence changed during --off-pool verification "
                        f"(op={pre_fence_op!r}->{post_fence_op!r}, gen={pre_fence_gen!r}->{post_fence_gen!r})"
                    )
                if not pre_lane_sha or pre_lane_sha != post_lane_sha:
                    failures.append(
                        f"router ({rhk}): lane_key_env SHA-256 changed during --off-pool verification "
                        f"({(pre_lane_sha or '')[:16]!r} -> {(post_lane_sha or '')[:16]!r})"
                    )
                if pre_state_sig != post_state_sig:
                    failures.append(
                        f"router ({rhk}): router membership, worker instance/reg_gen, topology generations, fences, unit, or loaded key changed during --off-pool verification"
                    )
                elif post_lane_sha:
                    for rid, r0_sha in sorted(rank0_lane_hashes.items()):
                        if r0_sha != post_lane_sha:
                            failures.append(
                                f"router (post-verify) ({rhk}): lane_key_env SHA-256={post_lane_sha[:16]} != "
                                f"ring '{rid}' rank-0 api_key_file SHA-256={r0_sha[:16]}"
                            )

    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "hosts": _sanitize_returned_hosts(hosts, cfg, expected_hc=verify_expected_hc),
    }


# ============================================================================
# CLI Entrypoint
# ============================================================================


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Declarative ds41-fast fleet validator, renderer, and read-only verifier")
    ap.add_argument("--config", type=pathlib.Path, required=True, help="Path to cluster.toml / multi-ring.toml")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="Validate TOML manifest, profiles, switch registry, and UMA memory floors")

    p_ik = sub.add_parser("init-keys", help="Generate local 0600 key files (never prints secret values)")
    p_ik.add_argument("--out", type=pathlib.Path, required=True, help="Output directory (created mode 0700)")
    p_ik.add_argument("--force", action="store_true", help="Overwrite existing key files")

    p_rd = sub.add_parser("render", help="Render deterministic per-host configs, systemd units, and SHA256SUMS")
    p_rd.add_argument("--out", type=pathlib.Path, required=True, help="Output bundle directory")
    p_rd.add_argument("--release-id", default="v1.0.0", help="Release identifier embedded in paths/manifest")
    p_rd.add_argument("--safety-store-id", default=None, help="32-hex router safety_store_id to pin in unit ExecStart")
    p_rd.add_argument("--bootstrap-empty", action="store_true", help="Render router with WORKERS_JSON=[] and --bootstrap-empty")
    p_rd.add_argument("--exclude-ring", action="append", default=[], help="Exclude ring ID from WORKERS_JSON while keeping it in ALLOWED_WORKER_URLS (for rolling maintenance)")
    p_rd.add_argument("--force", action="store_true", help="Overwrite an existing verified fleet bundle directory")

    p_pf = sub.add_parser("preflight", help="Read-only SSH host readiness check")
    p_pf.add_argument("--ring", default=None, help="Limit checks to a single ring ID")
    p_pf.add_argument("--ssh-timeout", type=int, default=30, help="SSH probe timeout in seconds")

    p_st = sub.add_parser("status", help="Read-only cluster status across ranks and router")
    p_st.add_argument("--ring", default=None, help="Limit status to a single ring ID")
    p_st.add_argument("--ssh-timeout", type=int, default=30, help="SSH probe timeout in seconds")

    p_vf = sub.add_parser("verify", help="Read-only post-deploy contract verification")
    p_vf.add_argument("--ring", default=None, help="Limit verification to a single ring ID")
    p_vf.add_argument("--expected-release-id", default=None, help="Assert ring active release symlink and /proc/pid/exe match")
    p_vf.add_argument("--expected-router-release-id", default=None, help="Assert router active release symlink and /proc/pid/exe match")
    p_vf.add_argument("--expected-safety-store-id", default=None, help="Assert router disk and live safety_store_id match (32 hex)")
    p_vf.add_argument("--off-pool", action="store_true", help="Verify selected --ring off-pool (absent from router, finalized stop fence, sibling live)")
    p_vf.add_argument("--also-excluded-ring", action="append", default=[], help="With --off-pool, additional ring ID(s) also excluded with committed live+durable stop fences (for Case 0 multi-ring progressive recovery)")
    p_vf.add_argument("--expected-stop-fence-op-id", default=None, help="With --off-pool, assert active finalized stop fence matches this op_id")
    p_vf.add_argument("--allow-maintenance-fence", action="store_true", help="With --off-pool + --expected-stop-fence-op-id, accept a committed maintenance_force_lease stop fence after crash-epoch reconciliation and drain release")
    p_vf.add_argument("--allow-stale-quarantine", action="store_true", help="Pre-restart router certification gate ONLY: with --off-pool + --expected-stop-fence-op-id, run full unit/env/key/store/fence/sibling audit while permitting only the excluded target in quarantined_startup_workers before controlled systemctl restart")
    p_vf.add_argument("--smoke", action="store_true", help="Run a 1-token /v1/chat/completions probe using api_key_file")
    p_vf.add_argument("--ssh-timeout", type=int, default=30, help="SSH probe timeout in seconds")
    return ap


def main(argv: list[str] | None = None, *, runner: Runner | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        reg = load_registry()
        cfg = load_and_validate_config(args.config, reg)
        run = runner if runner is not None else SshRunner()
        if args.cmd == "validate":
            res = cmd_validate(cfg, reg)
        elif args.cmd == "init-keys":
            res = cmd_init_keys(cfg, args.out, force=args.force)
        elif args.cmd == "render":
            res = cmd_render(
                cfg, reg, args.out,
                release_id=args.release_id,
                safety_store_id=args.safety_store_id,
                bootstrap_empty=args.bootstrap_empty,
                exclude_rings=args.exclude_ring,
                force=args.force,
            )
        elif args.cmd == "preflight":
            res = cmd_preflight(cfg, reg, run, ring_id=args.ring, ssh_timeout=args.ssh_timeout)
        elif args.cmd == "status":
            res = cmd_status(cfg, run, ring_id=args.ring, ssh_timeout=args.ssh_timeout, registry=reg)
        elif args.cmd == "verify":
            res = cmd_verify(
                cfg, reg, run,
                ring_id=args.ring,
                expected_release_id=args.expected_release_id,
                expected_router_release_id=args.expected_router_release_id,
                expected_safety_store_id=args.expected_safety_store_id,
                off_pool=args.off_pool,
                also_excluded_rings=args.also_excluded_ring,
                expected_stop_fence_op_id=args.expected_stop_fence_op_id,
                allow_maintenance_fence=args.allow_maintenance_fence,
                allow_stale_quarantine=args.allow_stale_quarantine,
                smoke=args.smoke,
                ssh_timeout=args.ssh_timeout,
            )
        else:
            raise FleetError(f"unknown subcommand: {args.cmd}")
    except (FleetError, fc.FleetContractError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
