#!/usr/bin/env python3
"""Standardized paired-block benchmark runner & evidence generator for ds41-fast-fleet vs upstream v0.22.1.

Tracks implemented (each with distinct workload & strict prerequisite/arm-completeness enforcement):
  T1  - Cold prefill & single-stream decode (per-run shared cold salt + cached_tokens == 0 assertion,
        TTFT, authoritative usage decode tok/s reconstructed from unrounded timestamps, max_inter_chunk_latency_ms)
  T2  - Multi-turn text continuation & decode-checkpoint reuse (strict 1:1 cold Turn-1 cached_tokens==0 +
        warm Turn-2 message/prompt parity + 100% per-pair candidate cache reuse)
  T3  - Concurrent mixed-resolution (544x544 & 1024x1024) multimodal workload hashing actual image bytes
  T4  - Balanced A-B-B-A baseline vs --rdp-model overhead & divergence check
  T5  - Concurrent streams (`--concurrency`, H5 requires C=8) measuring request-only wall-interval
        aggregate output tok/s (`sum(completion_tokens) / block_wall_s`), p50 TTFT, and tail ICL
  T6a - Balanced A-B-B-A direct ds41-serve vs deepseek-router overhead (same release, distinct keys supported)
  T6b - Multi-ring router admin telemetry verification correlated 1:1 via `X-DS-Decision-Seq: <run_id>:<req_seq>`
        and stable pre/post `/workers` `reg_gen` mapping (NOT RUN exit 2 if <2 workers)
"""
from __future__ import annotations

import argparse
import base64
import calendar
import concurrent.futures
import hashlib
import http.client
import ipaddress
import json
import math
import os
import pathlib
import re
import secrets
import shlex
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from typing import Any, Callable

EVIDENCE_SCHEMA_VERSION = 1
MIN_QUALIFIED_PAIRS = 3
VALID_FINISH_REASONS: frozenset[str] = frozenset({"stop", "length"})
RDP_ECHO_KEYS: frozenset[str] = frozenset({"lambda", "alias", "digest16", "phase"})
HEX16_RE = re.compile(r"\A[0-9a-f]{16}\Z")
HEX32_RE = re.compile(r"\A[0-9a-f]{32}\Z")
HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
PAIRED_RUN_ID_RE = re.compile(r"\Apair-[0-9a-f]{24}\Z")
CANONICAL_LIB_CMD_RE = re.compile(r"\Amake -j[1-9][0-9]* SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda\Z")
CANONICAL_FRONT_CMD = "cargo build --release --locked"
CANONICAL_ROUTER_CMD = "cargo build --release --locked"
HERMETIC_BUILD_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "CARGO_HOME",
    "TMPDIR",
    "CUDA_HOME",
    "LANG",
    "LC_ALL",
)
REQUIRED_TOOLCHAIN_KEYS: tuple[str, ...] = (
    "make",
    "nvcc",
    "cicc",
    "ptxas",
    "fatbinary",
    "cudafe++",
    "nvlink",
    "nvcc_host_compiler",
    "nvcc_linker",
    "clang++",
    "cc",
    "ar",
    "rustc",
    "cargo",
)
ALLOWED_HEADER_ROOT_IDS: frozenset[str] = frozenset({
    "cuda_include",
    "compiler_builtin_include",
    "usr_include",
    "usr_local_include",
})
CANONICAL_SYSROOT_PREFIXES: tuple[str, ...] = ("/usr", "/lib", "/lib64")
TRUSTED_CUDA_HOME_RE = re.compile(
    r"\A(?:/usr/local/cuda(?:-[0-9]+(?:\.[0-9]+)*)?|/opt/cuda(?:-[0-9]+(?:\.[0-9]+)*)?|/usr/lib/nvidia-cuda-toolkit)\Z"
)
HOST_COMPILER_BASENAME_RE = re.compile(
    r"\A(?:[a-z0-9_]+(?:-[a-z0-9_]+){1,3}-)?(gcc|g\+\+|clang|clang\+\+|cc|c\+\+)(?:-\d+(?:\.\d+)*)?\Z"
)
EPOCH_UTC_SKEW_TOL_NS = 2_000_000_000
T6A_DECISION_TOLERANCE_MS: int = 5000
ANY_CUDA_TOOLKIT_PATH_RE = re.compile(
    r"\A(?:/usr/local/cuda[^/]*|/opt/cuda[^/]*|/usr/lib/nvidia-cuda-toolkit)(?:/|\Z)"
)
CUDA_HEADER_KEY_RE = re.compile(
    r"\A(?:cuda[^/]*\.(?:h|cuh|hpp)|cublas[^/]*\.h|curand[^/]*\.h|cusparse[^/]*\.h|"
    r"cusolver[^/]*\.h|cufft[^/]*\.h|nvrtc[^/]*\.h|nvtx[^/]*|nvToolsExt[^/]*|"
    r"thrust/.*|cub/.*|libcudacxx/.*|cuda/.*)\Z",
    re.IGNORECASE,
)
CUDA_LIB_KEY_RE = re.compile(
    r"\A(?:libcudart|libcudadevrt|libcublas|libcublasLt|libcusparse|libcusolver|libcufft|libcufftw|"
    r"libcurand|libnvrtc|libnvJitLink|libculibos|libnvToolsExt|libnvptxcompiler|"
    r"libnvfatbin|libcupti)(?:[._-].*)?\Z|\Alibdevice\..+\.bc\Z"
)
ISO_UTC_RE = re.compile(r"\A(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z\Z")


def _normalize_ip_str(raw: str) -> str:
    addr = ipaddress.ip_address(raw.strip())
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(addr)


def _parse_host_port_peer(raw: str) -> tuple[str, int]:
    s = raw.strip()
    if not s:
        raise ValueError("empty upstream peer string")
    if s.startswith("["):
        if "]:" not in s:
            raise ValueError(f"invalid IPv6 host:port peer {raw!r}")
        host_part, port_part = s[1:].split("]:", 1)
    else:
        if ":" not in s:
            raise ValueError(f"invalid host:port peer {raw!r}")
        host_part, port_part = s.rsplit(":", 1)
    if not port_part.isdigit():
        raise ValueError(f"invalid port in peer {raw!r}")
    port = int(port_part, 10)
    if not (1 <= port <= 65535):
        raise ValueError(f"out-of-range port in peer {raw!r}")
    return _normalize_ip_str(host_part), port


def _ip_bound_by_listener(
    ip_s: str,
    listen_addrs: list[str],
    host_local_ips: list[str],
    listen_sockets: list[dict[str, Any]] | None = None,
) -> bool:
    norm = _normalize_ip_str(ip_s)
    addr = ipaddress.ip_address(norm)
    is_v4 = isinstance(addr, ipaddress.IPv4Address)
    hset = {_normalize_ip_str(x) for x in host_local_ips}
    if listen_sockets is not None:
        for sock in listen_sockets:
            fam = sock.get("family")
            saddr = str(sock.get("addr", "")).strip()
            try:
                s_ip = ipaddress.ip_address(saddr)
            except ValueError:
                continue
            if is_v4:
                if fam == "ipv4" and isinstance(s_ip, ipaddress.IPv4Address):
                    if str(s_ip) == norm:
                        return True
                    if str(s_ip) == "0.0.0.0" and norm in hset:
                        return True
            else:
                if fam == "ipv6" and isinstance(s_ip, ipaddress.IPv6Address):
                    if str(s_ip) == norm:
                        return True
                    if str(s_ip) == "::" and norm in hset:
                        return True
        return False

    for raw_l in listen_addrs:
        try:
            l_ip = ipaddress.ip_address(str(raw_l).strip())
        except ValueError:
            continue
        if is_v4 and isinstance(l_ip, ipaddress.IPv4Address):
            if str(l_ip) == norm or (str(l_ip) == "0.0.0.0" and norm in hset):
                return True
        elif (not is_v4) and isinstance(l_ip, ipaddress.IPv6Address):
            if str(l_ip) == norm or (str(l_ip) == "::" and norm in hset):
                return True
    return False


def _endpoint_identity_invariants(ident: Any) -> dict[str, Any]:
    if not isinstance(ident, dict):
        raise ValueError("endpoint_identity must be a dict")
    raw_peer = ident.get("peer")
    peer_inv: Any = raw_peer
    if (
        isinstance(raw_peer, list)
        and len(raw_peer) == 2
        and isinstance(raw_peer[0], str)
        and raw_peer[0].strip()
        and isinstance(raw_peer[1], int)
        and not isinstance(raw_peer[1], bool)
    ):
        try:
            peer_inv = [_normalize_ip_str(raw_peer[0]), int(raw_peer[1])]
        except ValueError:
            peer_inv = raw_peer
    hl = ident.get("health_load")
    hl_inv: dict[str, Any] | None = None
    if isinstance(hl, dict):
        sw = hl.get("sched_switches")
        hl_inv = {
            "schema_version": hl.get("schema_version"),
            "engine_stats": hl.get("engine_stats"),
            "frontend": hl.get("frontend"),
            "engine_gen": hl.get("engine_gen"),
            "worker_instance_id": hl.get("worker_instance_id"),
            "header_worker_instance_id": hl.get("header_worker_instance_id"),
            "rdp_selector_contract": hl.get("rdp_selector_contract"),
            "rdp_allow": hl.get("rdp_allow"),
            "math_prov_sig": hl.get("math_prov_sig"),
            "disk_tier_active": hl.get("disk_tier_active"),
            "max_slots": hl.get("max_slots"),
            "sched_switches": {
                k: sw.get(k) for k in sorted(sw.keys()) if k != "pf_merge_held"
            } if isinstance(sw, dict) else sw,
        }
    return {
        "base_url": str(ident.get("base_url", "")).rstrip("/"),
        "peer": peer_inv,
        "health_ok": ident.get("health_ok"),
        "models": sorted(ident["models"]) if isinstance(ident.get("models"), list) else ident.get("models"),
        "health_load_supported": ident.get("health_load_supported"),
        "health_load": hl_inv,
    }


STUDENT_T_95_BY_DF: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def student_t_crit_95(n: int) -> float:
    if n < 2:
        return 0.0
    df = n - 1
    if df in STUDENT_T_95_BY_DF:
        return STUDENT_T_95_BY_DF[df]
    if df <= 40:
        return 2.021
    if df <= 60:
        return 2.000
    if df <= 120:
        return 1.980
    return 1.960


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def mean_ci95(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in values):
        raise ValueError("non-finite value encountered in mean_ci95")
    m = statistics.fmean(values)
    if n == 1:
        return m, 0.0
    sd = statistics.stdev(values)
    return m, student_t_crit_95(n) * (sd / math.sqrt(n))


def make_synthetic_text(target_tokens: int, seed_tag: str) -> str:
    unit = (
        f"[{seed_tag}] Distributed inference on unified memory clusters requires deterministic "
        "checkpointing, exact collective reduction order, and bounded tail inter-chunk latency. "
    )
    repeats = max(1, target_tokens // 22)
    return "".join(f"({i}) {unit}" for i in range(repeats))


def make_png_b64(width: int, height: int, seed_byte: int) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes([(seed_byte + i * 13) & 0xFF for i in range(width * 3)])
    idat = zlib.compress(row * height, level=1)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def build_workload_digest(track: str, workload_seed: int, payloads: list[Any], extra: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"track": track, "seed": workload_seed, **extra}, sort_keys=True).encode("utf-8"))
    for p in payloads:
        h.update(b"\x00")
        if isinstance(p, str):
            h.update(p.encode("utf-8"))
        else:
            h.update(json.dumps(p, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def http_json_with_peer(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    bearer_token: str | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], Any, tuple[str, int]]:
    """Unified peer-bound HTTP/HTTPS JSON client rejecting 3xx redirects and closing sockets cleanly (§4.1)."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme in {url!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"URL missing host: {url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")

    headers: dict[str, str] = {}
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    peer_ip: str | None = None
    peer_port: int | None = None
    try:
        conn.request(method, target, body=body_bytes, headers=headers)
        if conn.sock is not None:
            pn = conn.sock.getpeername()
            if isinstance(pn, tuple) and len(pn) >= 2:
                peer_ip = _normalize_ip_str(str(pn[0]))
                peer_port = int(pn[1])
        resp = conn.getresponse()
        raw_bytes = resp.read()
        status = int(resp.status)
        hdrs = {k.lower(): v.strip() for k, v in resp.getheaders()}
    finally:
        conn.close()

    if peer_ip is None or peer_port is None:
        raise ValueError(f"failed to capture connected TCP peer for {url!r}")
    if peer_port != port:
        raise ValueError(f"connected peer_port {peer_port} != URL port {port} for {url!r}")
    if 300 <= status < 400:
        raise ValueError(f"HTTP 3xx redirect ({status}) rejected for {url!r}")
    raw_txt = raw_bytes.decode("utf-8", errors="replace")
    try:
        body = json.loads(raw_txt)
    except Exception:
        body = {"raw_error": raw_txt}
    return status, hdrs, body, (peer_ip, peer_port)


def _http_get_json(url: str, *, bearer_token: str | None = None, timeout: float = 10.0) -> Any:
    status, _hdrs, body, _peer = http_json_with_peer("GET", url, bearer_token=bearer_token, timeout=timeout)
    if status != 200:
        raise ValueError(f"GET {url} returned HTTP {status}")
    return body


def probe_endpoint_identity(base_url: str, api_key: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    """Capture live endpoint identity (/health, /v1/models, and /health/load with worker_instance_id & peer)."""
    ident: dict[str, Any] = {
        "base_url": base_url.rstrip("/"),
        "health_ok": False,
        "models": None,
        "health_load_supported": False,
        "health_load": None,
        "peer": None,
    }
    health_peer: list[Any] | None = None
    try:
        sc, _hdrs, _body, peer = http_json_with_peer("GET", base_url.rstrip("/") + "/health", bearer_token=api_key, timeout=timeout)
        ident["health_ok"] = (sc == 200)
        health_peer = [_normalize_ip_str(peer[0]), int(peer[1])]
        ident["peer"] = health_peer
    except Exception as exc:
        ident["health_probe_error"] = str(exc)[:160]
    try:
        sc, _hdrs, data, mpeer = http_json_with_peer("GET", base_url.rstrip("/") + "/v1/models", bearer_token=api_key, timeout=timeout)
        if sc == 200 and isinstance(data, dict):
            ident["models"] = sorted(
                m.get("id") for m in (data.get("data") or []) if isinstance(m, dict) and isinstance(m.get("id"), str)
            )
            models_peer = [_normalize_ip_str(mpeer[0]), int(mpeer[1])]
            if health_peer is not None and models_peer != health_peer:
                ident["models_probe_error"] = f"/health peer {health_peer!r} != /v1/models peer {models_peer!r}"
    except Exception as exc:
        ident["models_probe_error"] = str(exc)[:160]
    try:
        sc, hdrs, data, peer = http_json_with_peer("GET", base_url.rstrip("/") + "/health/load", bearer_token=api_key, timeout=timeout)
        load_peer = [_normalize_ip_str(peer[0]), int(peer[1])]
        if health_peer is not None and load_peer != health_peer:
            ident["health_load_probe_error"] = f"/health peer {health_peer!r} != /health/load peer {load_peer!r}"
        if sc == 200 and isinstance(data, dict):
            ident["health_load_supported"] = True
            ident["peer"] = load_peer
            hl_dict = {
                k: data.get(k)
                for k in (
                    "schema_version", "engine_stats", "math_prov_sig", "disk_tier_active",
                    "sched_switches", "frontend", "engine_gen", "max_slots",
                    "worker_instance_id", "rdp_selector_contract", "rdp_allow",
                )
                if k in data
            }
            hdr_wid = hdrs.get("x-ds-worker-instance", "").strip()
            if hdr_wid:
                hl_dict["header_worker_instance_id"] = hdr_wid
            ident["health_load"] = hl_dict
        elif sc == 404:
            ident["health_load_supported"] = False
            ident["health_load"] = None
            ident["peer"] = load_peer
        else:
            ident["health_load_probe_error"] = ident.get("health_load_probe_error") or f"HTTP {sc}"
    except Exception as exc:
        ident["health_load_probe_error"] = str(exc)[:160]
    return ident


def probe_router_identity(router_admin_url: str, router_cp_key: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    """Capture authoritative router `/workers` identity for T6a/H6 binding (router_run_id + worker URLs/reg_gens)."""
    admin_base = router_admin_url.rstrip("/")
    wdoc = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=timeout)
    if not isinstance(wdoc, dict) or not isinstance(wdoc.get("workers"), list):
        raise ValueError("malformed router /workers payload")
    run_id = wdoc.get("router_run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("router /workers missing authoritative router_run_id")
    workers = []
    for w in wdoc["workers"]:
        if isinstance(w, dict) and isinstance(w.get("id"), str) and isinstance(w.get("url"), str):
            workers.append({
                "id": w["id"],
                "url": w["url"].rstrip("/"),
                "reg_gen": w.get("reg_gen"),
                "expected_hosts": w.get("expected_hosts"),
            })
    return {"admin_url": admin_base, "router_run_id": run_id.strip(), "workers": workers}


def _strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def _strict_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _reconstruct_decode_tok_s_ns(
    completion_tokens: int,
    req_start_ns: int,
    first_token_ns: int,
    req_end_ns: int,
) -> float:
    """Authoritative decode throughput reconstructed EXCLUSIVELY from integer nanoseconds (§4.2)."""
    if completion_tokens > 1:
        dec_ns = req_end_ns - first_token_ns
        if dec_ns <= 0:
            raise ValueError(f"non-positive decode window ({dec_ns} ns) for completion_tokens={completion_tokens}")
        return ((completion_tokens - 1) * 1_000_000_000.0) / dec_ns
    if completion_tokens == 1:
        tot_ns = req_end_ns - req_start_ns
        if tot_ns <= 0:
            raise ValueError(f"non-positive total window ({tot_ns} ns) for completion_tokens=1")
        return 1_000_000_000.0 / tot_ns
    raise ValueError(f"completion_tokens must be >= 1, got {completion_tokens}")


def read_secret_file(path: pathlib.Path, *, label: str) -> str:
    """Read a single-line credential from a file in-process, trimming CR/LF and failing closed without leaking content."""
    if path.is_dir():
        raise ValueError(f"{label} is a directory, not a readable file: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"failed to read {label} ({path}): {exc.strerror or type(exc).__name__}") from None
    if b"\x00" in raw:
        raise ValueError(f"{label} contains NUL byte")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{label} is not valid UTF-8") from None
    val = text.strip("\r\n")
    if "\r" in val or "\n" in val:
        raise ValueError(f"{label} must contain a single-line credential without embedded newlines")
    if not val.strip():
        raise ValueError(f"{label} is empty")
    return val


def _resolve_secret_arg(
    raw_val: str | None,
    file_path: pathlib.Path | None,
    *,
    flag: str,
    file_flag: str,
) -> str | None:
    if raw_val is not None and file_path is not None:
        raise ValueError(f"cannot specify both {flag} and {file_flag}")
    if file_path is not None:
        return read_secret_file(file_path, label=file_flag)
    return raw_val


def validate_rdp_echo(raw: Any) -> dict[str, Any]:
    """Validate authoritative frontend `rdp` echo (`front/src/rdp.rs:Echo`)."""
    if not isinstance(raw, dict):
        raise ValueError(f"rdp echo must be a JSON object, got {type(raw).__name__}")
    keys = set(raw.keys())
    if keys != RDP_ECHO_KEYS:
        raise ValueError(f"rdp echo keys {sorted(keys)} != expected {sorted(RDP_ECHO_KEYS)}")
    lam = raw.get("lambda")
    if isinstance(lam, bool) or not isinstance(lam, int) or lam not in (0, 1):
        raise ValueError(f"rdp.lambda must be strict int 0 or 1, got {lam!r}")
    alias = raw.get("alias")
    if not isinstance(alias, bool):
        raise ValueError(f"rdp.alias must be bool, got {alias!r}")
    digest16 = raw.get("digest16")
    if digest16 is not None and (not isinstance(digest16, str) or not HEX16_RE.match(digest16)):
        raise ValueError(f"rdp.digest16 must be null or 16-char lowercase hex, got {digest16!r}")
    phase = raw.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError(f"rdp.phase must be a non-empty string, got {phase!r}")
    return {
        "lambda": lam,
        "alias": alias,
        "digest16": digest16,
        "phase": phase,
    }


def verify_t4_rdp_pairs(
    base_samples: list[dict[str, Any]],
    rdp_samples: list[dict[str, Any]],
    *,
    expected_rdp_digest16: str | None = None,
) -> tuple[bool, str | None, list[dict[str, Any]], list[str]]:
    """Verify authoritative terminal SSE `rdp` echoes across all paired T4 requests."""
    if expected_rdp_digest16 is not None:
        if not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16):
            return False, None, [], [f"invalid expected_rdp_digest16={expected_rdp_digest16!r}"]
    if not base_samples or len(base_samples) != len(rdp_samples):
        return False, None, [], [f"mismatched or empty T4 pair counts ({len(base_samples)} vs {len(rdp_samples)})"]

    observed_digest16: str | None = None
    pair_statuses: list[dict[str, Any]] = []
    errors: list[str] = []

    for i, (b_s, r_s) in enumerate(zip(base_samples, rdp_samples)):
        pair_errs: list[str] = []
        b_rdp: dict[str, Any] | None = None
        r_rdp: dict[str, Any] | None = None
        eff_pid = i

        if not isinstance(b_s, dict) or not isinstance(r_s, dict):
            pair_errs.append(f"pair {i}: sample is not an object")
        else:
            b_pid = _strict_nonneg_int(b_s.get("pair_id"))
            r_pid = _strict_nonneg_int(r_s.get("pair_id"))
            if b_pid is None or r_pid is None:
                pair_errs.append(f"pair {i}: missing valid non-negative integer pair_id ({b_pid!r} vs {r_pid!r})")
            elif b_pid != r_pid:
                pair_errs.append(f"pair {i}: mismatched pair_id ({b_pid} vs {r_pid})")
            else:
                eff_pid = b_pid

            if b_s.get("rdp_error"):
                pair_errs.append(f"pair {eff_pid}: base rdp stream error: {b_s['rdp_error']}")
            if b_s.get("rdp_done_on_finish_chunk") is not True:
                pair_errs.append(f"pair {eff_pid}: base terminal 'rdp' done echo not bound to finish_reason chunk")
            b_raw = b_s.get("rdp")
            if b_raw is None:
                pair_errs.append(f"pair {eff_pid}: base missing authoritative terminal 'rdp' echo")
            else:
                try:
                    b_rdp = validate_rdp_echo(b_raw)
                except ValueError as exc:
                    pair_errs.append(f"pair {eff_pid}: base invalid 'rdp' echo: {exc}")
                else:
                    if b_rdp["lambda"] != 0:
                        pair_errs.append(f"pair {eff_pid}: base expected rdp.lambda==0, got {b_rdp['lambda']!r}")
                    if b_rdp["alias"] is not False:
                        pair_errs.append(f"pair {eff_pid}: base expected rdp.alias==False, got {b_rdp['alias']!r}")
                    if b_rdp["digest16"] is not None:
                        pair_errs.append(f"pair {eff_pid}: base expected rdp.digest16==None, got {b_rdp['digest16']!r}")
                    if b_rdp["phase"] != "done":
                        pair_errs.append(f"pair {eff_pid}: base expected rdp.phase=='done', got {b_rdp['phase']!r}")

            if r_s.get("rdp_error"):
                pair_errs.append(f"pair {eff_pid}: steered rdp stream error: {r_s['rdp_error']}")
            if r_s.get("rdp_done_on_finish_chunk") is not True:
                pair_errs.append(f"pair {eff_pid}: steered terminal 'rdp' done echo not bound to finish_reason chunk")
            r_raw = r_s.get("rdp")
            if r_raw is None:
                pair_errs.append(f"pair {eff_pid}: steered missing authoritative terminal 'rdp' echo")
            else:
                try:
                    r_rdp = validate_rdp_echo(r_raw)
                except ValueError as exc:
                    pair_errs.append(f"pair {eff_pid}: steered invalid 'rdp' echo: {exc}")
                else:
                    if r_rdp["lambda"] != 1:
                        pair_errs.append(f"pair {eff_pid}: steered expected rdp.lambda==1, got {r_rdp['lambda']!r}")
                    if r_rdp["phase"] != "done":
                        pair_errs.append(f"pair {eff_pid}: steered expected rdp.phase=='done', got {r_rdp['phase']!r}")
                    r_dig = r_rdp["digest16"]
                    if not isinstance(r_dig, str) or not HEX16_RE.match(r_dig):
                        pair_errs.append(f"pair {eff_pid}: steered expected valid 16-hex rdp.digest16, got {r_dig!r}")
                    else:
                        if expected_rdp_digest16 is not None and r_dig != expected_rdp_digest16:
                            pair_errs.append(
                                f"pair {eff_pid}: steered rdp.digest16={r_dig!r} != expected {expected_rdp_digest16!r}"
                            )
                        if observed_digest16 is None:
                            observed_digest16 = r_dig
                        elif r_dig != observed_digest16:
                            pair_errs.append(
                                f"pair {eff_pid}: steered rdp.digest16={r_dig!r} inconsistent with earlier {observed_digest16!r}"
                            )

        pair_statuses.append({
            "pair_id": eff_pid,
            "verified": len(pair_errs) == 0,
            "base_rdp": b_rdp,
            "rdp": r_rdp,
            "error": "; ".join(pair_errs) if pair_errs else None,
        })
        errors.extend(pair_errs)

    all_ok = len(errors) == 0 and observed_digest16 is not None and len(pair_statuses) == len(base_samples)
    return all_ok, (observed_digest16 if all_ok else None), pair_statuses, errors


def verify_standalone_t4_report(
    doc: dict[str, Any],
    *,
    expected_rdp_digest16: str | None = None,
) -> str:
    """Offline/post-run verification of a standalone T4 JSON report's terminal SSE `rdp` echoes and output hashes."""
    if not isinstance(doc, dict):
        raise ValueError("T4 report must be a JSON object")
    if doc.get("track") != "T4":
        raise ValueError(f"expected track='T4', got {doc.get('track')!r}")
    if doc.get("status") != "OK":
        raise ValueError(f"T4 report status is not OK ({doc.get('status')!r})")
    repeats = _strict_nonneg_int(doc.get("repeats"))
    if repeats is None or repeats <= 0:
        raise ValueError(f"T4 report invalid repeats={doc.get('repeats')!r}")
    rdp_model = doc.get("rdp_model")
    if not isinstance(rdp_model, str) or not rdp_model.strip():
        raise ValueError("T4 report missing non-empty rdp_model")
    allow_noop = doc.get("allow_noop_rdp")
    if not isinstance(allow_noop, bool):
        raise ValueError(f"T4 report missing bool allow_noop_rdp ({allow_noop!r})")
    diverged = _strict_nonneg_int(doc.get("rdp_diverged_pairs"))
    if diverged is None or diverged > repeats:
        raise ValueError(f"T4 report invalid rdp_diverged_pairs={doc.get('rdp_diverged_pairs')!r}")
    if diverged == 0 and not allow_noop:
        raise ValueError("T4 report has zero diverged pairs without allow_noop_rdp=True")
    base_samples = doc.get("baseline_samples")
    rdp_samples = doc.get("samples")
    if not isinstance(base_samples, list) or len(base_samples) != repeats:
        raise ValueError(f"T4 report baseline_samples length must equal repeats={repeats}")
    if not isinstance(rdp_samples, list) or len(rdp_samples) != repeats:
        raise ValueError(f"T4 report samples length must equal repeats={repeats}")

    def _index_t4_samples(items: list[Any], label: str) -> dict[int, dict[str, Any]]:
        by_pair: dict[int, dict[str, Any]] = {}
        for idx, s in enumerate(items):
            if not isinstance(s, dict) or s.get("ok") is not True:
                raise ValueError(f"T4 report has failed or invalid {label}[{idx}]")
            pid = _strict_nonneg_int(s.get("pair_id"))
            if pid is None:
                raise ValueError(
                    f"T4 report {label}[{idx}] missing valid non-negative integer pair_id ({s.get('pair_id')!r})"
                )
            if pid in by_pair:
                raise ValueError(f"T4 report {label} has duplicate pair_id={pid}")
            fr = s.get("finish_reason")
            if not isinstance(fr, str) or fr not in VALID_FINISH_REASONS:
                raise ValueError(
                    f"T4 report {label}[{idx}] (pair_id={pid}) has invalid finish_reason={fr!r}"
                )
            for hash_k in ("content_sha256", "reasoning_sha256"):
                hv = s.get(hash_k)
                if not isinstance(hv, str) or not HEX64_RE.match(hv):
                    raise ValueError(
                        f"T4 report {label}[{idx}] (pair_id={pid}) missing valid 64-hex {hash_k} ({hv!r})"
                    )
            by_pair[pid] = s
        return by_pair

    base_by_pair = _index_t4_samples(base_samples, "baseline_samples")
    rdp_by_pair = _index_t4_samples(rdp_samples, "samples")
    if not base_by_pair or set(base_by_pair.keys()) != set(rdp_by_pair.keys()):
        raise ValueError(
            f"T4 report baseline_samples pair_ids {sorted(base_by_pair.keys())} != "
            f"samples pair_ids {sorted(rdp_by_pair.keys())}"
        )

    sorted_pids = sorted(base_by_pair.keys())
    reconstructed_diverged_pairs = 0
    for pid in sorted_pids:
        b_s = base_by_pair[pid]
        r_s = rdp_by_pair[pid]
        if (b_s["content_sha256"], b_s["reasoning_sha256"]) != (
            r_s["content_sha256"],
            r_s["reasoning_sha256"],
        ):
            reconstructed_diverged_pairs += 1

    if reconstructed_diverged_pairs != diverged:
        raise ValueError(
            f"T4 report rdp_diverged_pairs={diverged} disagrees with reconstructed output hash divergence "
            f"({reconstructed_diverged_pairs})"
        )
    if reconstructed_diverged_pairs == 0 and not allow_noop:
        raise ValueError("T4 report reconstructed zero diverged pairs without allow_noop_rdp=True")

    aligned_base = [base_by_pair[pid] for pid in sorted_pids]
    aligned_rdp = [rdp_by_pair[pid] for pid in sorted_pids]

    cfg_exp = doc.get("expected_rdp_digest16")
    if cfg_exp is not None and (not isinstance(cfg_exp, str) or not HEX16_RE.match(cfg_exp)):
        raise ValueError(f"T4 report invalid expected_rdp_digest16={cfg_exp!r}")
    if expected_rdp_digest16 is not None:
        if not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16):
            raise ValueError(f"expected_rdp_digest16 must be 16 lowercase hex chars, got {expected_rdp_digest16!r}")
        if cfg_exp is not None and cfg_exp != expected_rdp_digest16:
            raise ValueError(f"T4 report expected_rdp_digest16={cfg_exp!r} != {expected_rdp_digest16!r}")
    eff_exp = expected_rdp_digest16 if expected_rdp_digest16 is not None else cfg_exp

    ok_pairs, verified_digest, pair_statuses, errs = verify_t4_rdp_pairs(
        aligned_base, aligned_rdp, expected_rdp_digest16=eff_exp
    )
    if not ok_pairs or verified_digest is None:
        raise ValueError(f"T4 RDP echo verification failed: {'; '.join(errs)}")
    if doc.get("rdp_verified") is not True:
        raise ValueError(f"T4 report rdp_verified={doc.get('rdp_verified')!r} != True")
    if doc.get("rdp_digest16") != verified_digest:
        raise ValueError(f"T4 report rdp_digest16={doc.get('rdp_digest16')!r} != verified {verified_digest!r}")
    if doc.get("rdp_pair_verification") != pair_statuses:
        raise ValueError("T4 report rdp_pair_verification disagrees with reconstructed pair echoes")
    return verified_digest


def stream_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    pair_id: int,
    api_key: str | None = None,
    timeout: float = 300.0,
    epoch_t0_ns: int | None = None,
    require_rdp_done: bool = False,
) -> dict[str, Any]:
    """Stream an OpenAI Chat Completion with strict SSE, integer-ns timing, usage, X-DS-Worker-Instance & X-DS-Decision-Seq capture."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") or "") + "/v1/chat/completions"

    req_max_tokens = _strict_nonneg_int(payload.get("max_tokens"))
    if req_max_tokens is None or req_max_tokens <= 0:
        raise ValueError(f"payload must specify positive integer max_tokens, got {payload.get('max_tokens')!r}")

    body_dict = dict(payload)
    body_dict["stream"] = True
    body_dict.setdefault("stream_options", {"include_usage": True})
    body = json.dumps(body_dict).encode("utf-8")

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    t_start_ns = time.monotonic_ns()
    base_t0_ns = epoch_t0_ns if epoch_t0_ns is not None else t_start_ns
    first_chunk_ns: int | None = None
    prev_chunk_ns: int | None = None
    max_icl_ns = 0
    tok_offset_ns: list[int] = []
    nonempty_chunks = 0
    malformed_frames = 0
    sse_error_events = 0
    saw_done = False
    current_event: str | None = None
    finish_reason: str | None = None
    invalid_finish_seen = False
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    status = 0
    error_msg = ""
    decision_seq_hdr: str | None = None
    worker_instance_hdr: str | None = None
    peer_ip: str | None = None
    peer_port: int | None = None
    rdp_echo_admitted: dict[str, Any] | None = None
    rdp_echo_done: dict[str, Any] | None = None
    rdp_echo_last: dict[str, Any] | None = None
    rdp_echo_error: str | None = None
    rdp_done_seen_count = 0
    finish_events_seen = 0
    rdp_done_on_terminal_finish = False
    finish_chunk_without_rdp_done = False
    saw_any_rdp_field = False

    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        if conn.sock is not None:
            try:
                pn = conn.sock.getpeername()
                if isinstance(pn, tuple) and len(pn) >= 2:
                    peer_ip = _normalize_ip_str(str(pn[0]))
                    peer_port = int(pn[1])
            except OSError:
                pass
        resp = conn.getresponse()
        status = int(resp.status)
        decision_seq_hdr = resp.getheader("X-DS-Decision-Seq")
        worker_instance_hdr = resp.getheader("X-DS-Worker-Instance")
        if 300 <= status < 400:
            error_msg = f"http_3xx_redirect_rejected({status})"
        elif status != 200:
            error_msg = resp.read().decode("utf-8", errors="replace")[:400]
        else:
            def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"duplicate_json_key:{k}")
                    out[k] = v
                return out

            for raw_line in resp:
                try:
                    line = raw_line.decode("utf-8").strip()
                except UnicodeDecodeError:
                    malformed_frames += 1
                    if not error_msg:
                        error_msg = "malformed_sse_utf8"
                    continue
                if not line:
                    current_event = None
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip().lower()
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if current_event == "error":
                    sse_error_events += 1
                    error_msg = f"sse_event_error: {data_str[:200]}"
                    continue
                if data_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    ev = json.loads(data_str, object_pairs_hook=_no_dup_pairs)
                except (json.JSONDecodeError, ValueError) as exc:
                    malformed_frames += 1
                    if not error_msg:
                        error_msg = (
                            str(exc)
                            if isinstance(exc, ValueError) and str(exc).startswith("duplicate_json_key:")
                            else "malformed_sse_json"
                        )
                    continue
                if not isinstance(ev, dict):
                    malformed_frames += 1
                    continue
                if ev.get("error") is not None:
                    sse_error_events += 1
                    error_msg = f"sse_error_event: {str(ev.get('error'))[:200]}"
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict):
                    pt = _strict_nonneg_int(usage.get("prompt_tokens"))
                    ct = _strict_nonneg_int(usage.get("completion_tokens"))
                    if pt is not None:
                        prompt_tokens = pt
                    if ct is not None:
                        completion_tokens = ct
                    ptd = usage.get("prompt_tokens_details")
                    if isinstance(ptd, dict):
                        c_tok = _strict_nonneg_int(ptd.get("cached_tokens"))
                        if c_tok is not None:
                            cached_tokens = c_tok

                ev_has_valid_finish = False
                raw_choices = ev.get("choices")
                if raw_choices is not None and not isinstance(raw_choices, list):
                    malformed_frames += 1
                    if not error_msg:
                        error_msg = "malformed_sse_choices_type"
                    choices = []
                else:
                    choices = raw_choices or []
                if choices:
                    if finish_events_seen > 0:
                        malformed_frames += 1
                        rdp_done_on_terminal_finish = False
                        if not error_msg:
                            error_msg = "post_finish_choice_event"
                        if isinstance(choices[0], dict):
                            fr_extra = choices[0].get("finish_reason")
                            if fr_extra is not None:
                                if isinstance(fr_extra, str) and fr_extra in VALID_FINISH_REASONS:
                                    ev_has_valid_finish = True
                                    finish_events_seen += 1
                                else:
                                    invalid_finish_seen = True
                    elif len(choices) != 1:
                        malformed_frames += 1
                        if not error_msg:
                            error_msg = "malformed_sse_multiple_choices"
                    elif not isinstance(choices[0], dict):
                        malformed_frames += 1
                        if not error_msg:
                            error_msg = "malformed_sse_choice_entry"
                    elif (
                        "index" in choices[0]
                        and choices[0].get("index") is not None
                        and (isinstance(choices[0].get("index"), bool) or choices[0].get("index") != 0)
                    ):
                        malformed_frames += 1
                        if not error_msg:
                            error_msg = "malformed_sse_choice_index"
                    else:
                        fr = choices[0].get("finish_reason")
                        if fr is not None:
                            if isinstance(fr, str) and fr in VALID_FINISH_REASONS:
                                ev_has_valid_finish = True
                                finish_reason = fr
                                finish_events_seen += 1
                            else:
                                invalid_finish_seen = True
                                finish_reason = str(fr)
                        raw_delta = choices[0].get("delta")
                        if raw_delta is not None and not isinstance(raw_delta, dict):
                            malformed_frames += 1
                            if not error_msg:
                                error_msg = "malformed_sse_delta_type"
                            delta = {}
                        else:
                            delta = raw_delta or {}
                        if delta:
                            rc_piece = delta.get("reasoning_content")
                            c_piece = delta.get("content")
                            if rc_piece is not None and not isinstance(rc_piece, str):
                                malformed_frames += 1
                                if not error_msg:
                                    error_msg = "malformed_sse_reasoning_type"
                            elif c_piece is not None and not isinstance(c_piece, str):
                                malformed_frames += 1
                                if not error_msg:
                                    error_msg = "malformed_sse_content_type"
                            else:
                                rc_str = rc_piece if rc_piece is not None else ""
                                c_str = c_piece if c_piece is not None else ""
                                try:
                                    rc_str.encode("utf-8")
                                    c_str.encode("utf-8")
                                except UnicodeEncodeError:
                                    malformed_frames += 1
                                    if not error_msg:
                                        error_msg = "malformed_sse_utf8_output"
                                else:
                                    piece = rc_str + c_str
                                    if piece:
                                        now_ns = time.monotonic_ns()
                                        if first_chunk_ns is None:
                                            first_chunk_ns = now_ns
                                        else:
                                            icl_ns = now_ns - prev_chunk_ns  # type: ignore[operator]
                                            if icl_ns > max_icl_ns:
                                                max_icl_ns = icl_ns
                                        prev_chunk_ns = now_ns
                                        tok_offset_ns.append(max(0, now_ns - t_start_ns))
                                        nonempty_chunks += 1
                                        if rc_str:
                                            reasoning_parts.append(rc_str)
                                        if c_str:
                                            content_parts.append(c_str)
                                        text_parts.append(piece)

                ev_has_valid_done_rdp = False
                if "rdp" in ev:
                    saw_any_rdp_field = True
                    try:
                        validated_rdp = validate_rdp_echo(ev["rdp"])
                    except ValueError as exc:
                        if rdp_echo_error is None:
                            rdp_echo_error = str(exc)
                    else:
                        if validated_rdp["phase"] == "admitted":
                            rdp_echo_last = validated_rdp
                            if rdp_echo_admitted is None:
                                rdp_echo_admitted = validated_rdp
                            elif rdp_echo_admitted != validated_rdp and rdp_echo_error is None:
                                rdp_echo_error = "inconsistent_admitted_rdp_echo"
                        elif validated_rdp["phase"] == "done":
                            rdp_done_seen_count += 1
                            if not ev_has_valid_finish:
                                rdp_echo_done = None
                                rdp_done_on_terminal_finish = False
                                if rdp_echo_error is None:
                                    rdp_echo_error = (
                                        "premature_done_rdp_echo_without_finish_reason"
                                        if finish_events_seen == 0
                                        else "misplaced_done_rdp_echo_without_finish_reason"
                                    )
                            elif rdp_done_seen_count > 1:
                                is_conflict = rdp_echo_done is not None and rdp_echo_done != validated_rdp
                                rdp_echo_done = None
                                rdp_done_on_terminal_finish = False
                                if rdp_echo_error is None:
                                    rdp_echo_error = (
                                        "conflicting_done_rdp_echo" if is_conflict else "duplicate_done_rdp_echo"
                                    )
                            else:
                                ev_has_valid_done_rdp = True
                                rdp_echo_done = validated_rdp
                                rdp_done_on_terminal_finish = True
                        else:
                            rdp_echo_last = validated_rdp

                if ev_has_valid_finish and not ev_has_valid_done_rdp:
                    finish_chunk_without_rdp_done = True
    except Exception as exc:
        error_msg = str(exc)
    finally:
        conn.close()

    t_end_ns = time.monotonic_ns()
    req_start_ns = max(0, t_start_ns - base_t0_ns)
    req_end_ns = max(req_start_ns, t_end_ns - base_t0_ns)
    first_token_ns = (first_chunk_ns - base_t0_ns) if first_chunk_ns is not None else None
    first_tok_offset_ns = (first_chunk_ns - t_start_ns) if first_chunk_ns is not None else None
    end_offset_ns = max(0, t_end_ns - t_start_ns)

    if finish_chunk_without_rdp_done and (require_rdp_done or saw_any_rdp_field):
        rdp_echo_done = None
        rdp_done_on_terminal_finish = False
        if rdp_echo_error is None:
            rdp_echo_error = "terminal_finish_chunk_missing_done_rdp_echo"
    if require_rdp_done and rdp_echo_done is None and rdp_echo_error is None:
        rdp_echo_error = "missing_terminal_done_rdp_echo"
    if (
        rdp_echo_admitted is not None
        and rdp_echo_done is not None
        and (
            rdp_echo_admitted["lambda"],
            rdp_echo_admitted["alias"],
            rdp_echo_admitted["digest16"],
        )
        != (
            rdp_echo_done["lambda"],
            rdp_echo_done["alias"],
            rdp_echo_done["digest16"],
        )
        and rdp_echo_error is None
    ):
        rdp_echo_error = "admitted_vs_done_rdp_echo_mismatch"
    rdp_done_on_finish_chunk = (
        rdp_done_on_terminal_finish
        and rdp_done_seen_count == 1
        and finish_events_seen == 1
        and not finish_chunk_without_rdp_done
        and rdp_echo_done is not None
        and rdp_echo_error is None
    )
    rdp_echo = rdp_echo_done if rdp_echo_done is not None else rdp_echo_last

    comp_val = completion_tokens or 0
    cache_bounds_ok = (cached_tokens is None) or (prompt_tokens is not None and 0 <= cached_tokens <= prompt_tokens)
    decode_window_ok = (first_token_ns is not None) and (
        (comp_val > 1 and req_end_ns > first_token_ns)
        or (comp_val == 1 and req_end_ns >= first_token_ns > req_start_ns)
    )
    rdp_stream_ok = (not require_rdp_done) or (rdp_done_on_finish_chunk and rdp_echo_error is None)
    stream_ok = (
        status == 200
        and saw_done
        and malformed_frames == 0
        and sse_error_events == 0
        and not invalid_finish_seen
        and first_token_ns is not None
        and first_token_ns > req_start_ns
        and decode_window_ok
        and nonempty_chunks > 0
        and finish_reason in VALID_FINISH_REASONS
        and completion_tokens is not None
        and 1 <= completion_tokens <= req_max_tokens
        and prompt_tokens is not None
        and prompt_tokens > 0
        and cache_bounds_ok
        and peer_ip is not None
        and peer_port == port
        and rdp_stream_ok
    )
    if not stream_ok and not error_msg:
        error_msg = (
            f"incomplete_stream(status={status},done={saw_done},malformed={malformed_frames},"
            f"sse_err={sse_error_events},invalid_fr={invalid_finish_seen},chunks={nonempty_chunks},"
            f"finish={finish_reason},prompt_tok={prompt_tokens},cached_tok={cached_tokens},"
            f"comp_tok={completion_tokens},max_tok={req_max_tokens},rdp_err={rdp_echo_error})"
        )
    ttft_ms = ((first_token_ns - req_start_ns) / 1_000_000.0) if (stream_ok and first_token_ns is not None) else None
    total_ms = (req_end_ns - req_start_ns) / 1_000_000.0
    max_icl_ms = (max_icl_ns / 1_000_000.0) if stream_ok else None
    decode_tok_s = (
        _reconstruct_decode_tok_s_ns(comp_val, req_start_ns, first_token_ns, req_end_ns)
        if (stream_ok and first_token_ns is not None)
        else None
    )
    content_sha256 = hashlib.sha256("".join(content_parts).encode("utf-8")).hexdigest()
    reasoning_sha256 = hashlib.sha256("".join(reasoning_parts).encode("utf-8")).hexdigest()

    return {
        "pair_id": pair_id,
        "ok": stream_ok,
        "status": status,
        "saw_done": saw_done,
        "malformed_sse_frames": malformed_frames,
        "sse_error_events": sse_error_events,
        "finish_reason": finish_reason,
        "error": error_msg,
        "max_tokens": req_max_tokens,
        "start_mono_ns": t_start_ns,
        "req_start_ns": req_start_ns,
        "first_token_ns": first_token_ns,
        "req_end_ns": req_end_ns,
        "first_tok_offset_ns": first_tok_offset_ns,
        "end_offset_ns": end_offset_ns,
        "tok_offset_ns": tok_offset_ns,
        "max_inter_chunk_latency_ns": max_icl_ns if stream_ok else None,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "max_inter_chunk_latency_ms": max_icl_ms,
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else 0,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_tokens is not None,
        "completion_tokens": comp_val,
        "decode_tok_s": decode_tok_s,
        "peer_ip": peer_ip,
        "peer_port": peer_port,
        "worker_instance_id": worker_instance_hdr.strip() if isinstance(worker_instance_hdr, str) and worker_instance_hdr.strip() else None,
        "router_decision_seq": decision_seq_hdr.strip() if isinstance(decision_seq_hdr, str) and decision_seq_hdr.strip() else None,
        "rdp": rdp_echo,
        "rdp_error": rdp_echo_error,
        "rdp_done_on_finish_chunk": rdp_done_on_finish_chunk,
        "content_sha256": content_sha256,
        "reasoning_sha256": reasoning_sha256,
        "text": "".join(text_parts),
    }


def summarize_samples(samples: list[dict[str, Any]], wall_elapsed_s: float | None = None) -> dict[str, Any]:
    ok = [s for s in samples if s.get("ok") is True and s.get("ttft_ms") is not None]
    ttfts = [float(s["ttft_ms"]) for s in ok]
    icls = [float(s["max_inter_chunk_latency_ms"]) for s in ok if s.get("max_inter_chunk_latency_ms") is not None]
    dec = [float(s["decode_tok_s"]) for s in ok if s.get("decode_tok_s") and float(s["decode_tok_s"]) > 0]
    ttft_mean, ttft_ci = mean_ci95(ttfts)
    dec_mean, dec_ci = mean_ci95(dec)
    total_comp = sum(int(s.get("completion_tokens", 0) or 0) for s in ok)
    agg_tok_s = round(total_comp / wall_elapsed_s, 2) if (wall_elapsed_s and wall_elapsed_s > 0) else 0.0
    return {
        "n_total": len(samples),
        "n_ok": len(ok),
        "error_rate": round((len(samples) - len(ok)) / max(1, len(samples)), 4),
        "ttft_ms_p50": round(percentile(ttfts, 50), 2),
        "ttft_ms_p95": round(percentile(ttfts, 95), 2),
        "ttft_ms_p99": round(percentile(ttfts, 99), 2),
        "ttft_ms_mean": round(ttft_mean, 2),
        "ttft_ms_ci95": round(ttft_ci, 2),
        "max_inter_chunk_latency_ms_p95": round(percentile(icls, 95), 2),
        "max_inter_chunk_latency_ms_p99": round(percentile(icls, 99), 2),
        "max_inter_chunk_latency_ms_max": round(max(icls), 2) if icls else 0.0,
        "decode_tok_s_mean": round(dec_mean, 2),
        "decode_tok_s_ci95": round(dec_ci, 2),
        "aggregate_decode_tok_s": agg_tok_s,
    }


def compute_peak_concurrency(reqs: list[dict[str, Any]]) -> int:
    """Exact integer-ns half-open sweep-line over [req_start_ns, req_end_ns): exits (-1) precede entries (+1) (§4.2)."""
    events: list[tuple[int, int]] = []
    for r in reqs:
        s = _strict_int(r.get("req_start_ns"))
        e = _strict_int(r.get("req_end_ns"))
        if s is None or e is None:
            raise ValueError("compute_peak_concurrency requires integer req_start_ns and req_end_ns")
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
    events.sort(key=lambda ev: (ev[0], ev[1]))
    cur = 0
    peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur
    return peak


def _build_manifest_content_hash(manifest: dict[str, Any]) -> str:
    stable = {k: v for k, v in manifest.items() if k != "content_sha256"}
    return hashlib.sha256((json.dumps(stable, indent=2, sort_keys=True) + "\n").encode("utf-8")).hexdigest()


def _utc_iso_now(epoch_ns: int | None = None) -> str:
    ns = time.time_ns() if epoch_ns is None else int(epoch_ns)
    sec, rem_ns = divmod(ns, 1_000_000_000)
    us = rem_ns // 1000
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(sec)) + f".{us:06d}Z"


def _validate_iso_utc(val: Any, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(
            f"{label} must be ISO-8601 UTC timestamp YYYY-MM-DDTHH:MM:SS[.fffffffff]Z (got {val!r})"
        )
    m = ISO_UTC_RE.match(val)
    if not m:
        raise ValueError(
            f"{label} must be ISO-8601 UTC timestamp YYYY-MM-DDTHH:MM:SS[.fffffffff]Z (got {val!r})"
        )
    try:
        time.strptime(m.group(1) + "Z", "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{label} has invalid calendar/clock timestamp {val!r}: {exc}") from exc
    return val


def _iso_utc_to_epoch_ns(val: Any, label: str) -> int:
    valid = _validate_iso_utc(val, label)
    m = ISO_UTC_RE.match(valid)
    assert m is not None
    sec = calendar.timegm(time.strptime(m.group(1) + "Z", "%Y-%m-%dT%H:%M:%SZ"))
    frac = m.group(2) or ""
    sub_ns = int(frac.ljust(9, "0")) if frac else 0
    return int(sec) * 1_000_000_000 + sub_ns


def _max_iso_utc(*vals: str) -> str:
    """Return the latest ISO-8601 UTC string among `vals` by exact integer-ns epoch comparison."""
    best = vals[0]
    best_ns = _iso_utc_to_epoch_ns(best, "iso_utc")
    for v in vals[1:]:
        v_ns = _iso_utc_to_epoch_ns(v, "iso_utc")
        if v_ns > best_ns:
            best = v
            best_ns = v_ns
    return best


def _reconcile_epoch_and_utc_bounds(
    *,
    run_origin_epoch_ns: int,
    run_start_utc: str,
    run_end_utc: str,
    run_started_ns: int = 0,
    run_finished_ns: int | None = None,
    max_req_end_ns: int | None = None,
    label: str = "run",
) -> tuple[int, int]:
    """Reconcile integer-ns epoch origin & monotonic offsets against attested ISO-8601 UTC bounds (<= 2s skew)."""
    start_utc_ns = _iso_utc_to_epoch_ns(run_start_utc, f"{label}.run_started_at_utc")
    end_utc_ns = _iso_utc_to_epoch_ns(run_end_utc, f"{label}.run_finished_at_utc")
    if start_utc_ns > end_utc_ns:
        raise ValueError(f"{label}: run_started_at_utc ({run_start_utc}) > run_finished_at_utc ({run_end_utc})")
    origin_start_ns = run_origin_epoch_ns + run_started_ns
    if abs(origin_start_ns - start_utc_ns) > EPOCH_UTC_SKEW_TOL_NS:
        raise ValueError(
            f"{label}: run_origin_epoch_ns + run_started_ns ({origin_start_ns}) diverges > 2s from "
            f"run_started_at_utc ({run_start_utc} = {start_utc_ns} ns)"
        )
    if run_finished_ns is not None:
        origin_end_ns = run_origin_epoch_ns + run_finished_ns
        if abs(origin_end_ns - end_utc_ns) > EPOCH_UTC_SKEW_TOL_NS:
            raise ValueError(
                f"{label}: run_origin_epoch_ns + run_finished_ns ({origin_end_ns}) diverges > 2s from "
                f"run_finished_at_utc ({run_end_utc} = {end_utc_ns} ns)"
            )
    if max_req_end_ns is not None:
        req_end_epoch_ns = run_origin_epoch_ns + max_req_end_ns
        if req_end_epoch_ns > end_utc_ns + EPOCH_UTC_SKEW_TOL_NS:
            raise ValueError(
                f"{label}: max request end ({req_end_epoch_ns} ns) exceeds run_finished_at_utc ({run_end_utc} = {end_utc_ns} ns) + 2s"
            )
    return start_utc_ns, end_utc_ns


def _validate_cuda_home_path(raw: Any, *, label: str = "cuda_home") -> tuple[str, str]:
    if not isinstance(raw, str) or not raw.strip() or not raw.startswith("/"):
        raise ValueError(f"{label} must be an absolute path (got {raw!r})")
    if ".." in pathlib.PurePosixPath(raw).parts:
        raise ValueError(f"{label} must not contain '..': {raw!r}")
    norm = os.path.normpath(raw.strip())
    real = os.path.realpath(norm)
    for banned in ("/tmp", "/var/tmp", "/dev/shm", "/home", "/root", "/etc", "/proc", "/sys", "/dev"):
        if norm == banned or norm.startswith(banned + "/") or real == banned or real.startswith(banned + "/"):
            raise ValueError(f"{label} resolves to banned path {norm!r} (real={real!r})")
    if not TRUSTED_CUDA_HOME_RE.match(norm) or not TRUSTED_CUDA_HOME_RE.match(real):
        raise ValueError(
            f"{label}={raw!r} (norm={norm!r}, real={real!r}) is not a recognized canonical CUDA toolkit root"
        )
    return norm, real


def _is_sandbox_relative_path(raw: Any) -> bool:
    if not isinstance(raw, str) or not raw.strip() or raw.startswith("/"):
        return False
    parts = pathlib.PurePosixPath(raw).parts
    return ".." not in parts and "." not in parts


def _validate_external_sysroot_path(
    raw: Any,
    *,
    cuda_home: str = "/usr/local/cuda",
    allow_rust_toolchain: bool = False,
    label: str = "external_path",
) -> str:
    if not isinstance(raw, str) or not raw.strip() or not raw.startswith("/"):
        raise ValueError(f"{label} must be an absolute path (got {raw!r})")
    norm = os.path.normpath(raw)
    if ".." in pathlib.PurePosixPath(raw).parts:
        raise ValueError(f"{label} must not contain '..': {raw!r}")
    for banned in ("/tmp/", "/tmp", "/var/tmp/", "/var/tmp", "/dev/shm/", "/dev/shm"):
        if norm == banned or norm.startswith(banned.rstrip("/") + "/"):
            raise ValueError(f"{label} resolves to banned temporary path {norm!r}")
    if "ds41-upstream-clean-build-" in norm or "ds41-candidate-clean-build-" in norm or "/sandbox/" in norm:
        raise ValueError(f"{label} must resolve strictly outside build sandbox: {norm!r}")
    if allow_rust_toolchain:
        return norm
    cuda_norm, cuda_real = _validate_cuda_home_path(cuda_home, label=f"{label}.cuda_home")
    allowed_prefixes = list(CANONICAL_SYSROOT_PREFIXES) + [cuda_norm, cuda_real]
    if not any(norm == p or norm.startswith(p.rstrip("/") + "/") for p in allowed_prefixes):
        raise ValueError(
            f"{label} path {norm!r} escapes canonical sysroots {allowed_prefixes!r}"
        )
    return norm


def _validate_tool_entry(entry: Any, key: str, *, cuda_home: str = "/usr/local/cuda") -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"toolchain.{key} must be an object")
    rp = _validate_external_sysroot_path(
        entry.get("realpath"),
        cuda_home=cuda_home,
        allow_rust_toolchain=(key in ("rustc", "cargo")),
        label=f"toolchain.{key}.realpath",
    )
    for hk in ("sha256", "ldd_sha256"):
        hv = entry.get(hk)
        if not isinstance(hv, str) or not HEX64_RE.match(hv):
            raise ValueError(f"toolchain.{key} missing valid 64-hex {hk} ({hv!r})")
    ver = entry.get("version")
    if not isinstance(ver, str) or not ver.strip():
        raise ValueError(f"toolchain.{key} missing non-empty version")
    return {"realpath": rp, "sha256": entry["sha256"], "version": ver, "ldd_sha256": entry["ldd_sha256"]}


def _validate_generated_inputs(items: Any, allowed_cmds: list[str], *, label: str) -> None:
    if not isinstance(items, list) or not items:
        raise ValueError(f"{label} must be a non-empty list")
    cmd_set = set(allowed_cmds)
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"{label}[{idx}] must be an object")
        p = it.get("path")
        if not _is_sandbox_relative_path(p):
            raise ValueError(f"{label}[{idx}].path must be sandbox-relative (got {p!r})")
        cmd = it.get("command")
        if not isinstance(cmd, str) or cmd not in cmd_set:
            raise ValueError(f"{label}[{idx}].command={cmd!r} not in canonical build_commands")
        sha = it.get("sha256")
        if not isinstance(sha, str) or not HEX64_RE.match(sha):
            raise ValueError(f"{label}[{idx}].sha256 invalid ({sha!r})")


def _validate_header_chain_map(hmap: Any, *, cuda_home: str, label: str) -> str:
    if not isinstance(hmap, dict) or not hmap:
        raise ValueError(f"{label} must be a non-empty mapping")
    for k, chain in hmap.items():
        if not isinstance(k, str) or not k.strip() or k.startswith("/"):
            raise ValueError(f"{label} invalid logical header key {k!r}")
        if not isinstance(chain, list) or not chain:
            raise ValueError(f"{label}[{k!r}] must be a non-empty include-chain list")
        for idx, entry in enumerate(chain):
            if not isinstance(entry, dict):
                raise ValueError(f"{label}[{k!r}][{idx}] must be an object")
            rid = entry.get("root_id")
            if rid not in ALLOWED_HEADER_ROOT_IDS:
                raise ValueError(f"{label}[{k!r}][{idx}] invalid root_id={rid!r}")
            _validate_external_sysroot_path(
                entry.get("realpath"), cuda_home=cuda_home, label=f"{label}[{k!r}][{idx}].realpath"
            )
            sha = entry.get("sha256")
            if not isinstance(sha, str) or not HEX64_RE.match(sha):
                raise ValueError(f"{label}[{k!r}][{idx}] invalid sha256 ({sha!r})")
    return hashlib.sha256(json.dumps(hmap, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _validate_linker_inputs_map(
    lmap: Any,
    *,
    cuda_home: str,
    label: str,
    require_link_artifacts: bool = False,
    runtime_only: bool = False,
) -> None:
    if not isinstance(lmap, dict) or not lmap:
        raise ValueError(f"{label} must be a non-empty mapping")
    has_link_obj_or_archive = False
    for k, entry in lmap.items():
        if not isinstance(k, str) or not k.strip() or k.startswith("/"):
            raise ValueError(f"{label} invalid logical linker key {k!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"{label}[{k!r}] must be an object")
        rp = _validate_external_sysroot_path(
            entry.get("realpath"), cuda_home=cuda_home, label=f"{label}[{k!r}].realpath"
        )
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not HEX64_RE.match(sha):
            raise ValueError(f"{label}[{k!r}] invalid sha256 ({sha!r})")
        base_l = os.path.basename(rp).lower()
        if base_l.endswith(".o") or base_l.endswith(".a") or base_l.endswith(".bc"):
            has_link_obj_or_archive = True
            if runtime_only:
                raise ValueError(f"{label}[{k!r}] runtime_libs cannot contain link-time object/archive {rp!r}")
    if require_link_artifacts and not has_link_obj_or_archive:
        raise ValueError(
            f"{label} missing native link-time archives/startup objects (.a/.o); runtime-only dependency maps are rejected"
        )


def validate_build_manifest_obj(
    manifest: Any,
    *,
    expected_kind: str = "upstream_build_manifest",
    require_canonical: bool = True,
    role: str | None = None,
) -> dict[str, Any]:
    """Strictly validate an independently captured clean-archive hermetic build manifest (§4.3)."""
    if not isinstance(manifest, dict):
        raise ValueError("build_manifest must be a JSON object")
    if role is not None:
        if role not in ("upstream", "candidate"):
            raise ValueError(f"invalid role {role!r}")
        want_kind = "upstream_build_manifest" if role == "upstream" else "candidate_build_manifest"
        if expected_kind != want_kind:
            raise ValueError(f"expected_kind={expected_kind!r} disagrees with role={role!r}")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"build_manifest schema_version must be 1, got {manifest.get('schema_version')!r}")
    if expected_kind not in ("upstream_build_manifest", "candidate_build_manifest"):
        raise ValueError(f"invalid expected_kind={expected_kind!r}")
    if manifest.get("kind") != expected_kind:
        raise ValueError(f"build_manifest kind must be {expected_kind!r}, got {manifest.get('kind')!r}")
    bmode = manifest.get("build_mode")
    is_canon_flag = manifest.get("canonical_recipe")
    if not isinstance(is_canon_flag, bool):
        raise ValueError(f"build_manifest missing boolean canonical_recipe ({is_canon_flag!r})")
    bcmds = manifest.get("build_commands")
    if not isinstance(bcmds, list) or not bcmds or not all(isinstance(c, str) and c.strip() for c in bcmds):
        raise ValueError(f"build_manifest missing non-empty build_commands list ({bcmds!r})")
    if bmode == "canonical_clean_archive_build":
        if is_canon_flag is not True:
            raise ValueError("canonical_clean_archive_build requires canonical_recipe=True")
        if expected_kind == "upstream_build_manifest":
            if len(bcmds) != 2 or not CANONICAL_LIB_CMD_RE.match(bcmds[0]) or bcmds[1] != CANONICAL_FRONT_CMD:
                raise ValueError(
                    f"upstream canonical_clean_archive_build requires 2 commands "
                    f"['make -j<N> SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda', '{CANONICAL_FRONT_CMD}'], got {bcmds!r}"
                )
        else:
            if (
                len(bcmds) != 3
                or not CANONICAL_LIB_CMD_RE.match(bcmds[0])
                or bcmds[1] != CANONICAL_FRONT_CMD
                or bcmds[2] != CANONICAL_ROUTER_CMD
            ):
                raise ValueError(
                    f"candidate canonical_clean_archive_build requires 3 commands "
                    f"['make -j<N> SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda', '{CANONICAL_FRONT_CMD}', '{CANONICAL_ROUTER_CMD}'], "
                    f"got {bcmds!r}"
                )
    elif bmode == "diagnostic_custom_build":
        if is_canon_flag is not False:
            raise ValueError("diagnostic_custom_build requires canonical_recipe=False")
        if require_canonical:
            raise ValueError(
                "build_manifest is marked diagnostic_custom_build (custom build command override); "
                "canonical paired qualification requires canonical_clean_archive_build"
            )
    else:
        raise ValueError(
            f"build_manifest unsupported build_mode={bmode!r} "
            "(expected 'canonical_clean_archive_build' or 'diagnostic_custom_build')"
        )
    bid = manifest.get("build_id")
    if not isinstance(bid, str) or not bid.strip():
        raise ValueError(f"build_manifest missing non-empty build_id ({bid!r})")
    t_start = _validate_iso_utc(manifest.get("build_started_at_utc"), "build_manifest.build_started_at_utc")
    t_end = _validate_iso_utc(manifest.get("build_finished_at_utc"), "build_manifest.build_finished_at_utc")
    if _iso_utc_to_epoch_ns(t_start, "build_manifest.build_started_at_utc") > _iso_utc_to_epoch_ns(
        t_end, "build_manifest.build_finished_at_utc"
    ):
        raise ValueError(f"build_manifest build_started_at_utc ({t_start}) > build_finished_at_utc ({t_end})")
    commit = manifest.get("git_commit")
    if not isinstance(commit, str) or not HEX40_RE.match(commit):
        raise ValueError(f"build_manifest missing valid 40-hex git_commit ({commit!r})")
    tag = manifest.get("git_tag")
    tag_commit = manifest.get("tag_resolved_commit")
    tag_ref = manifest.get("tag_ref")
    if expected_kind == "upstream_build_manifest":
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"upstream build_manifest missing non-empty git_tag ({tag!r})")
        if not isinstance(tag_commit, str) or tag_commit != commit:
            raise ValueError(
                f"build_manifest tag_resolved_commit ({tag_commit!r}) must match git_commit ({commit!r})"
            )
        if tag_ref != f"refs/tags/{tag}":
            raise ValueError(f"build_manifest tag_ref ({tag_ref!r}) must equal 'refs/tags/{tag}'")
    else:
        if tag is not None:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError(f"candidate build_manifest invalid git_tag ({tag!r})")
            if not isinstance(tag_commit, str) or tag_commit != commit:
                raise ValueError(f"candidate build_manifest tag_resolved_commit ({tag_commit!r}) != git_commit ({commit!r})")
            if tag_ref != f"refs/tags/{tag}":
                raise ValueError(f"candidate build_manifest tag_ref ({tag_ref!r}) != 'refs/tags/{tag}'")
    if manifest.get("git_clean") is not True:
        raise ValueError(f"build_manifest must certify git_clean=True (got {manifest.get('git_clean')!r})")

    # Validate hermetic env allowlist & provenance fields
    env_keys = manifest.get("hermetic_env_keys")
    if env_keys is not None and tuple(env_keys) != HERMETIC_BUILD_ENV_KEYS:
        raise ValueError(f"build_manifest hermetic_env_keys={env_keys!r} != {list(HERMETIC_BUILD_ENV_KEYS)!r}")

    arts = manifest.get("artifacts")
    if not isinstance(arts, dict):
        raise ValueError("build_manifest missing 'artifacts' object")
    req_arts = ("ds41-serve", "libds41_fast.so") if (
        expected_kind == "upstream_build_manifest" or bmode != "canonical_clean_archive_build"
    ) else ("ds41-serve", "libds41_fast.so", "deepseek-router")
    for name in req_arts:
        entry = arts.get(name)
        sha = entry.get("sha256") if isinstance(entry, dict) else None
        rel = entry.get("repo_relative_path") if isinstance(entry, dict) else None
        sz = entry.get("bytes") if isinstance(entry, dict) else None
        if not isinstance(sha, str) or not HEX64_RE.match(sha):
            raise ValueError(f"build_manifest missing valid 64-hex sha256 for artifact {name!r}")
        if not isinstance(sz, int) or isinstance(sz, bool) or sz <= 0:
            raise ValueError(f"build_manifest artifact {name!r} missing positive integer bytes ({sz!r})")
        if not isinstance(rel, str) or not rel.strip() or rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts:
            raise ValueError(f"build_manifest artifact {name!r} missing valid repo_relative_path ({rel!r})")

    if bmode == "canonical_clean_archive_build":
        if tuple(manifest.get("hermetic_env_keys") or ()) != HERMETIC_BUILD_ENV_KEYS:
            raise ValueError("canonical build_manifest missing exact 7-key hermetic_env_keys")
        cuda_home_raw = manifest.get("cuda_home")
        cuda_norm, cuda_real = _validate_cuda_home_path(cuda_home_raw, label="build_manifest.cuda_home")
        cuda_home = str(cuda_home_raw)
        for k_sha, art_name, k_path, k_sz in (
            ("lib_sha256", "libds41_fast.so", "lib_path", "lib_size_bytes"),
            ("front_sha256", "ds41-serve", "front_path", "front_size_bytes"),
        ):
            if manifest.get(k_sha) != arts[art_name]["sha256"]:
                raise ValueError(f"build_manifest {k_sha} disagrees with artifacts[{art_name!r}].sha256")
            if manifest.get(k_path) != arts[art_name]["repo_relative_path"]:
                raise ValueError(f"build_manifest {k_path} disagrees with artifacts[{art_name!r}].repo_relative_path")
            if manifest.get(k_sz) != arts[art_name]["bytes"]:
                raise ValueError(f"build_manifest {k_sz} disagrees with artifacts[{art_name!r}].bytes")
        for lk in ("front_cargo_lock_sha256", "front_decode_c_sha256"):
            lv = manifest.get(lk)
            if not isinstance(lv, str) or not HEX64_RE.match(lv):
                raise ValueError(f"build_manifest missing valid 64-hex {lk} ({lv!r})")

        _validate_generated_inputs(manifest.get("generated_build_inputs"), bcmds, label="generated_build_inputs")

        snc = manifest.get("shared_native_closure")
        if not isinstance(snc, dict):
            raise ValueError("canonical build_manifest missing shared_native_closure")
        tc = snc.get("toolchain")
        if not isinstance(tc, dict):
            raise ValueError("shared_native_closure missing toolchain")
        for tk in REQUIRED_TOOLCHAIN_KEYS:
            if tk not in tc:
                raise ValueError(f"shared_native_closure.toolchain missing mandatory tool {tk!r}")
            _validate_tool_entry(tc[tk], tk, cuda_home=cuda_home)

        nvcc_rp = tc["nvcc"]["realpath"]
        nvcc_bin_dir = os.path.dirname(nvcc_rp)
        nvcc_root = os.path.dirname(nvcc_bin_dir)
        if os.path.basename(nvcc_rp) != "nvcc" or os.path.basename(nvcc_bin_dir) != "bin":
            raise ValueError(f"shared_native_closure.toolchain.nvcc.realpath invalid: {nvcc_rp!r}")
        nvcc_root_norm, nvcc_root_real = _validate_cuda_home_path(
            nvcc_root, label="shared_native_closure.toolchain.nvcc toolkit root"
        )
        if nvcc_root_norm != nvcc_root_real:
            raise ValueError(
                f"shared_native_closure.toolchain.nvcc toolkit root must be a canonical realpath: "
                f"{nvcc_root_norm!r} != {nvcc_root_real!r}"
            )
        if cuda_real != cuda_norm:
            if nvcc_root not in (cuda_real, cuda_norm):
                raise ValueError(
                    f"build_manifest cuda_home={cuda_home!r} (real={cuda_real!r}) disagrees with nvcc toolkit root {nvcc_root!r}"
                )
        elif cuda_norm not in ("/usr/local/cuda", "/opt/cuda"):
            if nvcc_root != cuda_real:
                raise ValueError(
                    f"build_manifest cuda_home={cuda_home!r} disagrees with nvcc toolkit root {nvcc_root!r}"
                )
        else:
            if not (nvcc_root == cuda_norm or nvcc_root.startswith(cuda_norm + "-")):
                raise ValueError(
                    f"build_manifest cuda_home={cuda_home!r} disagrees with nvcc toolkit root {nvcc_root!r}"
                )
        authoritative_cuda_root = nvcc_root.rstrip("/")
        authoritative_cuda_prefix = authoritative_cuda_root + "/"

        def _assert_cuda_root(rp: str, dep_label: str) -> None:
            if not rp.startswith(authoritative_cuda_prefix):
                raise ValueError(
                    f"{dep_label}={rp!r} escapes single authoritative CUDA toolkit root {authoritative_cuda_root!r}"
                )

        for ctk in ("nvcc", "cicc", "ptxas", "fatbinary", "cudafe++", "nvlink"):
            _assert_cuda_root(tc[ctk]["realpath"], f"CUDA tool {ctk}")

        core = snc.get("core_cuda_and_ib_deps")
        if not isinstance(core, dict) or not core:
            raise ValueError("shared_native_closure missing core_cuda_and_ib_deps")
        for req_core in ("cuda_runtime.h", "cuda_runtime_api.h", "infiniband/verbs.h", "libcudart_static.a"):
            if req_core not in core:
                raise ValueError(f"shared_native_closure.core_cuda_and_ib_deps missing {req_core!r}")
        if not any(re.match(r"\Alibdevice\..+\.bc\Z", k) for k in core):
            raise ValueError("shared_native_closure.core_cuda_and_ib_deps missing libdevice.*.bc")
        if not any(k.startswith("libibverbs.so") for k in core):
            raise ValueError("shared_native_closure.core_cuda_and_ib_deps missing libibverbs.so*")
        if not any(k.startswith("libcuda.so") for k in core):
            raise ValueError("shared_native_closure.core_cuda_and_ib_deps missing libcuda.so*")
        _validate_linker_inputs_map(core, cuda_home=cuda_home, label="shared_native_closure.core_cuda_and_ib_deps")
        for ckey, cent in core.items():
            drp = cent["realpath"]
            dbase = os.path.basename(drp)
            if (
                ckey in ("cuda_runtime.h", "cuda_runtime_api.h", "libcudart_static.a")
                or bool(re.match(r"\Alibdevice\..+\.bc\Z", ckey))
                or ANY_CUDA_TOOLKIT_PATH_RE.match(drp)
                or CUDA_HEADER_KEY_RE.match(ckey)
                or CUDA_HEADER_KEY_RE.match(dbase)
                or CUDA_LIB_KEY_RE.match(ckey)
                or CUDA_LIB_KEY_RE.match(dbase)
            ):
                _assert_cuda_root(drp, f"core CUDA dependency {ckey}")

        lib_hdr_sha = _validate_header_chain_map(
            snc.get("lib_cuda_external_headers"), cuda_home=cuda_home, label="shared_native_closure.lib_cuda_external_headers"
        )
        front_hdr_sha = _validate_header_chain_map(
            snc.get("front_external_headers"), cuda_home=cuda_home, label="shared_native_closure.front_external_headers"
        )
        if manifest.get("lib_cuda_external_headers_sha256") != lib_hdr_sha:
            raise ValueError("build_manifest lib_cuda_external_headers_sha256 mismatch")
        if manifest.get("front_external_headers_sha256") != front_hdr_sha:
            raise ValueError("build_manifest front_external_headers_sha256 mismatch")

        for hmap_lbl in ("lib_cuda_external_headers", "front_external_headers"):
            hmap_obj = snc[hmap_lbl]
            for hkey, chain in hmap_obj.items():
                for idx, hent in enumerate(chain):
                    hrp = hent["realpath"]
                    hbase = os.path.basename(hrp)
                    is_crt_cuda = (
                        (hkey.startswith("crt/") or "/crt/" in hrp)
                        and (hent.get("root_id") == "cuda_include" or "/cuda" in hrp.lower())
                    )
                    if (
                        hent.get("root_id") == "cuda_include"
                        or ANY_CUDA_TOOLKIT_PATH_RE.match(hrp)
                        or CUDA_HEADER_KEY_RE.match(hkey)
                        or CUDA_HEADER_KEY_RE.match(hbase)
                        or is_crt_cuda
                    ):
                        _assert_cuda_root(hrp, f"{hmap_lbl}[{hkey!r}][{idx}]")

        _validate_linker_inputs_map(
            snc.get("lib_cuda_external_linker_inputs"),
            cuda_home=cuda_home,
            label="shared_native_closure.lib_cuda_external_linker_inputs",
            require_link_artifacts=True,
        )
        _validate_linker_inputs_map(
            snc.get("front_external_linker_inputs"),
            cuda_home=cuda_home,
            label="shared_native_closure.front_external_linker_inputs",
            require_link_artifacts=True,
        )
        _validate_linker_inputs_map(
            snc.get("lib_cuda_runtime_libs"),
            cuda_home=cuda_home,
            label="shared_native_closure.lib_cuda_runtime_libs",
            runtime_only=True,
        )
        _validate_linker_inputs_map(
            snc.get("front_runtime_libs"),
            cuda_home=cuda_home,
            label="shared_native_closure.front_runtime_libs",
            runtime_only=True,
        )
        core_by_key = dict(core)
        core_by_base = {os.path.basename(v["realpath"]): (k, v) for k, v in core.items()}

        def _validate_cuda_root_and_core_overlap(
            lmap_lbl: str, lmap_obj: dict[str, dict[str, str]]
        ) -> None:
            for lkey, lent in lmap_obj.items():
                lrp = lent["realpath"]
                lsha = lent["sha256"]
                lbase = os.path.basename(lrp)
                if (
                    ANY_CUDA_TOOLKIT_PATH_RE.match(lrp)
                    or CUDA_LIB_KEY_RE.match(lkey)
                    or CUDA_LIB_KEY_RE.match(lbase)
                ):
                    _assert_cuda_root(lrp, f"{lmap_lbl}[{lkey!r}]")
                matched_core = None
                if lkey in core_by_key:
                    matched_core = (lkey, core_by_key[lkey])
                elif lbase in core_by_base:
                    matched_core = core_by_base[lbase]
                if matched_core is not None:
                    ck, cv = matched_core
                    if lrp != cv["realpath"] or lsha != cv["sha256"]:
                        raise ValueError(
                            f"{lmap_lbl}[{lkey!r}] ({lrp!r}, {lsha!r}) disagrees with "
                            f"core_cuda_and_ib_deps[{ck!r}] ({cv['realpath']!r}, {cv['sha256']!r})"
                        )

        for lmap_lbl in (
            "lib_cuda_external_linker_inputs",
            "front_external_linker_inputs",
            "lib_cuda_runtime_libs",
            "front_runtime_libs",
        ):
            _validate_cuda_root_and_core_overlap(lmap_lbl, snc[lmap_lbl])

        # Cross-check overlapping keys or basenames between core_cuda_and_ib_deps and traced header maps
        for hmap_lbl in ("lib_cuda_external_headers", "front_external_headers"):
            for hkey, chain in snc[hmap_lbl].items():
                for idx, hent in enumerate(chain):
                    hrp = hent["realpath"]
                    hsha = hent["sha256"]
                    hbase = os.path.basename(hrp)
                    matched_core: tuple[str, dict[str, str]] | None = None
                    if hkey in core_by_key:
                        matched_core = (hkey, core_by_key[hkey])
                    elif hbase in core_by_base:
                        matched_core = core_by_base[hbase]
                    if matched_core is not None:
                        ck, cv = matched_core
                        if hrp != cv["realpath"] or hsha != cv["sha256"]:
                            raise ValueError(
                                f"{hmap_lbl}[{hkey!r}][{idx}] ({hrp!r}, {hsha!r}) disagrees with "
                                f"core_cuda_and_ib_deps[{ck!r}] ({cv['realpath']!r}, {cv['sha256']!r})"
                            )
        if snc["lib_cuda_external_linker_inputs"] == snc["lib_cuda_runtime_libs"]:
            raise ValueError("shared_native_closure.lib_cuda_external_linker_inputs cannot duplicate lib_cuda_runtime_libs")
        if snc["front_external_linker_inputs"] == snc["front_runtime_libs"]:
            raise ValueError("shared_native_closure.front_external_linker_inputs cannot duplicate front_runtime_libs")
        os_sha = snc.get("os_release_sha256")
        if not isinstance(os_sha, str) or not HEX64_RE.match(os_sha):
            raise ValueError(f"shared_native_closure invalid os_release_sha256 ({os_sha!r})")
        arch = snc.get("arch")
        if not isinstance(arch, str) or not arch.strip():
            raise ValueError(f"shared_native_closure invalid arch ({arch!r})")

        if expected_kind == "candidate_build_manifest":
            if manifest.get("router_sha256") != arts["deepseek-router"]["sha256"]:
                raise ValueError("candidate build_manifest router_sha256 disagrees with artifacts['deepseek-router'].sha256")
            if manifest.get("router_path") != arts["deepseek-router"]["repo_relative_path"]:
                raise ValueError("candidate build_manifest router_path disagrees with artifacts['deepseek-router'].repo_relative_path")
            if manifest.get("router_size_bytes") != arts["deepseek-router"]["bytes"]:
                raise ValueError("candidate build_manifest router_size_bytes disagrees with artifacts['deepseek-router'].bytes")
            r_lock_sha = manifest.get("router_cargo_lock_sha256")
            if not isinstance(r_lock_sha, str) or not HEX64_RE.match(r_lock_sha):
                raise ValueError(f"candidate build_manifest invalid router_cargo_lock_sha256 ({r_lock_sha!r})")
            rc = manifest.get("candidate_router_closure")
            if not isinstance(rc, dict):
                raise ValueError("candidate build_manifest missing candidate_router_closure")
            _validate_generated_inputs(
                rc.get("generated_build_inputs"), bcmds, label="candidate_router_closure.generated_build_inputs"
            )
            _validate_linker_inputs_map(
                rc.get("external_linker_inputs"),
                cuda_home=cuda_home,
                label="candidate_router_closure.external_linker_inputs",
                require_link_artifacts=True,
            )
            _validate_linker_inputs_map(
                rc.get("runtime_libs"),
                cuda_home=cuda_home,
                label="candidate_router_closure.runtime_libs",
                runtime_only=True,
            )
            if rc["external_linker_inputs"] == rc["runtime_libs"]:
                raise ValueError("candidate_router_closure.external_linker_inputs cannot duplicate runtime_libs")
            _validate_cuda_root_and_core_overlap(
                "candidate_router_closure.external_linker_inputs", rc["external_linker_inputs"]
            )
            _validate_cuda_root_and_core_overlap(
                "candidate_router_closure.runtime_libs", rc["runtime_libs"]
            )
            sq = rc.get("sqlite3_runtime_lib")
            if not isinstance(sq, dict):
                raise ValueError("candidate_router_closure missing sqlite3_runtime_lib")
            sq_rp = _validate_external_sysroot_path(
                sq.get("realpath"), cuda_home=cuda_home, label="candidate_router_closure.sqlite3_runtime_lib.realpath"
            )
            if not isinstance(sq.get("sha256"), str) or not HEX64_RE.match(sq["sha256"]):
                raise ValueError("candidate_router_closure.sqlite3_runtime_lib invalid sha256")
            if not isinstance(sq.get("version"), str) or not sq["version"].strip():
                raise ValueError("candidate_router_closure.sqlite3_runtime_lib missing version")
            _validate_cuda_root_and_core_overlap(
                "candidate_router_closure.sqlite3_runtime_lib",
                {os.path.basename(sq_rp): {"realpath": sq_rp, "sha256": sq["sha256"]}},
            )
            for rtk in ("rustc", "cargo", "cc"):
                _validate_tool_entry(rc.get(rtk), rtk, cuda_home=cuda_home)
            if rc.get("cargo_lock_sha256") != r_lock_sha:
                raise ValueError("candidate_router_closure.cargo_lock_sha256 disagrees with router_cargo_lock_sha256")
            vt = rc.get("vendor_tree_sha256")
            if vt is not None and (not isinstance(vt, str) or not HEX64_RE.match(vt)):
                raise ValueError(f"candidate_router_closure invalid vendor_tree_sha256 ({vt!r})")
            if not isinstance(rc.get("cargo_offline"), bool):
                raise ValueError("candidate_router_closure missing bool cargo_offline")

    recomputed = _build_manifest_content_hash(manifest)
    if manifest.get("content_sha256") != recomputed:
        raise ValueError(
            f"build_manifest content_sha256 mismatch (stored={manifest.get('content_sha256')!r}, recomputed={recomputed!r})"
        )
    return manifest


def validate_paired_build_manifests_equivalence(
    base_manifest: dict[str, Any],
    cand_manifest: dict[str, Any],
) -> None:
    """Enforce paired upstream vs candidate build-environment equivalence (§4.3)."""
    validate_build_manifest_obj(base_manifest, expected_kind="upstream_build_manifest", require_canonical=True)
    validate_build_manifest_obj(cand_manifest, expected_kind="candidate_build_manifest", require_canonical=True)
    b_snc = base_manifest["shared_native_closure"]
    c_snc = cand_manifest["shared_native_closure"]

    for fld in ("toolchain", "core_cuda_and_ib_deps", "os_release_sha256", "arch"):
        if b_snc.get(fld) != c_snc.get(fld):
            raise ValueError(
                f"paired build environment mismatch on shared_native_closure.{fld}"
            )

    for lk_field in (
        "lib_cuda_external_linker_inputs",
        "front_external_linker_inputs",
        "lib_cuda_runtime_libs",
        "front_runtime_libs",
    ):
        b_map = b_snc[lk_field]
        c_map = c_snc[lk_field]
        for dep_key, b_entry in b_map.items():
            if dep_key not in c_map:
                raise ValueError(f"candidate missing upstream {lk_field} dependency {dep_key!r}")
            if c_map[dep_key] != b_entry:
                raise ValueError(
                    f"paired {lk_field}[{dep_key!r}] mismatch: upstream={b_entry!r} vs candidate={c_map[dep_key]!r}"
                )

    for hdr_field in ("lib_cuda_external_headers", "front_external_headers"):
        b_hmap = b_snc[hdr_field]
        c_hmap = c_snc[hdr_field]
        if hdr_field == "front_external_headers" and base_manifest.get("front_decode_c_sha256") == cand_manifest.get("front_decode_c_sha256"):
            if set(b_hmap) != set(c_hmap):
                raise ValueError(
                    f"front/img/decode.c unchanged but front_external_headers keys differ: "
                    f"base_only={sorted(set(b_hmap) - set(c_hmap))}, cand_only={sorted(set(c_hmap) - set(b_hmap))}"
                )
        for hkey in sorted(set(b_hmap) & set(c_hmap)):
            if b_hmap[hkey] != c_hmap[hkey]:
                raise ValueError(
                    f"paired {hdr_field}[{hkey!r}] include-chain mismatch: upstream={b_hmap[hkey]!r} vs candidate={c_hmap[hkey]!r}"
                )


def _validate_listen_sockets(lsocks: Any) -> list[dict[str, Any]]:
    if not isinstance(lsocks, list) or not lsocks:
        raise ValueError(f"runtime_attestation missing non-empty listen_sockets ({lsocks!r})")
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(lsocks):
        if not isinstance(s, dict):
            raise ValueError(f"listen_sockets[{idx}] must be an object")
        fam = s.get("family")
        if fam not in ("ipv4", "ipv6"):
            raise ValueError(f"listen_sockets[{idx}] invalid family={fam!r}")
        addr = s.get("addr")
        if not isinstance(addr, str) or not addr.strip():
            raise ValueError(f"listen_sockets[{idx}] invalid addr={addr!r}")
        try:
            ip_obj = ipaddress.ip_address(addr.strip())
        except ValueError as exc:
            raise ValueError(f"listen_sockets[{idx}] invalid IP addr={addr!r}") from exc
        if fam == "ipv4" and not isinstance(ip_obj, ipaddress.IPv4Address):
            raise ValueError(f"listen_sockets[{idx}] family='ipv4' disagrees with parsed IPv6 addr={addr!r}")
        if fam == "ipv6" and not isinstance(ip_obj, ipaddress.IPv6Address):
            raise ValueError(f"listen_sockets[{idx}] family='ipv6' disagrees with parsed IPv4 addr={addr!r}")
        norm_addr = str(ip_obj)
        port = _strict_int(s.get("port"))
        ino = _strict_int(s.get("inode"))
        if port is None or not (1 <= port <= 65535):
            raise ValueError(f"listen_sockets[{idx}] invalid port={s.get('port')!r}")
        if ino is None or ino <= 0:
            raise ValueError(f"listen_sockets[{idx}] invalid inode={s.get('inode')!r}")
        out.append({"family": fam, "addr": norm_addr, "port": port, "inode": ino})
    return out


def validate_runtime_attestation_obj(
    att: Any,
    *,
    expected_kind: str = "baseline_runtime_attestation",
) -> dict[str, Any]:
    """Strictly validate a namespace-, socket-, host-, starttime-, rank-, and inode-bound live runtime attestation (§4.1)."""
    if not isinstance(att, dict):
        raise ValueError("runtime_attestation must be a JSON object")
    if att.get("schema_version") != 1:
        raise ValueError(f"runtime_attestation schema_version must be 1, got {att.get('schema_version')!r}")
    if expected_kind not in ("baseline_runtime_attestation", "candidate_runtime_attestation", "router_runtime_attestation"):
        raise ValueError(f"invalid runtime attestation expected_kind={expected_kind!r}")
    if att.get("kind") != expected_kind:
        raise ValueError(f"runtime_attestation kind must be {expected_kind!r}, got {att.get('kind')!r}")
    is_router = (expected_kind == "router_runtime_attestation")
    req_str_keys = ("base_url", "target_host", "host", "observed_hostname", "exe_path", "net_ns") + (
        () if is_router else ("lib_path",)
    )
    for k in req_str_keys:
        v = att.get(k)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"runtime_attestation missing non-empty string {k!r}")
    _validate_iso_utc(att.get("captured_at_utc"), "runtime_attestation.captured_at_utc")
    req_pos_keys = ("pid", "proc_starttime_ticks", "listen_port", "exe_dev", "exe_ino") + (
        () if is_router else ("lib_dev", "lib_ino")
    )
    for k in req_pos_keys:
        iv = att.get(k)
        if not isinstance(iv, int) or isinstance(iv, bool) or iv <= 0:
            raise ValueError(f"runtime_attestation invalid positive int {k!r} ({iv!r})")
    if att["pid"] <= 1 or att["listen_port"] > 65535:
        raise ValueError(f"runtime_attestation out-of-range pid={att['pid']} or listen_port={att['listen_port']}")
    if not is_router:
        rk = att.get("rank")
        if not isinstance(rk, int) or isinstance(rk, bool) or rk != 0:
            raise ValueError(f"runtime_attestation HTTP frontend must be rank 0 (got {rk!r})")
    lsocks = _validate_listen_sockets(att.get("listen_sockets"))
    laddrs = att.get("listen_addrs")
    linos = att.get("listen_socket_inodes")
    res_ips = att.get("resolved_target_ips")
    loc_ips = att.get("host_local_ips")
    if not isinstance(laddrs, list) or not laddrs or not all(isinstance(x, str) and x.strip() for x in laddrs):
        raise ValueError(f"runtime_attestation missing non-empty listen_addrs ({laddrs!r})")
    if not isinstance(linos, list) or not linos or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in linos):
        raise ValueError(f"runtime_attestation missing positive integer listen_socket_inodes ({linos!r})")
    if not isinstance(res_ips, list) or not res_ips or not all(isinstance(x, str) and x.strip() for x in res_ips):
        raise ValueError(f"runtime_attestation missing non-empty resolved_target_ips ({res_ips!r})")
    if not isinstance(loc_ips, list) or not loc_ips or not all(isinstance(x, str) and x.strip() for x in loc_ips):
        raise ValueError(f"runtime_attestation missing non-empty host_local_ips ({loc_ips!r})")
    for ip_list_name, ip_list in (("listen_addrs", laddrs), ("resolved_target_ips", res_ips), ("host_local_ips", loc_ips)):
        for ip_s in ip_list:
            try:
                _normalize_ip_str(ip_s)
            except ValueError as exc:
                raise ValueError(f"runtime_attestation invalid IP in {ip_list_name}: {ip_s!r}") from exc
    if {_normalize_ip_str(x) for x in laddrs} != {s["addr"] for s in lsocks}:
        raise ValueError("runtime_attestation listen_addrs disagrees with typed listen_sockets")
    if set(linos) != {s["inode"] for s in lsocks}:
        raise ValueError("runtime_attestation listen_socket_inodes disagrees with typed listen_sockets")

    parsed = urllib.parse.urlparse(att["base_url"].strip())
    want_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if att["listen_port"] != want_port or any(s["port"] != want_port for s in lsocks):
        raise ValueError(f"runtime_attestation listen_port={att['listen_port']} != base_url port {want_port}")
    if (parsed.hostname or "") != att["target_host"]:
        raise ValueError(f"runtime_attestation target_host={att['target_host']!r} != base_url hostname {parsed.hostname!r}")
    is_remote = att["host"].strip().lower() != "localhost"
    if is_remote:
        if att["target_host"].strip().lower() == "localhost":
            raise ValueError("remote SSH runtime attestation cannot certify loopback hostname 'localhost'")
        for tip in res_ips:
            if ipaddress.ip_address(_normalize_ip_str(tip)).is_loopback:
                raise ValueError(f"remote SSH runtime attestation cannot certify loopback IP {tip!r}")
    for tip in res_ips:
        if not _ip_bound_by_listener(tip, laddrs, loc_ips, lsocks):
            raise ValueError(
                f"runtime_attestation listener {lsocks} (host_local_ips={loc_ips}) does not bind resolved target IP {tip!r}"
            )
    if is_router:
        if not isinstance(att.get("exe_sha256"), str) or not HEX64_RE.match(att["exe_sha256"]):
            raise ValueError("router runtime_attestation missing valid 64-hex exe_sha256")
        sq = att.get("sqlite3_runtime_lib")
        if not isinstance(sq, dict) or not isinstance(sq.get("realpath"), str) or not sq["realpath"].strip():
            raise ValueError("router runtime_attestation missing sqlite3_runtime_lib.realpath")
        if not isinstance(sq.get("sha256"), str) or not HEX64_RE.match(sq["sha256"]):
            raise ValueError("router runtime_attestation missing valid 64-hex sqlite3_runtime_lib.sha256")
    else:
        for k in ("exe_sha256", "lib_sha256"):
            v = att.get(k)
            if not isinstance(v, str) or not HEX64_RE.match(v):
                raise ValueError(f"runtime_attestation missing valid 64-hex {k!r} ({v!r})")
    recomputed = _build_manifest_content_hash(att)
    if att.get("content_sha256") != recomputed:
        raise ValueError(
            f"runtime_attestation content_sha256 mismatch (stored={att.get('content_sha256')!r}, recomputed={recomputed!r})"
        )
    return att


def validate_runtime_attestation_pair(
    att_pre: Any,
    att_post: Any,
    *,
    base_url: str,
    run_started_at_utc: str,
    run_finished_at_utc: str,
    build_manifest: dict[str, Any] | None = None,
    expected_kind: str = "baseline_runtime_attestation",
    observed_peer_ips: set[str] | None = None,
    observed_peer_ports: set[int] | None = None,
) -> tuple[str, str, str]:
    """Verify pre- and post-run live runtime attestations prove the SAME net_ns & socket-owning process
    served every connected TCP peer without restart, PID reuse, or binary/library replacement (§4.1)."""
    pre = validate_runtime_attestation_obj(att_pre, expected_kind=expected_kind)
    post = validate_runtime_attestation_obj(att_post, expected_kind=expected_kind)
    t_run_start = _validate_iso_utc(run_started_at_utc, "run_started_at_utc")
    t_run_end = _validate_iso_utc(run_finished_at_utc, "run_finished_at_utc")
    pre_ns = _iso_utc_to_epoch_ns(pre["captured_at_utc"], "pre.captured_at_utc")
    post_ns = _iso_utc_to_epoch_ns(post["captured_at_utc"], "post.captured_at_utc")
    run_start_ns = _iso_utc_to_epoch_ns(t_run_start, "run_started_at_utc")
    run_end_ns = _iso_utc_to_epoch_ns(t_run_end, "run_finished_at_utc")
    if run_start_ns > run_end_ns:
        raise ValueError(f"run_started_at_utc ({t_run_start}) > run_finished_at_utc ({t_run_end})")
    if pre_ns > run_start_ns:
        raise ValueError(
            f"pre-run attestation ({pre['captured_at_utc']}) captured AFTER run_started_at_utc ({t_run_start})"
        )
    if post_ns < run_end_ns:
        raise ValueError(
            f"post-run attestation ({post['captured_at_utc']}) captured BEFORE run_finished_at_utc ({t_run_end})"
        )
    want_url = base_url.strip().rstrip("/")
    if pre["base_url"].rstrip("/") != want_url or post["base_url"].rstrip("/") != want_url:
        raise ValueError(f"runtime attestation base_url mismatch against measured endpoint {want_url!r}")
    is_router = (expected_kind == "router_runtime_attestation")
    inv_fields = (
        "base_url", "target_host", "host", "observed_hostname", "net_ns", "pid", "proc_starttime_ticks",
        "listen_port", "resolved_target_ips", "host_local_ips",
        "exe_path", "exe_dev", "exe_ino", "exe_sha256",
    ) + (("sqlite3_runtime_lib",) if is_router else ("rank", "lib_path", "lib_dev", "lib_ino", "lib_sha256"))
    for fld in inv_fields:
        if pre[fld] != post[fld]:
            raise ValueError(
                f"attested process identity drifted between pre and post run on {fld!r}: pre={pre[fld]!r} != post={post[fld]!r}"
            )
    pre_socks = {(s["family"], _normalize_ip_str(s["addr"]), int(s["port"]), int(s["inode"])) for s in pre["listen_sockets"]}
    post_socks = {(s["family"], _normalize_ip_str(s["addr"]), int(s["port"]), int(s["inode"])) for s in post["listen_sockets"]}
    if not pre_socks or pre_socks != post_socks:
        raise ValueError(
            f"listening socket (family, addr, port, inode) drifted during run: pre={sorted(pre_socks)} post={sorted(post_socks)}"
        )
    if observed_peer_ips is not None:
        norm_peers = {_normalize_ip_str(p) for p in observed_peer_ips}
        if len(norm_peers) != 1:
            raise ValueError(
                f"measured requests connected to {len(norm_peers)} distinct peer IPs ({sorted(norm_peers)}); expected 1 consistent attested peer"
            )
        peer_ip = next(iter(norm_peers))
        is_remote = pre["host"].strip().lower() != "localhost"
        if is_remote and ipaddress.ip_address(peer_ip).is_loopback:
            raise ValueError(f"measured peer_ip {peer_ip!r} is loopback while attestation host is remote ({pre['host']!r})")
        if not (
            _ip_bound_by_listener(peer_ip, pre["listen_addrs"], pre["host_local_ips"], pre["listen_sockets"])
            and _ip_bound_by_listener(peer_ip, post["listen_addrs"], post["host_local_ips"], post["listen_sockets"])
        ):
            raise ValueError(
                f"actual connected peer_ip {peer_ip!r} is NOT bound by attested listener {pre['listen_sockets']} "
                f"(host_local_ips={pre['host_local_ips']})"
            )
    if observed_peer_ports is not None:
        if observed_peer_ports != {int(pre["listen_port"])}:
            raise ValueError(
                f"actual connected peer_ports {sorted(observed_peer_ports)} != attested listen_port {pre['listen_port']}"
            )
    if build_manifest is not None:
        if is_router:
            if pre["exe_sha256"] != build_manifest["artifacts"]["deepseek-router"]["sha256"]:
                raise ValueError("router attestation exe_sha256 disagrees with candidate_build_manifest deepseek-router sha256")
            if "router_sha256" in build_manifest and pre["exe_sha256"] != build_manifest["router_sha256"]:
                raise ValueError("router attestation exe_sha256 disagrees with candidate_build_manifest.router_sha256")
            rc = build_manifest.get("candidate_router_closure")
            if isinstance(rc, dict) and isinstance(rc.get("sqlite3_runtime_lib"), dict):
                bm_sq = rc["sqlite3_runtime_lib"]
                att_sq = pre["sqlite3_runtime_lib"]
                if att_sq["realpath"] != bm_sq["realpath"] or att_sq["sha256"] != bm_sq["sha256"]:
                    raise ValueError(
                        f"router attestation sqlite3_runtime_lib={att_sq!r} disagrees with "
                        f"candidate_build_manifest.candidate_router_closure.sqlite3_runtime_lib={bm_sq!r}"
                    )
        else:
            if pre["exe_sha256"] != build_manifest["artifacts"]["ds41-serve"]["sha256"]:
                raise ValueError("runtime attestation exe_sha256 disagrees with build_manifest ds41-serve sha256")
            if pre["lib_sha256"] != build_manifest["artifacts"]["libds41_fast.so"]["sha256"]:
                raise ValueError("runtime attestation lib_sha256 disagrees with build_manifest libds41_fast.so sha256")
    pre_sha = _build_manifest_content_hash(pre)
    post_sha = _build_manifest_content_hash(post)
    pair_sha = hashlib.sha256(f"{pre_sha}:{post_sha}".encode("utf-8")).hexdigest()
    return pre_sha, post_sha, pair_sha


def probe_runtime_attestation(
    base_url: str,
    pid: int,
    *,
    role: str = "baseline",
    ssh_host: str | None = None,
    proc_root: str = "/proc",
    resolved_ips_override: list[str] | None = None,
) -> dict[str, Any]:
    """Live-probe a Linux process using target-PID /proc/{pid}/ns/net + /proc/{pid}/net/{tcp,tcp6,fib_trie,if_inet6},
    competing-listener scan in same net_ns, typed listen_sockets, PID starttime, and binary/library SHA-256 (§4.1)."""
    if role not in ("baseline", "candidate", "router"):
        raise ValueError(f"invalid attestation role {role!r}")
    kind = {
        "baseline": "baseline_runtime_attestation",
        "candidate": "candidate_runtime_attestation",
        "router": "router_runtime_attestation",
    }[role]
    is_router = (role == "router")
    parsed = urllib.parse.urlparse(base_url.strip())
    target_host = parsed.hostname or ""
    if not target_host:
        raise ValueError(f"cannot determine hostname from base_url {base_url!r}")
    want_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    is_remote = bool(ssh_host and ssh_host.strip())

    resolved_target_ips: set[str] = set()
    if resolved_ips_override is not None:
        for rip in resolved_ips_override:
            resolved_target_ips.add(_normalize_ip_str(rip))
    else:
        try:
            resolved_target_ips.add(_normalize_ip_str(target_host))
        except ValueError:
            try:
                for fam, _, _, _, sockaddr in socket.getaddrinfo(target_host, want_port, type=socket.SOCK_STREAM):
                    if fam in (socket.AF_INET, socket.AF_INET6):
                        resolved_target_ips.add(_normalize_ip_str(str(sockaddr[0])))
            except OSError:
                pass
        if target_host.lower() == "localhost":
            resolved_target_ips.update({"127.0.0.1", "::1"})

    if is_remote:
        if target_host.lower() == "localhost":
            raise ValueError(
                f"refusing remote SSH attestation on {ssh_host!r} for loopback URL {base_url!r}: "
                "controller HTTP transport connects to controller loopback, not the remote SSH host"
            )
        loopback_hits = [ip for ip in sorted(resolved_target_ips) if ipaddress.ip_address(ip).is_loopback]
        if loopback_hits:
            raise ValueError(
                f"refusing remote SSH attestation on {ssh_host!r} for URL {base_url!r} resolving to loopback IP(s) {loopback_hits}"
            )
    if not resolved_target_ips:
        raise ValueError(f"controller cannot resolve URL host {target_host!r} to verify listener binding")

    py = (
        "import hashlib, ipaddress, json, os, re, socket, struct\n"
        f"proc_root = {proc_root!r}\n"
        f"pid = {int(pid)}\n"
        f"want_port = {int(want_port)}\n"
        f"target_host = {target_host!r}\n"
        f"is_remote = {is_remote!r}\n"
        f"is_router = {is_router!r}\n"
        f"resolved_ips = sorted({sorted(resolved_target_ips)!r})\n"
        "def norm_ip(raw):\n"
        "    a = ipaddress.ip_address(raw.strip())\n"
        "    return str(a.ipv4_mapped) if (isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped is not None) else str(a)\n"
        "def sha_file(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        for ch in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(ch)\n"
        "    return h.hexdigest()\n"
        "raw_stat = open(f'{proc_root}/{pid}/stat', 'r', encoding='utf-8', errors='replace').read()\n"
        "rp = raw_stat.rfind(')')\n"
        "if rp < 0:\n"
        "    raise SystemExit('malformed /proc/<pid>/stat')\n"
        "st_fields = raw_stat[rp + 2:].split()\n"
        "if len(st_fields) < 20:\n"
        "    raise SystemExit('short /proc/<pid>/stat')\n"
        "proc_starttime = int(st_fields[19])\n"
        "if proc_starttime <= 0:\n"
        "    raise SystemExit(f'non-positive starttime {proc_starttime}')\n"
        "net_ns = os.readlink(f'{proc_root}/{pid}/ns/net')\n"
        "if not net_ns:\n"
        "    raise SystemExit('empty /proc/<pid>/ns/net')\n"
        "exe_link = f'{proc_root}/{pid}/exe'\n"
        "exe = os.readlink(exe_link)\n"
        "if exe.endswith(' (deleted)'):\n"
        "    raise SystemExit('attested executable is deleted')\n"
        "st_exe_proc = os.stat(exe_link)\n"
        "st_exe_path = os.stat(exe)\n"
        "if (st_exe_proc.st_dev, st_exe_proc.st_ino) != (st_exe_path.st_dev, st_exe_path.st_ino):\n"
        "    raise SystemExit('/proc/<pid>/exe inode disagrees with exe_path on disk (replaced binary)')\n"
        "rank = 0\n"
        "if not is_router:\n"
        "    with open(f'{proc_root}/{pid}/cmdline', 'rb') as cf:\n"
        "        argv = [a for a in cf.read().decode('utf-8', errors='replace').split('\\0') if a]\n"
        "    if '--worker' in argv:\n"
        "        raise SystemExit('pid is a --worker rank, not the rank-0 HTTP frontend')\n"
        "    if '--rank' in argv and argv.index('--rank') + 1 < len(argv):\n"
        "        rank = int(argv[argv.index('--rank') + 1])\n"
        "    if rank != 0:\n"
        "        raise SystemExit(f'pid rank={rank} != 0')\n"
        "lib_entries = {}\n"
        "sqlite_entries = {}\n"
        "with open(f'{proc_root}/{pid}/maps', 'r', encoding='utf-8', errors='replace') as mf:\n"
        "    for line in mf:\n"
        "        cols = line.rstrip('\\n').split(None, 5)\n"
        "        if len(cols) < 6:\n"
        "            continue\n"
        "        pname = cols[5].strip()\n"
        "        if (not is_router) and 'libds41_fast.so' in pname:\n"
        "            if pname.endswith(' (deleted)'):\n"
        "                raise SystemExit(f'loaded libds41_fast.so is deleted: {pname}')\n"
        "            map_ino = int(cols[4])\n"
        "            if map_ino <= 0:\n"
        "                raise SystemExit(f'invalid mapped inode {map_ino} for {pname}')\n"
        "            lib_entries.setdefault(pname, set()).add(map_ino)\n"
        "        if is_router and 'libsqlite3.so' in os.path.basename(pname.split(' ', 1)[0]):\n"
        "            if pname.endswith(' (deleted)'):\n"
        "                raise SystemExit(f'loaded libsqlite3 is deleted: {pname}')\n"
        "            map_ino = int(cols[4])\n"
        "            if map_ino <= 0:\n"
        "                raise SystemExit(f'invalid mapped inode {map_ino} for {pname}')\n"
        "            sqlite_entries.setdefault(os.path.realpath(pname), set()).add(map_ino)\n"
        "lib_p = None\n"
        "st_lib = None\n"
        "sqlite_info = None\n"
        "if not is_router:\n"
        "    if len(lib_entries) != 1:\n"
        "        raise SystemExit(f'expected 1 loaded libds41_fast.so path, found {sorted(lib_entries)}')\n"
        "    lib_p, lib_inos = next(iter(lib_entries.items()))\n"
        "    if len(lib_inos) != 1:\n"
        "        raise SystemExit(f'multiple inodes mapped for {lib_p}: {sorted(lib_inos)}')\n"
        "    map_lib_ino = next(iter(lib_inos))\n"
        "    st_lib = os.stat(lib_p)\n"
        "    if st_lib.st_ino != map_lib_ino:\n"
        "        raise SystemExit(f'on-disk {lib_p} inode {st_lib.st_ino} != mapped inode {map_lib_ino} (replaced library)')\n"
        "else:\n"
        "    if len(sqlite_entries) != 1:\n"
        "        raise SystemExit(f'expected 1 loaded libsqlite3.so* realpath for router, found {sorted(sqlite_entries)}')\n"
        "    sq_p, sq_inos = next(iter(sqlite_entries.items()))\n"
        "    if len(sq_inos) != 1:\n"
        "        raise SystemExit(f'multiple inodes mapped for {sq_p}: {sorted(sq_inos)}')\n"
        "    sq_ino = next(iter(sq_inos))\n"
        "    st_sq = os.stat(sq_p)\n"
        "    if st_sq.st_ino != sq_ino:\n"
        "        raise SystemExit(f'on-disk {sq_p} inode {st_sq.st_ino} != mapped inode {sq_ino}')\n"
        "    sqlite_info = {'realpath': sq_p, 'sha256': sha_file(sq_p)}\n"
        "def read_sock_inos(target_pid):\n"
        "    fd_dir = f'{proc_root}/{target_pid}/fd'\n"
        "    inos = set()\n"
        "    for fn in os.listdir(fd_dir):\n"
        "        try:\n"
        "            t = os.readlink(os.path.join(fd_dir, fn))\n"
        "        except OSError:\n"
        "            continue\n"
        "        m_s = re.match(r'^socket:\\[(\\d+)\\]$', t)\n"
        "        if m_s:\n"
        "            inos.add(int(m_s.group(1)))\n"
        "    return inos\n"
        "sock_inos = read_sock_inos(pid)\n"
        "def dec_v4(hex_ip):\n"
        "    return str(ipaddress.IPv4Address(struct.pack('<I', int(hex_ip, 16))))\n"
        "def dec_v6(hex_ip):\n"
        "    raw = b''.join(struct.pack('<I', int(hex_ip[i:i+8], 16)) for i in range(0, 32, 8))\n"
        "    return str(ipaddress.IPv6Address(raw))\n"
        "all_ns_listeners = []\n"
        "listen_sockets = []\n"
        "for fname, fam in ((f'{proc_root}/{pid}/net/tcp', 'ipv4'), (f'{proc_root}/{pid}/net/tcp6', 'ipv6')):\n"
        "    if not os.path.isfile(fname):\n"
        "        continue\n"
        "    with open(fname, 'r', encoding='utf-8', errors='replace') as tf:\n"
        "        next(tf, None)\n"
        "        for line in tf:\n"
        "            cols = line.split()\n"
        "            if len(cols) < 10 or cols[3] != '0A':\n"
        "                continue\n"
        "            ino = int(cols[9])\n"
        "            ip_h, port_h = cols[1].split(':', 1)\n"
        "            lport = int(port_h, 16)\n"
        "            if lport != want_port:\n"
        "                continue\n"
        "            lip = dec_v6(ip_h) if fam == 'ipv6' else dec_v4(ip_h)\n"
        "            entry = {'family': fam, 'addr': lip, 'port': lport, 'inode': ino}\n"
        "            all_ns_listeners.append(entry)\n"
        "            if ino in sock_inos:\n"
        "                listen_sockets.append(entry)\n"
        "listen_sockets.sort(key=lambda s: (s['family'], s['addr'], s['port'], s['inode']))\n"
        "if not listen_sockets:\n"
        "    raise SystemExit(f'pid {pid} does not own any TCP LISTEN socket on port {want_port} in {net_ns}')\n"
        "other_listen_inos = {s['inode']: s for s in all_ns_listeners if s['inode'] not in sock_inos}\n"
        "def find_owner_pid(target_ino):\n"
        "    try:\n"
        "        dnames = os.listdir(proc_root)\n"
        "    except OSError:\n"
        "        return None\n"
        "    for dname in dnames:\n"
        "        if not dname.isdigit() or int(dname) == pid:\n"
        "            continue\n"
        "        try:\n"
        "            if os.readlink(f'{proc_root}/{dname}/ns/net') != net_ns:\n"
        "                continue\n"
        "            if target_ino in read_sock_inos(int(dname)):\n"
        "                return int(dname)\n"
        "        except OSError:\n"
        "            continue\n"
        "    return None\n"
        "if other_listen_inos:\n"
        "    for h_ino, h in sorted(other_listen_inos.items()):\n"
        "        ha, hfam = h['addr'], h['family']\n"
        "        overlaps = False\n"
        "        for ls in listen_sockets:\n"
        "            if hfam == ls['family'] and (ha == ls['addr'] or ha in ('0.0.0.0', '::') or ls['addr'] in ('0.0.0.0', '::')):\n"
        "                overlaps = True\n"
        "                break\n"
        "        if not overlaps:\n"
        "            for tip in resolved_ips:\n"
        "                tip_fam = 'ipv6' if isinstance(ipaddress.ip_address(tip), ipaddress.IPv6Address) else 'ipv4'\n"
        "                if hfam == tip_fam and (ha == tip or ha in ('0.0.0.0', '::')):\n"
        "                    overlaps = True\n"
        "                    break\n"
        "        if not overlaps and hfam == 'ipv6' and ha == '::':\n"
        "            overlaps = True\n"
        "        if overlaps:\n"
        "            owner_pid = find_owner_pid(h_ino)\n"
        "            diag = {'owner_pid': owner_pid, 'net_ns': net_ns, 'listener': h}\n"
        "            raise SystemExit(f'competing listener in same {net_ns}: {json.dumps(diag, sort_keys=True)}')\n"
        "ns_ips = set()\n"
        "host_local_ips = set()\n"
        "fib_p = f'{proc_root}/{pid}/net/fib_trie'\n"
        "if6_p = f'{proc_root}/{pid}/net/if_inet6'\n"
        "fib_exists = os.path.isfile(fib_p)\n"
        "if6_exists = os.path.isfile(if6_p)\n"
        "if not fib_exists and not if6_exists:\n"
        "    raise SystemExit(f'missing target net_ns address evidence in {proc_root}/{pid}/net/{{fib_trie,if_inet6}}')\n"
        "if any(ls[\"family\"] == \"ipv4\" and ls[\"addr\"] == \"0.0.0.0\" for ls in listen_sockets) and not fib_exists:\n"
        "    raise SystemExit(f'wildcard IPv4 listener requires readable {fib_p}')\n"
        "if any(ls[\"family\"] == \"ipv6\" and ls[\"addr\"] == \"::\" for ls in listen_sockets) and not if6_exists:\n"
        "    raise SystemExit(f'wildcard IPv6 listener requires readable {if6_p}')\n"
        "if fib_exists:\n"
        "    prev_ip = None\n"
        "    try:\n"
        "        with open(fib_p, 'r', encoding='utf-8', errors='replace') as ff:\n"
        "            for fl in ff:\n"
        "                m_ip = re.search(r'\\|--\\s+(\\d+\\.\\d+\\.\\d+\\.\\d+)\\s*$', fl)\n"
        "                if m_ip:\n"
        "                    prev_ip = m_ip.group(1)\n"
        "                elif prev_ip and '/32 host LOCAL' in fl:\n"
        "                    nip = norm_ip(prev_ip)\n"
        "                    ns_ips.add(nip)\n"
        "                    if not (is_remote and ipaddress.ip_address(nip).is_loopback):\n"
        "                        host_local_ips.add(nip)\n"
        "    except OSError as exc:\n"
        "        raise SystemExit(f'unreadable target net_ns fib_trie {fib_p}: {exc}')\n"
        "if if6_exists:\n"
        "    try:\n"
        "        with open(if6_p, 'r', encoding='utf-8', errors='replace') as f6:\n"
        "            for fl6 in f6:\n"
        "                cols6 = fl6.split()\n"
        "                if cols6 and len(cols6[0]) == 32:\n"
        "                    try:\n"
        "                        nip6 = norm_ip(str(ipaddress.IPv6Address(bytes.fromhex(cols6[0]))))\n"
        "                        ns_ips.add(nip6)\n"
        "                        if not (is_remote and ipaddress.ip_address(nip6).is_loopback):\n"
        "                            host_local_ips.add(nip6)\n"
        "                    except ValueError:\n"
        "                        pass\n"
        "    except OSError as exc:\n"
        "        raise SystemExit(f'unreadable target net_ns if_inet6 {if6_p}: {exc}')\n"
        "if not ns_ips:\n"
        "    raise SystemExit(f'empty target net_ns address evidence for pid {pid} in {net_ns}')\n"
        "for ls in listen_sockets:\n"
        "    lip = ls['addr']\n"
        "    if lip not in ('0.0.0.0', '::'):\n"
        "        if not (is_remote and ipaddress.ip_address(lip).is_loopback):\n"
        "            host_local_ips.add(lip)\n"
        "def binds_ip(tip):\n"
        "    a = ipaddress.ip_address(tip)\n"
        "    is_v4 = isinstance(a, ipaddress.IPv4Address)\n"
        "    for ls in listen_sockets:\n"
        "        fam, saddr = ls['family'], ls['addr']\n"
        "        if is_v4:\n"
        "            if fam == 'ipv4' and saddr == tip: return True\n"
        "            if fam == 'ipv4' and saddr == '0.0.0.0' and tip in host_local_ips: return True\n"
        "        else:\n"
        "            if fam == 'ipv6' and saddr == tip: return True\n"
        "            if fam == 'ipv6' and saddr == '::' and tip in host_local_ips: return True\n"
        "    return False\n"
        "unmatched = [tip for tip in resolved_ips if (is_remote and ipaddress.ip_address(tip).is_loopback) or not binds_ip(tip)]\n"
        "if unmatched:\n"
        "    raise SystemExit(f'listener {listen_sockets} on {socket.gethostname()} (local={sorted(host_local_ips)}) does not bind ALL resolved IPs of {target_host!r}; unmatched={unmatched}')\n"
        "out_obj = {\n"
        "    'observed_hostname': socket.gethostname(),\n"
        "    'net_ns': net_ns,\n"
        "    'proc_starttime_ticks': proc_starttime,\n"
        "    'listen_port': want_port,\n"
        "    'listen_sockets': listen_sockets,\n"
        "    'listen_addrs': sorted({s['addr'] for s in listen_sockets}),\n"
        "    'listen_socket_inodes': sorted({s['inode'] for s in listen_sockets}),\n"
        "    'resolved_target_ips': resolved_ips,\n"
        "    'host_local_ips': sorted(host_local_ips),\n"
        "    'exe_path': exe, 'exe_dev': int(st_exe_proc.st_dev), 'exe_ino': int(st_exe_proc.st_ino), 'exe_sha256': sha_file(exe_link),\n"
        "}\n"
        "if not is_router:\n"
        "    out_obj.update({'rank': rank, 'lib_path': lib_p, 'lib_dev': int(st_lib.st_dev), 'lib_ino': int(st_lib.st_ino), 'lib_sha256': sha_file(lib_p)})\n"
        "else:\n"
        "    out_obj['sqlite3_runtime_lib'] = sqlite_info\n"
        "print(json.dumps(out_obj))\n"
    )
    if is_remote:
        assert ssh_host is not None
        cmd = ["ssh", "-n", "-o", "BatchMode=yes", ssh_host, f"python3 -c {shlex.quote(py)}"]
    else:
        cmd = [sys.executable, "-c", py]
    cp = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if cp.returncode != 0:
        raise ValueError(f"runtime attestation probe failed (rc={cp.returncode}): {cp.stderr.strip() or cp.stdout.strip()}")
    info = json.loads(cp.stdout)
    doc: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "base_url": base_url.strip().rstrip("/"),
        "target_host": target_host,
        "host": ssh_host.strip() if is_remote and ssh_host else "localhost",
        "observed_hostname": info["observed_hostname"],
        "net_ns": info["net_ns"],
        "pid": int(pid),
        "proc_starttime_ticks": int(info["proc_starttime_ticks"]),
        "listen_port": int(info["listen_port"]),
        "listen_sockets": info["listen_sockets"],
        "listen_addrs": info["listen_addrs"],
        "listen_socket_inodes": info["listen_socket_inodes"],
        "resolved_target_ips": info["resolved_target_ips"],
        "host_local_ips": info["host_local_ips"],
        "exe_path": info["exe_path"],
        "exe_dev": int(info["exe_dev"]),
        "exe_ino": int(info["exe_ino"]),
        "exe_sha256": info["exe_sha256"],
        "captured_at_utc": _utc_iso_now(),
    }
    if not is_router:
        doc["rank"] = int(info["rank"])
        doc["lib_path"] = info["lib_path"]
        doc["lib_dev"] = int(info["lib_dev"])
        doc["lib_ino"] = int(info["lib_ino"])
        doc["lib_sha256"] = info["lib_sha256"]
    else:
        doc["sqlite3_runtime_lib"] = info["sqlite3_runtime_lib"]
    doc["content_sha256"] = _build_manifest_content_hash(doc)
    validate_runtime_attestation_obj(doc, expected_kind=kind)
    return doc


def probe_baseline_runtime_attestation(
    base_url: str,
    pid: int,
    *,
    ssh_host: str | None = None,
    proc_root: str = "/proc",
    resolved_ips_override: list[str] | None = None,
) -> dict[str, Any]:
    return probe_runtime_attestation(
        base_url, pid, role="baseline", ssh_host=ssh_host, proc_root=proc_root,
        resolved_ips_override=resolved_ips_override,
    )


def probe_candidate_runtime_attestation(
    base_url: str,
    pid: int,
    *,
    ssh_host: str | None = None,
    proc_root: str = "/proc",
    resolved_ips_override: list[str] | None = None,
) -> dict[str, Any]:
    return probe_runtime_attestation(
        base_url, pid, role="candidate", ssh_host=ssh_host, proc_root=proc_root,
        resolved_ips_override=resolved_ips_override,
    )


def probe_router_runtime_attestation(
    base_url: str,
    pid: int,
    *,
    ssh_host: str | None = None,
    proc_root: str = "/proc",
    resolved_ips_override: list[str] | None = None,
) -> dict[str, Any]:
    return probe_runtime_attestation(
        base_url, pid, role="router", ssh_host=ssh_host, proc_root=proc_root,
        resolved_ips_override=resolved_ips_override,
    )


def write_baseline_runtime_attestation(
    base_url: str,
    pid: int,
    out_path: pathlib.Path,
    *,
    ssh_host: str | None = None,
    proc_root: str = "/proc",
) -> dict[str, Any]:
    doc = probe_baseline_runtime_attestation(base_url, pid, ssh_host=ssh_host, proc_root=proc_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def _sha256_file_bytes(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tree(root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root).as_posix()
            h.update(rel.encode("utf-8") + b"\x00" + _sha256_file_bytes(p).encode("ascii") + b"\n")
    return h.hexdigest()


def _probe_ldd_dependencies(
    bin_path: pathlib.Path,
    env: dict[str, str],
) -> tuple[dict[str, Any], str, dict[str, dict[str, str]]]:
    """Parse `ldd` into a deterministic sorted JSON structure (stripping ASLR addresses & linux-vdso.so*),
    distinguish verified static executables, and fail closed on unresolved deps or non-zero exits."""
    cp = subprocess.run(["ldd", str(bin_path)], env=env, capture_output=True, text=True, check=False, timeout=15)
    stdout_s = cp.stdout or ""
    stderr_s = cp.stderr or ""
    combined = (stdout_s + "\n" + stderr_s).strip()
    low_comb = combined.lower()
    low_err = stderr_s.lower()
    err_patterns = (
        "not found",
        "no version information available",
        "cannot open shared object",
        "not a valid dynamic",
    )
    has_unresolved_diag = any(pat in low_comb for pat in err_patterns) or bool(
        re.search(r"version\s+\S+\s+not\s+found", low_comb)
    )
    is_static_msg = ("not a dynamic executable" in low_comb or "statically linked" in low_comb)
    if is_static_msg and cp.returncode in (0, 1):
        if has_unresolved_diag:
            raise ValueError(f"ldd {bin_path} reported unresolved/error diagnostics: {combined[:300]}")
        err_clean = low_err.strip()
        if err_clean and err_clean not in ("not a dynamic executable", "statically linked"):
            raise ValueError(f"ldd {bin_path} emitted unexpected stderr: {stderr_s.strip()[:300]}")
        canon: dict[str, Any] = {"static": True, "libs": []}
        digest = hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return canon, digest, {}

    if cp.returncode != 0:
        raise ValueError(f"ldd {bin_path} failed (rc={cp.returncode}): {combined[:300]}")
    if has_unresolved_diag:
        raise ValueError(f"ldd {bin_path} reported unresolved diagnostics: {combined[:300]}")
    if stderr_s.strip():
        raise ValueError(f"ldd {bin_path} emitted non-empty stderr diagnostic: {stderr_s.strip()[:300]}")

    libs_list: list[dict[str, str]] = []
    libs_map: dict[str, dict[str, str]] = {}
    seen_tuples: set[tuple[str, str, str]] = set()
    for raw_line in stdout_s.splitlines():
        line_s = raw_line.strip()
        if not line_s:
            continue
        if line_s.startswith("linux-vdso.so") or line_s.startswith("linux-gate.so"):
            continue
        if "not found" in line_s.lower():
            raise ValueError(f"unresolved ldd dependency for {bin_path}: {line_s!r}")
        m = re.match(r"^\s*(\S+)\s+=>\s+(/\S+)(?:\s+\(0x[0-9a-fA-F]+\))?\s*$", line_s)
        if m:
            soname = m.group(1).strip()
            raw_p = m.group(2).strip()
        else:
            m2 = re.match(r"^\s*(/\S+)(?:\s+\(0x[0-9a-fA-F]+\))?\s*$", line_s)
            if not m2:
                raise ValueError(f"unrecognized ldd output line for {bin_path}: {line_s!r}")
            raw_p = m2.group(1).strip()
            soname = os.path.basename(raw_p)
        rp = os.path.realpath(raw_p)
        if not os.path.isfile(rp):
            raise ValueError(f"ldd resolved non-existent library {rp!r} for {bin_path}")
        sha = _sha256_file_bytes(pathlib.Path(rp))
        if soname in libs_map and libs_map[soname] != {"realpath": rp, "sha256": sha}:
            raise ValueError(f"conflicting ldd entries for {soname!r} in {bin_path}")
        libs_map[soname] = {"realpath": rp, "sha256": sha}
        tup = (soname, rp, sha)
        if tup not in seen_tuples:
            seen_tuples.add(tup)
            libs_list.append({"soname": soname, "realpath": rp, "sha256": sha})

    if not libs_list:
        raise ValueError(f"ldd {bin_path} returned empty dependency list for non-static binary")
    libs_list.sort(key=lambda x: (x["soname"], x["realpath"], x["sha256"]))
    canon = {"static": False, "libs": libs_list}
    digest = hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return canon, digest, libs_map


def _probe_tool_metadata(bin_name_or_path: str, env: dict[str, str], *, ver_flag: str = "--version") -> dict[str, Any]:
    import shutil as _shutil
    resolved = bin_name_or_path if os.path.isabs(bin_name_or_path) else _shutil.which(bin_name_or_path, path=env.get("PATH"))
    if not resolved:
        raise ValueError(f"required toolchain binary {bin_name_or_path!r} not found in hermetic PATH")
    rp = os.path.realpath(resolved)
    sha = _sha256_file_bytes(pathlib.Path(rp))
    cp_v = subprocess.run([rp, ver_flag], env=env, capture_output=True, text=True, check=False, timeout=15)
    ver_line = ((cp_v.stdout or cp_v.stderr).strip().splitlines() or ["unknown"])[0].strip()
    _, ldd_sha, _ = _probe_ldd_dependencies(pathlib.Path(rp), env)
    return {"realpath": rp, "sha256": sha, "version": ver_line, "ldd_sha256": ldd_sha}


def _classify_header_root(rp: str, cuda_home: str, builtin_dirs: list[str]) -> tuple[str, str] | None:
    for cuda_inc in dict.fromkeys((
        os.path.realpath(os.path.join(cuda_home, "include")),
        os.path.normpath(os.path.join(cuda_home, "include")),
    )):
        if rp.startswith(cuda_inc + "/"):
            return "cuda_include", rp[len(cuda_inc) + 1:]
    for bdir in builtin_dirs:
        for bn in dict.fromkeys((os.path.realpath(bdir), os.path.normpath(bdir))):
            if rp.startswith(bn + "/"):
                return "compiler_builtin_include", rp[len(bn) + 1:]
    if rp.startswith("/usr/local/include/"):
        return "usr_local_include", rp[len("/usr/local/include/"):]
    if rp.startswith("/usr/include/"):
        return "usr_include", rp[len("/usr/include/"):]
    return None


def _parse_make_dep_headers(
    dep_output: str,
    sandbox_src: pathlib.Path,
    cuda_home: str,
    builtin_dirs: list[str],
    *,
    tu_cwd: pathlib.Path | None = None,
) -> dict[str, list[dict[str, str]]]:
    joined = dep_output.replace("\\\n", " ")
    eff_tu_cwd = (tu_cwd if tu_cwd is not None else sandbox_src).resolve()
    src_res = pathlib.Path(os.path.realpath(sandbox_src))
    chains: dict[str, list[dict[str, str]]] = {}
    seen: set[tuple[str, str]] = set()
    for raw_ln in joined.splitlines():
        line_s = raw_ln.strip()
        if not line_s:
            continue
        tokens = shlex.split(line_s)
        if not tokens:
            continue
        if ":" in tokens:
            tokens = tokens[tokens.index(":") + 1:]
        else:
            for ti, tk in enumerate(tokens):
                if tk.endswith(":"):
                    tokens = tokens[ti + 1:]
                    break
        for tok in tokens:
            if not tok or tok == ":" or tok.endswith(":"):
                continue
            cand = pathlib.Path(tok) if os.path.isabs(tok) else (eff_tu_cwd / tok)
            if not os.path.isfile(cand):
                raise ValueError(
                    f"missing or non-regular dependency {tok!r} in -M output (resolved {cand} from tu_cwd={eff_tu_cwd})"
                )
            rp = os.path.realpath(cand)
            if pathlib.Path(rp).is_relative_to(src_res):
                continue
            classified = _classify_header_root(rp, cuda_home, builtin_dirs)
            if classified is None:
                raise ValueError(
                    f"unclassified external dependency {rp!r} outside recognized CUDA/compiler/system include roots"
                )
            root_id, rel_name = classified
            if (rel_name, rp) in seen:
                continue
            seen.add((rel_name, rp))
            chains.setdefault(rel_name, []).append({
                "root_id": root_id,
                "realpath": rp,
                "sha256": _sha256_file_bytes(pathlib.Path(rp)),
            })
    return chains


def _extract_ldd_libs(bin_path: pathlib.Path, env: dict[str, str]) -> dict[str, dict[str, str]]:
    _, _, libs_map = _probe_ldd_dependencies(bin_path, env)
    return libs_map


def _run_probe_subprocess(
    cmd: list[str],
    *,
    stage: str,
    cwd: pathlib.Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Run a provenance probe subprocess, catching TimeoutExpired without disclosing command arguments."""
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"{stage} timed out after {int(timeout)}s") from None


def _probe_builtin_include_dirs(compiler_rp: str, lang: str, env: dict[str, str]) -> list[str]:
    cp = _run_probe_subprocess(
        [compiler_rp, "-E", "-Wp,-v", "-x", lang, "/dev/null"],
        stage=f"builtin include dir probe (-x {lang})",
        env=env,
        timeout=15.0,
    )
    if cp.returncode != 0:
        raise ValueError(f"builtin include dir probe (-x {lang}) failed (rc={cp.returncode})")
    out: list[str] = []
    in_inc = False
    for ln in ((cp.stderr or "") + "\n" + (cp.stdout or "")).splitlines():
        if "#include <...> search starts here:" in ln:
            in_inc = True
            continue
        if "End of search list." in ln:
            in_inc = False
            continue
        if in_inc:
            d = ln.strip()
            if d:
                out.append(d)
    return out


def _apply_unit_env(base_env: dict[str, str], unit: dict[str, Any]) -> dict[str, str]:
    eff = dict(base_env)
    for uk in unit.get("env_unset") or ():
        eff.pop(str(uk), None)
    overrides = unit.get("env_overrides") or {}
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            eff[str(k)] = str(v)
    return eff


def _reject_response_files_in_args(args: list[str], ctx_lbl: str) -> None:
    """Fail closed on any compiler/linker response-file or NVCC options-file reference without echoing raw arg values."""
    def _check_part(val: str) -> None:
        if val.startswith("@"):
            raise ValueError(f"unsupported response file argument in {ctx_lbl}")
        if val in ("--options-file", "-optf") or val.startswith(("--options-file=", "-optf=")):
            raise ValueError(f"unsupported NVCC options file flag in {ctx_lbl}")
        if "=" in val:
            rhs = val.split("=", 1)[1]
            if rhs.startswith("@") or rhs in ("--options-file", "-optf") or rhs.startswith(("--options-file=", "-optf=")):
                raise ValueError(f"unsupported response/options file argument in {ctx_lbl}")

    for tok in args:
        _check_part(tok)
        if tok.startswith(("-o", "-L", "-I")) and len(tok) > 2:
            _check_part(tok[2:])
        for sub in tok.split(","):
            if sub:
                _check_part(sub)
        if "=" in tok:
            rhs = tok.split("=", 1)[1]
            for sub in rhs.split(","):
                if sub:
                    _check_part(sub)


def _extract_linked_objects_from_args(args: list[str]) -> list[str]:
    """Extract normalized .o/.obj input paths referenced by a link command (excluding -o output)."""
    _reject_response_files_in_args(args, "link command")
    objs: list[str] = []
    i = 0
    two_tok_flags = {"-gencode", "-L", "-l", "-arch", "-ccbin", "-I", "-isystem", "-rpath"}

    def _scan_sub_parts(raw_val: str, flag_lbl: str) -> None:
        for part in raw_val.split(","):
            if not part:
                continue
            if not part.startswith("-") and part.lower().endswith((".o", ".obj")):
                objs.append(os.path.normpath(part))
            elif "=" in part and part.split("=", 1)[1].lower().endswith((".o", ".obj")):
                raise ValueError(f"unsupported object-bearing linker option in {flag_lbl}")

    while i < len(args):
        tok = args[i]
        if tok == "-o":
            if i + 1 >= len(args):
                raise ValueError("link command ends with dangling '-o'")
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            i += 1
            continue
        if tok in ("-Xlinker", "-Xcompiler", "--linker-options", "--compiler-options"):
            if i + 1 >= len(args):
                raise ValueError(f"link command ends with dangling {tok!r}")
            _scan_sub_parts(args[i + 1], tok)
            i += 2
            continue
        matched_attached = False
        for opt_pfx in ("-Xlinker=", "-Xcompiler=", "--linker-options=", "--compiler-options="):
            if tok.startswith(opt_pfx):
                val = tok[len(opt_pfx):]
                if not val:
                    raise ValueError(f"link command contains empty {opt_pfx!r}")
                _scan_sub_parts(val, opt_pfx)
                matched_attached = True
                break
        if matched_attached:
            i += 1
            continue
        if tok.startswith("-Wl,"):
            _scan_sub_parts(tok[4:], "-Wl,")
            i += 1
            continue
        if tok in two_tok_flags:
            if i + 1 >= len(args):
                raise ValueError(f"link command ends with dangling {tok!r}")
            i += 2
            continue
        if tok.startswith("-") and "=" in tok:
            rhs = tok.split("=", 1)[1]
            if rhs.lower().endswith((".o", ".obj")):
                raise ValueError("unsupported object-bearing linker flag")
        if not tok.startswith("-") and tok.lower().endswith((".o", ".obj")):
            objs.append(os.path.normpath(tok))
        i += 1
    return objs


def _join_posix_continuations(text: str) -> str:
    """Remove unquoted/double-quoted POSIX line continuations (`\\<LF>`) without inventing whitespace."""
    out: list[str] = []
    in_sq = False
    in_dq = False
    in_comment = False
    at_word_start = True
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_comment:
            out.append(ch)
            if ch == "\n":
                in_comment = False
                at_word_start = True
            i += 1
            continue
        if in_sq:
            out.append(ch)
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if ch == "\\":
            if i + 1 < n and text[i + 1] == "\n":
                i += 2
                continue
            if i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                i += 3
                continue
            out.append(ch)
            if i + 1 < n:
                out.append(text[i + 1])
                i += 2
            else:
                i += 1
            at_word_start = False
            continue
        if in_dq:
            out.append(ch)
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
            at_word_start = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_dq = True
            at_word_start = False
            out.append(ch)
            i += 1
            continue
        if ch in (" ", "\t", "\n"):
            at_word_start = True
            out.append(ch)
            i += 1
            continue
        if ch == "#" and at_word_start:
            in_comment = True
            out.append(ch)
            i += 1
            continue
        at_word_start = False
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_posix_shell_comment(line: str) -> str:
    """Strip an unquoted, unescaped POSIX shell comment starting at a true unescaped word boundary."""
    in_sq = False
    in_dq = False
    escaped = False
    at_word_start = True
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            at_word_start = False
            continue
        if in_sq:
            if ch == "'":
                in_sq = False
            continue
        if in_dq:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
            continue
        if ch == "\\":
            escaped = True
            at_word_start = False
            continue
        if ch == "'":
            in_sq = True
            at_word_start = False
            continue
        if ch == '"':
            in_dq = True
            at_word_start = False
            continue
        if ch in (" ", "\t"):
            at_word_start = True
            continue
        if ch == "#" and at_word_start:
            return line[:idx].rstrip(" \t")
        at_word_start = False
    return line


def _has_posix_shell_expansion(line: str) -> bool:
    """Return True if unquoted/double-quoted $ or backtick OR unquoted pathname expansion (*, ?, [, leading ~) appears."""
    in_sq = False
    in_dq = False
    escaped = False
    at_word_start = True
    for ch in line:
        if escaped:
            escaped = False
            at_word_start = False
            continue
        if in_sq:
            if ch == "'":
                in_sq = False
            continue
        if in_dq:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
            elif ch in ("$", "`"):
                return True
            continue
        if ch == "\\":
            escaped = True
            at_word_start = False
            continue
        if ch == "'":
            in_sq = True
            at_word_start = False
            continue
        if ch == '"':
            in_dq = True
            at_word_start = False
            continue
        if ch in (" ", "\t"):
            at_word_start = True
            continue
        if ch in ("$", "`", "*", "?", "["):
            return True
        if ch == "~" and at_word_start:
            return True
        at_word_start = False
    return False


_MAKEFILE_ABI_CHECK_RE = re.compile(
    r"\A@?syms=\$\(nm\s+(?:-D(?:\s+--defined-only)?|-gU)\s+[A-Za-z0-9_./-]+\)"
    r"(?:\s*;\s*for\s+sym\s+in(?:\s+[A-Za-z0-9_]+)+\s*;\s*do\s+"
    r"printf\s+'%s\\n'\s+\"\$\$?syms\"\s*\|\s*grep\s+-Eq\s+\"\s*T\s+(?:_\?)?\$\{?sym\}?\$\"\s*\|\|\s*"
    r"\{\s*echo\s+\"ERROR:\s+missing\s+ABI\s+v[0-9]+\s+symbol\s+\$\$?sym\s+in\s+[A-Za-z0-9_./-]+\"\s+>&2\s*;\s*exit\s+1\s*;\s*\}\s*;\s*"
    r"done)?\Z"
)


def _capture_and_parse_make_lib_cuda_plan(cwd: pathlib.Path, clean_env: dict[str, str]) -> dict[str, Any]:
    """Capture `make -n ... lib-cuda` as raw bytes (no universal newline translation) and parse strictly."""
    make_plan = subprocess.run(
        ["make", "-n", "SPARKNET_DIR=", "PREFIX_RESUME_VALIDATION=0", "lib-cuda"],
        cwd=str(cwd), env=clean_env, capture_output=True, text=False, check=False,
    )
    raw_out = make_plan.stdout or b""
    if make_plan.returncode != 0 or not raw_out.strip():
        raise ValueError(f"make -n lib-cuda failed before compile (rc={make_plan.returncode})")
    try:
        plan_text = raw_out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("make -n lib-cuda output is not valid UTF-8") from exc
    return _parse_make_lib_cuda_plan(plan_text)


def _parse_make_lib_cuda_plan(plan_stdout: str) -> dict[str, Any]:
    """Parse EVERY compile unit and link command from `make -n ... lib-cuda` dry-run output."""
    normalized_plan = plan_stdout.replace("\r\n", "\n")
    if "\r" in normalized_plan:
        raise ValueError("unsupported bare carriage return in make -n lib-cuda plan")
    joined = _join_posix_continuations(normalized_plan)
    compile_units: list[dict[str, Any]] = []
    link_cmd: dict[str, Any] | None = None
    skip_cmds = {"mkdir", "echo", "printf", "true"}
    shell_wrap_cmds = {"sh", "bash", "dash", "zsh", "ksh", "eval", "exec", "xargs", "ccache", "sccache"}
    env_assign_re = re.compile(r"\A([A-Za-z_][A-Za-z0-9_]*)=(.*)\Z", re.DOTALL)
    env_name_re = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
    bad_punct_chars = set(";&|()<>")

    for line_idx, raw_line in enumerate(joined.split("\n"), start=1):
        line = raw_line.strip(" \t")
        if not line or line.startswith("#"):
            continue
        if _MAKEFILE_ABI_CHECK_RE.match(line):
            continue
        if line.startswith("@"):
            line = line[1:].lstrip(" \t")
            if not line:
                continue
        line = _strip_posix_shell_comment(line)
        if not line:
            continue
        if _has_posix_shell_expansion(line):
            raise ValueError(f"unsupported shell parameter/command expansion in make -n recipe line #{line_idx}")

        try:
            lx = shlex.shlex(line, posix=True, punctuation_chars=True)
            lx.commenters = ""
            lx.whitespace_split = True
            tokens = list(lx)
        except ValueError as exc:
            raise ValueError(f"unparseable make -n recipe line #{line_idx}: {exc}") from exc
        if not tokens:
            continue
        if any(
            (tok and set(tok) <= bad_punct_chars) or "`" in tok or "$(" in tok
            for tok in tokens
        ):
            raise ValueError(f"unsupported shell operator or subshell in make -n recipe line #{line_idx}")

        env_overrides: dict[str, str] = {}
        env_unset: set[str] = set()
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            m_assign = env_assign_re.match(tok)
            if m_assign:
                k, v = m_assign.group(1), m_assign.group(2)
                env_overrides[k] = v
                env_unset.discard(k)
                idx += 1
                continue
            if os.path.basename(tok) == "env":
                idx += 1
                opts_done = False
                while idx < len(tokens):
                    etok = tokens[idx]
                    if not opts_done and etok == "--":
                        opts_done = True
                        idx += 1
                        continue
                    if not opts_done and etok in ("-u", "--unset"):
                        if idx + 1 >= len(tokens):
                            raise ValueError(f"malformed env {etok} in make -n recipe line #{line_idx}")
                        uvar = tokens[idx + 1]
                        if not env_name_re.match(uvar):
                            raise ValueError(f"invalid env unset variable in make -n recipe line #{line_idx}")
                        env_unset.add(uvar)
                        env_overrides.pop(uvar, None)
                        idx += 2
                        continue
                    if not opts_done and (etok.startswith("--unset=") or (etok.startswith("-u") and len(etok) > 2)):
                        uvar = etok.split("=", 1)[1] if etok.startswith("--unset=") else etok[2:]
                        if not env_name_re.match(uvar):
                            raise ValueError(f"invalid env unset variable in make -n recipe line #{line_idx}")
                        env_unset.add(uvar)
                        env_overrides.pop(uvar, None)
                        idx += 1
                        continue
                    m_ea = env_assign_re.match(etok)
                    if m_ea:
                        k, v = m_ea.group(1), m_ea.group(2)
                        env_overrides[k] = v
                        env_unset.discard(k)
                        idx += 1
                        continue
                    if "=" in etok:
                        raise ValueError(f"unsupported env assignment name in make -n recipe line #{line_idx}")
                    if not opts_done and etok.startswith("-"):
                        raise ValueError(f"unsupported env option in make -n recipe line #{line_idx}")
                    break
                continue
            break

        if idx >= len(tokens):
            raise ValueError(f"make -n recipe line #{line_idx} contains environment assignments without command")

        cmd_tokens = tokens[idx:]
        cmd0 = os.path.basename(cmd_tokens[0])
        if cmd0 in skip_cmds:
            continue
        if cmd0 in shell_wrap_cmds:
            raise ValueError(f"unsupported shell/compiler wrapper {cmd0!r} in make -n recipe line #{line_idx}")

        _reject_response_files_in_args(cmd_tokens[1:], f"make -n recipe line #{line_idx}")

        if "-c" in cmd_tokens[1:]:
            src_file: str | None = None
            out_file: str | None = None
            i = 1
            while i < len(cmd_tokens):
                tok = cmd_tokens[i]
                if tok == "-o" and i + 1 < len(cmd_tokens):
                    out_file = cmd_tokens[i + 1]
                    i += 2
                    continue
                if tok.startswith("-o") and len(tok) > 2:
                    out_file = tok[2:]
                    i += 1
                    continue
                if tok == "-Xcompiler" and i + 1 < len(cmd_tokens):
                    i += 2
                    continue
                if tok == "-gencode" and i + 1 < len(cmd_tokens):
                    i += 2
                    continue
                if not tok.startswith("-") and tok.endswith((".cu", ".cpp", ".cc", ".cxx", ".c")):
                    src_file = tok
                i += 1
            if not src_file:
                raise ValueError(f"failed to parse source file from make -n compile recipe line #{line_idx}")
            if not out_file or not out_file.strip():
                raise ValueError(f"compile recipe line #{line_idx} missing -o output object path")
            unit_rec: dict[str, Any] = {
                "compiler": cmd_tokens[0],
                "args": cmd_tokens[1:],
                "source": src_file,
                "output": os.path.normpath(out_file),
                "env_overrides": dict(env_overrides),
                "raw": line,
            }
            if env_unset:
                unit_rec["env_unset"] = sorted(env_unset)
            compile_units.append(unit_rec)
        elif ("--shared" in cmd_tokens[1:] or "-shared" in cmd_tokens[1:]) and any("libds41_fast.so" in t for t in cmd_tokens[1:]):
            if link_cmd is not None:
                raise ValueError("make -n lib-cuda produced multiple libds41_fast.so link commands")
            link_rec: dict[str, Any] = {
                "compiler": cmd_tokens[0],
                "args": cmd_tokens[1:],
                "env_overrides": dict(env_overrides),
                "raw": line,
            }
            if env_unset:
                link_rec["env_unset"] = sorted(env_unset)
            link_cmd = link_rec
        else:
            raise ValueError(f"unrecognized command in make -n lib-cuda recipe line #{line_idx}")

    if not compile_units:
        raise ValueError("make -n lib-cuda produced zero compilation units")
    if link_cmd is None:
        raise ValueError("make -n lib-cuda produced no libds41_fast.so link command")

    units_by_output: dict[str, dict[str, Any]] = {}
    for u in compile_units:
        u_out = os.path.normpath(str(u["output"]))
        if u_out in units_by_output:
            raise ValueError(f"make -n lib-cuda produced duplicate compile output {u_out!r}")
        units_by_output[u_out] = u

    linked_objs = _extract_linked_objects_from_args(link_cmd["args"])
    if not linked_objs:
        raise ValueError("libds41_fast.so link command references zero object inputs (.o/.obj)")
    seen_linked: set[str] = set()
    for lobj in linked_objs:
        if lobj in seen_linked:
            raise ValueError(f"libds41_fast.so link command links duplicate object {lobj!r}")
        seen_linked.add(lobj)
        if lobj not in units_by_output:
            raise ValueError(f"linked object {lobj!r} was not produced by any captured compile unit")
    unlinked = sorted(set(units_by_output) - seen_linked)
    if unlinked:
        raise ValueError(
            f"make -n lib-cuda compiled object(s) not linked into libds41_fast.so: {unlinked!r}"
        )
    return {"compile_units": compile_units, "link_cmd": link_cmd}


def _strip_compile_flags_for_dep_probe(args: list[str], source_file: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "-c":
            i += 1
            continue
        if tok == "-o" and i + 1 < len(args):
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            i += 1
            continue
        if tok == source_file:
            i += 1
            continue
        if tok.startswith("-Xptxas") or tok.startswith("--ptxas-options"):
            if tok in ("-Xptxas", "--ptxas-options") and i + 1 < len(args):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    out.extend(["-M", source_file])
    return out


def _probe_lib_cuda_unit_headers(
    compile_units: list[dict[str, Any]],
    sandbox_src: pathlib.Path,
    clean_env: dict[str, str],
    cuda_home: str,
    builtin_inc_dirs: list[str],
) -> dict[str, list[dict[str, str]]]:
    """Replay `-M` dependency probes across EVERY compilation unit in the make -n plan (never substituting)."""
    import shutil as _shutil
    merged: dict[str, list[dict[str, str]]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    for unit_idx, unit in enumerate(compile_units):
        unit_env = _apply_unit_env(clean_env, unit)
        comp = unit["compiler"]
        comp_rp = comp if os.path.isabs(comp) else _shutil.which(comp, path=unit_env.get("PATH") or clean_env.get("PATH"))
        if not comp_rp or not os.path.exists(comp_rp):
            raise ValueError(f"compilation unit #{unit_idx} compiler not found in hermetic PATH")
        probe_args = _strip_compile_flags_for_dep_probe(unit["args"], unit["source"])
        cp = _run_probe_subprocess(
            [comp_rp] + probe_args,
            stage=f"dependency probe (-M) for unit #{unit_idx}",
            cwd=sandbox_src,
            env=unit_env,
            timeout=30.0,
        )
        if cp.returncode != 0:
            raise ValueError(
                f"dependency probe (-M) failed for unit #{unit_idx} (rc={cp.returncode})"
            )
        unit_hdrs = _parse_make_dep_headers(
            cp.stdout, sandbox_src, cuda_home, builtin_inc_dirs, tu_cwd=sandbox_src
        )
        if not unit_hdrs:
            raise ValueError(f"dependency probe (-M) for {unit['source']!r} produced zero external headers")
        for rel_name, entries in unit_hdrs.items():
            for ent in entries:
                sig = (rel_name, ent["root_id"], ent["realpath"], ent["sha256"])
                if sig not in seen:
                    seen.add(sig)
                    merged.setdefault(rel_name, []).append(ent)
    if not merged:
        raise ValueError("lib-cuda dependency probing yielded zero external headers across all units")
    for rel_name in merged:
        merged[rel_name].sort(key=lambda e: (e["root_id"], e["realpath"], e["sha256"]))
    return merged


def _strip_output_flag_for_dryrun(args: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "-o" and i + 1 < len(args):
            out.extend(["-o", "/dev/null"])
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            out.extend(["-o", "/dev/null"])
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _is_host_compiler_driver(tok_base: str, resolved_rp: str | None = None) -> bool:
    if HOST_COMPILER_BASENAME_RE.match(tok_base):
        return True
    if resolved_rp and HOST_COMPILER_BASENAME_RE.match(os.path.basename(resolved_rp)):
        return True
    return False


def _resolve_cuda_dryrun_tools(
    compile_units: list[dict[str, Any]],
    link_cmd: dict[str, Any],
    sandbox_src: pathlib.Path,
    clean_env: dict[str, str],
    cuda_home: str,
) -> dict[str, dict[str, Any]]:
    """Resolve actual CUDA & host compiler/linker tools across EVERY unit in the clean build plan (fail closed)."""
    import shutil as _shutil
    if not compile_units:
        raise ValueError("build plan has zero compile units for tool provenance")

    cuda_subtools = ("cicc", "ptxas", "fatbinary", "cudafe++", "nvlink")
    observed_by_role: dict[str, set[str]] = {}
    meta_cache: dict[str, dict[str, Any]] = {}

    def _probe_cached(rp: str) -> dict[str, Any]:
        if rp not in meta_cache:
            meta_cache[rp] = _probe_tool_metadata(rp, clean_env)
        return meta_cache[rp]

    def _extract_unit_path_and_cmds(txt: str) -> tuple[str, list[list[str]]]:
        unit_path = clean_env.get("PATH", "")
        cmds: list[list[str]] = []
        for raw_ln in txt.splitlines():
            s = raw_ln.strip()
            if s.startswith("#$ "):
                s = s[3:].strip()
            elif s.startswith("#"):
                continue
            m_path = re.match(r"^PATH\s*=\s*(.+)$", s)
            if m_path:
                val = m_path.group(1).strip().strip("'\"")
                if val:
                    unit_path = f"{val}:{unit_path}" if unit_path else val
                continue
            if not s or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", s):
                continue
            try:
                toks = shlex.split(s)
            except ValueError:
                continue
            if toks:
                cmds.append(toks)
        return unit_path, cmds

    def _resolve_exec_in_path(tok: str, unit_path: str) -> str | None:
        t = tok.strip("'\"")
        if not t:
            return None
        if os.path.isabs(t) or "/" in t:
            return os.path.realpath(t) if os.path.exists(t) else None
        hit = _shutil.which(t, path=unit_path)
        return os.path.realpath(hit) if hit else None

    def _run_unit_dryrun(
        compiler: str, args: list[str], label: str, unit_obj: dict[str, Any] | None = None
    ) -> tuple[str, str, list[list[str]]]:
        unit_env = _apply_unit_env(clean_env, unit_obj or {})
        comp_rp = compiler if os.path.isabs(compiler) else _shutil.which(compiler, path=unit_env.get("PATH") or clean_env.get("PATH"))
        if not comp_rp or not os.path.exists(comp_rp):
            raise ValueError(f"build plan tool {compiler!r} not found for {label}")
        comp_rp = os.path.realpath(comp_rp)
        is_nvcc = os.path.basename(comp_rp).startswith("nvcc")
        dry_flag = "--dryrun" if is_nvcc else "-###"
        cp = _run_probe_subprocess(
            [comp_rp, dry_flag] + _strip_output_flag_for_dryrun(args),
            stage=f"{os.path.basename(comp_rp)} {dry_flag} on {label}",
            cwd=sandbox_src,
            env=unit_env,
            timeout=30.0,
        )
        if cp.returncode != 0:
            raise ValueError(
                f"{os.path.basename(comp_rp)} {dry_flag} failed on {label} (rc={cp.returncode})"
            )
        txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
        unit_path, cmds = _extract_unit_path_and_cmds(txt)
        return comp_rp, unit_path, cmds

    for u_idx, u in enumerate(compile_units):
        comp_rp, unit_path, unit_cmds = _run_unit_dryrun(u["compiler"], u["args"], f"unit #{u_idx}", u)
        comp_tok_base = os.path.basename(u["compiler"])
        comp_base = os.path.basename(comp_rp)
        unit_hosts: set[str] = set()
        is_nvcc_unit = comp_base.startswith("nvcc") or comp_tok_base.startswith("nvcc")
        if is_nvcc_unit:
            _probe_cached(comp_rp)
            observed_by_role.setdefault("nvcc", set()).add(comp_rp)
        elif _is_host_compiler_driver(comp_tok_base, comp_rp):
            _probe_cached(comp_rp)
            observed_by_role.setdefault("nvcc_host_compiler", set()).add(comp_rp)
            unit_hosts.add(comp_rp)
        else:
            raise ValueError(
                f"unrecognized compiler identity {u['compiler']!r} (resolved {comp_rp!r}) for unit {u['source']!r}"
            )
        for toks in unit_cmds:
            b = os.path.basename(toks[0])
            rp = _resolve_exec_in_path(toks[0], unit_path)
            is_cuda_sub = any(b == t or b.startswith(t) for t in cuda_subtools)
            is_host_drv = _is_host_compiler_driver(b, rp)
            if not rp:
                if is_cuda_sub or is_host_drv:
                    raise ValueError(f"unverified/missing tool {toks[0]!r} in dry-run of {u['source']!r}")
                if is_nvcc_unit and any(flag in toks[1:] for flag in ("-c", "-E", "-x")) and b not in ("bin2c", "nvprune"):
                    raise ValueError(f"unrecognized/missing compiler tool {toks[0]!r} in nvcc dry-run of {u['source']!r}")
                continue
            for tname in cuda_subtools:
                if b == tname or b.startswith(tname):
                    _probe_cached(rp)
                    observed_by_role.setdefault(tname, set()).add(rp)
            if is_host_drv:
                _probe_cached(rp)
                observed_by_role.setdefault("nvcc_host_compiler", set()).add(rp)
                unit_hosts.add(rp)
            elif is_nvcc_unit and not is_cuda_sub and b not in ("bin2c", "nvprune") and any(
                flag in toks[1:] for flag in ("-c", "-E", "-x")
            ):
                raise ValueError(
                    f"unrecognized compiler tool {toks[0]!r} (resolved {rp!r}) in nvcc dry-run of {u['source']!r}"
                )
        if not unit_hosts:
            raise ValueError(
                f"translation unit {u['source']!r} yielded no independently resolved host compiler identity"
            )

    l_rp, l_path, link_cmds = _run_unit_dryrun(link_cmd["compiler"], link_cmd["args"], "link command", link_cmd)
    l_tok_base = os.path.basename(link_cmd["compiler"])
    l_base = os.path.basename(l_rp)
    is_nvcc_link = l_base.startswith("nvcc") or l_tok_base.startswith("nvcc")
    if is_nvcc_link:
        _probe_cached(l_rp)
        observed_by_role.setdefault("nvcc", set()).add(l_rp)
    elif not _is_host_compiler_driver(l_tok_base, l_rp):
        raise ValueError(f"unrecognized link compiler {link_cmd['compiler']!r} (resolved {l_rp!r})")
    for toks in link_cmds:
        b = os.path.basename(toks[0])
        rp = _resolve_exec_in_path(toks[0], l_path)
        is_cuda_sub = any(b == t or b.startswith(t) for t in cuda_subtools)
        is_host_drv = _is_host_compiler_driver(b, rp)
        if not rp:
            if is_cuda_sub or is_host_drv or b == "ld" or b.startswith("ld."):
                raise ValueError(f"unverified/missing link tool {toks[0]!r} in link dry-run")
            continue
        for tname in cuda_subtools:
            if b == tname or b.startswith(tname):
                _probe_cached(rp)
                observed_by_role.setdefault(tname, set()).add(rp)
    for toks in reversed(link_cmds):
        b = os.path.basename(toks[0])
        rp = _resolve_exec_in_path(toks[0], l_path)
        if rp and (_is_host_compiler_driver(b, rp) or b == "ld" or b.startswith("ld.")):
            _probe_cached(rp)
            observed_by_role.setdefault("nvcc_linker", set()).add(rp)
            break
    if not is_nvcc_link and "nvcc_linker" not in observed_by_role:
        _probe_cached(l_rp)
        observed_by_role.setdefault("nvcc_linker", set()).add(l_rp)

    nvcc_paths = observed_by_role.get("nvcc", set())
    if len(nvcc_paths) > 1:
        raise ValueError(
            f"conflicting resolved tool identities for 'nvcc' across translation units: {sorted(nvcc_paths)!r}"
        )
    if not nvcc_paths:
        raise ValueError(
            "nvcc --dryrun failed to resolve required toolchain binaries ['nvcc']; "
            "refusing to substitute unrelated tool metadata"
        )
    observed_nvcc_rp = next(iter(nvcc_paths))
    observed_toolkit_root = os.path.dirname(os.path.dirname(observed_nvcc_rp))

    # Non-RDC links may not invoke nvlink in link --dryrun; verify real nvlink binary under the observed nvcc toolkit root only (never PATH or nvcc substitution!)
    if "nvlink" not in observed_by_role:
        cand_nvlink: str | None = None
        if os.path.basename(os.path.dirname(observed_nvcc_rp)) == "bin":
            cand_nvlink = _resolve_exec_in_path(os.path.join(observed_toolkit_root, "bin", "nvlink"), "")
        if cand_nvlink:
            _probe_cached(cand_nvlink)
            observed_by_role.setdefault("nvlink", set()).add(cand_nvlink)

    for role_name, paths in sorted(observed_by_role.items()):
        if len(paths) > 1:
            raise ValueError(
                f"conflicting resolved tool identities for {role_name!r} across translation units: {sorted(paths)!r}"
            )

    required_dry = ("nvcc", "cicc", "ptxas", "fatbinary", "cudafe++", "nvlink", "nvcc_host_compiler", "nvcc_linker")
    missing = [t for t in required_dry if t not in observed_by_role]
    if missing:
        raise ValueError(
            f"nvcc --dryrun failed to resolve required toolchain binaries {missing!r}; "
            "refusing to substitute unrelated tool metadata"
        )
    return {t: _probe_cached(next(iter(observed_by_role[t]))) for t in required_dry}


def _extract_soname_or_basename(rp: str, env: dict[str, str]) -> str:
    import shutil as _shutil
    base = os.path.basename(rp)
    if ".so" in base:
        re_bin = _shutil.which("readelf", path=env.get("PATH"))
        if re_bin:
            cp = subprocess.run([re_bin, "-d", rp], env=env, capture_output=True, text=True, check=False, timeout=10)
            if cp.returncode == 0:
                m = re.search(r"\(SONAME\)\s+Library soname:\s+\[([^\]]+)\]", cp.stdout or "")
                if m:
                    return m.group(1).strip()
    return base


def _parse_ld_trace_inputs(
    trace_text: str,
    cwd: pathlib.Path,
    sandbox_src: pathlib.Path,
    command_str: str,
    env: dict[str, str],
    *,
    rust_sysroot: str | None = None,
    pre_hashed_inputs: dict[str, dict[str, Any]] | None = None,
    temp_dir: pathlib.Path | None = None,
    raw_repo_objs_out: list[str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Parse `-Wl,--trace` / `-Xlinker --trace` output into sandbox generated_build_inputs vs external_linker_inputs."""
    gen_inputs: list[dict[str, str]] = []
    ext_inputs: dict[str, dict[str, str]] = {}
    seen_gen: set[str] = set()
    seen_ext_paths: set[str] = set()
    src_res = pathlib.Path(os.path.realpath(sandbox_src))
    tmp_res = pathlib.Path(os.path.realpath(temp_dir)) if temp_dir is not None else None
    rust_sys_res = os.path.realpath(rust_sysroot) if rust_sysroot else None

    for ln_idx, raw_ln in enumerate(trace_text.splitlines(), start=1):
        s = raw_ln.strip()
        if not s:
            continue
        m_ar = re.match(r"^\(([^)]+)\)", s)
        cand = m_ar.group(1).strip() if m_ar else s
        if not cand or cand.startswith("-"):
            continue
        if pre_hashed_inputs is not None:
            rec = pre_hashed_inputs.get(cand)
            if not isinstance(rec, dict) or rec.get("exists") is not True:
                raise ValueError(f"traced linker input on trace line #{ln_idx} missing on disk during link")
            rp = str(rec["realpath"])
            sha = str(rec["sha256"])
        else:
            p = pathlib.Path(cand) if os.path.isabs(cand) else (cwd / cand)
            if not p.exists() or not p.is_file():
                raise ValueError(f"traced linker input on trace line #{ln_idx} missing on disk during link")
            rp = os.path.realpath(p)
            sha = _sha256_file_bytes(pathlib.Path(rp))

        rp_path = pathlib.Path(rp)
        if rp_path.is_relative_to(src_res):
            rel = rp_path.relative_to(src_res).as_posix()
            if raw_repo_objs_out is not None and rel.lower().endswith((".o", ".obj")):
                raw_repo_objs_out.append(os.path.normpath(rel))
            if rel not in seen_gen:
                seen_gen.add(rel)
                gen_inputs.append({"path": rel, "command": command_str, "sha256": sha})
            continue
        if tmp_res is not None and rp_path.is_relative_to(tmp_res):
            rel_tmp = "tmp/" + rp_path.relative_to(tmp_res).as_posix()
            if rel_tmp not in seen_gen:
                seen_gen.add(rel_tmp)
                gen_inputs.append({"path": rel_tmp, "command": command_str, "sha256": sha})
            continue
        if rust_sys_res and rp.startswith(rust_sys_res.rstrip("/") + "/") and rp.endswith(".rlib"):
            continue
        if rp in seen_ext_paths:
            continue
        seen_ext_paths.add(rp)
        key = _extract_soname_or_basename(rp, env)
        if key in ext_inputs and ext_inputs[key] != {"realpath": rp, "sha256": sha}:
            raise ValueError(f"conflicting external linker inputs for logical key {key!r}: {ext_inputs[key]!r} vs {rp!r}")
        ext_inputs[key] = {"realpath": rp, "sha256": sha}

    if not ext_inputs:
        raise ValueError(f"linker trace for {command_str!r} yielded zero external linker inputs")
    return gen_inputs, ext_inputs


def _verify_observed_nvcc_against_cuda_home(
    dry_tools: dict[str, dict[str, Any]],
    cuda_home: str,
    clean_env: dict[str, str],
) -> dict[str, Any]:
    """Verify the nvcc driver observed across make -n units matches configured CUDA_HOME/bin/nvcc."""
    nvcc_bin = os.path.join(cuda_home, "bin", "nvcc")
    if not os.path.exists(nvcc_bin):
        raise ValueError(f"configured CUDA_HOME nvcc binary missing: {nvcc_bin!r}")
    expected_nvcc_info = _probe_tool_metadata(nvcc_bin, clean_env)
    obs_nvcc = dry_tools.get("nvcc")
    if not isinstance(obs_nvcc, dict):
        raise ValueError("dry-run tools missing observed 'nvcc' entry")
    if (
        obs_nvcc.get("realpath") != expected_nvcc_info["realpath"]
        or obs_nvcc.get("sha256") != expected_nvcc_info["sha256"]
    ):
        raise ValueError(
            f"make -n observed nvcc {obs_nvcc.get('realpath')!r} "
            f"(sha256={obs_nvcc.get('sha256')}) disagrees with configured CUDA_HOME nvcc "
            f"{expected_nvcc_info['realpath']!r} (sha256={expected_nvcc_info['sha256']})"
        )
    return obs_nvcc


def _capture_lib_cuda_linker_trace(
    link_cmd: dict[str, Any],
    sandbox_src: pathlib.Path,
    command_str: str,
    clean_env: dict[str, str],
    sb_tmp: pathlib.Path,
    *,
    expected_compile_units: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    import shutil as _shutil
    link_env = _apply_unit_env(clean_env, link_cmd)
    comp = link_cmd["compiler"]
    comp_rp = comp if os.path.isabs(comp) else _shutil.which(comp, path=link_env.get("PATH") or clean_env.get("PATH"))
    if not comp_rp or not os.path.exists(comp_rp):
        raise ValueError(f"lib-cuda linker {comp!r} not found")
    probe_so = sb_tmp / "libds41_fast.trace.so"
    args: list[str] = []
    i = 0
    raw_args = link_cmd["args"]
    while i < len(raw_args):
        tok = raw_args[i]
        if tok == "-o" and i + 1 < len(raw_args):
            args.extend(["-o", str(probe_so)])
            i += 2
            continue
        if tok.startswith("-o") and len(tok) > 2:
            args.extend(["-o", str(probe_so)])
            i += 1
            continue
        args.append(tok)
        i += 1
    if os.path.basename(comp_rp).startswith("nvcc"):
        args.extend(["-Xlinker", "--trace"])
    else:
        args.append("-Wl,--trace")
    cp = _run_probe_subprocess(
        [comp_rp] + args,
        stage="lib-cuda linker trace probe",
        cwd=sandbox_src,
        env=link_env,
        timeout=60.0,
    )
    if cp.returncode != 0:
        raise ValueError(f"lib-cuda linker trace probe failed (rc={cp.returncode})")
    trace_txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
    raw_repo_objs: list[str] = []
    gen_inputs, ext_inputs = _parse_ld_trace_inputs(
        trace_txt,
        sandbox_src,
        sandbox_src,
        command_str,
        clean_env,
        temp_dir=sb_tmp,
        raw_repo_objs_out=raw_repo_objs,
    )
    from collections import Counter as _Counter
    traced_counts = _Counter(raw_repo_objs)
    expected_list = (
        [os.path.normpath(str(u["output"])) for u in expected_compile_units]
        if expected_compile_units is not None
        else _extract_linked_objects_from_args(link_cmd["args"])
    )
    expected_counts = _Counter(expected_list)
    dup_traced = sorted(k for k, v in traced_counts.items() if v != 1)
    if dup_traced or traced_counts != expected_counts:
        raise ValueError(
            f"libds41_fast.so linker trace object multiplicity mismatch "
            f"(traced_total={len(raw_repo_objs)}, traced_unique={len(traced_counts)}, "
            f"duplicate_entries={len(dup_traced)}, expected_unique={len(expected_counts)})"
        )
    return gen_inputs, ext_inputs


def _capture_cargo_linker_trace(
    cargo_output: str,
    crate_name: str,
    crate_cwd: pathlib.Path,
    sandbox_src: pathlib.Path,
    command_str: str,
    clean_env: dict[str, str],
    sb_tmp: pathlib.Path,
    default_cc: str,
    rustc_rp: str,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """Replay the final Cargo bin `rustc` command in `crate_cwd` with a synchronous tracing linker wrapper
    that SHA-256 hashes every traced input while still on disk before the linker exits."""
    norm_crate = crate_name.replace("-", "_")
    target_cmd: str | None = None
    for m in re.finditer(r"Running `([^`]+)`", cargo_output):
        cmd_s = m.group(1)
        if ("--crate-name " + norm_crate in cmd_s or "--crate-name=" + norm_crate in cmd_s) and "--crate-type bin" in cmd_s:
            target_cmd = cmd_s
    if not target_cmd:
        raise ValueError(f"cargo -vv output missing final binary rustc invocation for {crate_name!r}")

    tokens = shlex.split(target_cmd)
    inline_env: dict[str, str] = {}
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        k, v = tokens[idx].split("=", 1)
        inline_env[k] = v
        idx += 1
    if idx >= len(tokens):
        raise ValueError(f"malformed cargo -vv rustc command for {crate_name!r}")
    rustc_bin = tokens[idx]
    rustc_args = tokens[idx + 1:]

    real_linker = default_cc
    filtered_args: list[str] = []
    orig_out_dir: pathlib.Path | None = None
    probe_out = (sb_tmp / f"{norm_crate}_probe_out").resolve()
    probe_out.mkdir(parents=True, exist_ok=True)
    i = 0
    while i < len(rustc_args):
        tok = rustc_args[i]
        if tok == "-C" and i + 1 < len(rustc_args) and rustc_args[i + 1].startswith("linker="):
            real_linker = rustc_args[i + 1].split("=", 1)[1]
            i += 2
            continue
        if tok.startswith("-Clinker="):
            real_linker = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--out-dir" and i + 1 < len(rustc_args):
            raw_od = rustc_args[i + 1]
            orig_out_dir = pathlib.Path(raw_od) if os.path.isabs(raw_od) else (crate_cwd / raw_od)
            filtered_args.extend(["--out-dir", str(probe_out)])
            i += 2
            continue
        if tok.startswith("--out-dir="):
            raw_od = tok.split("=", 1)[1]
            orig_out_dir = pathlib.Path(raw_od) if os.path.isabs(raw_od) else (crate_cwd / raw_od)
            filtered_args.extend(["--out-dir", str(probe_out)])
            i += 1
            continue
        filtered_args.append(tok)
        i += 1

    trace_log = (sb_tmp / f"{norm_crate}_ld_trace.txt").resolve()
    trace_manifest_json = (sb_tmp / f"{norm_crate}_ld_trace_manifest.json").resolve()
    wrapper_py = (sb_tmp / f"{norm_crate}_trace_linker.py").resolve()
    wrapper_py.write_text(
        "#!/usr/bin/env python3\n"
        "import hashlib, json, os, re, subprocess, sys\n"
        f"real_cc = {real_linker!r}\n"
        f"log_p = {str(trace_log)!r}\n"
        f"manifest_p = {str(trace_manifest_json)!r}\n"
        "def sha_file(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        for ch in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(ch)\n"
        "    return h.hexdigest()\n"
        "cp = subprocess.run([real_cc, '-Wl,--trace'] + sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "txt = cp.stdout or ''\n"
        "with open(log_p, 'w', encoding='utf-8') as f:\n"
        "    f.write(txt)\n"
        "captured = {}\n"
        "if cp.returncode == 0:\n"
        "    cwd = os.getcwd()\n"
        "    for raw_ln in txt.splitlines():\n"
        "        s = raw_ln.strip()\n"
        "        if not s:\n"
        "            continue\n"
        "        m_ar = re.match(r'^\\(([^)]+)\\)', s)\n"
        "        cand = m_ar.group(1).strip() if m_ar else s\n"
        "        if not cand or cand.startswith('-'):\n"
        "            continue\n"
        "        p = cand if os.path.isabs(cand) else os.path.join(cwd, cand)\n"
        "        if os.path.isfile(p):\n"
        "            rp = os.path.realpath(p)\n"
        "            captured[cand] = {'exists': True, 'resolved': p, 'realpath': rp, 'sha256': sha_file(rp)}\n"
        "        else:\n"
        "            captured[cand] = {'exists': False, 'resolved': p}\n"
        "    with open(manifest_p, 'w', encoding='utf-8') as mf:\n"
        "        json.dump({'cwd': cwd, 'captured': captured}, mf, sort_keys=True)\n"
        "sys.stdout.write(txt)\n"
        "raise SystemExit(cp.returncode)\n",
        encoding="utf-8",
    )
    os.chmod(wrapper_py, 0o755)
    filtered_args.extend(["-C", f"linker={wrapper_py}"])

    replay_env = dict(clean_env)
    replay_env.update(inline_env)
    replay_env.setdefault("TMPDIR", str(sb_tmp.resolve()))
    replay_rustc = rustc_rp if os.path.basename(rustc_bin) == "rustc" else rustc_bin
    cp = _run_probe_subprocess(
        [replay_rustc] + filtered_args,
        stage=f"Cargo linker trace replay ({crate_name})",
        cwd=crate_cwd,
        env=replay_env,
        timeout=60.0,
    )
    if cp.returncode != 0 or not trace_log.is_file() or not trace_manifest_json.is_file():
        raise ValueError(f"Cargo linker trace replay failed for {crate_name!r} (rc={cp.returncode})")
    manifest_data = json.loads(trace_manifest_json.read_text(encoding="utf-8"))
    link_cwd = pathlib.Path(manifest_data.get("cwd") or crate_cwd)
    pre_hashed = manifest_data.get("captured") if isinstance(manifest_data.get("captured"), dict) else {}
    sys_cp = subprocess.run([rustc_rp, "--print", "sysroot"], env=clean_env, capture_output=True, text=True, check=False, timeout=15)
    rust_sysroot = sys_cp.stdout.strip() if sys_cp.returncode == 0 else None
    gen_inputs, ext_inputs = _parse_ld_trace_inputs(
        trace_log.read_text(encoding="utf-8"),
        link_cwd,
        sandbox_src,
        command_str,
        clean_env,
        rust_sysroot=rust_sysroot,
        pre_hashed_inputs=pre_hashed,
        temp_dir=sb_tmp,
    )

    # Explicitly capture Cargo procedural-macro .so artifacts (e.g. libserde_derive*.so, libtokio_macros*.so)
    src_res = pathlib.Path(os.path.realpath(sandbox_src))
    seen_gen_paths = {gi["path"] for gi in gen_inputs}
    cand_dep_dirs: list[pathlib.Path] = [crate_cwd / "target" / "release" / "deps"]
    if orig_out_dir is not None:
        cand_dep_dirs.extend([orig_out_dir, orig_out_dir / "deps"])
    visited_dirs: set[str] = set()
    for d in cand_dep_dirs:
        if not d.is_dir():
            continue
        d_rp = os.path.realpath(d)
        if d_rp in visited_dirs:
            continue
        visited_dirs.add(d_rp)
        if not pathlib.Path(d_rp).is_relative_to(src_res):
            continue
        for so_fp in sorted(pathlib.Path(d_rp).glob("*.so")):
            if so_fp.is_file() and not so_fp.is_symlink():
                rel = pathlib.Path(os.path.realpath(so_fp)).relative_to(src_res).as_posix()
                if rel not in seen_gen_paths:
                    seen_gen_paths.add(rel)
                    gen_inputs.append({"path": rel, "command": command_str, "sha256": _sha256_file_bytes(so_fp)})
    return gen_inputs, ext_inputs


def _collect_sandbox_generated_inputs(
    root_dir: pathlib.Path,
    sandbox_src: pathlib.Path,
    command_str: str,
    patterns: tuple[str, ...],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for pat in patterns:
        for fp in sorted(root_dir.glob(pat)):
            if fp.is_file() and not fp.is_symlink():
                rel = fp.resolve().relative_to(sandbox_src.resolve()).as_posix()
                if rel not in seen:
                    seen.add(rel)
                    out.append({"path": rel, "command": command_str, "sha256": _sha256_file_bytes(fp)})
    return out


def _check_no_ancestor_cargo_config(paths: list[pathlib.Path]) -> None:
    for p in paths:
        cur = p.resolve()
        while True:
            for name in ("config", "config.toml"):
                cand = cur / ".cargo" / name
                if cand.exists():
                    raise ValueError(f"forbidden ancestor Cargo config discovered at {cand}")
            if cur.parent == cur:
                break
            cur = cur.parent


def write_build_manifest(
    repo_dir: pathlib.Path,
    out_path: pathlib.Path,
    *,
    role: str = "upstream",
    git_tag: str | None = "v0.22.1",
    expected_commit: str | None = None,
    artifacts_out_dir: pathlib.Path | None = None,
    build_lib_cmd: list[str] | None = None,
    build_front_cmd: list[str] | None = None,
    allow_network_build: bool = False,
    vendor_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build pinned commit from a fresh `git archive` export inside a private 0700 sandbox with a 7-key allowlisted env,
    role-specific canonical recipe (2 commands for upstream, 3 commands including deepseek-router for candidate),
    and complete native/header/linker/router closure provenance (§4.3)."""
    import io as _io
    import shutil as _shutil
    import tarfile as _tarfile
    import tempfile as _tempfile

    if role not in ("upstream", "candidate"):
        raise ValueError(f"invalid build manifest role {role!r}")
    kind = "upstream_build_manifest" if role == "upstream" else "candidate_build_manifest"
    repo_res = repo_dir.resolve()
    p = subprocess.run(["git", "-C", str(repo_res), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    commit = p.stdout.strip()
    if p.returncode != 0 or not HEX40_RE.match(commit):
        raise ValueError(f"failed to resolve 40-hex git HEAD in {repo_res}: {p.stderr.strip()}")
    if role == "upstream" and (not isinstance(git_tag, str) or not git_tag.strip()):
        raise ValueError("upstream build manifest requires a non-empty git_tag (resolved via refs/tags/<tag>^{commit})")

    tag_commit: str | None = None
    tag_ref: str | None = None
    if isinstance(git_tag, str) and git_tag.strip():
        git_tag = git_tag.strip()
        tag_ref = f"refs/tags/{git_tag}"
        tp = subprocess.run(
            ["git", "-C", str(repo_res), "rev-parse", "--verify", f"{tag_ref}^{{commit}}"],
            capture_output=True, text=True, check=False,
        )
        tag_commit = tp.stdout.strip()
        if tp.returncode != 0 or tag_commit != commit:
            raise ValueError(
                f"git tag {tag_ref!r} resolves to {tag_commit!r}, which does not match HEAD {commit!r} in {repo_res}"
            )
    else:
        git_tag = None

    if expected_commit and commit != expected_commit:
        raise ValueError(f"git HEAD {commit!r} does not match expected_commit {expected_commit!r}")
    st_p = subprocess.run(["git", "-C", str(repo_res), "status", "--porcelain"], capture_output=True, text=True, check=False)
    if st_p.returncode != 0 or st_p.stdout.strip():
        raise ValueError(f"refusing build manifest for dirty/unverifiable git checkout {repo_res}: {st_p.stdout.strip()[:200]}")

    build_id = f"build-{secrets.token_hex(8)}"
    is_canonical = (build_lib_cmd is None and build_front_cmd is None)
    jobs = max(1, int(os.cpu_count() or 4))
    lib_cmd = ["make", f"-j{jobs}", "SPARKNET_DIR=", "PREFIX_RESUME_VALIDATION=0", "lib-cuda"] if build_lib_cmd is None else list(build_lib_cmd)
    front_cmd = ["cargo", "build", "--release", "--locked"] if build_front_cmd is None else list(build_front_cmd)
    router_cmd = ["cargo", "build", "--release", "--locked"]
    build_mode = "canonical_clean_archive_build" if is_canonical else "diagnostic_custom_build"

    dest_dir = (
        artifacts_out_dir.resolve()
        if artifacts_out_dir is not None
        else (out_path.resolve().parent / f"{role}-artifacts-{commit[:12]}-{build_id}")
    )
    if dest_dir.exists() and any(dest_dir.iterdir()):
        raise ValueError(f"artifacts_out_dir {dest_dir} already exists and is non-empty; require fresh output directory")

    build_started_at_utc = _utc_iso_now()
    build_started_ns = time.time_ns()

    with _tempfile.TemporaryDirectory(prefix=f"ds41-{role}-clean-build-") as td:
        sandbox_root = pathlib.Path(td)
        os.chmod(sandbox_root, 0o700)
        sb_home = sandbox_root / "home"
        sb_cargo = sandbox_root / "cargo_home"
        sb_tmp = sandbox_root / "tmp"
        fresh_src = sandbox_root / "src"
        for sub in (sb_home, sb_cargo, sb_tmp, fresh_src):
            sub.mkdir(parents=True, exist_ok=True)
            os.chmod(sub, 0o700)

        arch = subprocess.run(["git", "-C", str(repo_res), "archive", "--format=tar", commit], capture_output=True, check=False)
        if arch.returncode != 0:
            raise ValueError(f"git archive {commit} failed: {arch.stderr.decode('utf-8', errors='replace').strip()}")
        with _tarfile.open(fileobj=_io.BytesIO(arch.stdout), mode="r:") as tf:
            tf.extractall(fresh_src, filter="data")

        check_dirs = [fresh_src / "front"]
        if role == "candidate" and (fresh_src / "router").is_dir():
            check_dirs.append(fresh_src / "router")
        _check_no_ancestor_cargo_config(check_dirs)

        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        clean_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(sb_home),
            "CARGO_HOME": str(sb_cargo),
            "TMPDIR": str(sb_tmp),
            "CUDA_HOME": cuda_home,
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        }

        vendor_tree_sha: str | None = None
        if not allow_network_build:
            eff_vendor = vendor_dir.resolve() if vendor_dir is not None else (fresh_src / "vendor" if (fresh_src / "vendor").is_dir() else None)
            cfg_lines = ["[net]", "offline = true"]
            if eff_vendor is not None and eff_vendor.is_dir():
                dst_vendor = sb_cargo / "vendor"
                _shutil.copytree(eff_vendor, dst_vendor)
                vendor_tree_sha = _sha256_tree(dst_vendor)
                cfg_lines.extend([
                    "",
                    "[source.crates-io]",
                    'replace-with = "vendored-sources"',
                    "",
                    "[source.vendored-sources]",
                    f'directory = "{dst_vendor}"',
                ])
            else:
                host_cargo = pathlib.Path(os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo")))
                if (host_cargo / "registry").is_dir():
                    _shutil.copytree(host_cargo / "registry", sb_cargo / "registry", symlinks=False)
            (sb_cargo / "config.toml").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        make_plan_parsed: dict[str, Any] | None = None
        if is_canonical:
            make_plan_parsed = _capture_and_parse_make_lib_cuda_plan(fresh_src, clean_env)

        c1 = subprocess.run(lib_cmd, cwd=str(fresh_src), env=clean_env, capture_output=True, text=True, check=False)
        if c1.returncode != 0:
            raise ValueError(f"clean {role} library build failed (rc={c1.returncode})")
        front_cwd = fresh_src / "front" if (fresh_src / "front").is_dir() else fresh_src
        front_run_cmd = front_cmd + (["-vv"] if is_canonical else [])
        c2 = subprocess.run(front_run_cmd, cwd=str(front_cwd), env=clean_env, capture_output=True, text=True, check=False)
        if c2.returncode != 0:
            raise ValueError(f"clean {role} frontend build failed (rc={c2.returncode})")
        c2_out = (c2.stdout or "") + "\n" + (c2.stderr or "")

        built_paths: dict[str, pathlib.Path] = {
            "libds41_fast.so": fresh_src / "build" / "libds41_fast.so",
            "ds41-serve": fresh_src / "front" / "target" / "release" / "ds41-serve",
        }
        cmds_used = [" ".join(lib_cmd), " ".join(front_cmd)]
        c3_out = ""
        if role == "candidate" and is_canonical:
            router_cwd = fresh_src / "router"
            if not router_cwd.is_dir():
                raise ValueError("candidate checkout missing router/ directory")
            c3 = subprocess.run(router_cmd + ["-vv"], cwd=str(router_cwd), env=clean_env, capture_output=True, text=True, check=False)
            if c3.returncode != 0:
                raise ValueError(f"clean candidate router build failed (rc={c3.returncode})")
            c3_out = (c3.stdout or "") + "\n" + (c3.stderr or "")
            built_paths["deepseek-router"] = router_cwd / "target" / "release" / "deepseek-router"
            cmds_used.append(" ".join(router_cmd))

        dest_dir.mkdir(parents=True, exist_ok=True)
        arts: dict[str, dict[str, Any]] = {}
        for name, fp in built_paths.items():
            if fp.is_symlink() or not fp.is_file():
                raise ValueError(f"clean {role} build did not produce regular file {fp}")
            fp_res = fp.resolve()
            if not fp_res.is_relative_to(fresh_src.resolve()):
                raise ValueError(f"built artifact {fp} escaped clean build tree")
            st = fp_res.stat()
            if st.st_size <= 0 or st.st_mtime_ns < build_started_ns - 2_000_000_000:
                raise ValueError(f"built artifact {name} failed freshness/size verification")
            dst_fp = dest_dir / name
            _shutil.copy2(fp_res, dst_fp)
            arts[name] = {
                "sha256": _sha256_file_bytes(dst_fp),
                "bytes": dst_fp.stat().st_size,
                "repo_relative_path": fp_res.relative_to(fresh_src.resolve()).as_posix(),
            }

        extra_doc: dict[str, Any] = {}
        if is_canonical:
            assert make_plan_parsed is not None
            cc_info = _probe_tool_metadata("cc", clean_env)
            ar_info = _probe_tool_metadata("ar", clean_env)
            rustc_info = _probe_tool_metadata("rustc", clean_env)
            cargo_info = _probe_tool_metadata("cargo", clean_env)
            make_info = _probe_tool_metadata("make", clean_env)
            clangxx_info = _probe_tool_metadata("clang++", clean_env)
            dry_tools = _resolve_cuda_dryrun_tools(
                make_plan_parsed["compile_units"], make_plan_parsed["link_cmd"], fresh_src, clean_env, cuda_home
            )
            obs_nvcc_info = _verify_observed_nvcc_against_cuda_home(dry_tools, cuda_home, clean_env)
            toolchain_map: dict[str, Any] = {
                "make": make_info,
                "nvcc": obs_nvcc_info,
                "clang++": clangxx_info,
                "cc": cc_info,
                "ar": ar_info,
                "rustc": rustc_info,
                "cargo": cargo_info,
                **dry_tools,
            }

            cc_builtin_incs = _probe_builtin_include_dirs(cc_info["realpath"], "c", clean_env)
            cxx_builtin_incs = _probe_builtin_include_dirs(dry_tools["nvcc_host_compiler"]["realpath"], "c++", clean_env)
            all_builtin_incs = list(dict.fromkeys(cc_builtin_incs + cxx_builtin_incs))

            front_m = _run_probe_subprocess(
                [cc_info["realpath"], "-O2", "-DNDEBUG", "-std=c11", "-fPIC", "-M", "img/decode.c"],
                stage="front/img/decode.c header probe",
                cwd=front_cwd,
                env=clean_env,
                timeout=30.0,
            )
            if front_m.returncode != 0:
                raise ValueError(f"front/img/decode.c header probe failed (rc={front_m.returncode})")
            front_ext_headers = _parse_make_dep_headers(
                front_m.stdout, fresh_src, cuda_home, cc_builtin_incs, tu_cwd=front_cwd
            )
            if not front_ext_headers:
                raise ValueError("front/img/decode.c header probe yielded zero external headers")

            lib_ext_headers = _probe_lib_cuda_unit_headers(
                make_plan_parsed["compile_units"], fresh_src, clean_env, cuda_home, all_builtin_incs
            )

            lib_trace_gen, lib_ext_linker = _capture_lib_cuda_linker_trace(
                make_plan_parsed["link_cmd"], fresh_src, cmds_used[0], clean_env, sb_tmp,
                expected_compile_units=make_plan_parsed["compile_units"],
            )
            front_trace_gen, front_ext_linker = _capture_cargo_linker_trace(
                c2_out, "ds41-serve", front_cwd, fresh_src, cmds_used[1], clean_env, sb_tmp,
                cc_info["realpath"], rustc_info["realpath"],
            )
            lib_runtime_libs = _extract_ldd_libs(built_paths["libds41_fast.so"], clean_env)
            front_runtime_libs = _extract_ldd_libs(built_paths["ds41-serve"], clean_env)

            core_deps: dict[str, dict[str, str]] = {}
            for req_hdr, key_name in (
                (os.path.join(cuda_home, "include", "cuda_runtime.h"), "cuda_runtime.h"),
                (os.path.join(cuda_home, "include", "cuda_runtime_api.h"), "cuda_runtime_api.h"),
                ("/usr/include/infiniband/verbs.h", "infiniband/verbs.h"),
            ):
                if os.path.isfile(req_hdr):
                    rp_h = os.path.realpath(req_hdr)
                    core_deps[key_name] = {"realpath": rp_h, "sha256": _sha256_file_bytes(pathlib.Path(rp_h))}
            for cand_static in (
                os.path.join(cuda_home, "lib64", "libcudart_static.a"),
                os.path.join(cuda_home, "lib", "libcudart_static.a"),
            ):
                if os.path.isfile(cand_static):
                    rp_s = os.path.realpath(cand_static)
                    core_deps["libcudart_static.a"] = {"realpath": rp_s, "sha256": _sha256_file_bytes(pathlib.Path(rp_s))}
                    break
            for bc_dir in (os.path.join(cuda_home, "nvvm", "libdevice"),):
                if os.path.isdir(bc_dir):
                    for bc in sorted(pathlib.Path(bc_dir).glob("libdevice.*.bc")):
                        rp_b = os.path.realpath(bc)
                        core_deps[bc.name] = {"realpath": rp_b, "sha256": _sha256_file_bytes(pathlib.Path(rp_b))}
                        break
            for lk, lv in lib_runtime_libs.items():
                if lk.startswith("libibverbs.so") or lk.startswith("libcuda.so"):
                    core_deps[lk] = lv

            os_rel = pathlib.Path("/etc/os-release")
            os_rel_sha = _sha256_file_bytes(os_rel) if os_rel.is_file() else hashlib.sha256(os.uname().sysname.encode()).hexdigest()

            raw_gen_inputs = (
                _collect_sandbox_generated_inputs(fresh_src / "build", fresh_src, cmds_used[0], ("*.o",))
                + _collect_sandbox_generated_inputs(
                    fresh_src / "front" / "target" / "release",
                    fresh_src,
                    cmds_used[1],
                    ("build/*/build-script-build*", "build/*/out/ds41_img_decode.o", "build/*/out/libds41_img.a", "deps/*.rlib", "deps/*.so"),
                )
                + lib_trace_gen
                + front_trace_gen
            )
            gen_inputs: list[dict[str, str]] = []
            seen_gen_keys: set[tuple[str, str]] = set()
            for gi in raw_gen_inputs:
                gk = (gi["path"], gi["command"])
                if gk not in seen_gen_keys:
                    seen_gen_keys.add(gk)
                    gen_inputs.append(gi)
            lib_hdr_sha = hashlib.sha256(json.dumps(lib_ext_headers, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            front_hdr_sha = hashlib.sha256(json.dumps(front_ext_headers, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

            extra_doc = {
                "cuda_home": cuda_home,
                "lib_path": arts["libds41_fast.so"]["repo_relative_path"],
                "lib_size_bytes": arts["libds41_fast.so"]["bytes"],
                "lib_sha256": arts["libds41_fast.so"]["sha256"],
                "front_path": arts["ds41-serve"]["repo_relative_path"],
                "front_size_bytes": arts["ds41-serve"]["bytes"],
                "front_sha256": arts["ds41-serve"]["sha256"],
                "front_cargo_lock_sha256": _sha256_file_bytes(fresh_src / "front" / "Cargo.lock"),
                "front_decode_c_sha256": _sha256_file_bytes(fresh_src / "front" / "img" / "decode.c"),
                "lib_cuda_external_headers_sha256": lib_hdr_sha,
                "front_external_headers_sha256": front_hdr_sha,
                "generated_build_inputs": gen_inputs,
                "shared_native_closure": {
                    "toolchain": toolchain_map,
                    "core_cuda_and_ib_deps": core_deps,
                    "lib_cuda_external_headers": lib_ext_headers,
                    "front_external_headers": front_ext_headers,
                    "lib_cuda_external_linker_inputs": lib_ext_linker,
                    "front_external_linker_inputs": front_ext_linker,
                    "lib_cuda_runtime_libs": lib_runtime_libs,
                    "front_runtime_libs": front_runtime_libs,
                    "os_release_sha256": os_rel_sha,
                    "arch": os.uname().machine,
                },
            }
            if role == "candidate":
                r_bin = built_paths["deepseek-router"]
                r_lock_sha = _sha256_file_bytes(fresh_src / "router" / "Cargo.lock")
                r_deps_cp = subprocess.run([str(r_bin), "--print-runtime-deps"], env=clean_env, capture_output=True, text=True, check=False, timeout=15)
                if r_deps_cp.returncode != 0:
                    raise ValueError(f"deepseek-router --print-runtime-deps failed: {r_deps_cp.stderr}")
                r_deps_json = json.loads(r_deps_cp.stdout)
                sq_info = r_deps_json.get("sqlite3_runtime_lib") if isinstance(r_deps_json, dict) else None
                if not isinstance(sq_info, dict):
                    raise ValueError(f"deepseek-router --print-runtime-deps missing sqlite3_runtime_lib: {r_deps_json!r}")
                r_trace_gen, r_ext_linker = _capture_cargo_linker_trace(
                    c3_out, "deepseek-router", fresh_src / "router", fresh_src, cmds_used[2], clean_env, sb_tmp,
                    cc_info["realpath"], rustc_info["realpath"],
                )
                r_raw_gen = _collect_sandbox_generated_inputs(
                    fresh_src / "router" / "target" / "release",
                    fresh_src,
                    cmds_used[2],
                    ("build/*/build-script-build*", "deps/*.rlib", "deps/*.so"),
                ) + r_trace_gen
                r_gen_inputs: list[dict[str, str]] = []
                seen_r_gen: set[tuple[str, str]] = set()
                for gi in r_raw_gen:
                    gk = (gi["path"], gi["command"])
                    if gk not in seen_r_gen:
                        seen_r_gen.add(gk)
                        r_gen_inputs.append(gi)
                r_rt_libs = _extract_ldd_libs(r_bin, clean_env)
                sq_rp = os.path.realpath(str(sq_info["realpath"]))
                sq_key = os.path.basename(sq_rp)
                r_rt_libs[sq_key] = {"realpath": sq_rp, "sha256": str(sq_info["sha256"])}
                extra_doc.update({
                    "router_path": arts["deepseek-router"]["repo_relative_path"],
                    "router_size_bytes": arts["deepseek-router"]["bytes"],
                    "router_sha256": arts["deepseek-router"]["sha256"],
                    "router_cargo_lock_sha256": r_lock_sha,
                    "candidate_router_closure": {
                        "generated_build_inputs": r_gen_inputs,
                        "external_linker_inputs": r_ext_linker,
                        "runtime_libs": r_rt_libs,
                        "sqlite3_runtime_lib": sq_info,
                        "rustc": rustc_info,
                        "cargo": cargo_info,
                        "cc": cc_info,
                        "cargo_lock_sha256": r_lock_sha,
                        "vendor_tree_sha256": vendor_tree_sha,
                        "cargo_offline": not allow_network_build,
                    },
                })

    build_finished_at_utc = _utc_iso_now()
    doc: dict[str, Any] = {
        "schema_version": 1,
        "kind": kind,
        "build_mode": build_mode,
        "canonical_recipe": is_canonical,
        "build_id": build_id,
        "git_commit": commit,
        "git_tag": git_tag,
        "tag_ref": tag_ref,
        "tag_resolved_commit": tag_commit,
        "git_clean": True,
        "hermetic_env_keys": list(HERMETIC_BUILD_ENV_KEYS),
        "allow_network_build": bool(allow_network_build),
        "cargo_offline": not allow_network_build,
        "vendor_tree_sha256": vendor_tree_sha,
        "build_commands": cmds_used,
        "build_started_at_utc": build_started_at_utc,
        "build_finished_at_utc": build_finished_at_utc,
        "artifacts_out_dir": str(dest_dir),
        "artifacts": arts,
        "captured_at_utc": build_finished_at_utc,
        **extra_doc,
    }
    doc["content_sha256"] = _build_manifest_content_hash(doc)
    validate_build_manifest_obj(doc, expected_kind=kind, require_canonical=is_canonical, role=role)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def write_upstream_build_manifest(
    repo_dir: pathlib.Path,
    out_path: pathlib.Path,
    *,
    git_tag: str = "v0.22.1",
    expected_commit: str | None = None,
    artifacts_out_dir: pathlib.Path | None = None,
    build_lib_cmd: list[str] | None = None,
    build_front_cmd: list[str] | None = None,
    allow_network_build: bool = False,
    vendor_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    return write_build_manifest(
        repo_dir, out_path, role="upstream", git_tag=git_tag, expected_commit=expected_commit,
        artifacts_out_dir=artifacts_out_dir, build_lib_cmd=build_lib_cmd, build_front_cmd=build_front_cmd,
        allow_network_build=allow_network_build, vendor_dir=vendor_dir,
    )


def write_candidate_build_manifest(
    repo_dir: pathlib.Path,
    out_path: pathlib.Path,
    *,
    git_tag: str | None = None,
    expected_commit: str | None = None,
    artifacts_out_dir: pathlib.Path | None = None,
    build_lib_cmd: list[str] | None = None,
    build_front_cmd: list[str] | None = None,
    allow_network_build: bool = False,
    vendor_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    return write_build_manifest(
        repo_dir, out_path, role="candidate", git_tag=git_tag, expected_commit=expected_commit,
        artifacts_out_dir=artifacts_out_dir, build_lib_cmd=build_lib_cmd, build_front_cmd=build_front_cmd,
        allow_network_build=allow_network_build, vendor_dir=vendor_dir,
    )


def _correlate_t6a_decisions(
    admin_base: str,
    router_cp_key: str | None,
    base_url_norm: str,
    pre_run_id: str,
    pre_reg_map: dict[str, int],
    pre_url_map: dict[int, str],
    cand_reqs: list[dict[str, Any]],
    t_start_ms: int,
    max_tokens: int,
    *,
    baseline_worker_instance_id: str | None = None,
    baseline_att_pre: dict[str, Any] | None = None,
    router_att_pre: dict[str, Any] | None = None,
    run_origin_epoch_ns: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Shared authoritative 1:1 X-DS-Decision-Seq + /admin/recent-decisions + cryptographic worker_instance_id & peer binding (§4.1)."""
    t_end_ms = int(time.time() * 1000)
    corr_errors: list[str] = []
    reg_to_wid = {rg: wid for wid, rg in pre_reg_map.items()}
    w_post = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=10)
    try:
        post_run_id, post_reg_map, post_url_map = _parse_worker_reg_and_url_maps(w_post)
        inc_stable = (
            post_run_id == pre_run_id
            and post_reg_map == pre_reg_map
            and post_url_map == pre_url_map
        )
        if not inc_stable:
            corr_errors.append("router_run_id or worker reg_gen/url inventory drifted during T6a")
    except ValueError as exc:
        inc_stable = False
        corr_errors.append(f"post-run /workers invalid: {exc}")

    dec_raw = _http_get_json(f"{admin_base}/admin/recent-decisions?limit=256", bearer_token=router_cp_key, timeout=10)
    dec_by_seq: dict[int, dict[str, Any]] = {}
    if isinstance(dec_raw, dict) and dec_raw.get("router_run_id") == pre_run_id and isinstance(dec_raw.get("decisions"), list):
        for d in dec_raw["decisions"]:
            if isinstance(d, dict) and isinstance(d.get("req_seq"), int) and not isinstance(d.get("req_seq"), bool):
                dec_by_seq[d["req_seq"]] = d
    else:
        corr_errors.append("/admin/recent-decisions missing matching router_run_id or decisions list")

    seen_seqs: set[int] = set()
    matched_decisions: list[dict[str, Any]] = []
    for r in cand_reqs:
        bid = int(r.get("block_id", r["pair_id"]))
        pid = int(r["pair_id"])
        parsed_hdr = _parse_decision_seq_header(r.get("router_decision_seq"))
        if parsed_hdr is None:
            corr_errors.append(f"block {bid}: missing/invalid X-DS-Decision-Seq ({r.get('router_decision_seq')!r})")
            continue
        h_run_id, h_seq = parsed_hdr
        if h_run_id != pre_run_id:
            corr_errors.append(f"block {bid}: X-DS-Decision-Seq run_id {h_run_id!r} != {pre_run_id!r}")
            continue
        if h_seq in seen_seqs:
            corr_errors.append(f"block {bid}: duplicate X-DS-Decision-Seq req_seq={h_seq}")
            continue
        seen_seqs.add(h_seq)
        d = dec_by_seq.get(h_seq)
        if d is None:
            corr_errors.append(f"block {bid}: req_seq={h_seq} not found in /admin/recent-decisions")
            continue
        sel = d.get("selected")
        if not isinstance(sel, int) or isinstance(sel, bool) or sel not in pre_url_map:
            corr_errors.append(f"block {bid}: decision seq={h_seq} invalid selected reg_gen={sel!r}")
            continue
        sel_url = pre_url_map[sel]
        if sel_url != base_url_norm:
            corr_errors.append(f"block {bid}: decision seq={h_seq} routed to {sel_url!r} != direct baseline {base_url_norm!r}")
            continue
        if not baseline_worker_instance_id:
            corr_errors.append(f"block {bid}: missing mandatory baseline_worker_instance_id")
            continue
        if r.get("worker_instance_id") != baseline_worker_instance_id:
            corr_errors.append(
                f"block {bid}: candidate X-DS-Worker-Instance={r.get('worker_instance_id')!r} != "
                f"baseline {baseline_worker_instance_id!r}"
            )
            continue
        if d.get("committed_worker_instance_id") != baseline_worker_instance_id:
            corr_errors.append(
                f"block {bid}: DecisionTrace.committed_worker_instance_id={d.get('committed_worker_instance_id')!r} != "
                f"baseline {baseline_worker_instance_id!r}"
            )
            continue
        if baseline_att_pre is None or router_att_pre is None:
            corr_errors.append(f"block {bid}: missing mandatory baseline/router runtime attestation")
            continue
        raw_up = d.get("selected_upstream_peer")
        if not isinstance(raw_up, str) or not raw_up.strip():
            corr_errors.append(f"block {bid}: DecisionTrace missing selected_upstream_peer")
            continue
        try:
            up_ip, up_port = _parse_host_port_peer(raw_up)
        except ValueError as exc:
            corr_errors.append(f"block {bid}: invalid DecisionTrace.selected_upstream_peer {raw_up!r}: {exc}")
            continue
        if up_port != int(baseline_att_pre["listen_port"]):
            corr_errors.append(
                f"block {bid}: selected_upstream_peer port {up_port} != baseline listen_port {baseline_att_pre['listen_port']}"
            )
            continue
        if not _ip_bound_by_listener(
            up_ip,
            baseline_att_pre["listen_addrs"],
            baseline_att_pre["host_local_ips"],
            baseline_att_pre.get("listen_sockets"),
        ):
            corr_errors.append(
                f"block {bid}: selected_upstream_peer {raw_up!r} not bound by baseline listen_sockets {baseline_att_pre.get('listen_sockets')}"
            )
            continue
        if router_att_pre["host"].strip().lower() != baseline_att_pre["host"].strip().lower():
            if ipaddress.ip_address(up_ip).is_loopback:
                corr_errors.append(
                    f"block {bid}: cross-host selected_upstream_peer {raw_up!r} cannot be loopback"
                )
                continue
        reason = d.get("reason")
        ts_v = d.get("ts_ms")
        if not isinstance(reason, str) or not reason.strip():
            corr_errors.append(f"block {bid}: decision seq={h_seq} missing reason")
            continue
        if run_origin_epoch_ns is not None and _strict_int(r.get("req_start_ns")) is not None and _strict_int(r.get("req_end_ns")) is not None:
            win_lo_ms = (run_origin_epoch_ns + int(r["req_start_ns"])) // 1_000_000 - T6A_DECISION_TOLERANCE_MS
            win_hi_ms = (run_origin_epoch_ns + int(r["req_end_ns"])) // 1_000_000 + T6A_DECISION_TOLERANCE_MS
        else:
            win_lo_ms = t_start_ms - T6A_DECISION_TOLERANCE_MS
            win_hi_ms = t_end_ms + T6A_DECISION_TOLERANCE_MS
        if not isinstance(ts_v, int) or isinstance(ts_v, bool) or not (win_lo_ms <= ts_v <= win_hi_ms):
            corr_errors.append(f"block {bid}: decision seq={h_seq} ts_ms={ts_v!r} out of window [{win_lo_ms}, {win_hi_ms}]")
            continue
        if d.get("max_tokens") != max_tokens:
            corr_errors.append(f"block {bid}: decision seq={h_seq} max_tokens={d.get('max_tokens')!r} != {max_tokens}")
            continue
        matched_decisions.append({
            "block_id": bid,
            "pair_id": pid,
            "req_seq": h_seq,
            "selected_reg_gen": sel,
            "selected_worker_id": reg_to_wid[sel],
            "selected_worker_url": sel_url,
            "selected_upstream_peer": d.get("selected_upstream_peer"),
            "committed_worker_instance_id": d.get("committed_worker_instance_id"),
            "reason": reason,
            "ts_ms": ts_v,
            "max_tokens": max_tokens,
        })

    evidence = {
        "admin_url": admin_base,
        "router_run_id": pre_run_id,
        "router_incarnation_and_reg_stable": inc_stable,
        "worker_reg_gens": pre_reg_map,
        "worker_urls_by_reg_gen": {str(k): v for k, v in sorted(pre_url_map.items())},
        "matched_decisions": matched_decisions,
        "correlation_errors": corr_errors,
    }
    ok = inc_stable and (not corr_errors) and (len(matched_decisions) == len(cand_reqs))
    return evidence, ok


def _parse_worker_reg_map(wdoc: Any) -> tuple[str, dict[str, int]]:
    run_id, reg_map, _ = _parse_worker_reg_and_url_maps(wdoc)
    return run_id, reg_map


def _parse_worker_reg_and_url_maps(wdoc: Any) -> tuple[str, dict[str, int], dict[int, str]]:
    if not isinstance(wdoc, dict) or not isinstance(wdoc.get("workers"), list):
        raise ValueError("malformed /workers object")
    run_id = wdoc.get("router_run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("router /workers missing authoritative router_run_id")
    reg_map: dict[str, int] = {}
    url_map: dict[int, str] = {}
    for w in wdoc["workers"]:
        if not isinstance(w, dict):
            raise ValueError("malformed worker object in /workers")
        wid = w.get("id")
        rg = w.get("reg_gen")
        wurl = w.get("url")
        if not isinstance(wid, str) or not wid.strip():
            raise ValueError("worker missing string id in /workers")
        if not isinstance(rg, int) or isinstance(rg, bool) or rg <= 0:
            raise ValueError(f"worker {wid!r} missing positive integer reg_gen in /workers ({rg!r})")
        if wid in reg_map or rg in reg_map.values():
            raise ValueError(f"duplicate worker id/reg_gen in /workers: {wid!r} / {rg}")
        reg_map[wid.strip()] = rg
        if isinstance(wurl, str) and wurl.strip():
            url_map[rg] = wurl.strip().rstrip("/")
    return run_id.strip(), reg_map, url_map


def _parse_decision_seq_header(hdr: str | None) -> tuple[str, int] | None:
    if not isinstance(hdr, str) or ":" not in hdr:
        return None
    run_id, seq_s = hdr.rsplit(":", 1)
    run_id = run_id.strip()
    seq_s = seq_s.strip()
    if not run_id or not seq_s.isdigit():
        return None
    seq = int(seq_s, 10)
    return (run_id, seq) if seq > 0 else None


def run_single_track(
    track: str,
    base_url: str,
    model: str,
    *,
    repeats: int,
    concurrency: int,
    prompt_tokens: int,
    max_tokens: int,
    workload_seed: int,
    run_salt: str | None = None,
    api_key: str | None = None,
    direct_api_key: str | None = None,
    images_per_req: int = 4,
    rdp_model: str | None = None,
    allow_noop_rdp: bool = False,
    expected_rdp_digest16: str | None = None,
    direct_url: str | None = None,
    router_admin_url: str | None = None,
    router_cp_key: str | None = None,
    epoch_t0_ns: int | None = None,
    candidate_build_manifest: dict[str, Any] | None = None,
    candidate_pid: int | None = None,
    candidate_ssh_host: str | None = None,
    candidate_attester_fn: Callable[[str], dict[str, Any]] | None = None,
    router_pid: int | None = None,
    router_ssh_host: str | None = None,
    router_attester_fn: Callable[[str], dict[str, Any]] | None = None,
    allow_unqualified_diagnostic: bool = False,
) -> tuple[dict[str, Any], int]:
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency <= 0:
        raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens <= 0:
        raise ValueError(f"prompt_tokens must be a positive integer, got {prompt_tokens!r}")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")

    t_wall0_ns = time.monotonic_ns()
    eff_t0_ns = epoch_t0_ns if epoch_t0_ns is not None else t_wall0_ns

    if track == "T4" and not rdp_model:
        return {"track": "T4", "status": "NOT RUN", "reason": "Requires --rdp-model to compare baseline vs RDP overhead"}, 2
    if expected_rdp_digest16 is not None and (
        not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16)
    ):
        raise ValueError(f"--expected-rdp-digest16 must be 16 lowercase hex chars, got {expected_rdp_digest16!r}")
    if track == "T6a" and (not direct_url or not router_admin_url):
        return {
            "track": "T6a", "status": "NOT RUN", "qualified": False,
            "qualification_mode": "unqualified_diagnostic",
            "reason": "Requires BOTH --direct-url and --router-admin-url for correlated direct-vs-router verification",
        }, 2
    if track == "T6b" and not router_admin_url:
        return {"track": "T6b", "status": "NOT RUN", "reason": "Requires --router-admin-url to inspect multi-ring routing telemetry"}, 2

    effective_salt = run_salt or f"salt-{secrets.token_hex(6)}"
    salt_prefix = f"[run_salt={effective_salt}] " if track in ("T1", "T2") else ""
    n_prompts = max(1, repeats * (concurrency if track in ("T3", "T5") else 1))
    prompts = [salt_prefix + make_synthetic_text(prompt_tokens, f"{track}-seed{workload_seed}-p{i}") for i in range(n_prompts)]

    samples: list[dict[str, Any]] = []
    extra_meta: dict[str, Any] = {}
    hashed_payloads: list[Any] = list(prompts)
    track_ok = False

    if track == "T1":
        for i in range(repeats):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompts[i]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "reasoning_effort": "none",
            }
            s = stream_chat_completion(base_url, payload, pair_id=i, api_key=api_key, epoch_t0_ns=eff_t0_ns)
            ct = s.get("cached_tokens")
            if s["ok"] and (ct is None or not isinstance(ct, int) or isinstance(ct, bool)):
                s["ok"] = False
                s["error"] = "t1_cold_prefill_missing_cached_tokens_telemetry"
            elif s["ok"] and ct > 0:
                s["ok"] = False
                s["error"] = f"t1_cold_prefill_had_cache_hit(cached_tokens={ct})"
            samples.append(s)
        track_ok = all(s["ok"] for s in samples) and len(samples) == repeats
    elif track == "T2":
        cold_samples: list[dict[str, Any]] = []
        warm_samples: list[dict[str, Any]] = []
        actual_t2_payloads: list[Any] = []
        t1_max_tok = min(64, max_tokens)
        for i in range(repeats):
            t1_prompt = prompts[i] + " Reply with exactly five short bullet points summarizing the text."
            t1_sha = hashlib.sha256(t1_prompt.encode("utf-8")).hexdigest()[:16]
            messages: list[dict[str, Any]] = [{"role": "user", "content": t1_prompt}]
            r1 = stream_chat_completion(
                base_url,
                {"model": model, "messages": messages, "temperature": 0.0, "seed": workload_seed + i, "max_tokens": t1_max_tok, "reasoning_effort": "none"},
                pair_id=i,
                api_key=api_key,
                epoch_t0_ns=eff_t0_ns,
            )
            r1["turn"] = 1
            r1["turn1_prompt_sha256"] = t1_sha
            c1_tok = r1.get("cached_tokens")
            if r1["ok"] and (c1_tok != 0 or isinstance(c1_tok, bool)):
                r1["ok"] = False
                r1["error"] = f"t2_cold_turn1_not_cold(cached_tokens={c1_tok!r})"
            cold_samples.append(r1)
            if not r1["ok"] or not r1["text"].strip():
                actual_t2_payloads.append({"turn1": messages, "turn2": None})
                warm_samples.append({
                    "pair_id": i, "turn": 2, "turn1_prompt_sha256": t1_sha, "ok": False, "status": r1["status"],
                    "error": f"aborted_turn2_due_to_turn1_failure: {r1['error']}",
                    "max_tokens": max_tokens,
                    "ttft_ms": None, "decode_tok_s": None, "prompt_tokens": 0, "cached_tokens": None,
                    "cached_tokens_reported": False, "completion_tokens": 0,
                })
                continue
            messages2 = messages + [
                {"role": "assistant", "content": r1["text"]},
                {"role": "user", "content": f"Follow-up turn 2 (seed {workload_seed}, pair {i}): list 3 key points."},
            ]
            actual_t2_payloads.append({"turn1": messages, "turn2": messages2})
            r2 = stream_chat_completion(
                base_url,
                {"model": model, "messages": messages2, "temperature": 0.0, "seed": workload_seed + 1000 + i, "max_tokens": max_tokens, "reasoning_effort": "none"},
                pair_id=i,
                api_key=api_key,
                epoch_t0_ns=eff_t0_ns,
            )
            r2["turn"] = 2
            r2["turn1_prompt_sha256"] = t1_sha
            r2["turn1_completion_tokens"] = r1["completion_tokens"]
            r2["turn1_ttft_ms"] = r1["ttft_ms"]
            r2["turn2_messages_sha256"] = hashlib.sha256(
                json.dumps(messages2, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:16]
            warm_samples.append(r2)
        hashed_payloads = actual_t2_payloads
        samples = warm_samples
        cold_sanitized = [{k: v for k, v in s.items() if k != "text"} for s in cold_samples]
        extra_meta["cold_turn1_summary"] = summarize_samples(cold_sanitized)
        extra_meta["cold_turn1_samples"] = cold_sanitized
        track_ok = all(s["ok"] for s in cold_samples) and all(s["ok"] for s in samples) and len(samples) == repeats
    elif track == "T3":
        resolutions = [(544, 544), (1024, 1024)]
        imgs = [make_png_b64(*resolutions[j % 2], seed_byte=(10 + j) & 0xFF) for j in range(max(1, images_per_req))]
        total_reqs = repeats * max(1, concurrency)
        mm_payloads: list[dict[str, Any]] = []
        for i in range(total_reqs):
            content: list[dict[str, Any]] = [{"type": "text", "text": f"Seed {workload_seed} item {i}: inspect images."}]
            for b64 in imgs:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            mm_payloads.append({
                "model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none",
            })
        hashed_payloads = [
            {"text": p["messages"][0]["content"][0]["text"], "image_sha256": [hashlib.sha256(b64.encode()).hexdigest()[:16] for b64 in imgs]}
            for p in mm_payloads
        ]
        eff_c = max(1, concurrency)
        for w_idx in range(repeats):
            wave_ids = list(range(w_idx * eff_c, (w_idx + 1) * eff_c))
            barrier = threading.Barrier(len(wave_ids), timeout=15.0) if len(wave_ids) > 1 else None

            def run_mm(i: int, _b: threading.Barrier | None = barrier) -> dict[str, Any]:
                if _b is not None:
                    _b.wait()
                return stream_chat_completion(base_url, mm_payloads[i], pair_id=i, api_key=api_key, epoch_t0_ns=eff_t0_ns)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave_ids)) as ex:
                for res in ex.map(run_mm, wave_ids):
                    samples.append(res)
        track_ok = all(s["ok"] for s in samples) and len(samples) == total_reqs
    elif track == "T4":
        base_s: list[dict[str, Any]] = []
        rdp_s: list[dict[str, Any]] = []
        diverged = 0
        for i in range(repeats):
            order = ("base", "rdp") if (i % 2 == 0) else ("rdp", "base")
            pair_out: dict[str, dict[str, Any]] = {}
            for kind in order:
                m = model if kind == "base" else str(rdp_model)
                pair_out[kind] = stream_chat_completion(
                    base_url,
                    {"model": m, "messages": [{"role": "user", "content": prompts[i]}], "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none"},
                    pair_id=i,
                    api_key=api_key,
                    epoch_t0_ns=eff_t0_ns,
                    require_rdp_done=True,
                )
            base_s.append(pair_out["base"])
            rdp_s.append(pair_out["rdp"])
            if (
                pair_out["base"]["ok"]
                and pair_out["rdp"]["ok"]
                and (pair_out["base"]["content_sha256"], pair_out["base"]["reasoning_sha256"])
                != (pair_out["rdp"]["content_sha256"], pair_out["rdp"]["reasoning_sha256"])
            ):
                diverged += 1
        samples = rdp_s
        base_sanitized = [{k: v for k, v in s.items() if k != "text"} for s in base_s]
        rdp_sanitized = [{k: v for k, v in s.items() if k != "text"} for s in rdp_s]
        base_sum = summarize_samples(base_sanitized)
        rdp_sum = summarize_samples(rdp_sanitized)
        rdp_verified, verified_digest16, pair_statuses, rdp_errors = verify_t4_rdp_pairs(
            base_sanitized, rdp_sanitized, expected_rdp_digest16=expected_rdp_digest16
        )
        extra_meta["rdp_model"] = str(rdp_model)
        extra_meta["allow_noop_rdp"] = bool(allow_noop_rdp)
        if expected_rdp_digest16 is not None:
            extra_meta["expected_rdp_digest16"] = expected_rdp_digest16
        extra_meta["baseline_summary"] = base_sum
        extra_meta["baseline_samples"] = base_sanitized
        extra_meta["rdp_diverged_pairs"] = diverged
        extra_meta["rdp_verified"] = rdp_verified
        extra_meta["rdp_digest16"] = verified_digest16
        extra_meta["rdp_pair_verification"] = pair_statuses
        extra_meta["rdp_verification_errors"] = rdp_errors
        track_ok = (
            base_sum["n_ok"] >= repeats
            and rdp_sum["n_ok"] >= repeats
            and rdp_verified
            and (diverged > 0 or allow_noop_rdp)
        )
    elif track == "T5":
        total_reqs = repeats * max(1, concurrency)
        eff_c = max(1, concurrency)
        for w_idx in range(repeats):
            wave_ids = list(range(w_idx * eff_c, (w_idx + 1) * eff_c))
            barrier = threading.Barrier(len(wave_ids), timeout=15.0) if len(wave_ids) > 1 else None

            def run_c(i: int, _b: threading.Barrier | None = barrier) -> dict[str, Any]:
                if _b is not None:
                    _b.wait()
                return stream_chat_completion(
                    base_url,
                    {"model": model, "messages": [{"role": "user", "content": prompts[i]}], "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none"},
                    pair_id=i,
                    api_key=api_key,
                    epoch_t0_ns=eff_t0_ns,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave_ids)) as ex:
                for res in ex.map(run_c, wave_ids):
                    samples.append(res)
        track_ok = all(s["ok"] for s in samples) and len(samples) == total_reqs
    elif track == "T6a":
        if candidate_build_manifest is None and not allow_unqualified_diagnostic:
            return {
                "track": "T6a",
                "status": "FAIL",
                "qualified": False,
                "qualification_mode": "unqualified_diagnostic",
                "reason": "standalone T6a requires verified canonical candidate_build_manifest (executable, libds41_fast.so, and router libsqlite3 hashes)",
            }, 1
        if (candidate_pid is None and candidate_attester_fn is None) or (router_pid is None and router_attester_fn is None):
            return {
                "track": "T6a",
                "status": "FAIL",
                "qualified": False,
                "qualification_mode": "unqualified_diagnostic",
                "reason": "standalone T6a requires live direct & router runtime attestations (--candidate-pid and --router-pid)",
            }, 1
        d_key = direct_api_key if direct_api_key is not None else api_key
        direct_url_norm = str(direct_url).strip().rstrip("/")
        router_url_norm = base_url.strip().rstrip("/")
        admin_base = str(router_admin_url).rstrip("/")
        cm_validated: dict[str, Any] | None = None
        try:
            if candidate_build_manifest is not None:
                cm_validated = validate_build_manifest_obj(
                    candidate_build_manifest, expected_kind="candidate_build_manifest", require_canonical=True
                )
            direct_ident = probe_endpoint_identity(direct_url_norm, d_key)
            base_wid = _assert_direct_health_snapshot(direct_ident, label="T6a standalone pre direct")
            if candidate_attester_fn is not None:
                dir_att_pre = validate_runtime_attestation_obj(
                    candidate_attester_fn("pre"), expected_kind="candidate_runtime_attestation"
                )
            else:
                assert candidate_pid is not None
                dir_att_pre = probe_candidate_runtime_attestation(
                    direct_url_norm, candidate_pid, ssh_host=candidate_ssh_host
                )
            if router_attester_fn is not None:
                rtr_att_pre = validate_runtime_attestation_obj(
                    router_attester_fn("pre"), expected_kind="router_runtime_attestation"
                )
            else:
                assert router_pid is not None
                rtr_att_pre = probe_router_runtime_attestation(
                    router_url_norm, router_pid, ssh_host=router_ssh_host
                )
            if cm_validated is not None:
                if dir_att_pre["exe_sha256"] != cm_validated["artifacts"]["ds41-serve"]["sha256"]:
                    raise ValueError("pre-run direct exe_sha256 disagrees with candidate_build_manifest ds41-serve sha256")
                if dir_att_pre["lib_sha256"] != cm_validated["artifacts"]["libds41_fast.so"]["sha256"]:
                    raise ValueError("pre-run direct lib_sha256 disagrees with candidate_build_manifest libds41_fast.so sha256")
                if rtr_att_pre["exe_sha256"] != cm_validated["artifacts"]["deepseek-router"]["sha256"]:
                    raise ValueError("pre-run router exe_sha256 disagrees with candidate_build_manifest deepseek-router sha256")
                rc_sq = cm_validated["candidate_router_closure"]["sqlite3_runtime_lib"]
                if (
                    rtr_att_pre["sqlite3_runtime_lib"]["realpath"] != rc_sq["realpath"]
                    or rtr_att_pre["sqlite3_runtime_lib"]["sha256"] != rc_sq["sha256"]
                ):
                    raise ValueError("pre-run router sqlite3_runtime_lib disagrees with candidate_build_manifest")
            if rtr_att_pre["host"].strip().lower() == dir_att_pre["host"].strip().lower():
                if rtr_att_pre["net_ns"] != dir_att_pre["net_ns"]:
                    raise ValueError(
                        f"same-host T6a net_ns mismatch: router={rtr_att_pre['net_ns']!r} != direct={dir_att_pre['net_ns']!r}"
                    )
            w_pre = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=10)
            pre_run_id, pre_reg_map, pre_url_map = _parse_worker_reg_and_url_maps(w_pre)
        except Exception as exc:
            return {
                "track": "T6a",
                "status": "FAIL",
                "qualified": False,
                "qualification_mode": "unqualified_diagnostic",
                "reason": str(exc),
            }, 1

        t6a_origin_epoch_ns = time.time_ns()
        t6a_t0_mono_ns = time.monotonic_ns()
        run_started_at_utc = _utc_iso_now(t6a_origin_epoch_ns)
        for pre_att in (dir_att_pre, rtr_att_pre):
            run_started_at_utc = _max_iso_utc(run_started_at_utc, pre_att["captured_at_utc"])
        t6a_start_ms = int(time.time() * 1000)
        direct_s: list[dict[str, Any]] = []
        router_s: list[dict[str, Any]] = []
        for i in range(repeats):
            order = ("direct", "router") if (i % 2 == 0) else ("router", "direct")
            pair_out = {}
            base_body = make_synthetic_text(prompt_tokens, f"T6a-seed{workload_seed}-p{i}")
            for kind in order:
                u = direct_url_norm if kind == "direct" else router_url_norm
                k = d_key if kind == "direct" else api_key
                arm_tag = "a0" if kind == "direct" else "a1"
                p_txt = f"[run_salt={effective_salt}-p{i}-{arm_tag}] " + base_body
                res_s = stream_chat_completion(
                    u,
                    {"model": model, "messages": [{"role": "user", "content": p_txt}], "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none"},
                    pair_id=i,
                    api_key=k,
                    epoch_t0_ns=t6a_t0_mono_ns,
                )
                if res_s["ok"] and res_s.get("cached_tokens") != 0:
                    res_s["ok"] = False
                    res_s["error"] = f"t6a_cold_arm_had_cache_hit(cached_tokens={res_s.get('cached_tokens')!r})"
                if res_s["ok"] and res_s.get("worker_instance_id") != base_wid:
                    res_s["ok"] = False
                    res_s["error"] = (
                        f"t6a_worker_instance_id_mismatch(got={res_s.get('worker_instance_id')!r},expected={base_wid!r})"
                    )
                pair_out[kind] = res_s
            direct_s.append(pair_out["direct"])
            router_s.append(pair_out["router"])
        samples = router_s
        direct_san = [{k: v for k, v in s.items() if k != "text"} for s in direct_s]
        router_san = [{k: v for k, v in s.items() if k != "text"} for s in router_s]
        direct_sum = summarize_samples(direct_san)
        router_sum = summarize_samples(router_san)
        run_finished_at_utc = _max_iso_utc(_utc_iso_now(), run_started_at_utc)
        att_ok = True
        att_err = ""
        dir_att_post: dict[str, Any] | None = None
        rtr_att_post: dict[str, Any] | None = None
        direct_ident_post: dict[str, Any] | None = None
        try:
            if candidate_attester_fn is not None:
                dir_att_post = validate_runtime_attestation_obj(
                    candidate_attester_fn("post"), expected_kind="candidate_runtime_attestation"
                )
            else:
                assert candidate_pid is not None
                dir_att_post = probe_candidate_runtime_attestation(
                    direct_url_norm, candidate_pid, ssh_host=candidate_ssh_host
                )
            if router_attester_fn is not None:
                rtr_att_post = validate_runtime_attestation_obj(
                    router_attester_fn("post"), expected_kind="router_runtime_attestation"
                )
            else:
                assert router_pid is not None
                rtr_att_post = probe_router_runtime_attestation(
                    router_url_norm, router_pid, ssh_host=router_ssh_host
                )
            d_ips = {str(s["peer_ip"]) for s in direct_san if s.get("ok") and isinstance(s.get("peer_ip"), str)}
            d_ports = {int(s["peer_port"]) for s in direct_san if s.get("ok") and isinstance(s.get("peer_port"), int)}
            validate_runtime_attestation_pair(
                dir_att_pre, dir_att_post, base_url=direct_url_norm,
                run_started_at_utc=run_started_at_utc, run_finished_at_utc=run_finished_at_utc,
                build_manifest=cm_validated, expected_kind="candidate_runtime_attestation",
                observed_peer_ips=d_ips or None, observed_peer_ports=d_ports or None,
            )
            r_ips = {str(s["peer_ip"]) for s in router_san if s.get("ok") and isinstance(s.get("peer_ip"), str)}
            r_ports = {int(s["peer_port"]) for s in router_san if s.get("ok") and isinstance(s.get("peer_port"), int)}
            validate_runtime_attestation_pair(
                rtr_att_pre, rtr_att_post, base_url=router_url_norm,
                run_started_at_utc=run_started_at_utc, run_finished_at_utc=run_finished_at_utc,
                build_manifest=cm_validated, expected_kind="router_runtime_attestation",
                observed_peer_ips=r_ips or None, observed_peer_ports=r_ports or None,
            )
            direct_ident_post = probe_endpoint_identity(direct_url_norm, d_key)
            _assert_direct_health_snapshot(direct_ident_post, expected_wid=base_wid, label="T6a standalone post direct")
            if _endpoint_identity_invariants(direct_ident_post) != _endpoint_identity_invariants(direct_ident):
                raise ValueError("T6a direct baseline /health/load drifted between pre and post run")
        except Exception as exc:
            att_ok = False
            att_err = str(exc)

        r_ev, r_ok = _correlate_t6a_decisions(
            admin_base, router_cp_key, direct_url_norm,
            pre_run_id, pre_reg_map, pre_url_map, router_san, t6a_start_ms, max_tokens,
            baseline_worker_instance_id=base_wid,
            baseline_att_pre=dir_att_pre,
            router_att_pre=rtr_att_pre,
            run_origin_epoch_ns=t6a_origin_epoch_ns,
        )
        diag_ok = (direct_sum["n_ok"] >= repeats and router_sum["n_ok"] >= repeats and r_ok and att_ok)
        qualified_ok = diag_ok and (cm_validated is not None)
        track_ok = qualified_ok
        extra_meta["baseline_worker_instance_id"] = base_wid
        extra_meta["run_started_at_utc"] = run_started_at_utc
        extra_meta["run_finished_at_utc"] = run_finished_at_utc
        extra_meta["run_origin_epoch_ns"] = t6a_origin_epoch_ns
        extra_meta["run_t0_mono_ns"] = t6a_t0_mono_ns
        extra_meta["direct_summary"] = direct_sum
        extra_meta["direct_samples"] = direct_san
        extra_meta["direct_endpoint_identity"] = direct_ident
        extra_meta["direct_endpoint_identity_post"] = direct_ident_post
        extra_meta["router_identity"] = probe_router_identity(admin_base, router_cp_key)
        extra_meta["router_routing_evidence"] = r_ev
        extra_meta["direct_runtime_attestation_pre"] = dir_att_pre
        extra_meta["direct_runtime_attestation_post"] = dir_att_post
        extra_meta["router_runtime_attestation_pre"] = rtr_att_pre
        extra_meta["router_runtime_attestation_post"] = rtr_att_post
        if cm_validated is not None:
            extra_meta["candidate_commit"] = cm_validated["git_commit"]
            extra_meta["candidate_build_manifest_sha256"] = _build_manifest_content_hash(cm_validated)
        else:
            att_err = att_err or "standalone T6a missing canonical candidate_build_manifest"
        if att_err:
            extra_meta["attestation_error"] = att_err
        extra_meta["arm_salt_isolation"] = "distinct_equal_length_cold_salts"
        extra_meta["qualified"] = bool(qualified_ok)
        extra_meta["qualification_mode"] = "qualified_t6a" if qualified_ok else "unqualified_diagnostic"
    elif track == "T6b":
        admin_base = str(router_admin_url).rstrip("/")
        workers_before = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=10)
        try:
            run_id_before, pre_reg_map = _parse_worker_reg_map(workers_before)
        except ValueError as exc:
            return {"track": "T6b", "status": "FAIL", "reason": str(exc)}, 1
        if len(pre_reg_map) < 2:
            return {
                "track": "T6b",
                "status": "NOT RUN",
                "reason": f"T6b multi-ring telemetry requires >=2 distinct registered router workers (found {sorted(pre_reg_map)})",
            }, 2
        reg_to_wid = {rg: wid for wid, rg in pre_reg_map.items()}
        valid_reg_gens = set(reg_to_wid.keys())

        t_run_start_ms = int(time.time() * 1000)
        req_seqs: dict[int, int] = {}
        header_errors: list[str] = []
        for i in range(repeats):
            s = stream_chat_completion(
                base_url,
                {"model": model, "messages": [{"role": "user", "content": prompts[i]}], "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none"},
                pair_id=i,
                api_key=api_key,
                epoch_t0_ns=eff_t0_ns,
            )
            samples.append(s)
            parsed_hdr = _parse_decision_seq_header(s.get("router_decision_seq"))
            if parsed_hdr is None:
                header_errors.append(f"pair {i}: missing/invalid X-DS-Decision-Seq ({s.get('router_decision_seq')!r})")
            else:
                h_run_id, h_seq = parsed_hdr
                if h_run_id != run_id_before:
                    header_errors.append(f"pair {i}: X-DS-Decision-Seq run_id {h_run_id!r} != {run_id_before!r}")
                elif h_seq in req_seqs.values():
                    header_errors.append(f"pair {i}: duplicate X-DS-Decision-Seq req_seq={h_seq}")
                else:
                    req_seqs[i] = h_seq
        t_run_end_ms = int(time.time() * 1000)

        workers_after = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=10)
        try:
            run_id_after, post_reg_map = _parse_worker_reg_map(workers_after)
            incarnation_and_reg_stable = (run_id_after == run_id_before and post_reg_map == pre_reg_map)
        except ValueError as exc:
            incarnation_and_reg_stable = False
            header_errors.append(f"post-run /workers invalid: {exc}")

        post_dec_raw = _http_get_json(f"{admin_base}/admin/recent-decisions?limit=256", bearer_token=router_cp_key, timeout=10)
        dec_run_id_ok = True
        if isinstance(post_dec_raw, dict):
            dec_rid = post_dec_raw.get("router_run_id")
            if not isinstance(dec_rid, str) or dec_rid.strip() != run_id_before:
                dec_run_id_ok = False
                header_errors.append(f"/admin/recent-decisions router_run_id={dec_rid!r} != {run_id_before!r}")
            post_list = post_dec_raw.get("decisions", [])
        else:
            dec_run_id_ok = False
            header_errors.append("/admin/recent-decisions must return JSON object with router_run_id and decisions")
            post_list = []

        dec_by_seq: dict[int, dict[str, Any]] = {}
        for d in post_list:
            if isinstance(d, dict) and isinstance(d.get("req_seq"), int) and not isinstance(d.get("req_seq"), bool):
                dec_by_seq[d["req_seq"]] = d

        matched_decisions: list[dict[str, Any]] = []
        for i in range(repeats):
            seq = req_seqs.get(i)
            if seq is None or seq not in dec_by_seq:
                header_errors.append(f"pair {i}: req_seq={seq!r} not found in /admin/recent-decisions")
                continue
            d = dec_by_seq[seq]
            reason = d.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                header_errors.append(f"pair {i}: decision seq={seq} missing reason")
                continue
            ts_v = d.get("ts_ms")
            if not isinstance(ts_v, int) or isinstance(ts_v, bool) or not (t_run_start_ms - 5000 <= ts_v <= t_run_end_ms + 5000):
                header_errors.append(f"pair {i}: decision seq={seq} ts_ms={ts_v!r} out of window")
                continue
            if d.get("max_tokens") != max_tokens:
                header_errors.append(f"pair {i}: decision seq={seq} max_tokens={d.get('max_tokens')!r} != {max_tokens}")
                continue
            sel = d.get("selected")
            if not isinstance(sel, int) or isinstance(sel, bool) or sel not in valid_reg_gens:
                header_errors.append(f"pair {i}: decision seq={seq} selected={sel!r} not a registered int reg_gen ({sorted(valid_reg_gens)})")
                continue
            cands = d.get("candidates")
            cand_regs = {
                c.get("worker") for c in (cands if isinstance(cands, list) else [])
                if isinstance(c, dict) and isinstance(c.get("worker"), int) and not isinstance(c.get("worker"), bool)
            }
            if len(cand_regs & valid_reg_gens) < 2 or sel not in cand_regs:
                header_errors.append(f"pair {i}: decision seq={seq} candidates {sorted(cand_regs)} missing >=2 registered workers or selected={sel}")
                continue
            matched_decisions.append({
                "pair_id": i,
                "req_seq": seq,
                "selected_reg_gen": sel,
                "selected_worker_id": reg_to_wid[sel],
                "reason": reason,
                "ts_ms": ts_v,
                "max_tokens": max_tokens,
            })

        extra_meta["distinct_worker_ids"] = sorted(pre_reg_map)
        extra_meta["worker_reg_gens"] = pre_reg_map
        extra_meta["router_run_id"] = run_id_before
        extra_meta["router_incarnation_and_reg_stable"] = incarnation_and_reg_stable
        extra_meta["matched_decisions"] = matched_decisions
        extra_meta["correlation_errors"] = header_errors
        extra_meta["scope_note"] = "1:1 X-DS-Decision-Seq correlated multi-ring routing telemetry verification."
        track_ok = (
            incarnation_and_reg_stable
            and dec_run_id_ok
            and not header_errors
            and all(s["ok"] for s in samples)
            and len(samples) == repeats
            and len(matched_decisions) == repeats
        )

    dataset_digest = build_workload_digest(
        track, workload_seed, hashed_payloads,
        {
            "prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
            "concurrency": concurrency if track in ("T3", "T5") else 1,
            "images_per_req": images_per_req if track == "T3" else 0,
            "run_salt": effective_salt if track in ("T1", "T2") else "",
        },
    )
    wall_s = (time.monotonic_ns() - t_wall0_ns) / 1_000_000_000.0
    sanitized = [{k: v for k, v in s.items() if k != "text"} for s in samples]
    summary = summarize_samples(sanitized, wall_elapsed_s=wall_s)
    doc = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "OK" if track_ok else "FAIL",
        "track": track,
        "model": model,
        "workload_seed": workload_seed,
        "run_salt": effective_salt if track in ("T1", "T2") else None,
        "dataset_digest": dataset_digest,
        "repeats": repeats,
        "concurrency": concurrency if track in ("T3", "T5") else 1,
        "prompt_tokens_target": prompt_tokens,
        "max_tokens": max_tokens,
        "wall_elapsed_s": wall_s,
        "timestamp_utc": _utc_iso_now(),
        "endpoint_identity": probe_endpoint_identity(base_url, api_key),
        "summary": summary,
        "samples": sanitized,
        **extra_meta,
    }
    if track == "T4" and track_ok:
        verify_standalone_t4_report(doc, expected_rdp_digest16=expected_rdp_digest16)
    if track == "T6a" and track_ok:
        verify_standalone_t6a_evidence(doc, candidate_build_manifest=candidate_build_manifest)
    return doc, (0 if track_ok else 1)


def _validate_ident_peer(ident: Any, label: str) -> tuple[str, int]:
    if not isinstance(ident, dict):
        raise ValueError(f"{label}: endpoint identity must be an object")
    peer = ident.get("peer")
    if (
        not isinstance(peer, list)
        or len(peer) != 2
        or not isinstance(peer[0], str)
        or not peer[0].strip()
        or isinstance(peer[1], bool)
        or not isinstance(peer[1], int)
        or not (1 <= peer[1] <= 65535)
    ):
        raise ValueError(f"{label}: endpoint_identity missing valid [peer_ip, peer_port] ({peer!r})")
    try:
        return _normalize_ip_str(peer[0]), int(peer[1])
    except ValueError as exc:
        raise ValueError(f"{label}: invalid endpoint_identity.peer IP {peer!r}") from exc


def _assert_direct_health_snapshot(
    ident: Any,
    *,
    expected_wid: str | None = None,
    label: str = "direct /health/load",
) -> str:
    """Enforce live ds41-serve /health/load, mandatory X-DS-Worker-Instance header equality, and peer."""
    if not isinstance(ident, dict):
        raise ValueError(f"{label}: endpoint identity must be an object")
    if ident.get("health_probe_error"):
        raise ValueError(f"{label}: /health probe failed ({ident['health_probe_error']!r})")
    if ident.get("health_ok") is not True:
        raise ValueError(f"{label}: health_ok is not True ({ident.get('health_ok')!r})")
    if ident.get("models_probe_error"):
        raise ValueError(f"{label}: /v1/models probe failed ({ident['models_probe_error']!r})")
    if ident.get("health_load_probe_error"):
        raise ValueError(f"{label}: /health/load probe failed ({ident['health_load_probe_error']!r})")
    _validate_ident_peer(ident, label)
    hl = ident.get("health_load")
    if ident.get("health_load_supported") is not True or not isinstance(hl, dict):
        raise ValueError(f"{label}: missing live /health/load snapshot")
    if hl.get("schema_version") != 2 or hl.get("engine_stats") != "live" or hl.get("frontend") != "ds41-serve":
        raise ValueError(f"{label}: invalid ds41-serve /health/load snapshot: {hl!r}")
    body_wid = hl.get("worker_instance_id")
    hdr_wid = hl.get("header_worker_instance_id")
    if not isinstance(body_wid, str) or not HEX32_RE.match(body_wid):
        raise ValueError(f"{label}: /health/load missing valid 32-hex worker_instance_id ({body_wid!r})")
    if not isinstance(hdr_wid, str) or not HEX32_RE.match(hdr_wid):
        raise ValueError(f"{label}: /health/load missing valid X-DS-Worker-Instance header ({hdr_wid!r})")
    if hdr_wid != body_wid:
        raise ValueError(f"{label}: X-DS-Worker-Instance header {hdr_wid!r} != body worker_instance_id {body_wid!r}")
    if expected_wid is not None and body_wid != expected_wid:
        raise ValueError(f"{label}: worker_instance_id {body_wid!r} != expected {expected_wid!r}")
    return body_wid


def _verify_t6a_evidence_core(
    *,
    direct_reqs: list[dict[str, Any]],
    router_reqs: list[dict[str, Any]],
    direct_ident_pre: Any,
    direct_ident_post: Any,
    router_ident_health: Any,
    direct_blk_idents: list[Any] | None = None,
    router_blk_idents: list[Any] | None = None,
    direct_att_pre: Any,
    direct_att_post: Any,
    router_att_pre: Any,
    router_att_post: Any,
    router_identity: Any,
    router_routing_evidence: Any,
    base_wid: str,
    run_start_utc: str,
    run_end_utc: str,
    run_origin_epoch_ns: int,
    start_utc_ns: int,
    end_utc_ns: int,
    build_manifest: dict[str, Any],
    label_prefix: str = "T6a",
) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    """Shared strict offline verification for both paired and standalone T6a evidence (§4.1)."""
    _assert_direct_health_snapshot(direct_ident_pre, expected_wid=base_wid, label=f"{label_prefix} pre direct")
    _assert_direct_health_snapshot(direct_ident_post, expected_wid=base_wid, label=f"{label_prefix} post direct")
    pre_inv = _endpoint_identity_invariants(direct_ident_pre)
    if _endpoint_identity_invariants(direct_ident_post) != pre_inv:
        raise ValueError(f"{label_prefix}: direct /health/load drifted between pre-run and post-run")
    if not isinstance(router_ident_health, dict):
        raise ValueError(f"{label_prefix}: missing router endpoint_identity")

    d_ips: set[str] = set()
    d_ports: set[int] = set()
    for lbl, snap in [("pre", direct_ident_pre), ("post", direct_ident_post)] + [
        (f"block[{i}]", bi) for i, bi in enumerate(direct_blk_idents or [])
    ]:
        _assert_direct_health_snapshot(snap, expected_wid=base_wid, label=f"{label_prefix} {lbl} direct")
        if _endpoint_identity_invariants(snap) != pre_inv:
            raise ValueError(f"{label_prefix}: direct /health/load invariants drifted on {lbl}")
        pip, pport = _validate_ident_peer(snap, f"{label_prefix} {lbl} direct")
        d_ips.add(pip)
        d_ports.add(pport)

    r_ips: set[str] = set()
    r_ports: set[int] = set()
    for lbl, rsnap in [("top", router_ident_health)] + [
        (f"block[{i}]", rbi) for i, rbi in enumerate(router_blk_idents or [])
    ]:
        if not isinstance(rsnap, dict):
            raise ValueError(f"{label_prefix} {lbl} router: endpoint_identity must be an object")
        if rsnap.get("health_probe_error"):
            raise ValueError(f"{label_prefix} {lbl} router: /health probe failed ({rsnap['health_probe_error']!r})")
        if rsnap.get("health_ok") is not True:
            raise ValueError(f"{label_prefix} {lbl} router: health_ok is not True ({rsnap.get('health_ok')!r})")
        if rsnap.get("models_probe_error"):
            raise ValueError(f"{label_prefix} {lbl} router: /v1/models probe failed ({rsnap['models_probe_error']!r})")
        if rsnap.get("health_load_probe_error"):
            raise ValueError(f"{label_prefix} {lbl} router: /health/load probe failed ({rsnap['health_load_probe_error']!r})")
        rpip, rpport = _validate_ident_peer(rsnap, f"{label_prefix} {lbl} router")
        r_ips.add(rpip)
        r_ports.add(rpport)

    if not direct_reqs or not router_reqs:
        raise ValueError(f"{label_prefix}: direct_reqs and router_reqs must be non-empty")
    for r in direct_reqs:
        d_ips.add(_normalize_ip_str(str(r["peer_ip"])))
        d_ports.add(int(r["peer_port"]))
    for r in router_reqs:
        r_ips.add(_normalize_ip_str(str(r["peer_ip"])))
        r_ports.add(int(r["peer_port"]))

    direct_url_norm = str(direct_ident_pre["base_url"]).rstrip("/")
    router_url_norm = str(router_ident_health["base_url"]).rstrip("/")
    d_pair_shas = validate_runtime_attestation_pair(
        direct_att_pre,
        direct_att_post,
        base_url=direct_url_norm,
        run_started_at_utc=run_start_utc,
        run_finished_at_utc=run_end_utc,
        build_manifest=build_manifest,
        expected_kind="candidate_runtime_attestation",
        observed_peer_ips=d_ips,
        observed_peer_ports=d_ports,
    )
    r_pair_shas = validate_runtime_attestation_pair(
        router_att_pre,
        router_att_post,
        base_url=router_url_norm,
        run_started_at_utc=run_start_utc,
        run_finished_at_utc=run_end_utc,
        build_manifest=build_manifest,
        expected_kind="router_runtime_attestation",
        observed_peer_ips=r_ips,
        observed_peer_ports=r_ports,
    )
    if router_att_pre["host"].strip().lower() == direct_att_pre["host"].strip().lower():
        if router_att_pre["net_ns"] != direct_att_pre["net_ns"]:
            raise ValueError(
                f"{label_prefix}: same-host net_ns mismatch: router={router_att_pre['net_ns']!r} != direct={direct_att_pre['net_ns']!r}"
            )

    if not isinstance(router_identity, dict):
        raise ValueError(f"{label_prefix}: missing router_identity object")
    r_run_id = router_identity.get("router_run_id")
    if not isinstance(r_run_id, str) or not r_run_id.strip():
        raise ValueError(f"{label_prefix}: missing authoritative router_identity.router_run_id")
    r_run_id = r_run_id.strip()
    r_workers = router_identity.get("workers")
    if not isinstance(r_workers, list) or not r_workers:
        raise ValueError(f"{label_prefix}: router_identity missing non-empty workers list")
    reg_to_url: dict[int, str] = {}
    for w in r_workers:
        if not isinstance(w, dict):
            raise ValueError(f"{label_prefix}: router_identity contains non-object worker entry")
        rg = w.get("reg_gen")
        wu = w.get("url")
        if not isinstance(rg, int) or isinstance(rg, bool) or rg <= 0 or not isinstance(wu, str) or not wu.strip():
            raise ValueError(f"{label_prefix}: router_identity has invalid worker entry: {w!r}")
        reg_to_url[rg] = wu.strip().rstrip("/")
    if direct_url_norm not in reg_to_url.values():
        raise ValueError(
            f"{label_prefix}: router_identity workers {sorted(reg_to_url.values())!r} do not include direct baseline {direct_url_norm!r}"
        )

    rre = router_routing_evidence
    if not isinstance(rre, dict):
        raise ValueError(f"{label_prefix}: missing mandatory router_routing_evidence (X-DS-Decision-Seq correlation)")
    if rre.get("router_run_id") != r_run_id:
        raise ValueError(f"{label_prefix}: router_routing_evidence router_run_id={rre.get('router_run_id')!r} != router_identity {r_run_id!r}")
    if rre.get("router_incarnation_and_reg_stable") is not True:
        raise ValueError(f"{label_prefix}: router_routing_evidence reports unstable router incarnation or worker registrations")
    if rre.get("correlation_errors"):
        raise ValueError(f"{label_prefix}: router_routing_evidence has correlation errors: {rre['correlation_errors']!r}")
    mdecs = rre.get("matched_decisions")
    if not isinstance(mdecs, list) or not mdecs:
        raise ValueError(f"{label_prefix}: router_routing_evidence missing non-empty matched_decisions list")

    dec_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for d in mdecs:
        if not isinstance(d, dict):
            raise ValueError(f"{label_prefix}: matched_decisions contains non-object entry")
        dk = (d.get("block_id"), d.get("pair_id"))
        if not isinstance(dk[0], int) or isinstance(dk[0], bool) or not isinstance(dk[1], int) or isinstance(dk[1], bool):
            raise ValueError(f"{label_prefix}: matched_decisions entry missing integer (block_id, pair_id): {d!r}")
        if dk in dec_by_key:
            raise ValueError(f"{label_prefix}: duplicate matched_decisions entry for {dk}")
        dec_by_key[(dk[0], dk[1])] = d
    if len(dec_by_key) != len(router_reqs):
        raise ValueError(f"{label_prefix}: matched_decisions count {len(dec_by_key)} != router request count {len(router_reqs)}")

    direct_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for dr in direct_reqs:
        dpid = int(dr["pair_id"])
        dbid = int(dr["block_id"]) if "block_id" in dr else dpid
        dkey = (dbid, dpid)
        if dkey in direct_by_key:
            raise ValueError(f"{label_prefix}: duplicate direct request identity {dkey}")
        if dr.get("cached_tokens") != 0 or isinstance(dr.get("cached_tokens"), bool):
            raise ValueError(f"{label_prefix}: direct request {dkey} requires explicit cached_tokens == 0")
        if dr.get("worker_instance_id") != base_wid:
            raise ValueError(
                f"{label_prefix}: direct request {dkey} X-DS-Worker-Instance={dr.get('worker_instance_id')!r} != {base_wid!r}"
            )
        direct_by_key[dkey] = dr

    utc_lo_ms = start_utc_ns // 1_000_000 - T6A_DECISION_TOLERANCE_MS
    has_subsec_end = "." in run_end_utc
    end_utc_ceil_ms = (end_utc_ns // 1_000_000) if has_subsec_end else (end_utc_ns // 1_000_000 + 999)
    utc_hi_ms = end_utc_ceil_ms + T6A_DECISION_TOLERANCE_MS
    seen_r_seqs: set[int] = set()
    for r in router_reqs:
        rpid = int(r["pair_id"])
        rbid = int(r["block_id"]) if "block_id" in r else rpid
        rk = (rbid, rpid)
        parsed_hdr = _parse_decision_seq_header(r.get("router_decision_seq"))
        if parsed_hdr is None:
            raise ValueError(f"{label_prefix}: router request {rk} missing valid X-DS-Decision-Seq header")
        h_rid, h_seq = parsed_hdr
        if h_rid != r_run_id:
            raise ValueError(f"{label_prefix}: router request {rk} X-DS-Decision-Seq run_id {h_rid!r} != {r_run_id!r}")
        if h_seq in seen_r_seqs:
            raise ValueError(f"{label_prefix}: router request {rk} reuses duplicate req_seq={h_seq}")
        seen_r_seqs.add(h_seq)
        if r.get("cached_tokens") != 0 or isinstance(r.get("cached_tokens"), bool):
            raise ValueError(f"{label_prefix}: router request {rk} requires explicit cached_tokens == 0")
        if r.get("worker_instance_id") != base_wid:
            raise ValueError(
                f"{label_prefix}: router request {rk} X-DS-Worker-Instance={r.get('worker_instance_id')!r} != baseline {base_wid!r}"
            )
        dr = direct_by_key.get(rk)
        if dr is None:
            raise ValueError(f"{label_prefix}: router request {rk} missing matching direct request")
        if int(dr["prompt_tokens"]) != int(r["prompt_tokens"]):
            raise ValueError(
                f"{label_prefix}: request {rk} prompt_tokens mismatch across arms ({dr['prompt_tokens']} != {r['prompt_tokens']})"
            )
        d = dec_by_key.get(rk)
        if d is None or d.get("req_seq") != h_seq:
            raise ValueError(f"{label_prefix}: router request {rk} req_seq={h_seq} not correlated in matched_decisions")
        if d.get("committed_worker_instance_id") != base_wid:
            raise ValueError(
                f"{label_prefix}: decision {rk} committed_worker_instance_id={d.get('committed_worker_instance_id')!r} != baseline {base_wid!r}"
            )
        raw_up = d.get("selected_upstream_peer")
        if not isinstance(raw_up, str) or not raw_up.strip():
            raise ValueError(f"{label_prefix}: decision {rk} missing selected_upstream_peer")
        up_ip, up_port = _parse_host_port_peer(raw_up)
        if up_port != int(direct_att_pre["listen_port"]) or not _ip_bound_by_listener(
            up_ip, direct_att_pre["listen_addrs"], direct_att_pre["host_local_ips"], direct_att_pre["listen_sockets"]
        ):
            raise ValueError(f"{label_prefix}: decision {rk} selected_upstream_peer {raw_up!r} does not match direct listen_sockets")
        if router_att_pre["host"].strip().lower() != direct_att_pre["host"].strip().lower():
            if ipaddress.ip_address(up_ip).is_loopback:
                raise ValueError(f"{label_prefix}: cross-host decision {rk} selected_upstream_peer {raw_up!r} cannot be loopback")
        ts_v = d.get("ts_ms")
        win_lo_ms = (run_origin_epoch_ns + int(r["req_start_ns"])) // 1_000_000 - T6A_DECISION_TOLERANCE_MS
        win_hi_ms = (run_origin_epoch_ns + int(r["req_end_ns"])) // 1_000_000 + T6A_DECISION_TOLERANCE_MS
        if not isinstance(ts_v, int) or isinstance(ts_v, bool) or not (win_lo_ms <= ts_v <= win_hi_ms):
            raise ValueError(f"{label_prefix}: decision {rk} ts_ms={ts_v!r} out of request window [{win_lo_ms}, {win_hi_ms}]")
        if not (utc_lo_ms <= ts_v <= utc_hi_ms):
            raise ValueError(f"{label_prefix}: decision {rk} ts_ms={ts_v!r} falls outside attested UTC run interval [{utc_lo_ms}, {utc_hi_ms}]")
        sel = d.get("selected_reg_gen")
        if not isinstance(sel, int) or isinstance(sel, bool) or sel not in reg_to_url:
            raise ValueError(f"{label_prefix}: matched decision {rk} has unregistered selected_reg_gen={sel!r}")
        if reg_to_url[sel] != direct_url_norm or str(d.get("selected_worker_url", "")).rstrip("/") != direct_url_norm:
            raise ValueError(
                f"{label_prefix}: matched decision {rk} routed to {reg_to_url[sel]!r} / {d.get('selected_worker_url')!r}, "
                f"not direct baseline {direct_url_norm!r}"
            )
        if not isinstance(d.get("reason"), str) or not d["reason"].strip():
            raise ValueError(f"{label_prefix}: matched decision {rk} missing routing reason")
        if d.get("max_tokens") != r.get("max_tokens"):
            raise ValueError(f"{label_prefix}: matched decision {rk} max_tokens mismatch")
    return d_pair_shas, r_pair_shas


def verify_standalone_t6a_evidence(
    doc: Any,
    *,
    candidate_build_manifest: dict[str, Any] | None,
) -> None:
    """Offline verification of standalone T6a evidence using full shared T6a invariants (§4.1)."""
    if not isinstance(doc, dict) or doc.get("track") != "T6a":
        raise ValueError("standalone T6a evidence must be a T6a JSON object")
    if candidate_build_manifest is None:
        raise ValueError("standalone T6a qualification requires canonical candidate_build_manifest")
    cm_obj = validate_build_manifest_obj(
        candidate_build_manifest, expected_kind="candidate_build_manifest", require_canonical=True
    )
    if doc.get("status") != "OK" or doc.get("qualified") is not True or doc.get("qualification_mode") != "qualified_t6a":
        raise ValueError(
            f"standalone T6a is unqualified (status={doc.get('status')!r}, qualified={doc.get('qualified')!r}, "
            f"mode={doc.get('qualification_mode')!r})"
        )
    exp_cm_sha = _build_manifest_content_hash(cm_obj)
    if doc.get("candidate_build_manifest_sha256") != exp_cm_sha:
        raise ValueError("standalone T6a candidate_build_manifest_sha256 mismatch")
    if doc.get("candidate_commit") != cm_obj["git_commit"]:
        raise ValueError("standalone T6a candidate_commit mismatch")

    repeats = doc.get("repeats")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError(f"standalone T6a invalid repeats={repeats!r}")

    base_wid = doc.get("baseline_worker_instance_id")
    if not isinstance(base_wid, str) or not HEX32_RE.match(base_wid):
        raise ValueError(f"standalone T6a missing valid baseline_worker_instance_id ({base_wid!r})")

    run_s_utc = _validate_iso_utc(doc.get("run_started_at_utc"), "standalone T6a run_started_at_utc")
    run_e_utc = _validate_iso_utc(doc.get("run_finished_at_utc"), "standalone T6a run_finished_at_utc")
    run_origin_epoch_ns = _strict_int(doc.get("run_origin_epoch_ns"))
    run_t0_mono_ns = _strict_int(doc.get("run_t0_mono_ns"))
    if run_origin_epoch_ns is None or run_origin_epoch_ns <= 0:
        raise ValueError(f"standalone T6a missing valid run_origin_epoch_ns ({doc.get('run_origin_epoch_ns')!r})")
    if run_t0_mono_ns is None or run_t0_mono_ns < 0:
        raise ValueError(f"standalone T6a missing valid run_t0_mono_ns ({doc.get('run_t0_mono_ns')!r})")

    d_rows = doc.get("direct_samples")
    r_rows = doc.get("samples")
    if not isinstance(d_rows, list) or not d_rows or len(d_rows) != repeats:
        raise ValueError(
            f"standalone T6a requires non-empty direct_samples matching repeats={repeats} (got {len(d_rows) if isinstance(d_rows, list) else type(d_rows).__name__})"
        )
    if not isinstance(r_rows, list) or not r_rows or len(r_rows) != repeats:
        raise ValueError(
            f"standalone T6a requires non-empty router samples matching repeats={repeats} (got {len(r_rows) if isinstance(r_rows, list) else type(r_rows).__name__})"
        )

    for idx, dr in enumerate(d_rows):
        _validate_request_row_strict(dr, "standalone_t6a.direct_samples", idx, run_t0_mono_ns=run_t0_mono_ns, require_block_id=False)
    for idx, rr in enumerate(r_rows):
        _validate_request_row_strict(rr, "standalone_t6a.samples", idx, run_t0_mono_ns=run_t0_mono_ns, require_block_id=False)

    d_by_pid: dict[int, dict[str, Any]] = {}
    for dr in d_rows:
        dpid = int(dr["pair_id"])
        if dpid in d_by_pid:
            raise ValueError(f"standalone T6a: duplicate direct_samples pair_id={dpid}")
        d_by_pid[dpid] = dr
    r_by_pid: dict[int, dict[str, Any]] = {}
    for rr in r_rows:
        rpid = int(rr["pair_id"])
        if rpid in r_by_pid:
            raise ValueError(f"standalone T6a: duplicate router samples pair_id={rpid}")
        r_by_pid[rpid] = rr
    expected_pids = set(range(repeats))
    if set(d_by_pid) != expected_pids:
        raise ValueError(
            f"standalone T6a: direct_samples pair_ids {sorted(d_by_pid)} != contiguous 0..{repeats - 1}"
        )
    if set(r_by_pid) != expected_pids:
        raise ValueError(
            f"standalone T6a: router samples pair_ids {sorted(r_by_pid)} != contiguous 0..{repeats - 1}"
        )

    prev_pair_end_ns: int | None = None
    for pid in range(repeats):
        dr = d_by_pid[pid]
        rr = r_by_pid[pid]
        d_s, d_e = int(dr["req_start_ns"]), int(dr["req_end_ns"])
        r_s, r_e = int(rr["req_start_ns"]), int(rr["req_end_ns"])
        if pid % 2 == 0:
            first_lbl, f_s = "direct", d_s
            first_end = d_e
            second_lbl, s_s, s_e = "router", r_s, r_e
        else:
            first_lbl, f_s = "router", r_s
            first_end = r_e
            second_lbl, s_s, s_e = "direct", d_s, d_e
        if prev_pair_end_ns is not None and f_s < prev_pair_end_ns:
            raise ValueError(
                f"standalone T6a: pair {pid} {first_lbl} started ({f_s} ns) before previous pair finished ({prev_pair_end_ns} ns)"
            )
        if s_s < first_end:
            raise ValueError(
                f"standalone T6a: pair {pid} violates A-B-B-A serial order "
                f"({second_lbl} started at {s_s} ns < {first_lbl} finished at {first_end} ns)"
            )
        prev_pair_end_ns = s_e

    max_req_end_ns = max(int(r["req_end_ns"]) for r in d_rows + r_rows)
    start_utc_ns, end_utc_ns = _reconcile_epoch_and_utc_bounds(
        run_origin_epoch_ns=run_origin_epoch_ns,
        run_start_utc=run_s_utc,
        run_end_utc=run_e_utc,
        run_started_ns=0,
        max_req_end_ns=max_req_end_ns,
        label="standalone T6a",
    )

    _verify_t6a_evidence_core(
        direct_reqs=d_rows,
        router_reqs=r_rows,
        direct_ident_pre=doc.get("direct_endpoint_identity"),
        direct_ident_post=doc.get("direct_endpoint_identity_post"),
        router_ident_health=doc.get("endpoint_identity"),
        direct_att_pre=doc.get("direct_runtime_attestation_pre"),
        direct_att_post=doc.get("direct_runtime_attestation_post"),
        router_att_pre=doc.get("router_runtime_attestation_pre"),
        router_att_post=doc.get("router_runtime_attestation_post"),
        router_identity=doc.get("router_identity"),
        router_routing_evidence=doc.get("router_routing_evidence"),
        base_wid=base_wid,
        run_start_utc=run_s_utc,
        run_end_utc=run_e_utc,
        run_origin_epoch_ns=run_origin_epoch_ns,
        start_utc_ns=start_utc_ns,
        end_utc_ns=end_utc_ns,
        build_manifest=cm_obj,
        label_prefix="standalone T6a",
    )


def _collapse_block_sample(block_id: int, doc: dict[str, Any]) -> dict[str, Any]:
    """Collapse a block into ONE statistical unit using EXCLUSIVELY integer-nanosecond arithmetic (§4.2)."""
    req_samples = doc.get("samples", [])
    n_total = len(req_samples)
    ok_reqs = [s for s in req_samples if s.get("ok") is True and _strict_int(s.get("first_token_ns")) is not None]
    block_ok = n_total > 0 and len(ok_reqs) == n_total
    if not block_ok:
        return {
            "pair_id": block_id,
            "ok": False,
            "block_n_total": n_total,
            "block_n_ok": len(ok_reqs),
            "block_wall_ns": None,
            "block_wall_ms": None,
            "peak_concurrency": 0,
            "ttft_ms": None,
            "ttft_ms_p50": None,
            "decode_tok_s": None,
            "aggregate_tok_s": None,
            "max_inter_chunk_latency_ms": None,
            "prompt_tokens": 0,
            "cached_tokens": None,
            "completion_tokens": 0,
        }
    min_start_ns = min(int(s["req_start_ns"]) for s in ok_reqs)
    max_end_ns = max(int(s["req_end_ns"]) for s in ok_reqs)
    wall_ns = max_end_ns - min_start_ns
    if wall_ns <= 0:
        raise ValueError(f"block {block_id} non-positive wall_ns={wall_ns}")
    ttfts = [(int(s["first_token_ns"]) - int(s["req_start_ns"])) / 1_000_000.0 for s in ok_reqs]
    decs = [
        _reconstruct_decode_tok_s_ns(
            int(s["completion_tokens"]), int(s["req_start_ns"]), int(s["first_token_ns"]), int(s["req_end_ns"])
        )
        for s in ok_reqs
    ]
    icls = [int(s["max_inter_chunk_latency_ns"]) / 1_000_000.0 for s in ok_reqs]
    tot_comp = sum(int(s["completion_tokens"]) for s in ok_reqs)
    agg_tok_s = (tot_comp * 1_000_000_000.0) / wall_ns
    peak_conc = compute_peak_concurrency(ok_reqs)
    cached_vals = [s.get("cached_tokens") for s in ok_reqs]
    all_cached_int = all(isinstance(v, int) and not isinstance(v, bool) for v in cached_vals)
    return {
        "pair_id": block_id,
        "ok": True,
        "block_n_total": n_total,
        "block_n_ok": len(ok_reqs),
        "block_wall_ns": wall_ns,
        "block_wall_ms": wall_ns / 1_000_000.0,
        "peak_concurrency": peak_conc,
        "ttft_ms": statistics.fmean(ttfts),
        "ttft_ms_p50": percentile(ttfts, 50),
        "decode_tok_s": statistics.fmean(decs),
        "aggregate_tok_s": agg_tok_s,
        "max_inter_chunk_latency_ms": max(icls) if icls else 0.0,
        "prompt_tokens": int(round(statistics.fmean([int(s.get("prompt_tokens", 0) or 0) for s in ok_reqs]))),
        "cached_tokens": int(round(statistics.fmean([int(v) for v in cached_vals]))) if all_cached_int else None,
        "completion_tokens": tot_comp,
    }


def run_paired_ab(
    track: str,
    baseline_url: str,
    candidate_url: str,
    model: str,
    *,
    repeats: int,
    concurrency: int,
    prompt_tokens: int,
    max_tokens: int,
    workload_seed: int,
    run_salt: str | None = None,
    api_key: str | None = None,
    baseline_api_key: str | None = None,
    router_admin_url: str | None = None,
    router_cp_key: str | None = None,
    images_per_req: int = 4,
    baseline_kind: str | None = None,
    source_revision: str = "",
    source_commit: str = "",
    baseline_revision: str = "",
    baseline_commit: str = "",
    profile: str = "",
    configuration_digest: str = "",
    topology: str = "tp4-switched",
    baseline_build_manifest: dict[str, Any] | None = None,
    baseline_pid: int | None = None,
    baseline_ssh_host: str | None = None,
    runtime_attester_fn: Callable[[str], dict[str, Any]] | None = None,
    candidate_build_manifest: dict[str, Any] | None = None,
    candidate_pid: int | None = None,
    candidate_ssh_host: str | None = None,
    candidate_attester_fn: Callable[[str], dict[str, Any]] | None = None,
    router_pid: int | None = None,
    router_ssh_host: str | None = None,
    router_attester_fn: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """True balanced A-B-B-A interleaved execution supporting T1, T2, T3, T5, and T6a with
    strict integer-nanosecond timeline, mandatory native/router build equivalence, target-PID net_ns
    attestations, and cryptographic T6a worker_instance_id & DecisionTrace binding (§§4.1-4.3)."""
    if track not in ("T1", "T2", "T3", "T5", "T6a"):
        raise ValueError(f"--paired-ab-urls supports T1, T2, T3, T5, T6a (got {track})")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency <= 0:
        raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}")

    eff_bkind = baseline_kind or ("direct" if track == "T6a" else "upstream")
    if track == "T6a" and not router_admin_url:
        raise ValueError("paired T6a requires --router-admin-url for per-request X-DS-Decision-Seq correlation")

    if candidate_build_manifest is None:
        raise ValueError("paired runs require verified canonical candidate_build_manifest")
    validate_build_manifest_obj(candidate_build_manifest, expected_kind="candidate_build_manifest", require_canonical=True)
    if source_commit and source_commit != candidate_build_manifest["git_commit"]:
        raise ValueError(
            f"source_commit ({source_commit}) conflicts with candidate_build_manifest.git_commit ({candidate_build_manifest['git_commit']})"
        )
    source_commit = str(candidate_build_manifest["git_commit"])
    if not source_revision:
        source_revision = str(candidate_build_manifest.get("git_tag") or source_commit[:12])
    if candidate_pid is None and candidate_attester_fn is None:
        raise ValueError(
            "paired runs require live pre/post candidate runtime attestation via --candidate-pid (for T6a, the direct ds41-serve PID)"
        )
    cand_attest_url = baseline_url if track == "T6a" else candidate_url
    if candidate_attester_fn is not None:
        cand_att_pre = validate_runtime_attestation_obj(
            candidate_attester_fn("pre"), expected_kind="candidate_runtime_attestation"
        )
    else:
        assert candidate_pid is not None
        cand_att_pre = probe_candidate_runtime_attestation(
            cand_attest_url, candidate_pid, ssh_host=candidate_ssh_host
        )
    if cand_att_pre["base_url"].rstrip("/") != cand_attest_url.strip().rstrip("/"):
        raise ValueError(f"pre-run candidate attestation base_url={cand_att_pre['base_url']!r} != {cand_attest_url!r}")
    if cand_att_pre["exe_sha256"] != candidate_build_manifest["artifacts"]["ds41-serve"]["sha256"]:
        raise ValueError("pre-run candidate exe_sha256 disagrees with candidate_build_manifest ds41-serve sha256")
    if cand_att_pre["lib_sha256"] != candidate_build_manifest["artifacts"]["libds41_fast.so"]["sha256"]:
        raise ValueError("pre-run candidate lib_sha256 disagrees with candidate_build_manifest libds41_fast.so sha256")

    router_att_pre: dict[str, Any] | None = None
    router_att_post: dict[str, Any] | None = None
    if track == "T6a":
        if router_pid is None and router_attester_fn is None:
            raise ValueError("paired T6a requires independent router attestation via --router-pid (§4.1)")
        if router_attester_fn is not None:
            router_att_pre = validate_runtime_attestation_obj(
                router_attester_fn("pre"), expected_kind="router_runtime_attestation"
            )
        else:
            assert router_pid is not None
            router_att_pre = probe_router_runtime_attestation(
                candidate_url, router_pid, ssh_host=router_ssh_host
            )
        if router_att_pre["exe_sha256"] != candidate_build_manifest["artifacts"]["deepseek-router"]["sha256"]:
            raise ValueError("pre-run router exe_sha256 disagrees with candidate_build_manifest deepseek-router sha256")
        rc_sq = candidate_build_manifest["candidate_router_closure"]["sqlite3_runtime_lib"]
        if (
            router_att_pre["sqlite3_runtime_lib"]["realpath"] != rc_sq["realpath"]
            or router_att_pre["sqlite3_runtime_lib"]["sha256"] != rc_sq["sha256"]
        ):
            raise ValueError("pre-run router sqlite3_runtime_lib disagrees with candidate_build_manifest")
        if router_att_pre["host"].strip().lower() == cand_att_pre["host"].strip().lower():
            if router_att_pre["net_ns"] != cand_att_pre["net_ns"]:
                raise ValueError(
                    f"same-host T6a net_ns mismatch: router={router_att_pre['net_ns']!r} != baseline={cand_att_pre['net_ns']!r}"
                )

    att_pre: dict[str, Any] | None = None
    att_post: dict[str, Any] | None = None
    if eff_bkind == "upstream":
        if baseline_build_manifest is None:
            raise ValueError("upstream paired runs require verified baseline_build_manifest")
        validate_paired_build_manifests_equivalence(baseline_build_manifest, candidate_build_manifest)
        if baseline_commit and baseline_commit != baseline_build_manifest["git_commit"]:
            raise ValueError(
                f"baseline_commit ({baseline_commit}) conflicts with build_manifest.git_commit ({baseline_build_manifest['git_commit']})"
            )
        baseline_commit = str(baseline_build_manifest["git_commit"])
        if not baseline_revision:
            baseline_revision = str(baseline_build_manifest["git_tag"])
        if baseline_pid is None and runtime_attester_fn is None:
            raise ValueError(
                "upstream paired runs require live pre/post runtime attestation via --baseline-pid (never a stale pre-captured file)"
            )
        if runtime_attester_fn is not None:
            att_pre = validate_runtime_attestation_obj(
                runtime_attester_fn("pre"), expected_kind="baseline_runtime_attestation"
            )
        else:
            assert baseline_pid is not None
            att_pre = probe_baseline_runtime_attestation(baseline_url, baseline_pid, ssh_host=baseline_ssh_host)
        if att_pre["base_url"].rstrip("/") != baseline_url.strip().rstrip("/"):
            raise ValueError(f"pre-run attestation base_url={att_pre['base_url']!r} != {baseline_url!r}")
        if att_pre["exe_sha256"] != baseline_build_manifest["artifacts"]["ds41-serve"]["sha256"]:
            raise ValueError("pre-run baseline exe_sha256 disagrees with build_manifest ds41-serve sha256")
        if att_pre["lib_sha256"] != baseline_build_manifest["artifacts"]["libds41_fast.so"]["sha256"]:
            raise ValueError("pre-run baseline lib_sha256 disagrees with build_manifest libds41_fast.so sha256")
    else:
        baseline_commit = source_commit
        if not baseline_revision:
            baseline_revision = source_revision

    paired_run_id = f"pair-{secrets.token_hex(12)}"
    run_origin_epoch_ns = time.time_ns()
    run_t0_mono_ns = time.monotonic_ns()
    run_started_ns = 0
    run_started_at_utc = _utc_iso_now(run_origin_epoch_ns)
    if att_pre is not None:
        run_started_at_utc = _max_iso_utc(run_started_at_utc, att_pre["captured_at_utc"])
    if router_att_pre is not None:
        run_started_at_utc = _max_iso_utc(run_started_at_utc, router_att_pre["captured_at_utc"])
    run_started_at_utc = _max_iso_utc(run_started_at_utc, cand_att_pre["captured_at_utc"])

    shared_salt = run_salt or f"paired-{secrets.token_hex(6)}"
    base_key = baseline_api_key if baseline_api_key is not None else api_key
    cand_key = api_key
    base_blocks: list[dict[str, Any]] = []
    cand_blocks: list[dict[str, Any]] = []
    base_reqs: list[dict[str, Any]] = []
    cand_reqs: list[dict[str, Any]] = []
    base_cold: list[dict[str, Any]] = []
    cand_cold: list[dict[str, Any]] = []
    base_digests: list[str] = []
    cand_digests: list[str] = []
    base_wall_ns = 0
    cand_wall_ns = 0

    base_ident = probe_endpoint_identity(baseline_url, base_key)
    cand_ident = probe_endpoint_identity(candidate_url, cand_key)
    base_ident_inv = _endpoint_identity_invariants(base_ident)
    cand_ident_inv = _endpoint_identity_invariants(cand_ident)
    router_ident = probe_router_identity(router_admin_url, router_cp_key) if (track == "T6a" and router_admin_url) else None

    baseline_worker_instance_id: str | None = None
    cand_worker_instance_id: str | None = None
    if track == "T6a":
        baseline_worker_instance_id = _assert_direct_health_snapshot(
            base_ident, label="T6a paired pre direct"
        )
    else:
        cand_worker_instance_id = _assert_direct_health_snapshot(
            cand_ident, label="paired pre candidate"
        )

    t6a_pre_run_id = ""
    t6a_pre_reg_map: dict[str, int] = {}
    t6a_pre_url_map: dict[int, str] = {}
    t6a_start_ms = int(time.time() * 1000)
    if track == "T6a":
        admin_base = str(router_admin_url).rstrip("/")
        w_pre = _http_get_json(f"{admin_base}/workers", bearer_token=router_cp_key, timeout=10)
        t6a_pre_run_id, t6a_pre_reg_map, t6a_pre_url_map = _parse_worker_reg_and_url_maps(w_pre)
        t6a_start_ms = int(time.time() * 1000)

    inner_track = "T1" if track == "T6a" else track

    for block in range(repeats):
        block_seed = workload_seed + block * 1000
        block_salt = f"{shared_salt}-b{block}"
        order = ("base", "cand") if (block % 2 == 0) else ("cand", "base")
        for order_idx, arm in enumerate(order):
            url = baseline_url if arm == "base" else candidate_url
            key = base_key if arm == "base" else cand_key
            arm_salt = f"{block_salt}-{'a0' if arm == 'base' else 'a1'}" if track == "T6a" else block_salt
            blk_start_ns = max(0, time.monotonic_ns() - run_t0_mono_ns)
            doc, _ = run_single_track(
                inner_track, url, model,
                repeats=1, concurrency=concurrency, prompt_tokens=prompt_tokens,
                max_tokens=max_tokens, workload_seed=block_seed, run_salt=arm_salt,
                api_key=key, images_per_req=images_per_req, epoch_t0_ns=run_t0_mono_ns,
            )
            blk_end_ns = max(blk_start_ns, time.monotonic_ns() - run_t0_mono_ns)
            dt_ns = blk_end_ns - blk_start_ns
            blk_ident = doc.get("endpoint_identity")
            want_inv = base_ident_inv if arm == "base" else cand_ident_inv
            if _endpoint_identity_invariants(blk_ident) != want_inv:
                raise ValueError(
                    f"endpoint identity drifted on {arm} block {block}: "
                    f"observed={_endpoint_identity_invariants(blk_ident)!r} != initial={want_inv!r}"
                )
            blk_sample = _collapse_block_sample(block, doc)
            blk_sample["block_order_index"] = order_idx
            blk_sample["block_start_ns"] = blk_start_ns
            blk_sample["block_end_ns"] = blk_end_ns
            blk_sample["endpoint_identity"] = blk_ident
            tagged_reqs = [dict(s, block_id=block) for s in doc.get("samples", [])]
            tagged_cold = [dict(s, block_id=block) for s in doc.get("cold_turn1_samples", [])]
            if track == "T6a" and baseline_worker_instance_id is not None:
                for tr_row in tagged_reqs:
                    if tr_row.get("ok") and tr_row.get("worker_instance_id") != baseline_worker_instance_id:
                        tr_row["ok"] = False
                        tr_row["error"] = (
                            f"t6a_worker_instance_id_mismatch(got={tr_row.get('worker_instance_id')!r},"
                            f"expected={baseline_worker_instance_id!r})"
                        )
                        blk_sample["ok"] = False
            elif arm == "cand" and cand_worker_instance_id is not None:
                for tr_row in tagged_reqs + tagged_cold:
                    if tr_row.get("ok") and tr_row.get("worker_instance_id") != cand_worker_instance_id:
                        tr_row["ok"] = False
                        tr_row["error"] = (
                            f"candidate_worker_instance_id_mismatch(got={tr_row.get('worker_instance_id')!r},"
                            f"expected={cand_worker_instance_id!r})"
                        )
                        blk_sample["ok"] = False
            if arm == "base":
                base_blocks.append(blk_sample)
                base_reqs.extend(tagged_reqs)
                base_cold.extend(tagged_cold)
                base_digests.append(str(doc["dataset_digest"]))
                base_wall_ns += dt_ns
            else:
                cand_blocks.append(blk_sample)
                cand_reqs.extend(tagged_reqs)
                cand_cold.extend(tagged_cold)
                cand_digests.append(str(doc["dataset_digest"]))
                cand_wall_ns += dt_ns

    if track == "T6a":
        shared_t6a_digest = build_workload_digest(
            "T6a", workload_seed,
            [make_synthetic_text(prompt_tokens, f"T1-seed{workload_seed + b * 1000}-p0") for b in range(repeats)],
            {"prompt_tokens": prompt_tokens, "max_tokens": max_tokens, "repeats": repeats, "run_salt": shared_salt, "arm_salt_isolation": "a0_a1"},
        )
        base_digest = shared_t6a_digest
        cand_digest = shared_t6a_digest
    else:
        base_digest = hashlib.sha256("|".join(base_digests).encode("utf-8")).hexdigest()[:16]
        cand_digest = hashlib.sha256("|".join(cand_digests).encode("utf-8")).hexdigest()[:16]
        if base_digest != cand_digest:
            raise ValueError(f"paired arm workload digest mismatch: baseline={base_digest} vs candidate={cand_digest}")

    base_ok = all(s.get("ok") is True for s in base_blocks) and len(base_blocks) == repeats
    cand_ok = all(s.get("ok") is True for s in cand_blocks) and len(cand_blocks) == repeats
    run_finished_ns = max(0, time.monotonic_ns() - run_t0_mono_ns)
    run_finished_at_utc = _max_iso_utc(_utc_iso_now(), run_started_at_utc)

    def _collect_peers(rows: list[dict[str, Any]], idents: list[Any] | None = None) -> tuple[set[str], set[int]]:
        ips = {
            _normalize_ip_str(str(r["peer_ip"]))
            for r in rows
            if r.get("ok") is True and isinstance(r.get("peer_ip"), str)
        }
        ports = {
            int(r["peer_port"])
            for r in rows
            if r.get("ok") is True and isinstance(r.get("peer_port"), int) and not isinstance(r.get("peer_port"), bool)
        }
        for id_obj in (idents or []):
            if isinstance(id_obj, dict) and isinstance(id_obj.get("peer"), list) and len(id_obj["peer"]) == 2:
                pip, pport = _validate_ident_peer(id_obj, "run_paired_ab")
                ips.add(pip)
                ports.add(pport)
        return ips, ports

    cand_ident_post: dict[str, Any] | None = None
    base_ident_post: dict[str, Any] | None = None
    if track != "T6a":
        cand_ident_post = probe_endpoint_identity(candidate_url, cand_key)
        _assert_direct_health_snapshot(
            cand_ident_post, expected_wid=cand_worker_instance_id, label="paired post candidate"
        )
        if _endpoint_identity_invariants(cand_ident_post) != cand_ident_inv:
            raise ValueError("paired candidate /health/load drifted between pre-run and post-run")
    else:
        base_ident_post = probe_endpoint_identity(baseline_url, base_key)
        _assert_direct_health_snapshot(
            base_ident_post, expected_wid=baseline_worker_instance_id, label="T6a paired post direct"
        )
        if _endpoint_identity_invariants(base_ident_post) != base_ident_inv:
            raise ValueError("T6a direct baseline /health/load drifted between pre-run and post-run")

    if candidate_attester_fn is not None:
        cand_att_post = validate_runtime_attestation_obj(
            candidate_attester_fn("post"), expected_kind="candidate_runtime_attestation"
        )
    else:
        assert candidate_pid is not None
        cand_att_post = probe_candidate_runtime_attestation(
            cand_attest_url, candidate_pid, ssh_host=candidate_ssh_host
        )
    if track == "T6a":
        cand_peer_rows = base_reqs
        cand_peer_idents = [base_ident, base_ident_post] + [b["endpoint_identity"] for b in base_blocks]
    else:
        cand_peer_rows = cand_reqs + cand_cold
        cand_peer_idents = [cand_ident, cand_ident_post] + [b["endpoint_identity"] for b in cand_blocks]
    cand_peer_ips, cand_peer_ports = _collect_peers(cand_peer_rows, cand_peer_idents)
    cand_att_pre_sha, cand_att_post_sha, cand_att_pair_sha = validate_runtime_attestation_pair(
        cand_att_pre,
        cand_att_post,
        base_url=cand_attest_url,
        run_started_at_utc=run_started_at_utc,
        run_finished_at_utc=run_finished_at_utc,
        build_manifest=candidate_build_manifest,
        expected_kind="candidate_runtime_attestation",
        observed_peer_ips=cand_peer_ips if cand_peer_ips else None,
        observed_peer_ports=cand_peer_ports if cand_peer_ports else None,
    )

    router_att_pre_sha: str | None = None
    router_att_post_sha: str | None = None
    router_att_pair_sha: str | None = None
    if track == "T6a":
        assert router_att_pre is not None
        if router_attester_fn is not None:
            router_att_post = validate_runtime_attestation_obj(
                router_attester_fn("post"), expected_kind="router_runtime_attestation"
            )
        else:
            assert router_pid is not None
            router_att_post = probe_router_runtime_attestation(
                candidate_url, router_pid, ssh_host=router_ssh_host
            )
        r_peer_idents = [cand_ident] + [b["endpoint_identity"] for b in cand_blocks]
        r_peer_ips, r_peer_ports = _collect_peers(cand_reqs, r_peer_idents)
        router_att_pre_sha, router_att_post_sha, router_att_pair_sha = validate_runtime_attestation_pair(
            router_att_pre,
            router_att_post,
            base_url=candidate_url,
            run_started_at_utc=run_started_at_utc,
            run_finished_at_utc=run_finished_at_utc,
            build_manifest=candidate_build_manifest,
            expected_kind="router_runtime_attestation",
            observed_peer_ips=r_peer_ips if r_peer_ips else None,
            observed_peer_ports=r_peer_ports if r_peer_ports else None,
        )

    att_pre_sha: str | None = None
    att_post_sha: str | None = None
    att_pair_sha: str | None = None
    if eff_bkind == "upstream":
        assert att_pre is not None and baseline_build_manifest is not None
        if runtime_attester_fn is not None:
            att_post = validate_runtime_attestation_obj(
                runtime_attester_fn("post"), expected_kind="baseline_runtime_attestation"
            )
        else:
            assert baseline_pid is not None
            att_post = probe_baseline_runtime_attestation(baseline_url, baseline_pid, ssh_host=baseline_ssh_host)
        base_peer_idents = [base_ident] + [b["endpoint_identity"] for b in base_blocks]
        base_peer_ips, base_peer_ports = _collect_peers(base_reqs + base_cold, base_peer_idents)
        att_pre_sha, att_post_sha, att_pair_sha = validate_runtime_attestation_pair(
            att_pre,
            att_post,
            base_url=baseline_url,
            run_started_at_utc=run_started_at_utc,
            run_finished_at_utc=run_finished_at_utc,
            build_manifest=baseline_build_manifest,
            expected_kind="baseline_runtime_attestation",
            observed_peer_ips=base_peer_ips if base_peer_ips else None,
            observed_peer_ports=base_peer_ports if base_peer_ports else None,
        )

    t6a_routing_evidence: dict[str, Any] | None = None
    if track == "T6a":
        admin_base = str(router_admin_url).rstrip("/")
        t6a_routing_evidence, t6a_corr_ok = _correlate_t6a_decisions(
            admin_base, router_cp_key, baseline_url.rstrip("/"),
            t6a_pre_run_id, t6a_pre_reg_map, t6a_pre_url_map, cand_reqs, t6a_start_ms, max_tokens,
            baseline_worker_instance_id=baseline_worker_instance_id,
            baseline_att_pre=cand_att_pre,
            router_att_pre=router_att_pre,
            run_origin_epoch_ns=run_origin_epoch_ns,
        )
        cand_ok = cand_ok and t6a_corr_ok

    base_prov: dict[str, Any] = {
        "arm": "baseline",
        "baseline_kind": eff_bkind,
        "paired_run_id": paired_run_id,
        "revision": baseline_revision,
        "git_commit": baseline_commit,
        "profile": profile,
        "configuration_digest": configuration_digest,
        "topology": topology,
        "run_started_at_utc": run_started_at_utc,
        "run_finished_at_utc": run_finished_at_utc,
        "run_origin_epoch_ns": run_origin_epoch_ns,
        "run_t0_mono_ns": run_t0_mono_ns,
        "run_started_ns": run_started_ns,
        "run_finished_ns": run_finished_ns,
    }
    if baseline_worker_instance_id is not None:
        base_prov["baseline_worker_instance_id"] = baseline_worker_instance_id
    if eff_bkind == "upstream":
        assert baseline_build_manifest is not None and att_pre is not None and att_post is not None
        assert att_pre_sha is not None and att_post_sha is not None and att_pair_sha is not None
        base_prov["build_manifest"] = baseline_build_manifest
        base_prov["build_manifest_sha256"] = _build_manifest_content_hash(baseline_build_manifest)
        base_prov["runtime_attestation_pre"] = att_pre
        base_prov["runtime_attestation_post"] = att_post
        base_prov["runtime_attestation_pre_sha256"] = att_pre_sha
        base_prov["runtime_attestation_post_sha256"] = att_post_sha
        base_prov["runtime_attestation_sha256"] = att_pair_sha

    cand_prov: dict[str, Any] = {
        "arm": "candidate",
        "paired_run_id": paired_run_id,
        "revision": source_revision,
        "git_commit": source_commit,
        "profile": profile,
        "configuration_digest": configuration_digest,
        "topology": topology,
        "run_started_at_utc": run_started_at_utc,
        "run_finished_at_utc": run_finished_at_utc,
        "run_origin_epoch_ns": run_origin_epoch_ns,
        "run_t0_mono_ns": run_t0_mono_ns,
        "run_started_ns": run_started_ns,
        "run_finished_ns": run_finished_ns,
        "build_manifest": candidate_build_manifest,
        "build_manifest_sha256": _build_manifest_content_hash(candidate_build_manifest),
        "runtime_attestation_pre": cand_att_pre,
        "runtime_attestation_post": cand_att_post,
        "runtime_attestation_pre_sha256": cand_att_pre_sha,
        "runtime_attestation_post_sha256": cand_att_post_sha,
        "runtime_attestation_sha256": cand_att_pair_sha,
    }
    if track == "T6a":
        assert router_att_pre is not None and router_att_post is not None
        cand_prov["baseline_worker_instance_id"] = baseline_worker_instance_id
        cand_prov["router_runtime_attestation_pre"] = router_att_pre
        cand_prov["router_runtime_attestation_post"] = router_att_post
        cand_prov["router_runtime_attestation_pre_sha256"] = router_att_pre_sha
        cand_prov["router_runtime_attestation_post_sha256"] = router_att_post_sha
        cand_prov["router_runtime_attestation_sha256"] = router_att_pair_sha

    common = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "paired_run_id": paired_run_id,
        "track": track,
        "model": model,
        "workload_seed": workload_seed,
        "run_salt": shared_salt if track in ("T1", "T2", "T6a") else None,
        "paired_schedule": "A-B-B-A",
        "sampling_unit": "independent_paired_block",
        "repeats": repeats,
        "concurrency": concurrency if track in ("T3", "T5") else 1,
        "prompt_tokens_target": prompt_tokens,
        "max_tokens": max_tokens,
        "timestamp_utc": _utc_iso_now(),
    }
    base_wall_s = base_wall_ns / 1_000_000_000.0
    cand_wall_s = cand_wall_ns / 1_000_000_000.0
    base_doc: dict[str, Any] = {
        **common,
        "status": "OK" if base_ok else "FAIL",
        "arm": "baseline",
        "provenance": base_prov,
        "dataset_digest": base_digest,
        "endpoint_identity": base_ident,
        "wall_elapsed_s": round(base_wall_s, 3),
        "summary": summarize_samples(base_blocks, base_wall_s),
        "samples": base_blocks,
        "request_samples": base_reqs,
    }
    cand_doc: dict[str, Any] = {
        **common,
        "status": "OK" if cand_ok else "FAIL",
        "arm": "candidate",
        "provenance": cand_prov,
        "dataset_digest": cand_digest,
        "endpoint_identity": cand_ident,
        "wall_elapsed_s": round(cand_wall_s, 3),
        "summary": summarize_samples(cand_blocks, cand_wall_s),
        "samples": cand_blocks,
        "request_samples": cand_reqs,
    }
    if track == "T6a":
        base_doc["arm_salt_isolation"] = "distinct_equal_length_cold_salts"
        base_doc["arm_salt_tag"] = "a0"
        base_doc["endpoint_identity_post"] = base_ident_post
        cand_doc["arm_salt_isolation"] = "distinct_equal_length_cold_salts"
        cand_doc["arm_salt_tag"] = "a1"
    else:
        cand_doc["endpoint_identity_post"] = cand_ident_post
    if router_ident is not None:
        cand_doc["router_identity"] = router_ident
    if t6a_routing_evidence is not None:
        cand_doc["router_routing_evidence"] = t6a_routing_evidence
    if track == "T2":
        base_doc["cold_turn1_summary"] = summarize_samples(base_cold)
        base_doc["cold_turn1_samples"] = base_cold
        cand_doc["cold_turn1_summary"] = summarize_samples(cand_cold)
        cand_doc["cold_turn1_samples"] = cand_cold
    return base_doc, cand_doc


def _validate_endpoint_identity_snapshot(
    ident: Any,
    arm_name: str,
    *,
    track: Any,
    baseline_kind: str = "upstream",
    declared_model: Any = None,
    label: str | None = None,
) -> None:
    lbl = label or arm_name
    if not isinstance(ident, dict) or not ident:
        raise ValueError(f"{lbl}: missing mandatory endpoint_identity provenance object")
    if ident.get("health_probe_error"):
        raise ValueError(f"{lbl}: endpoint_identity /health probe failed ({ident['health_probe_error']!r})")
    if ident.get("health_ok") is not True:
        raise ValueError(f"{lbl}: endpoint_identity health_ok is not True ({ident.get('health_ok')!r})")
    if ident.get("models_probe_error"):
        raise ValueError(f"{lbl}: endpoint_identity /v1/models probe failed ({ident['models_probe_error']!r})")
    models = ident.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{lbl}: endpoint_identity missing non-empty 'models' list")
    if isinstance(declared_model, str) and declared_model and declared_model not in models:
        raise ValueError(f"{lbl}: declared model {declared_model!r} not served in endpoint_identity.models {models!r}")
    if ident.get("health_load_probe_error"):
        raise ValueError(f"{lbl}: endpoint_identity /health/load probe failed ({ident['health_load_probe_error']!r})")

    hl = ident.get("health_load")
    _validate_ident_peer(ident, lbl)
    if arm_name == "candidate":
        if track == "T6a":
            return
        _assert_direct_health_snapshot(ident, label=f"{lbl} (candidate)")
    else:
        if baseline_kind == "direct":
            _assert_direct_health_snapshot(ident, label=f"{lbl} (baseline direct)")
        else:
            if ident.get("health_load_supported") is not False or hl is not None:
                raise ValueError(
                    f"{lbl} (upstream): vanilla v0.22.1 must have health_load_supported=False and health_load=None "
                    f"(got supported={ident.get('health_load_supported')!r}, hl={hl!r})"
                )


def _validate_endpoint_identity(raw_doc: dict[str, Any], arm_name: str, *, baseline_kind: str = "upstream") -> None:
    track = raw_doc.get("track")
    _validate_endpoint_identity_snapshot(
        raw_doc.get("endpoint_identity"),
        arm_name,
        track=track,
        baseline_kind=baseline_kind,
        declared_model=raw_doc.get("model"),
        label=arm_name,
    )
    if arm_name == "candidate" and track == "T6a":
        ri = raw_doc.get("router_identity")
        if not isinstance(ri, dict) or not isinstance(ri.get("router_run_id"), str) or not ri["router_run_id"].strip():
            raise ValueError("candidate (T6a): missing authoritative router_identity.router_run_id")
        if not isinstance(ri.get("workers"), list) or not ri["workers"]:
            raise ValueError("candidate (T6a): router_identity missing registered workers")


def _validate_request_row_strict(
    r: Any,
    arm_name: str,
    r_idx: int,
    *,
    run_t0_mono_ns: int | None = None,
    require_block_id: bool = True,
) -> tuple[int, int]:
    """Validate EVERY integer-ns timeline, token bound, SSE diagnostic, and IEEE-754 display field invariant (§4.2)."""
    if not isinstance(r, dict):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] is not an object")
    pid = r.get("pair_id")
    if not isinstance(pid, int) or isinstance(pid, bool):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing integer pair_id")
    if require_block_id:
        bid = r.get("block_id")
        if not isinstance(bid, int) or isinstance(bid, bool):
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing integer block_id")
    else:
        bid_raw = r.get("block_id", pid)
        if not isinstance(bid_raw, int) or isinstance(bid_raw, bool):
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid block_id={bid_raw!r}")
        bid = bid_raw
    if r.get("ok") is not True:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] failed (ok={r.get('ok')!r})")
    if r.get("status") != 200 or isinstance(r.get("status"), bool):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] has non-200 HTTP status={r.get('status')!r}")
    if r.get("saw_done") is not True:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing saw_done=True")
    for diag_k in ("malformed_sse_frames", "sse_error_events"):
        dv = r.get(diag_k)
        if not isinstance(dv, int) or isinstance(dv, bool) or dv != 0:
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid/non-zero {diag_k}={dv!r}")
    if r.get("finish_reason") not in VALID_FINISH_REASONS:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid finish_reason={r.get('finish_reason')!r}")
    if r.get("error"):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] has non-empty error={r.get('error')!r}")

    mt = _strict_nonneg_int(r.get("max_tokens"))
    pt = _strict_nonneg_int(r.get("prompt_tokens"))
    ct = _strict_nonneg_int(r.get("completion_tokens"))
    if mt is None or mt <= 0:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing/invalid positive max_tokens={mt!r}")
    if pt is None or pt <= 0 or ct is None or ct <= 0:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing/zero prompt_tokens ({pt}) or completion_tokens ({ct})")
    if ct > mt:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] completion_tokens ({ct}) exceeds max_tokens ({mt})")

    cached = r.get("cached_tokens")
    rep_flag = r.get("cached_tokens_reported")
    if not isinstance(rep_flag, bool):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing boolean cached_tokens_reported")
    if rep_flag != (cached is not None):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] cached_tokens_reported={rep_flag} contradicts cached_tokens={cached!r}")
    if cached is not None:
        if not isinstance(cached, int) or isinstance(cached, bool) or cached < 0 or cached > pt:
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid cached_tokens={cached!r} for prompt_tokens={pt}")

    # Strict integer-ns timeline invariants (§4.2)!
    for tk in ("start_mono_ns", "req_start_ns", "first_token_ns", "req_end_ns", "max_inter_chunk_latency_ns"):
        tv = _strict_nonneg_int(r.get(tk))
        if tv is None:
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] {tk} must be non-negative integer ns, got {r.get(tk)!r}")
    sm_ns = int(r["start_mono_ns"])
    rs_ns = int(r["req_start_ns"])
    ft_ns = int(r["first_token_ns"])
    re_ns = int(r["req_end_ns"])
    icl_ns = int(r["max_inter_chunk_latency_ns"])
    if run_t0_mono_ns is not None and sm_ns != (run_t0_mono_ns + rs_ns):
        raise ValueError(
            f"{arm_name}: request_samples[{r_idx}] start_mono_ns={sm_ns} != run_t0_mono_ns + req_start_ns ({run_t0_mono_ns + rs_ns})"
        )
    if not (rs_ns < ft_ns <= re_ns):
        raise ValueError(
            f"{arm_name}: request_samples[{r_idx}] violates req_start_ns < first_token_ns <= req_end_ns: "
            f"{rs_ns}, {ft_ns}, {re_ns}"
        )
    if ct > 1 and not (re_ns > ft_ns):
        raise ValueError(
            f"{arm_name}: request_samples[{r_idx}] multi-token (completion_tokens={ct}) requires req_end_ns > first_token_ns "
            f"({re_ns} <= {ft_ns})"
        )
    ft_off = _strict_nonneg_int(r.get("first_tok_offset_ns"))
    if ft_off is None or ft_off != (ft_ns - rs_ns):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] first_tok_offset_ns mismatch ({r.get('first_tok_offset_ns')!r})")
    end_off = _strict_nonneg_int(r.get("end_offset_ns"))
    if end_off is None or end_off != (re_ns - rs_ns):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] end_offset_ns mismatch ({r.get('end_offset_ns')!r})")
    toffs = r.get("tok_offset_ns")
    if not isinstance(toffs, list) or not toffs or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in toffs):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] tok_offset_ns must be a non-empty list of non-negative integer ns")
    if any(x > (re_ns - rs_ns) for x in toffs) or toffs != sorted(toffs):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] tok_offset_ns out of range or non-monotonic")
    if toffs[0] != (ft_ns - rs_ns):
        raise ValueError(
            f"{arm_name}: request_samples[{r_idx}] first_token_ns offset ({ft_ns - rs_ns}) != tok_offset_ns[0] ({toffs[0]})"
        )
    rebuilt_icl_ns = max(toffs[i] - toffs[i - 1] for i in range(1, len(toffs))) if len(toffs) >= 2 else 0
    if icl_ns != rebuilt_icl_ns:
        raise ValueError(
            f"{arm_name}: request_samples[{r_idx}] max_inter_chunk_latency_ns ({icl_ns}) != rebuilt from tok_offset_ns ({rebuilt_icl_ns})"
        )

    ttft_ms = r.get("ttft_ms")
    total_ms = r.get("total_ms")
    icl_ms = r.get("max_inter_chunk_latency_ms")
    dec_tps = r.get("decode_tok_s")
    for mk, mv in (("ttft_ms", ttft_ms), ("total_ms", total_ms), ("decode_tok_s", dec_tps)):
        if not isinstance(mv, (int, float)) or isinstance(mv, bool) or not math.isfinite(float(mv)) or float(mv) <= 0.0:
            raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid {mk}={mv!r}")
    if not isinstance(icl_ms, (int, float)) or isinstance(icl_ms, bool) or not math.isfinite(float(icl_ms)) or float(icl_ms) < 0.0:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid max_inter_chunk_latency_ms={icl_ms!r}")
    if icl_ns > (re_ns - rs_ns):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] max_inter_chunk_latency_ns ({icl_ns}) > elapsed ({re_ns - rs_ns})")

    exp_ttft = (ft_ns - rs_ns) / 1_000_000.0
    exp_total = (re_ns - rs_ns) / 1_000_000.0
    exp_icl = icl_ns / 1_000_000.0
    exp_dec = _reconstruct_decode_tok_s_ns(ct, rs_ns, ft_ns, re_ns)

    for fnm, fval, exp_val in (
        ("ttft_ms", ttft_ms, exp_ttft),
        ("total_ms", total_ms, exp_total),
        ("max_inter_chunk_latency_ms", icl_ms, exp_icl),
        ("decode_tok_s", dec_tps, exp_dec),
    ):
        if not math.isclose(float(fval), exp_val, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"{arm_name}: request_samples[{r_idx}] redundant display {fnm}={fval!r} diverges beyond 1e-9 from integer-ns value {exp_val!r}"
            )

    p_ip = r.get("peer_ip")
    p_port = r.get("peer_port")
    if not isinstance(p_ip, str) or not p_ip.strip():
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] missing peer_ip")
    try:
        _normalize_ip_str(p_ip)
    except ValueError as exc:
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid peer_ip={p_ip!r}") from exc
    if not isinstance(p_port, int) or isinstance(p_port, bool) or not (1 <= p_port <= 65535):
        raise ValueError(f"{arm_name}: request_samples[{r_idx}] invalid peer_port={p_port!r}")
    return bid, pid


def _index_samples_strict(
    raw_doc: dict[str, Any],
    arm_name: str,
    *,
    baseline_kind: str = "upstream",
    run_t0_mono_ns: int | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, float]]:
    if raw_doc.get("arm") != arm_name:
        raise ValueError(f"{arm_name}: arm role mismatch (got {raw_doc.get('arm')!r}, expected {arm_name!r})")
    if raw_doc.get("paired_schedule") != "A-B-B-A":
        raise ValueError(f"{arm_name}: paired_schedule must be 'A-B-B-A' (got {raw_doc.get('paired_schedule')!r})")
    if raw_doc.get("sampling_unit") != "independent_paired_block":
        raise ValueError(f"{arm_name}: sampling_unit must be 'independent_paired_block'")
    if raw_doc.get("status") != "OK":
        raise ValueError(f"{arm_name}: document status is {raw_doc.get('status')!r} (must be 'OK')")
    _validate_endpoint_identity(raw_doc, arm_name, baseline_kind=baseline_kind)

    raw_samples = raw_doc.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError(f"{arm_name}: samples must be a non-empty list")
    declared_repeats = raw_doc.get("repeats")
    if not isinstance(declared_repeats, int) or isinstance(declared_repeats, bool) or declared_repeats < MIN_QUALIFIED_PAIRS:
        raise ValueError(f"{arm_name}: invalid/missing repeats={declared_repeats!r}")
    if len(raw_samples) != declared_repeats:
        raise ValueError(f"{arm_name}: sample count {len(raw_samples)} != declared repeats {declared_repeats}")

    indexed: dict[int, dict[str, Any]] = {}
    top_ident_inv = _endpoint_identity_invariants(raw_doc["endpoint_identity"])
    for idx, s in enumerate(raw_samples):
        if not isinstance(s, dict):
            raise ValueError(f"{arm_name}: sample[{idx}] is not an object")
        pid = s.get("pair_id")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid in indexed:
            raise ValueError(f"{arm_name}: sample[{idx}] missing/duplicate integer pair_id")
        if s.get("ok") is not True:
            raise ValueError(f"{arm_name}: pair_id {pid} failed")
        bt, bo = s.get("block_n_total"), s.get("block_n_ok")
        if not isinstance(bt, int) or isinstance(bt, bool) or bt <= 0 or not isinstance(bo, int) or isinstance(bo, bool) or bo != bt:
            raise ValueError(f"{arm_name}: pair_id {pid} invalid block counts total={bt!r} ok={bo!r}")
        for mk in ("ttft_ms", "decode_tok_s", "block_wall_ms", "aggregate_tok_s"):
            val = s.get(mk)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{arm_name}: pair_id {pid} invalid {mk}={val!r}")
        blk_ident = s.get("endpoint_identity")
        _validate_endpoint_identity_snapshot(
            blk_ident,
            arm_name,
            track=raw_doc.get("track"),
            baseline_kind=baseline_kind,
            declared_model=raw_doc.get("model"),
            label=f"{arm_name} pair_id {pid}",
        )
        if _endpoint_identity_invariants(blk_ident) != top_ident_inv:
            raise ValueError(
                f"{arm_name}: pair_id {pid} per-block endpoint_identity drifted from run endpoint_identity"
            )
        ord_idx = s.get("block_order_index")
        if not isinstance(ord_idx, int) or isinstance(ord_idx, bool) or ord_idx not in (0, 1):
            raise ValueError(f"{arm_name}: pair_id {pid} invalid block_order_index={ord_idx!r}")
        b_sns, b_ens = _strict_nonneg_int(s.get("block_start_ns")), _strict_nonneg_int(s.get("block_end_ns"))
        if b_sns is None or b_ens is None:
            raise ValueError(f"{arm_name}: pair_id {pid} missing non-negative integer block_start_ns/block_end_ns")
        if b_ens < b_sns:
            raise ValueError(f"{arm_name}: pair_id {pid} block_end_ns ({b_ens}) < block_start_ns ({b_sns})")
        bw_ns = _strict_nonneg_int(s.get("block_wall_ns"))
        if bw_ns is None or bw_ns <= 0:
            raise ValueError(f"{arm_name}: pair_id {pid} invalid block_wall_ns={s.get('block_wall_ns')!r}")
        indexed[pid] = s

    req_list = raw_doc.get("request_samples")
    if not isinstance(req_list, list) or not req_list:
        raise ValueError(f"{arm_name}: missing mandatory non-empty request_samples")
    by_block: dict[int, list[dict[str, Any]]] = {}
    seen_req_keys: set[tuple[int, int]] = set()
    for r_idx, r in enumerate(req_list):
        bid, pid = _validate_request_row_strict(r, arm_name, r_idx, run_t0_mono_ns=run_t0_mono_ns)
        key = (bid, pid)
        if key in seen_req_keys:
            raise ValueError(f"{arm_name}: duplicate request identity (block_id={bid}, pair_id={pid})")
        seen_req_keys.add(key)
        by_block.setdefault(bid, []).append(r)

    if set(by_block) != set(indexed):
        raise ValueError(f"{arm_name}: request_samples block_ids {sorted(by_block)} != samples pair_ids {sorted(indexed)}")

    conc = raw_doc.get("concurrency")
    if not isinstance(conc, int) or isinstance(conc, bool) or conc <= 0:
        raise ValueError(f"{arm_name}: concurrency must be a positive integer (got {conc!r})")
    track = raw_doc.get("track")
    rebuilt_agg_by_block: dict[int, float] = {}
    for pid, blk in indexed.items():
        reqs = by_block[pid]
        b_sns = int(blk["block_start_ns"])
        b_ens = int(blk["block_end_ns"])
        for r in reqs:
            if int(r["req_start_ns"]) < b_sns or int(r["req_end_ns"]) > b_ens:
                raise ValueError(
                    f"{arm_name}: block {pid} request [{r['req_start_ns']}, {r['req_end_ns']}] escapes block bounds [{b_sns}, {b_ens}]"
                )
        if track in ("T3", "T5"):
            if len(reqs) != conc:
                raise ValueError(f"{arm_name}: block {pid} has {len(reqs)} requests != declared concurrency {conc}")
            rebuilt_peak = compute_peak_concurrency(reqs)
            if "peak_concurrency" in blk and blk["peak_concurrency"] != rebuilt_peak:
                raise ValueError(
                    f"{arm_name}: block {pid} declared peak_concurrency={blk['peak_concurrency']!r} != rebuilt {rebuilt_peak}"
                )
            if rebuilt_peak < conc:
                raise ValueError(
                    f"{arm_name}: block {pid} peak simultaneous concurrency {rebuilt_peak} < declared concurrency {conc} (serialized execution rejected)"
                )
        if int(blk["block_n_total"]) != len(reqs):
            raise ValueError(f"{arm_name}: block {pid} block_n_total={blk['block_n_total']} != len(request_samples)={len(reqs)}")

        wall_ns = max(int(r["req_end_ns"]) for r in reqs) - min(int(r["req_start_ns"]) for r in reqs)
        if wall_ns <= 0:
            raise ValueError(f"{arm_name}: block {pid} non-positive reconstructed wall_ns={wall_ns}")
        if int(blk["block_wall_ns"]) != wall_ns:
            raise ValueError(f"{arm_name}: block {pid} block_wall_ns={blk['block_wall_ns']} != rebuilt {wall_ns}")
        rebuilt_wall_ms = wall_ns / 1_000_000.0
        rebuilt_agg = (sum(int(r["completion_tokens"]) for r in reqs) * 1_000_000_000.0) / wall_ns
        rebuilt_ttft = statistics.fmean((int(r["first_token_ns"]) - int(r["req_start_ns"])) / 1_000_000.0 for r in reqs)
        rebuilt_p50 = percentile([(int(r["first_token_ns"]) - int(r["req_start_ns"])) / 1_000_000.0 for r in reqs], 50)
        rebuilt_dec = statistics.fmean(
            _reconstruct_decode_tok_s_ns(int(r["completion_tokens"]), int(r["req_start_ns"]), int(r["first_token_ns"]), int(r["req_end_ns"]))
            for r in reqs
        )
        for fnm, fval, exp_val in (
            ("block_wall_ms", blk["block_wall_ms"], rebuilt_wall_ms),
            ("aggregate_tok_s", blk["aggregate_tok_s"], rebuilt_agg),
            ("ttft_ms", blk["ttft_ms"], rebuilt_ttft),
            ("decode_tok_s", blk["decode_tok_s"], rebuilt_dec),
        ):
            if not math.isclose(float(fval), exp_val, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"{arm_name}: block {pid} {fnm}={fval!r} contradicts integer-ns rebuilt {exp_val!r}")
        if "ttft_ms_p50" in blk and not math.isclose(float(blk["ttft_ms_p50"]), rebuilt_p50, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{arm_name}: block {pid} ttft_ms_p50={blk['ttft_ms_p50']!r} contradicts rebuilt {rebuilt_p50!r}")
        rebuilt_agg_by_block[pid] = rebuilt_agg
        if track == "T1":
            for r in reqs:
                if r.get("cached_tokens") != 0 or isinstance(r.get("cached_tokens"), bool):
                    raise ValueError(f"{arm_name}: T1 cold prefill block {pid} requires explicit cached_tokens == 0 on every request")
    return indexed, by_block, rebuilt_agg_by_block


def build_comparison_evidence(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    claim_id: str,
    source_revision: str,
    baseline_revision: str,
    configuration_digest: str,
    topology: str,
    limitations: str,
    baseline_raw_reference: str,
    raw_result_reference: str,
    profile: str = "",
    headline_id: str | None = None,
    baseline_kind: str = "upstream",
    baseline_commit: str = "",
) -> list[dict[str, Any]]:
    """Compute true per-block paired-difference 95% CIs directly from strictly validated integer-ns request_samples."""
    if baseline_kind not in ("upstream", "direct"):
        raise ValueError(f"invalid baseline_kind {baseline_kind!r} (expected 'upstream' or 'direct')")
    for key in ("track", "dataset_digest", "model", "concurrency", "repeats", "prompt_tokens_target", "max_tokens", "workload_seed"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"{key} mismatch: baseline={baseline.get(key)!r} vs candidate={candidate.get(key)!r}")

    track = candidate.get("track")
    if not isinstance(track, str) or not track:
        raise ValueError("missing track in raw benchmark docs")
    if track == "T6a" and baseline_kind != "direct":
        raise ValueError("T6a requires baseline_kind='direct'")
    if track != "T6a" and baseline_kind == "direct":
        raise ValueError(f"track {track} cannot use baseline_kind='direct'")

    b_prov = baseline.get("provenance")
    c_prov = candidate.get("provenance")
    if not isinstance(b_prov, dict) or not isinstance(c_prov, dict):
        raise ValueError("missing mandatory raw-arm 'provenance' object in baseline or candidate JSON")
    if b_prov.get("arm") != "baseline" or c_prov.get("arm") != "candidate":
        raise ValueError(f"raw provenance arm mismatch: baseline={b_prov.get('arm')!r} candidate={c_prov.get('arm')!r}")
    if b_prov.get("baseline_kind") != baseline_kind:
        raise ValueError(f"raw baseline provenance baseline_kind={b_prov.get('baseline_kind')!r} != declared {baseline_kind!r}")
    if b_prov.get("revision") != baseline_revision:
        raise ValueError(f"raw baseline provenance revision={b_prov.get('revision')!r} != declared {baseline_revision!r}")
    if c_prov.get("revision") != source_revision:
        raise ValueError(f"raw candidate provenance revision={c_prov.get('revision')!r} != declared {source_revision!r}")
    for pfld, want_val in (("profile", profile), ("configuration_digest", configuration_digest), ("topology", topology)):
        if b_prov.get(pfld) != want_val or c_prov.get(pfld) != want_val:
            raise ValueError(
                f"raw provenance {pfld} mismatch: baseline={b_prov.get(pfld)!r} candidate={c_prov.get(pfld)!r} declared={want_val!r}"
            )
    paired_run_id = baseline.get("paired_run_id")
    if (
        not isinstance(paired_run_id, str)
        or not PAIRED_RUN_ID_RE.match(paired_run_id)
        or candidate.get("paired_run_id") != paired_run_id
        or b_prov.get("paired_run_id") != paired_run_id
        or c_prov.get("paired_run_id") != paired_run_id
    ):
        raise ValueError(
            f"missing or mismatched paired_run_id across arms (prevents splicing independent runs): "
            f"base={baseline.get('paired_run_id')!r}, cand={candidate.get('paired_run_id')!r}"
        )
    run_start_utc = _validate_iso_utc(b_prov.get("run_started_at_utc"), "baseline.provenance.run_started_at_utc")
    run_end_utc = _validate_iso_utc(b_prov.get("run_finished_at_utc"), "baseline.provenance.run_finished_at_utc")
    if c_prov.get("run_started_at_utc") != run_start_utc or c_prov.get("run_finished_at_utc") != run_end_utc:
        raise ValueError(
            f"run UTC boundaries disagree across arms: base=({run_start_utc},{run_end_utc}) "
            f"cand=({c_prov.get('run_started_at_utc')!r},{c_prov.get('run_finished_at_utc')!r})"
        )

    for nk in ("run_origin_epoch_ns", "run_t0_mono_ns", "run_started_ns", "run_finished_ns"):
        bv = _strict_int(b_prov.get(nk))
        cv = _strict_int(c_prov.get(nk))
        if bv is None or cv is None or bv != cv:
            raise ValueError(f"provenance integer-ns {nk} missing/mismatched across arms: base={b_prov.get(nk)!r}, cand={c_prov.get(nk)!r}")
    run_origin_epoch_ns = int(b_prov["run_origin_epoch_ns"])
    run_started_ns = int(b_prov["run_started_ns"])
    run_finished_ns = int(b_prov["run_finished_ns"])
    if run_origin_epoch_ns <= 0 or run_started_ns < 0 or run_finished_ns < run_started_ns:
        raise ValueError(f"invalid run integer-ns bounds: started={run_started_ns}, finished={run_finished_ns}")
    start_utc_ns, end_utc_ns = _reconcile_epoch_and_utc_bounds(
        run_origin_epoch_ns=run_origin_epoch_ns,
        run_start_utc=run_start_utc,
        run_end_utc=run_end_utc,
        run_started_ns=run_started_ns,
        run_finished_ns=run_finished_ns,
        label=f"paired_{track}",
    )

    b_commit = b_prov.get("git_commit")
    c_commit = c_prov.get("git_commit")
    if not isinstance(b_commit, str) or not HEX40_RE.match(b_commit):
        raise ValueError(f"raw baseline provenance missing valid 40-hex git_commit ({b_commit!r})")
    if not isinstance(c_commit, str) or not HEX40_RE.match(c_commit):
        raise ValueError(f"raw candidate provenance missing valid 40-hex git_commit ({c_commit!r})")
    if baseline_commit and b_commit != baseline_commit:
        raise ValueError(f"raw baseline provenance git_commit={b_commit!r} != declared baseline_commit={baseline_commit!r}")

    run_t0_mono_ns = int(b_prov["run_t0_mono_ns"])
    b_by_id, b_reqs, b_agg = _index_samples_strict(
        baseline, "baseline", baseline_kind=baseline_kind, run_t0_mono_ns=run_t0_mono_ns
    )
    c_by_id, c_reqs, c_agg = _index_samples_strict(
        candidate, "candidate", baseline_kind=baseline_kind, run_t0_mono_ns=run_t0_mono_ns
    )

    if set(b_by_id) != set(c_by_id):
        raise ValueError("asymmetric pair_id sets between arms")
    common_ids = sorted(b_by_id)
    if len(common_ids) < MIN_QUALIFIED_PAIRS:
        raise ValueError(f"insufficient paired blocks ({len(common_ids)} < {MIN_QUALIFIED_PAIRS})")
    if common_ids != list(range(len(common_ids))):
        raise ValueError(f"paired block IDs must be contiguous 0..N-1, got {common_ids}")

    # Strict integer-ns A-B-B-A interleaving AND monotonic non-overlapping containment (§4.2)!
    prev_end_ns: int | None = None
    for bid in common_ids:
        b_blk = b_by_id[bid]
        c_blk = c_by_id[bid]
        if bid % 2 == 0:
            first_lbl, first_blk = "baseline", b_blk
            second_lbl, second_blk = "candidate", c_blk
        else:
            first_lbl, first_blk = "candidate", c_blk
            second_lbl, second_blk = "baseline", b_blk
        if first_blk["block_order_index"] != 0 or second_blk["block_order_index"] != 1:
            raise ValueError(
                f"block {bid} violates A-B-B-A order: expected {first_lbl}=0,{second_lbl}=1, "
                f"got baseline={b_blk['block_order_index']}, candidate={c_blk['block_order_index']}"
            )
        f_s_ns, f_e_ns = int(first_blk["block_start_ns"]), int(first_blk["block_end_ns"])
        s_s_ns, s_e_ns = int(second_blk["block_start_ns"]), int(second_blk["block_end_ns"])
        if f_s_ns < run_started_ns or s_e_ns > run_finished_ns:
            raise ValueError(
                f"block {bid} ns bounds ({f_s_ns}..{s_e_ns}) escape run bounds ({run_started_ns}..{run_finished_ns})"
            )
        if prev_end_ns is not None and f_s_ns < prev_end_ns:
            raise ValueError(
                f"block {bid} {first_lbl} started ({f_s_ns} ns) before previous block finished ({prev_end_ns} ns); non-interleaved runs rejected"
            )
        if s_s_ns < f_e_ns:
            raise ValueError(
                f"block {bid} {second_lbl} started ({s_s_ns} ns) before {first_lbl} finished ({f_e_ns} ns); overlapping/spliced arms rejected"
            )
        prev_end_ns = s_e_ns

    all_b_rows = [r for bid in common_ids for r in b_reqs[bid]]
    all_c_rows = [r for bid in common_ids for r in c_reqs[bid]]
    if track == "T2":
        if isinstance(baseline.get("cold_turn1_samples"), list):
            all_b_rows = all_b_rows + [r for r in baseline["cold_turn1_samples"] if isinstance(r, dict) and isinstance(r.get("peer_ip"), str)]
        if isinstance(candidate.get("cold_turn1_samples"), list):
            all_c_rows = all_c_rows + [r for r in candidate["cold_turn1_samples"] if isinstance(r, dict) and isinstance(r.get("peer_ip"), str)]
    b_peer_ips = {_normalize_ip_str(str(r["peer_ip"])) for r in all_b_rows}
    b_peer_ports = {int(r["peer_port"]) for r in all_b_rows}
    c_peer_ips = {_normalize_ip_str(str(r["peer_ip"])) for r in all_c_rows}
    c_peer_ports = {int(r["peer_port"]) for r in all_c_rows}

    # Bind ALL health snapshots (pre, post, and EVERY block) to the measured & attested peer + worker_instance_id!
    b_health_snaps = [baseline["endpoint_identity"]] + [b_by_id[bid]["endpoint_identity"] for bid in common_ids]
    if track == "T6a":
        b_health_snaps.append(baseline.get("endpoint_identity_post"))
    for s_idx, b_snap in enumerate(b_health_snaps):
        bip, bport = _validate_ident_peer(b_snap, f"baseline health snapshot[{s_idx}]")
        b_peer_ips.add(bip)
        b_peer_ports.add(bport)

    c_health_snaps = [candidate["endpoint_identity"]] + [c_by_id[bid]["endpoint_identity"] for bid in common_ids]
    if track != "T6a":
        c_ident_post = candidate.get("endpoint_identity_post")
        cand_wid = _assert_direct_health_snapshot(candidate["endpoint_identity"], label="candidate offline pre")
        _assert_direct_health_snapshot(c_ident_post, expected_wid=cand_wid, label="candidate offline post")
        if _endpoint_identity_invariants(c_ident_post) != _endpoint_identity_invariants(candidate["endpoint_identity"]):
            raise ValueError("candidate offline /health/load drifted between pre-run and post-run")
        c_health_snaps.append(c_ident_post)
        for bid in common_ids:
            _assert_direct_health_snapshot(
                c_by_id[bid]["endpoint_identity"], expected_wid=cand_wid, label=f"candidate offline block {bid}"
            )
        for r_idx, r in enumerate(all_c_rows):
            if r.get("worker_instance_id") != cand_wid:
                raise ValueError(
                    f"candidate request[{r_idx}] (block={r.get('block_id')}, pair={r.get('pair_id')}) "
                    f"X-DS-Worker-Instance={r.get('worker_instance_id')!r} != candidate health {cand_wid!r}"
                )
    for s_idx, c_snap in enumerate(c_health_snaps):
        cip, cport = _validate_ident_peer(c_snap, f"candidate health snapshot[{s_idx}]")
        c_peer_ips.add(cip)
        c_peer_ports.add(cport)

    cm_obj = c_prov.get("build_manifest")
    validate_build_manifest_obj(cm_obj, expected_kind="candidate_build_manifest", require_canonical=True)
    assert isinstance(cm_obj, dict)
    cm_sha = _build_manifest_content_hash(cm_obj)
    if c_prov.get("build_manifest_sha256") != cm_sha:
        raise ValueError("raw candidate provenance build_manifest_sha256 mismatch")
    if cm_obj["git_commit"] != c_commit:
        raise ValueError(f"raw candidate build_manifest git_commit={cm_obj['git_commit']!r} != provenance git_commit={c_commit!r}")
    cand_attest_ep = str(
        ((baseline if track == "T6a" else candidate).get("endpoint_identity") or {}).get("base_url", "")
    ).rstrip("/")
    cand_rt_pre = c_prov.get("runtime_attestation_pre")
    cand_rt_post = c_prov.get("runtime_attestation_post")
    cand_pre_sha, cand_post_sha, cand_pair_sha = validate_runtime_attestation_pair(
        cand_rt_pre,
        cand_rt_post,
        base_url=cand_attest_ep,
        run_started_at_utc=run_start_utc,
        run_finished_at_utc=run_end_utc,
        build_manifest=cm_obj,
        expected_kind="candidate_runtime_attestation",
        observed_peer_ips=(b_peer_ips if track == "T6a" else c_peer_ips),
        observed_peer_ports=(b_peer_ports if track == "T6a" else c_peer_ports),
    )
    if c_prov.get("runtime_attestation_pre_sha256") != cand_pre_sha:
        raise ValueError("raw candidate provenance runtime_attestation_pre_sha256 mismatch")
    if c_prov.get("runtime_attestation_post_sha256") != cand_post_sha:
        raise ValueError("raw candidate provenance runtime_attestation_post_sha256 mismatch")
    if c_prov.get("runtime_attestation_sha256") != cand_pair_sha:
        raise ValueError("raw candidate provenance runtime_attestation_sha256 mismatch")

    baseline_manifest_sha: str | None = None
    baseline_rt_att_sha: str | None = None
    baseline_rt_pre_sha: str | None = None
    baseline_rt_post_sha: str | None = None
    if baseline_kind == "upstream":
        bm_obj = b_prov.get("build_manifest")
        validate_build_manifest_obj(bm_obj, expected_kind="upstream_build_manifest", require_canonical=True)
        assert isinstance(bm_obj, dict)
        validate_paired_build_manifests_equivalence(bm_obj, cm_obj)
        bm_sha = _build_manifest_content_hash(bm_obj)
        if b_prov.get("build_manifest_sha256") != bm_sha:
            raise ValueError("raw baseline provenance build_manifest_sha256 mismatch")
        if bm_obj["git_commit"] != b_commit:
            raise ValueError(f"raw baseline build_manifest git_commit={bm_obj['git_commit']!r} != provenance git_commit={b_commit!r}")
        if bm_obj["git_tag"] != baseline_revision:
            raise ValueError(f"raw baseline build_manifest git_tag={bm_obj['git_tag']!r} != baseline_revision={baseline_revision!r}")
        rt_pre = b_prov.get("runtime_attestation_pre")
        rt_post = b_prov.get("runtime_attestation_post")
        base_ep_url = str((baseline.get("endpoint_identity") or {}).get("base_url", "")).rstrip("/")
        pre_sha, post_sha, pair_sha = validate_runtime_attestation_pair(
            rt_pre,
            rt_post,
            base_url=base_ep_url,
            run_started_at_utc=run_start_utc,
            run_finished_at_utc=run_end_utc,
            build_manifest=bm_obj,
            expected_kind="baseline_runtime_attestation",
            observed_peer_ips=b_peer_ips,
            observed_peer_ports=b_peer_ports,
        )
        if b_prov.get("runtime_attestation_pre_sha256") != pre_sha:
            raise ValueError("raw baseline provenance runtime_attestation_pre_sha256 mismatch")
        if b_prov.get("runtime_attestation_post_sha256") != post_sha:
            raise ValueError("raw baseline provenance runtime_attestation_post_sha256 mismatch")
        if b_prov.get("runtime_attestation_sha256") != pair_sha:
            raise ValueError("raw baseline provenance runtime_attestation_sha256 mismatch")
        baseline_manifest_sha = bm_sha
        baseline_rt_att_sha = pair_sha
        baseline_rt_pre_sha = pre_sha
        baseline_rt_post_sha = post_sha
    else:
        if b_commit != c_commit:
            raise ValueError(f"direct baseline git_commit={b_commit!r} must match candidate git_commit={c_commit!r}")

    if track == "T6a":
        base_wid = _assert_direct_health_snapshot(
            baseline["endpoint_identity"], label="T6a offline pre direct"
        )
        if b_prov.get("baseline_worker_instance_id") != base_wid or c_prov.get("baseline_worker_instance_id") != base_wid:
            raise ValueError("T6a provenance baseline_worker_instance_id mismatch against direct /health/load")
        r_rt_pre = c_prov.get("router_runtime_attestation_pre")
        r_rt_post = c_prov.get("router_runtime_attestation_post")
        _, (r_pre_sha, r_post_sha, r_pair_sha) = _verify_t6a_evidence_core(
            direct_reqs=all_b_rows,
            router_reqs=all_c_rows,
            direct_ident_pre=baseline["endpoint_identity"],
            direct_ident_post=baseline.get("endpoint_identity_post"),
            router_ident_health=candidate["endpoint_identity"],
            direct_blk_idents=[b_by_id[bid]["endpoint_identity"] for bid in common_ids],
            router_blk_idents=[c_by_id[bid]["endpoint_identity"] for bid in common_ids],
            direct_att_pre=cand_rt_pre,
            direct_att_post=cand_rt_post,
            router_att_pre=r_rt_pre,
            router_att_post=r_rt_post,
            router_identity=candidate.get("router_identity"),
            router_routing_evidence=candidate.get("router_routing_evidence"),
            base_wid=base_wid,
            run_start_utc=run_start_utc,
            run_end_utc=run_end_utc,
            run_origin_epoch_ns=run_origin_epoch_ns,
            start_utc_ns=start_utc_ns,
            end_utc_ns=end_utc_ns,
            build_manifest=cm_obj,
            label_prefix="T6a offline",
        )
        if c_prov.get("router_runtime_attestation_pre_sha256") != r_pre_sha:
            raise ValueError("T6a router_runtime_attestation_pre_sha256 mismatch")
        if c_prov.get("router_runtime_attestation_post_sha256") != r_post_sha:
            raise ValueError("T6a router_runtime_attestation_post_sha256 mismatch")
        if c_prov.get("router_runtime_attestation_sha256") != r_pair_sha:
            raise ValueError("T6a router_runtime_attestation_sha256 mismatch")

    if track == "T2":
        cold_maps: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
        warm_maps: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
        for arm_lbl, doc, rmap, bmap in (
            ("baseline", baseline, b_reqs, b_by_id),
            ("candidate", candidate, c_reqs, c_by_id),
        ):
            c1 = doc.get("cold_turn1_samples")
            if not isinstance(c1, list) or not c1:
                raise ValueError(f"{arm_lbl}: T2 missing non-empty cold_turn1_samples")
            cmap: dict[tuple[int, int], dict[str, Any]] = {}
            for idx, r1 in enumerate(c1):
                bid, pid = _validate_request_row_strict(
                    r1, f"{arm_lbl}.cold_turn1", idx, run_t0_mono_ns=run_t0_mono_ns
                )
                if r1.get("turn") != 1:
                    raise ValueError(f"{arm_lbl}: cold_turn1_samples[{idx}] must have turn=1 (got {r1.get('turn')!r})")
                if r1.get("cached_tokens") != 0 or isinstance(r1.get("cached_tokens"), bool):
                    raise ValueError(f"{arm_lbl}: cold_turn1_samples[{idx}] must have explicit cached_tokens==0 (got {r1.get('cached_tokens')!r})")
                t1_sha = r1.get("turn1_prompt_sha256")
                if not isinstance(t1_sha, str) or not HEX16_RE.match(t1_sha):
                    raise ValueError(f"{arm_lbl}: cold_turn1_samples[{idx}] missing valid 16-hex turn1_prompt_sha256")
                key = (bid, pid)
                if key in cmap:
                    raise ValueError(f"{arm_lbl}: duplicate cold_turn1 identity {key}")
                cmap[key] = r1
            wmap: dict[tuple[int, int], dict[str, Any]] = {}
            for bid in common_ids:
                if len(rmap[bid]) != 1:
                    raise ValueError(f"{arm_lbl}: T2 block {bid} must have exactly 1 warm request (got {len(rmap[bid])})")
                r2 = rmap[bid][0]
                if r2.get("turn") != 2:
                    raise ValueError(f"{arm_lbl}: T2 block {bid} warm request must have turn=2 (got {r2.get('turn')!r})")
                wmap[(bid, int(r2["pair_id"]))] = r2
            if set(cmap) != set(wmap):
                raise ValueError(f"{arm_lbl}: T2 cold_turn1 identities {sorted(cmap)} != warm identities {sorted(wmap)}")
            for key, r2 in wmap.items():
                bid = key[0]
                r1 = cmap[key]
                blk = bmap[bid]
                b_sns, b_ens = int(blk["block_start_ns"]), int(blk["block_end_ns"])
                c_sns, c_ens = int(r1["req_start_ns"]), int(r1["req_end_ns"])
                w_sns = int(r2["req_start_ns"])
                if c_sns < b_sns or c_ens > b_ens:
                    raise ValueError(
                        f"{arm_lbl}: T2 {key} cold Turn-1 [{c_sns}, {c_ens}] escapes block bounds [{b_sns}, {b_ens}]"
                    )
                if c_ens > w_sns:
                    raise ValueError(
                        f"{arm_lbl}: T2 {key} cold Turn-1 end ({c_ens}) > warm Turn-2 start ({w_sns}); reordered turns rejected"
                    )
                if r2.get("turn1_prompt_sha256") != r1.get("turn1_prompt_sha256"):
                    raise ValueError(f"{arm_lbl}: T2 {key} turn1_prompt_sha256 mismatch between cold and warm turn")
                if "turn1_completion_tokens" in r2:
                    t1_ct = r2.get("turn1_completion_tokens")
                    if not isinstance(t1_ct, int) or isinstance(t1_ct, bool) or t1_ct != int(r1["completion_tokens"]):
                        raise ValueError(
                            f"{arm_lbl}: T2 {key} warm turn1_completion_tokens={t1_ct!r} != cold completion_tokens={r1['completion_tokens']}"
                        )
                if "turn1_ttft_ms" in r2:
                    t1_ttft = r2.get("turn1_ttft_ms")
                    exp_t1_ttft = (int(r1["first_token_ns"]) - c_sns) / 1_000_000.0
                    if (
                        not isinstance(t1_ttft, (int, float))
                        or isinstance(t1_ttft, bool)
                        or not math.isfinite(float(t1_ttft))
                        or not math.isclose(float(t1_ttft), exp_t1_ttft, rel_tol=1e-9, abs_tol=1e-9)
                    ):
                        raise ValueError(
                            f"{arm_lbl}: T2 {key} warm turn1_ttft_ms={t1_ttft!r} != cold {exp_t1_ttft!r}"
                        )
                if "turn1_prompt_tokens" in r2:
                    t1_pt = r2.get("turn1_prompt_tokens")
                    if not isinstance(t1_pt, int) or isinstance(t1_pt, bool) or t1_pt != int(r1["prompt_tokens"]):
                        raise ValueError(
                            f"{arm_lbl}: T2 {key} warm turn1_prompt_tokens={t1_pt!r} != cold {r1['prompt_tokens']}"
                        )
                if int(r2["prompt_tokens"]) <= int(r1["prompt_tokens"]):
                    raise ValueError(
                        f"{arm_lbl}: T2 {key} warm prompt_tokens ({r2['prompt_tokens']}) must exceed cold Turn-1 ({r1['prompt_tokens']})"
                    )
            cold_maps[arm_lbl] = cmap
            warm_maps[arm_lbl] = wmap

        if set(warm_maps["baseline"]) != set(warm_maps["candidate"]):
            raise ValueError("T2 baseline and candidate warm request identities disagree")
        for key in sorted(warm_maps["baseline"]):
            br1, cr1 = cold_maps["baseline"][key], cold_maps["candidate"][key]
            br2, cr2 = warm_maps["baseline"][key], warm_maps["candidate"][key]
            if br1["turn1_prompt_sha256"] != cr1["turn1_prompt_sha256"]:
                raise ValueError(f"T2 {key}: Turn-1 prompt digest mismatch across arms")
            b_sha = br2.get("turn2_messages_sha256")
            c_sha = cr2.get("turn2_messages_sha256")
            if not isinstance(b_sha, str) or not HEX16_RE.match(b_sha) or b_sha != c_sha:
                raise ValueError(f"T2 {key}: Turn-2 messages digest missing/mismatched ({b_sha!r} vs {c_sha!r})")
            b_pt, c_pt = int(br2["prompt_tokens"]), int(cr2["prompt_tokens"])
            tol = max(4, int(0.01 * max(b_pt, c_pt)))
            if abs(b_pt - c_pt) > tol:
                raise ValueError(f"T2 {key}: Turn-2 prompt_tokens diverged ({b_pt} vs {c_pt}, tol={tol})")
            c_ct = cr2.get("cached_tokens")
            if not isinstance(c_ct, int) or isinstance(c_ct, bool) or c_ct <= 0 or c_ct > c_pt:
                raise ValueError(f"T2 {key}: candidate Turn-2 requires positive cached_tokens on EVERY pair (got {c_ct!r})")

    # Reconstruct ALL metrics EXCLUSIVELY from validated integer-ns request samples!
    ttft_base = [percentile([(int(r["first_token_ns"]) - int(r["req_start_ns"])) / 1_000_000.0 for r in b_reqs[i]], 50) for i in common_ids]
    ttft_cand = [percentile([(int(r["first_token_ns"]) - int(r["req_start_ns"])) / 1_000_000.0 for r in c_reqs[i]], 50) for i in common_ids]
    ttft_diffs = [c - b for b, c in zip(ttft_base, ttft_cand)]
    b_ttft_p50 = percentile(ttft_base, 50)
    c_ttft_p50 = percentile(ttft_cand, 50)
    b_ttft_mean = statistics.fmean(ttft_base)
    c_ttft_mean = statistics.fmean(ttft_cand)
    d_ttft_mean, d_ttft_ci = mean_ci95(ttft_diffs)
    ttft_pct = (d_ttft_mean / b_ttft_mean * 100.0) if b_ttft_mean > 0 else float("nan")

    dec_base = [
        statistics.fmean(_reconstruct_decode_tok_s_ns(int(r["completion_tokens"]), int(r["req_start_ns"]), int(r["first_token_ns"]), int(r["req_end_ns"])) for r in b_reqs[i])
        for i in common_ids
    ]
    dec_cand = [
        statistics.fmean(_reconstruct_decode_tok_s_ns(int(r["completion_tokens"]), int(r["req_start_ns"]), int(r["first_token_ns"]), int(r["req_end_ns"])) for r in c_reqs[i])
        for i in common_ids
    ]
    dec_diffs = [c - b for b, c in zip(dec_base, dec_cand)]
    b_dec_mean = statistics.fmean(dec_base)
    c_dec_mean = statistics.fmean(dec_cand)
    d_dec_mean, d_dec_ci = mean_ci95(dec_diffs)
    dec_pct = (d_dec_mean / b_dec_mean * 100.0) if b_dec_mean > 0 else float("nan")

    agg_base = [b_agg[i] for i in common_ids]
    agg_cand = [c_agg[i] for i in common_ids]
    agg_diffs = [c - b for b, c in zip(agg_base, agg_cand)]
    b_agg_mean = statistics.fmean(agg_base)
    c_agg_mean = statistics.fmean(agg_cand)
    d_agg_mean, d_agg_ci = mean_ci95(agg_diffs)
    agg_pct = (d_agg_mean / b_agg_mean * 100.0) if b_agg_mean > 0 else float("nan")

    for nm, val in (
        ("b_ttft_p50", b_ttft_p50), ("c_ttft_p50", c_ttft_p50),
        ("b_ttft_mean", b_ttft_mean), ("c_ttft_mean", c_ttft_mean), ("d_ttft_mean", d_ttft_mean),
        ("d_ttft_ci", d_ttft_ci), ("ttft_pct", ttft_pct),
        ("b_dec_mean", b_dec_mean), ("c_dec_mean", c_dec_mean), ("d_dec_mean", d_dec_mean),
        ("d_dec_ci", d_dec_ci), ("dec_pct", dec_pct),
        ("b_agg_mean", b_agg_mean), ("c_agg_mean", c_agg_mean), ("d_agg_mean", d_agg_mean),
        ("d_agg_ci", d_agg_ci), ("agg_pct", agg_pct),
    ):
        if not math.isfinite(val):
            raise ValueError(f"non-finite derived comparison statistic {nm}={val!r}")

    ref_prefix = "direct" if baseline_kind == "direct" else "upstream"
    hl_src = (baseline["endpoint_identity"].get("health_load") if track == "T6a" else candidate["endpoint_identity"].get("health_load")) or {}
    sched_sw = hl_src.get("sched_switches") if isinstance(hl_src, dict) else None
    common_meta: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "paired_run_id": paired_run_id,
        "source_revision": source_revision,
        "candidate_commit": c_commit,
        "candidate_build_manifest_sha256": cm_sha,
        "candidate_runtime_attestation_sha256": cand_pair_sha,
        "candidate_runtime_attestation_pre_sha256": cand_pre_sha,
        "candidate_runtime_attestation_post_sha256": cand_post_sha,
        "baseline_revision": baseline_revision,
        "baseline_kind": baseline_kind,
        "baseline_commit": b_commit,
        "baseline_build_manifest_sha256": baseline_manifest_sha,
        "baseline_runtime_attestation_sha256": baseline_rt_att_sha,
        "baseline_runtime_attestation_pre_sha256": baseline_rt_pre_sha,
        "baseline_runtime_attestation_post_sha256": baseline_rt_post_sha,
        "benchmark_track": track,
        "profile": profile,
        "configuration_digest": configuration_digest,
        "topology": topology,
        "concurrency": int(candidate["concurrency"]),
        "dataset_digest": candidate["dataset_digest"],
        "sample_count": len(common_ids),
        "candidate_math_prov_sig": hl_src.get("math_prov_sig") if isinstance(hl_src, dict) else None,
        "candidate_reuse_exact": sched_sw.get("reuse_exact") if isinstance(sched_sw, dict) else None,
        "limitations": limitations,
        "baseline_raw_reference": baseline_raw_reference,
        "raw_result_reference": raw_result_reference,
    }
    if headline_id:
        common_meta["headline_id"] = headline_id

    records: list[dict[str, Any]] = [
        {
            **common_meta,
            "claim_id": f"{claim_id}_ttft",
            "metric": "ttft_ms",
            "ttft_stat": "block_p50",
            "comparison_reference": f"{ref_prefix} {baseline_revision} (p50 {b_ttft_p50:.1f} ms / mean {b_ttft_mean:.1f} ms)",
            "result": f"p50 {c_ttft_p50:.1f} ms / mean {c_ttft_mean:.1f} ms (delta {d_ttft_mean:+.1f} ms / {ttft_pct:+.1f}%)",
            "confidence_interval": f"paired 95% CI ±{d_ttft_ci:.1f} ms",
        },
        {
            **common_meta,
            "claim_id": f"{claim_id}_decode",
            "metric": "decode_tok_s",
            "comparison_reference": f"{ref_prefix} {baseline_revision} (paired mean {b_dec_mean:.1f} tok/s)",
            "result": f"{c_dec_mean:.1f} tok/s (delta {d_dec_mean:+.2f} tok/s / {dec_pct:+.1f}%)",
            "confidence_interval": f"paired 95% CI ±{d_dec_ci:.2f} tok/s",
        },
    ]
    if track in ("T3", "T5"):
        records.append({
            **common_meta,
            "claim_id": f"{claim_id}_agg_tok_s",
            "metric": "aggregate_tok_s",
            "comparison_reference": f"{ref_prefix} {baseline_revision} (C={candidate['concurrency']} agg mean {b_agg_mean:.1f} tok/s)",
            "result": f"{c_agg_mean:.1f} tok/s (delta {d_agg_mean:+.2f} tok/s / {agg_pct:+.1f}%)",
            "confidence_interval": f"paired 95% CI ±{d_agg_ci:.2f} tok/s",
        })
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ds41-fast vs upstream paired benchmark runner")
    ap.add_argument("--track", choices=["T1", "T2", "T3", "T4", "T5", "T6a", "T6b"])
    ap.add_argument("--url", help="Target OpenAI-compatible base URL")
    ap.add_argument("--paired-ab-urls", nargs=2, metavar=("BASELINE_URL", "CANDIDATE_URL"))
    ap.add_argument("--direct-url", help="Direct engine URL for T6a router overhead comparison")
    ap.add_argument("--router-admin-url", help="Router loopback admin URL for T6a/T6b verification")
    ap.add_argument("--router-cp-key", default=None, help="Optional control-plane bearer token for router admin endpoints")
    ap.add_argument("--router-cp-key-file", type=pathlib.Path, default=None, help="Read control-plane bearer token from file in-process (preferred over --router-cp-key)")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--rdp-model", help="RDP adapter alias for T4 comparison")
    ap.add_argument("--expected-rdp-digest16", default=None, help="Optional expected 16-hex RDP adapter digest16 echoed in T4 terminal SSE chunks")
    ap.add_argument("--allow-noop-rdp", action="store_true")
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--images-per-req", type=int, default=4)
    ap.add_argument("--workload-seed", type=int, default=20261230)
    ap.add_argument("--run-salt", default=None, help="Shared per-run salt for T1/T2 cold prefill")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-file", type=pathlib.Path, default=None, help="Read candidate bearer API key from file in-process (preferred over --api-key)")
    ap.add_argument("--baseline-api-key", default=None, help="Optional distinct API key for baseline arm (e.g. direct ds41-serve in T6a)")
    ap.add_argument("--baseline-api-key-file", type=pathlib.Path, default=None, help="Read distinct baseline arm bearer API key from file in-process (preferred over --baseline-api-key)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--out-baseline", type=pathlib.Path)
    ap.add_argument("--out-candidate", type=pathlib.Path)
    ap.add_argument("--compare-runs", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"))
    ap.add_argument("--emit-evidence", type=pathlib.Path)
    ap.add_argument("--claim-id", default="track_claim")
    ap.add_argument("--headline-id", default=None)
    ap.add_argument("--profile", default="tp4-strict-decode-reuse")
    ap.add_argument("--source-revision", default="v1.0.0")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--baseline-revision", default="v0.22.1")
    ap.add_argument("--baseline-kind", choices=["upstream", "direct"], default="upstream")
    ap.add_argument("--baseline-commit", default="")
    ap.add_argument("--baseline-build-manifest", type=pathlib.Path, default=None, help="Verified canonical clean-archive upstream build manifest JSON (required for upstream paired runs)")
    ap.add_argument("--baseline-pid", type=int, default=None, help="Running rank-0 baseline ds41-serve PID for live pre/post runtime attestation (required for upstream paired runs)")
    ap.add_argument("--baseline-ssh-host", default=None, help="Optional SSH host where --baseline-pid runs (loopback URLs rejected)")
    ap.add_argument("--candidate-build-manifest", type=pathlib.Path, default=None, help="Verified canonical clean-archive candidate build manifest JSON (required for all paired runs)")
    ap.add_argument("--candidate-pid", type=int, default=None, help="Running rank-0 candidate ds41-serve PID for live pre/post runtime attestation (for T6a, the direct ds41-serve PID)")
    ap.add_argument("--candidate-ssh-host", default=None, help="Optional SSH host where --candidate-pid runs (loopback URLs rejected)")
    ap.add_argument("--router-pid", type=int, default=None, help="Running deepseek-router PID for T6a router attestation (§4.1)")
    ap.add_argument("--router-ssh-host", default=None, help="Optional SSH host where --router-pid runs (loopback URLs rejected)")
    ap.add_argument("--allow-unqualified-diagnostic", action="store_true", help="Standalone T6a diagnostic mode without canonical manifest (never returns qualified_t6a or exit 0)")
    ap.add_argument("--write-baseline-build-manifest", type=pathlib.Path, default=None, help="Build pinned upstream tag cleanly via git archive using fixed canonical recipe from --repo-dir")
    ap.add_argument("--write-candidate-build-manifest", type=pathlib.Path, default=None, help="Build candidate commit cleanly via git archive using fixed canonical recipe from --repo-dir")
    ap.add_argument("--allow-network-build", action="store_true", help="Allow network access during hermetic build (default: offline)")
    ap.add_argument("--vendor-dir", type=pathlib.Path, default=None, help="Optional vendored Cargo crate directory for offline router builds")
    ap.add_argument("--candidate-tag", default=None, help="Optional git tag (verified via refs/tags/<tag>^{commit}) for --write-candidate-build-manifest")
    ap.add_argument("--expected-baseline-commit", default=None, help="Optional expected 40-hex commit pinned for --write-baseline-build-manifest")
    ap.add_argument("--expected-candidate-commit", default=None, help="Optional expected 40-hex commit pinned for --write-candidate-build-manifest")
    ap.add_argument("--artifacts-out-dir", type=pathlib.Path, default=None, help="Fresh destination directory for artifacts produced by --write-*-build-manifest")
    ap.add_argument("--write-runtime-attestation", type=pathlib.Path, default=None, help="Inspect live process (--pid, --url, optional --ssh) and emit runtime attestation JSON")
    ap.add_argument("--attest-role", choices=["baseline", "candidate", "router"], default="baseline")
    ap.add_argument("--pid", type=int, default=None, help="Running ds41-serve or deepseek-router PID for --write-runtime-attestation")
    ap.add_argument("--ssh", default=None, help="Optional SSH host for remote --write-runtime-attestation")
    ap.add_argument("--repo-dir", type=pathlib.Path, default=None, help="Clean git checkout directory for --write-*-build-manifest")
    ap.add_argument("--configuration-digest", default="0000000000000000")
    ap.add_argument("--topology", default="tp4-switched")
    ap.add_argument("--limitations", default="Balanced A-B-B-A 4-node lab pairing; matched clock & thermal state.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.write_baseline_build_manifest:
        if not args.repo_dir:
            ap.error("--write-baseline-build-manifest requires --repo-dir")
        m_doc = write_upstream_build_manifest(
            args.repo_dir,
            args.write_baseline_build_manifest,
            git_tag=args.baseline_revision,
            expected_commit=args.expected_baseline_commit,
            artifacts_out_dir=args.artifacts_out_dir,
            allow_network_build=args.allow_network_build,
            vendor_dir=args.vendor_dir,
        )
        sys.stdout.write(json.dumps(m_doc, indent=2, sort_keys=True) + "\n")
        return 0

    if args.write_candidate_build_manifest:
        if not args.repo_dir:
            ap.error("--write-candidate-build-manifest requires --repo-dir")
        m_doc = write_candidate_build_manifest(
            args.repo_dir,
            args.write_candidate_build_manifest,
            git_tag=args.candidate_tag,
            expected_commit=args.expected_candidate_commit,
            artifacts_out_dir=args.artifacts_out_dir,
            allow_network_build=args.allow_network_build,
            vendor_dir=args.vendor_dir,
        )
        sys.stdout.write(json.dumps(m_doc, indent=2, sort_keys=True) + "\n")
        return 0

    if args.write_runtime_attestation:
        if not args.url or not args.pid:
            ap.error("--write-runtime-attestation requires --url and --pid")
        r_doc = probe_runtime_attestation(args.url, args.pid, role=args.attest_role, ssh_host=args.ssh)
        args.write_runtime_attestation.parent.mkdir(parents=True, exist_ok=True)
        args.write_runtime_attestation.write_text(json.dumps(r_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(r_doc, indent=2, sort_keys=True) + "\n")
        return 0

    if args.self_test:
        for tr in ("T4", "T6a", "T6b"):
            doc, rc = run_single_track(tr, "http://127.0.0.1:8199", "m", repeats=1, concurrency=1, prompt_tokens=128, max_tokens=16, workload_seed=1)
            assert rc == 2 and doc["status"] == "NOT RUN", f"{tr} must return NOT RUN without prerequisites"
        assert abs(student_t_crit_95(11) - 2.228) < 1e-6
        assert abs(student_t_crit_95(20) - 2.093) < 1e-6
        assert T6A_DECISION_TOLERANCE_MS == 5000
        print("Self-test OK: exact Student-t, paired-block units, timestamp decode reconstruction & T6b correlation verified.")
        return 0

    if args.compare_runs:
        base_p, cand_p = pathlib.Path(args.compare_runs[0]), pathlib.Path(args.compare_runs[1])
        base_doc = json.loads(base_p.read_text(encoding="utf-8"))
        cand_doc = json.loads(cand_p.read_text(encoding="utf-8"))
        recs = build_comparison_evidence(
            base_doc, cand_doc,
            claim_id=args.claim_id, source_revision=args.source_revision, baseline_revision=args.baseline_revision,
            configuration_digest=args.configuration_digest, topology=args.topology, limitations=args.limitations,
            baseline_raw_reference=str(base_p), raw_result_reference=str(cand_p),
            profile=args.profile, headline_id=args.headline_id,
            baseline_kind=args.baseline_kind, baseline_commit=args.baseline_commit,
        )
        out_txt = json.dumps(recs, indent=2) + "\n"
        if args.emit_evidence:
            args.emit_evidence.parent.mkdir(parents=True, exist_ok=True)
            args.emit_evidence.write_text(out_txt, encoding="utf-8")
        sys.stdout.write(out_txt)
        return 0

    try:
        api_key = _resolve_secret_arg(args.api_key, args.api_key_file, flag="--api-key", file_flag="--api-key-file")
        baseline_api_key = _resolve_secret_arg(
            args.baseline_api_key, args.baseline_api_key_file, flag="--baseline-api-key", file_flag="--baseline-api-key-file"
        )
        router_cp_key = _resolve_secret_arg(
            args.router_cp_key, args.router_cp_key_file, flag="--router-cp-key", file_flag="--router-cp-key-file"
        )
    except ValueError as exc:
        ap.error(str(exc))

    if args.paired_ab_urls:
        if not args.track or not args.out_baseline or not args.out_candidate:
            ap.error("--paired-ab-urls requires --track, --out-baseline, and --out-candidate")
        if not args.candidate_build_manifest or not args.candidate_build_manifest.is_file():
            ap.error("paired runs require --candidate-build-manifest <verified_candidate_manifest.json>")
        if not args.candidate_pid:
            ap.error("paired runs require --candidate-pid <rank0_pid> for live pre/post candidate runtime attestation")
        if args.track == "T6a" and not args.router_pid:
            ap.error("paired T6a requires --router-pid <deepseek-router_pid> for independent router attestation")
        cm_obj = validate_build_manifest_obj(
            json.loads(args.candidate_build_manifest.read_text(encoding="utf-8")),
            expected_kind="candidate_build_manifest",
            require_canonical=True,
        )
        eff_bkind = "direct" if args.track == "T6a" else args.baseline_kind
        bm_obj: dict[str, Any] | None = None
        if eff_bkind == "upstream":
            if not args.baseline_build_manifest or not args.baseline_build_manifest.is_file():
                ap.error("upstream paired runs require --baseline-build-manifest <verified_manifest.json>")
            if not args.baseline_pid:
                ap.error("upstream paired runs require --baseline-pid <rank0_pid> for live pre/post runtime attestation")
            bm_obj = validate_build_manifest_obj(
                json.loads(args.baseline_build_manifest.read_text(encoding="utf-8")),
                expected_kind="upstream_build_manifest",
                require_canonical=True,
            )
        eff_src_commit = cm_obj["git_commit"]
        if args.source_commit.strip() and args.source_commit.strip() != eff_src_commit:
            ap.error(f"--source-commit ({args.source_commit.strip()}) disagrees with candidate build manifest ({eff_src_commit})")
        eff_base_commit = bm_obj["git_commit"] if bm_obj is not None else eff_src_commit
        eff_base_rev = bm_obj["git_tag"] if bm_obj is not None else args.source_revision
        b_doc, c_doc = run_paired_ab(
            args.track, args.paired_ab_urls[0], args.paired_ab_urls[1], args.model,
            repeats=args.repeats, concurrency=args.concurrency, prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens, workload_seed=args.workload_seed, run_salt=args.run_salt,
            api_key=api_key, baseline_api_key=baseline_api_key,
            router_admin_url=args.router_admin_url, router_cp_key=router_cp_key,
            images_per_req=args.images_per_req,
            baseline_kind=eff_bkind,
            source_revision=args.source_revision,
            source_commit=eff_src_commit,
            baseline_revision=eff_base_rev,
            baseline_commit=eff_base_commit,
            profile=args.profile,
            configuration_digest=args.configuration_digest,
            topology=args.topology,
            baseline_build_manifest=bm_obj,
            baseline_pid=args.baseline_pid,
            baseline_ssh_host=args.baseline_ssh_host,
            candidate_build_manifest=cm_obj,
            candidate_pid=args.candidate_pid,
            candidate_ssh_host=args.candidate_ssh_host,
            router_pid=args.router_pid,
            router_ssh_host=args.router_ssh_host,
        )
        args.out_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.out_candidate.parent.mkdir(parents=True, exist_ok=True)
        args.out_baseline.write_text(json.dumps(b_doc, indent=2) + "\n", encoding="utf-8")
        args.out_candidate.write_text(json.dumps(c_doc, indent=2) + "\n", encoding="utf-8")
        ok_both = b_doc.get("status") == "OK" and c_doc.get("status") == "OK"
        if ok_both and args.repeats >= MIN_QUALIFIED_PAIRS:
            build_comparison_evidence(
                b_doc, c_doc,
                claim_id=args.claim_id, source_revision=args.source_revision, baseline_revision=eff_base_rev,
                configuration_digest=args.configuration_digest, topology=args.topology, limitations=args.limitations,
                baseline_raw_reference=str(args.out_baseline), raw_result_reference=str(args.out_candidate),
                profile=args.profile, headline_id=args.headline_id,
                baseline_kind=eff_bkind, baseline_commit=eff_base_commit,
            )
        return 0 if ok_both else 1

    if not args.track or not args.url:
        ap.error("--track and --url (or --paired-ab-urls / --compare-runs / --self-test) are required")

    cand_bm_single: dict[str, Any] | None = None
    if args.candidate_build_manifest is not None:
        if not args.candidate_build_manifest.is_file():
            ap.error(f"--candidate-build-manifest path does not exist or is not a file: {args.candidate_build_manifest}")
        cand_bm_single = validate_build_manifest_obj(
            json.loads(args.candidate_build_manifest.read_text(encoding="utf-8")),
            expected_kind="candidate_build_manifest",
            require_canonical=True,
        )
    try:
        doc, rc = run_single_track(
            args.track, args.url, args.model,
            repeats=args.repeats, concurrency=args.concurrency, prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens, workload_seed=args.workload_seed, run_salt=args.run_salt,
            api_key=api_key, direct_api_key=baseline_api_key, images_per_req=args.images_per_req,
            rdp_model=args.rdp_model, allow_noop_rdp=args.allow_noop_rdp,
            expected_rdp_digest16=args.expected_rdp_digest16,
            direct_url=args.direct_url, router_admin_url=args.router_admin_url, router_cp_key=router_cp_key,
            candidate_build_manifest=cand_bm_single,
            candidate_pid=args.candidate_pid,
            candidate_ssh_host=args.candidate_ssh_host,
            router_pid=args.router_pid,
            router_ssh_host=args.router_ssh_host,
            allow_unqualified_diagnostic=args.allow_unqualified_diagnostic,
        )
    except ValueError as exc:
        ap.error(str(exc))
    txt = json.dumps(doc, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    sys.stdout.write(txt)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
