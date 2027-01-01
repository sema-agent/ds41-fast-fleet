#!/usr/bin/env python3
"""Track T0: Correctness, Speculative Parity, Filtered Sampling, RDP Isolation & Multimodal Checks.

Runs deterministic qualification checks against an OpenAI-compatible ds41-fast endpoint (and
a K=0 reference endpoint for canonical profile qualification) with full field-level raw
RespRecord capture, 15-field static /health/load attestation, worker_instance_id continuity,
and deterministic raw T0 report reconstruction:
  - PASS (exit 0): every required check explicitly passed and zero checks failed.
  - FAIL (exit 1): one or more checks explicitly failed.
  - INCOMPLETE (exit 2): zero checks failed, but one or more required checks were NOT RUN / UNSUPPORTED.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import math
import pathlib
import re
import struct
import sys
import time
import tomllib
import urllib.parse
import zlib
from typing import Any, Callable

BENCH_DIR = pathlib.Path(__file__).resolve().parent
CANONICAL_SPEC_K = 5
SPEC_CHECK_ID_RE = re.compile(r"\AT0\.1_spec_k([1-9][0-9]*)_vs_k0\Z")
DISABLED_VISION_CODES: frozenset[str] = frozenset({"vision_disabled", "multimodal_disabled", "vision_not_enabled"})
DISABLED_VISION_PHRASES: frozenset[str] = frozenset({
    "vision is disabled; restart without --no-vision",
    "vision is disabled",
    "multimodal image input disabled",
    "vision not enabled",
    "vision support is disabled",
})
HEX16_RE = re.compile(r"\A[0-9a-f]{16}\Z")
HEX32_RE = re.compile(r"\A[0-9a-f]{32}\Z")
HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
SHA256_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

ALL_CHECK_IDS: frozenset[str] = frozenset({
    "T0.1_spec_k5_vs_k0",
    "T0.2_filtered_sampling",
    "T0.3_rdp_isolation",
    "T0.4_multimodal_reuse",
})

VALID_FINISH_REASONS: frozenset[str] = frozenset({"stop", "length"})

GREEDY_PROMPTS: tuple[str, ...] = (
    "List the first 12 prime numbers separated by commas, with no extra commentary.",
    "Write a concise Python function implementing binary search on a sorted list of integers.",
    "Explain the difference between TCP and RDMA RoCEv2 in three short bullet points.",
)

PROFILE_REQUIRED_CHECKS: dict[str, tuple[str, ...]] = {
    "tp4-strict-cold": ("T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling"),
    "tp4-strict-decode-reuse": ("T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling", "T0.4_multimodal_reuse"),
    "tp4-low-ttft-ced128": ("T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling", "T0.4_multimodal_reuse"),
}

STATIC_TOP_FIELDS: tuple[str, ...] = (
    "math_prov_sig",
    "max_slots",
    "rdp_allow",
    "rdp_selector_contract",
)

STATIC_SWITCH_BOOL_FIELDS: tuple[str, ...] = (
    "early_done",
    "late_pause",
    "nested_prefill_enabled",
)

STATIC_SWITCH_INT_FIELDS: tuple[str, ...] = (
    "admit_ms",
    "pf_yield_new",
    "pf_merge",
    "slice",
    "reuse_exact",
)

STATIC_SWITCH_FLOAT_FIELDS: tuple[str, ...] = (
    "bgate_a",
    "bgate_b",
    "pf_yield_ms",
)

ALL_STATIC_SWITCH_FIELDS: tuple[str, ...] = (
    STATIC_SWITCH_BOOL_FIELDS + STATIC_SWITCH_INT_FIELDS + STATIC_SWITCH_FLOAT_FIELDS
)


def _normalize_ip_str(raw: str) -> str:
    addr = ipaddress.ip_address(raw.strip())
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(addr)


def _strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def _strict_pos_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return None


def _strict_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return None


def _report_content_hash(doc: dict[str, Any]) -> str:
    stable = {k: v for k, v in doc.items() if k != "content_sha256"}
    return hashlib.sha256((json.dumps(stable, indent=2, sort_keys=True) + "\n").encode("utf-8")).hexdigest()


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


def load_t0_profile_specs(headline_path: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    hp = headline_path or (BENCH_DIR / "headline.toml")
    if not hp.is_file():
        raise ValueError(f"headline.toml not found: {hp}")
    matrix = tomllib.loads(hp.read_text(encoding="utf-8"))
    raw_profiles = matrix.get("t0_profiles")
    if not isinstance(raw_profiles, dict):
        raise ValueError("headline.toml missing [t0_profiles] section")
    specs: dict[str, dict[str, Any]] = {}
    for prof, spec in raw_profiles.items():
        if prof not in PROFILE_REQUIRED_CHECKS:
            raise ValueError(f"headline.toml unknown t0_profiles entry {prof!r}")
        validate_profile_spec(prof, spec)
        specs[prof] = spec
    for prof in PROFILE_REQUIRED_CHECKS:
        if prof not in specs:
            raise ValueError(f"headline.toml missing [t0_profiles.{prof}]")
    return specs


def validate_profile_spec(profile: str, spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"t0_profiles.{profile} must be an object")
    if not isinstance(spec.get("require_rdp_isolation"), bool):
        raise ValueError(f"t0_profiles.{profile} missing bool require_rdp_isolation")
    if not isinstance(spec.get("math_prov_sig"), str) or not spec["math_prov_sig"].strip():
        raise ValueError(f"t0_profiles.{profile} missing math_prov_sig")
    if _strict_pos_int(spec.get("max_slots")) is None:
        raise ValueError(f"t0_profiles.{profile} invalid max_slots")
    if spec.get("rdp_selector_contract") != 2 or isinstance(spec.get("rdp_selector_contract"), bool):
        raise ValueError(f"t0_profiles.{profile} rdp_selector_contract must equal 2")
    allow = spec.get("rdp_allow")
    if not isinstance(allow, list) or not allow or any(_strict_finite_float(x) is None for x in allow):
        raise ValueError(f"t0_profiles.{profile} invalid rdp_allow")
    for bk in STATIC_SWITCH_BOOL_FIELDS:
        if not isinstance(spec.get(bk), bool):
            raise ValueError(f"t0_profiles.{profile} missing bool {bk}")
    for ik in STATIC_SWITCH_INT_FIELDS:
        if _strict_nonneg_int(spec.get(ik)) is None:
            raise ValueError(f"t0_profiles.{profile} missing non-neg int {ik}")
    if spec["reuse_exact"] not in (0, 1):
        raise ValueError(f"t0_profiles.{profile} reuse_exact must be 0 or 1")
    for fk in STATIC_SWITCH_FLOAT_FIELDS:
        if _strict_finite_float(spec.get(fk)) is None:
            raise ValueError(f"t0_profiles.{profile} missing finite float {fk}")
    return spec


def http_json_with_peer(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, str], Any, tuple[str, int]]:
    """Execute HTTP/HTTPS JSON request without following 3xx redirects, returning exact connected (peer_ip, peer_port)."""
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
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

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

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    try:
        parsed_body = json.loads(raw_text)
    except Exception:
        parsed_body = {"raw_error": raw_text}
    return status, hdrs, parsed_body, (peer_ip, peer_port)


def post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    status, _hdrs, body, _peer = post_json_with_peer(url, payload, api_key=api_key, timeout=timeout)
    return status, body


def post_json_with_peer(
    url: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, str], dict[str, Any], tuple[str, int]]:
    status, hdrs, body, peer = http_json_with_peer("POST", url, payload=payload, api_key=api_key, timeout=timeout)
    if not isinstance(body, dict):
        body = {"raw_body": body}
    return status, hdrs, body, peer


def make_test_png_b64(width: int = 544, height: int = 544, seed_byte: int = 42) -> str:
    """Create a valid compressed RGB PNG in pure Python stdlib."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes([(seed_byte + i * 7) & 0xFF for i in range(width * 3)])
    idat = zlib.compress(row * height, level=1)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def extract_structured_response(resp: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Strictly validate response schema, terminal reason (`stop`/`length`), and positive usage counts (H-11)."""
    if not isinstance(resp, dict):
        return False, {"error": "response_not_object"}
    if resp.get("error") is not None:
        return False, {"error": "top_level_error_present"}
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, {"error": "missing_choices"}
    c0 = choices[0]
    if not isinstance(c0, dict):
        return False, {"error": "malformed_choice"}
    msg = c0.get("message")
    if not isinstance(msg, dict):
        return False, {"error": "missing_message"}
    reasoning = msg.get("reasoning_content")
    content = msg.get("content")
    reasoning_s = reasoning if isinstance(reasoning, str) else ""
    content_s = content if isinstance(content, str) else ""
    finish_reason = c0.get("finish_reason")
    if finish_reason not in VALID_FINISH_REASONS:
        return False, {"error": "invalid_finish_reason", "finish_reason": finish_reason}
    if not reasoning_s and not content_s:
        return False, {"error": "empty_generated_output", "finish_reason": finish_reason}
    usage = resp.get("usage")
    if not isinstance(usage, dict):
        return False, {"error": "missing_usage_object"}
    comp_tokens = _strict_nonneg_int(usage.get("completion_tokens"))
    if comp_tokens is None or comp_tokens <= 0:
        return False, {"error": "missing_or_zero_completion_tokens", "completion_tokens": usage.get("completion_tokens")}
    prompt_tokens = _strict_nonneg_int(usage.get("prompt_tokens"))
    if "prompt_tokens" in usage and (prompt_tokens is None or prompt_tokens <= 0):
        return False, {"error": "invalid_or_zero_prompt_tokens", "prompt_tokens": usage.get("prompt_tokens")}
    ptd = usage.get("prompt_tokens_details")
    cached_tokens = _strict_nonneg_int(ptd.get("cached_tokens")) if isinstance(ptd, dict) else None
    if isinstance(ptd, dict) and "cached_tokens" in ptd and cached_tokens is None:
        return False, {"error": "invalid_cached_tokens", "cached_tokens": ptd.get("cached_tokens")}
    if prompt_tokens is not None and cached_tokens is not None and cached_tokens > prompt_tokens:
        return False, {
            "error": "cached_tokens_exceeds_prompt_tokens",
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
        }
    return True, {
        "reasoning": reasoning_s,
        "content": content_s,
        "finish_reason": finish_reason,
        "completion_tokens": comp_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
    }


RDP_ECHO_KEYS: frozenset[str] = frozenset({"lambda", "alias", "digest16", "phase"})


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


def verify_t03_rdp_tiers(
    base_before: dict[str, Any],
    rdp_run: dict[str, Any],
    base_after: dict[str, Any],
    *,
    expected_rdp_digest16: str | None = None,
) -> tuple[bool, str | None]:
    """Verify authoritative frontend RDP echo across [base_before(0), rdp_run(1), base_after(0)]."""
    if expected_rdp_digest16 is not None:
        if not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16):
            return False, f"invalid expected_rdp_digest16={expected_rdp_digest16!r}"

    for label, rec in (("base_before", base_before), ("base_after", base_after)):
        if "rdp" not in rec or rec["rdp"] is None:
            return False, f"{label} missing authoritative 'rdp' echo"
        try:
            rdp = validate_rdp_echo(rec["rdp"])
        except ValueError as exc:
            return False, f"{label} invalid 'rdp' echo: {exc}"
        if rdp["lambda"] != 0:
            return False, f"{label} expected rdp.lambda==0, got {rdp['lambda']!r}"
        if rdp["alias"] is not False:
            return False, f"{label} expected rdp.alias==False, got {rdp['alias']!r}"
        if rdp["digest16"] is not None:
            return False, f"{label} expected rdp.digest16==None, got {rdp['digest16']!r}"
        if rdp["phase"] != "done":
            return False, f"{label} expected rdp.phase=='done', got {rdp['phase']!r}"

    if "rdp" not in rdp_run or rdp_run["rdp"] is None:
        return False, "rdp_run missing authoritative 'rdp' echo"
    try:
        rdp_mid = validate_rdp_echo(rdp_run["rdp"])
    except ValueError as exc:
        return False, f"rdp_run invalid 'rdp' echo: {exc}"
    if rdp_mid["lambda"] != 1:
        return False, f"rdp_run expected rdp.lambda==1, got {rdp_mid['lambda']!r}"
    if rdp_mid["phase"] != "done":
        return False, f"rdp_run expected rdp.phase=='done', got {rdp_mid['phase']!r}"
    mid_digest = rdp_mid["digest16"]
    if not isinstance(mid_digest, str) or not HEX16_RE.match(mid_digest):
        return False, f"rdp_run expected valid 16-hex rdp.digest16, got {mid_digest!r}"
    if expected_rdp_digest16 is not None and mid_digest != expected_rdp_digest16:
        return False, f"rdp_run rdp.digest16={mid_digest!r} != expected {expected_rdp_digest16!r}"

    return True, None


def _build_resp_record(
    status: int,
    headers: dict[str, str],
    body: dict[str, Any],
    peer: tuple[str, int],
) -> tuple[bool, dict[str, Any]]:
    ok, fields = extract_structured_response(body)
    if not ok:
        return False, fields
    if fields.get("prompt_tokens") is None:
        return False, {"error": "missing_prompt_tokens"}
    hdr_wid = headers.get("x-ds-worker-instance", "").strip()
    if not HEX32_RE.match(hdr_wid):
        return False, {"error": f"missing_or_invalid_x_ds_worker_instance({hdr_wid!r})"}
    r_bytes = fields["reasoning"].encode("utf-8")
    c_bytes = fields["content"].encode("utf-8")
    rec: dict[str, Any] = {
        "http_status": int(status),
        "peer": [peer[0], int(peer[1])],
        "worker_instance_id": hdr_wid,
        "reasoning_sha256": hashlib.sha256(r_bytes).hexdigest(),
        "reasoning_len": len(r_bytes),
        "content_sha256": hashlib.sha256(c_bytes).hexdigest(),
        "content_len": len(c_bytes),
        "finish_reason": fields["finish_reason"],
        "prompt_tokens": int(fields["prompt_tokens"]),
        "completion_tokens": int(fields["completion_tokens"]),
        "cached_tokens": fields["cached_tokens"],
    }
    if "rdp" in body:
        try:
            rec["rdp"] = validate_rdp_echo(body["rdp"])
        except ValueError as exc:
            return False, {"error": f"invalid_rdp_echo({exc})"}
    return True, rec


def validate_resp_record(
    rec: Any,
    *,
    expected_peer: tuple[str, int] | list[Any],
    expected_worker_instance_id: str,
    require_cached_tokens: bool = False,
) -> dict[str, Any]:
    """Validate strict RespRecord invariants and per-endpoint incarnation continuity."""
    if not isinstance(rec, dict):
        raise ValueError("RespRecord must be a JSON object")
    if rec.get("http_status") != 200 or isinstance(rec.get("http_status"), bool):
        raise ValueError(f"RespRecord http_status must be 200, got {rec.get('http_status')!r}")
    peer = rec.get("peer")
    exp_peer = [_normalize_ip_str(str(expected_peer[0])), int(expected_peer[1])]
    if (
        not isinstance(peer, list)
        or len(peer) != 2
        or not isinstance(peer[0], str)
        or isinstance(peer[1], bool)
        or not isinstance(peer[1], int)
        or [_normalize_ip_str(peer[0]), peer[1]] != exp_peer
    ):
        raise ValueError(f"RespRecord peer={peer!r} != expected {exp_peer!r}")
    wid = rec.get("worker_instance_id")
    if not isinstance(wid, str) or not HEX32_RE.match(wid) or wid != expected_worker_instance_id:
        raise ValueError(
            f"RespRecord worker_instance_id={wid!r} != expected {expected_worker_instance_id!r}"
        )
    if rec.get("finish_reason") not in VALID_FINISH_REASONS:
        raise ValueError(f"RespRecord invalid finish_reason={rec.get('finish_reason')!r}")

    for sha_k, len_k in (("reasoning_sha256", "reasoning_len"), ("content_sha256", "content_len")):
        sv = rec.get(sha_k)
        lv = _strict_nonneg_int(rec.get(len_k))
        if not isinstance(sv, str) or not HEX64_RE.match(sv):
            raise ValueError(f"RespRecord invalid {sha_k}={sv!r}")
        if lv is None:
            raise ValueError(f"RespRecord invalid {len_k}={rec.get(len_k)!r}")
        if (lv == 0) != (sv == SHA256_EMPTY):
            raise ValueError(f"RespRecord inconsistent {len_k}={lv} vs {sha_k}={sv!r}")
    if int(rec["reasoning_len"]) <= 0 and int(rec["content_len"]) <= 0:
        raise ValueError("RespRecord violates non-empty output invariant (reasoning_len == 0 and content_len == 0)")

    pt = _strict_pos_int(rec.get("prompt_tokens"))
    ct = _strict_pos_int(rec.get("completion_tokens"))
    if pt is None or ct is None:
        raise ValueError(
            f"RespRecord requires positive int prompt_tokens ({rec.get('prompt_tokens')!r}) "
            f"and completion_tokens ({rec.get('completion_tokens')!r})"
        )
    cached = rec.get("cached_tokens")
    if require_cached_tokens:
        c_int = _strict_nonneg_int(cached)
        if c_int is None or c_int > pt:
            raise ValueError(f"RespRecord requires valid cached_tokens in [0, {pt}], got {cached!r}")
    else:
        if cached is not None:
            c_int = _strict_nonneg_int(cached)
            if c_int is None or c_int > pt:
                raise ValueError(f"RespRecord invalid cached_tokens={cached!r} for prompt_tokens={pt}")
    if "rdp" in rec:
        validate_rdp_echo(rec["rdp"])
    return rec


def _canonical_endpoint_key(url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(url.strip())
    scheme = (parsed.scheme or "http").lower()
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        host = "__loopback__"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path.rstrip("/")
    return (scheme, host, port, path)


def _validate_health_load_snapshot_raw(
    data: Any,
    hdrs: dict[str, str],
    peer: tuple[str, int],
) -> tuple[bool, dict[str, Any]]:
    if not isinstance(data, dict):
        return False, {"error": "non-object /health/load payload"}
    if data.get("schema_version") != 2 or data.get("engine_stats") != "live":
        return False, {
            "error": "stale_or_unsupported_health_load",
            "schema_version": data.get("schema_version"),
            "engine_stats": data.get("engine_stats"),
        }
    if data.get("maint") is True:
        return False, {"error": "target_in_maintenance_hold"}
    wid = data.get("worker_instance_id")
    hdr_wid = hdrs.get("x-ds-worker-instance", "").strip()
    if not isinstance(wid, str) or not HEX32_RE.match(wid):
        return False, {"error": f"invalid /health/load worker_instance_id={wid!r}"}
    if hdr_wid != wid:
        return False, {
            "error": "worker_instance_id_header_mismatch",
            "body_worker_instance_id": wid,
            "header_worker_instance_id": hdr_wid,
        }
    max_slots = _strict_pos_int(data.get("max_slots"))
    if max_slots is None:
        return False, {"error": f"invalid /health/load max_slots={data.get('max_slots')!r}"}
    math_prov = data.get("math_prov_sig")
    if not isinstance(math_prov, str) or not math_prov.strip():
        return False, {"error": f"invalid /health/load math_prov_sig={math_prov!r}"}
    rdp_contract = data.get("rdp_selector_contract")
    if rdp_contract != 2 or isinstance(rdp_contract, bool):
        return False, {"error": f"invalid rdp_selector_contract={rdp_contract!r} (expected 2)"}
    raw_allow = data.get("rdp_allow")
    if not isinstance(raw_allow, list) or not raw_allow:
        return False, {"error": f"missing or empty /health/load rdp_allow={raw_allow!r}"}
    rdp_allow: list[float] = []
    for x in raw_allow:
        fx = _strict_finite_float(x)
        if fx is None:
            return False, {"error": f"non-numeric rdp_allow entry {x!r}"}
        rdp_allow.append(fx)
    sw = data.get("sched_switches")
    if not isinstance(sw, dict):
        return False, {"error": "missing sched_switches in /health/load"}
    admit_k = _strict_nonneg_int(sw.get("admit_k"))
    if admit_k is None:
        return False, {"error": f"invalid sched_switches.admit_k={sw.get('admit_k')!r}"}
    if not isinstance(sw.get("copy"), bool):
        return False, {"error": f"invalid sched_switches.copy={sw.get('copy')!r}"}
    for bk in STATIC_SWITCH_BOOL_FIELDS:
        if not isinstance(sw.get(bk), bool):
            return False, {"error": f"invalid sched_switches.{bk}={sw.get(bk)!r}"}
    for ik in STATIC_SWITCH_INT_FIELDS:
        if _strict_nonneg_int(sw.get(ik)) is None:
            return False, {"error": f"invalid sched_switches.{ik}={sw.get(ik)!r}"}
    if sw["reuse_exact"] not in (0, 1):
        return False, {"error": f"invalid sched_switches.reuse_exact={sw['reuse_exact']!r}"}
    for fk in STATIC_SWITCH_FLOAT_FIELDS:
        if _strict_finite_float(sw.get(fk)) is None:
            return False, {"error": f"invalid sched_switches.{fk}={sw.get(fk)!r}"}

    sw_clean: dict[str, Any] = {
        "admit_k": admit_k,
        "copy": sw["copy"],
    }
    for bk in STATIC_SWITCH_BOOL_FIELDS:
        sw_clean[bk] = sw[bk]
    for ik in STATIC_SWITCH_INT_FIELDS:
        sw_clean[ik] = int(sw[ik])
    for fk in STATIC_SWITCH_FLOAT_FIELDS:
        sw_clean[fk] = float(sw[fk])
    if "pf_merge_held" in sw:
        sw_clean["pf_merge_held"] = sw["pf_merge_held"]

    return True, {
        "peer": [peer[0], int(peer[1])],
        "worker_instance_id": wid,
        "admit_k": admit_k,
        "engine_gen": data.get("engine_gen"),
        "frontend": data.get("frontend"),
        "math_prov_sig": math_prov,
        "max_slots": max_slots,
        "rdp_allow": rdp_allow,
        "rdp_selector_contract": int(rdp_contract),
        "sched_switches": sw_clean,
    }


def probe_effective_spec_k(base_url: str, api_key: str | None = None, timeout: float = 10.0) -> tuple[bool, dict[str, Any]]:
    """Query live /health/load via peer-bound HTTP (rejecting 3xx) and extract full 15-field static attestation."""
    url = f"{base_url.rstrip('/')}/health/load"
    try:
        status, hdrs, data, peer = http_json_with_peer("GET", url, api_key=api_key, timeout=timeout)
    except Exception as exc:
        return False, {"error": str(exc)[:160]}
    if status != 200:
        return False, {"error": f"HTTP {status}"}
    return _validate_health_load_snapshot_raw(data, hdrs, peer)


def _validate_attested_snapshot_against_profile(
    snap: Any,
    profile_spec: dict[str, Any],
    *,
    role: str,
    expected_admit_k: int,
    expected_copy: bool | None,
) -> dict[str, Any]:
    if not isinstance(snap, dict):
        raise ValueError(f"{role} /health/load snapshot must be an object")
    peer = snap.get("peer")
    if (
        not isinstance(peer, list)
        or len(peer) != 2
        or not isinstance(peer[0], str)
        or isinstance(peer[1], bool)
        or not isinstance(peer[1], int)
        or not (1 <= peer[1] <= 65535)
    ):
        raise ValueError(f"{role} snapshot invalid peer={peer!r}")
    _normalize_ip_str(peer[0])
    wid = snap.get("worker_instance_id")
    if not isinstance(wid, str) or not HEX32_RE.match(wid):
        raise ValueError(f"{role} snapshot invalid worker_instance_id={wid!r}")
    if snap.get("math_prov_sig") != profile_spec["math_prov_sig"]:
        raise ValueError(
            f"{role} math_prov_sig={snap.get('math_prov_sig')!r} != profile {profile_spec['math_prov_sig']!r}"
        )
    if snap.get("max_slots") != profile_spec["max_slots"] or isinstance(snap.get("max_slots"), bool):
        raise ValueError(f"{role} max_slots={snap.get('max_slots')!r} != profile {profile_spec['max_slots']!r}")
    if snap.get("rdp_selector_contract") != profile_spec["rdp_selector_contract"] or isinstance(
        snap.get("rdp_selector_contract"), bool
    ):
        raise ValueError(f"{role} rdp_selector_contract={snap.get('rdp_selector_contract')!r} != 2")
    raw_allow = snap.get("rdp_allow")
    if not isinstance(raw_allow, list) or not raw_allow:
        raise ValueError(f"{role} missing rdp_allow")
    allow_floats = [_strict_finite_float(x) for x in raw_allow]
    if any(x is None for x in allow_floats):
        raise ValueError(f"{role} invalid rdp_allow={raw_allow!r}")
    if [float(x) for x in allow_floats if x is not None] != [float(x) for x in profile_spec["rdp_allow"]]:
        raise ValueError(f"{role} rdp_allow={raw_allow!r} != profile {profile_spec['rdp_allow']!r}")

    sw = snap.get("sched_switches")
    if not isinstance(sw, dict):
        raise ValueError(f"{role} snapshot missing sched_switches")
    admit_k = _strict_nonneg_int(sw.get("admit_k"))
    if admit_k != expected_admit_k:
        raise ValueError(f"{role} sched_switches.admit_k={sw.get('admit_k')!r} != expected {expected_admit_k}")
    copy_v = sw.get("copy")
    if not isinstance(copy_v, bool):
        raise ValueError(f"{role} sched_switches.copy must be bool, got {copy_v!r}")
    if expected_copy is not None and copy_v is not expected_copy:
        raise ValueError(f"{role} sched_switches.copy={copy_v!r} != expected {expected_copy!r}")
    for bk in STATIC_SWITCH_BOOL_FIELDS:
        if sw.get(bk) is not profile_spec[bk]:
            raise ValueError(f"{role} sched_switches.{bk}={sw.get(bk)!r} != profile {profile_spec[bk]!r}")
    for ik in STATIC_SWITCH_INT_FIELDS:
        val = sw.get(ik)
        if not isinstance(val, int) or isinstance(val, bool) or val != profile_spec[ik]:
            raise ValueError(f"{role} sched_switches.{ik}={val!r} != profile {profile_spec[ik]!r}")
    for fk in STATIC_SWITCH_FLOAT_FIELDS:
        fv = _strict_finite_float(sw.get(fk))
        if fv is None or fv != float(profile_spec[fk]):
            raise ValueError(f"{role} sched_switches.{fk}={sw.get(fk)!r} != profile {profile_spec[fk]!r}")
    return snap


def _spec_parity_check_id(expected_spec_k: int) -> str:
    if isinstance(expected_spec_k, int) and not isinstance(expected_spec_k, bool) and expected_spec_k > 0:
        return f"T0.1_spec_k{expected_spec_k}_vs_k0"
    return "T0.1_spec_k5_vs_k0"


def check_spec_parity(
    cand_url: str,
    ref_k0_url: str | None,
    model: str,
    api_key: str | None,
    *,
    ref_api_key: str | None = None,
    expected_spec_k: int = CANONICAL_SPEC_K,
    cand_pre: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_id = _spec_parity_check_id(expected_spec_k)
    is_canonical_k = (
        isinstance(expected_spec_k, int)
        and not isinstance(expected_spec_k, bool)
        and expected_spec_k == CANONICAL_SPEC_K
    )
    if not ref_k0_url:
        return {
            "id": check_id,
            "status": "NOT RUN",
            "skipped": True,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": f"Provide --ref-k0-url to verify greedy K={expected_spec_k} vs K=0 exact output equivalence.",
        }
    if not isinstance(expected_spec_k, int) or isinstance(expected_spec_k, bool) or expected_spec_k <= 0:
        return {
            "id": "T0.1_spec_k5_vs_k0",
            "status": "FAIL",
            "skipped": False,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": False,
            "detail": f"invalid expected_spec_k={expected_spec_k!r} (must be positive integer)",
        }
    if _canonical_endpoint_key(cand_url) == _canonical_endpoint_key(ref_k0_url):
        return {
            "id": check_id,
            "status": "FAIL",
            "skipped": False,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": f"candidate ({cand_url}) and ref_k0 ({ref_k0_url}) must be distinct endpoints",
        }
    eff_ref_key = ref_api_key if ref_api_key is not None else api_key
    if cand_pre is None:
        ok_cp, cand_pre_snap = probe_effective_spec_k(cand_url, api_key)
    else:
        ok_cp, cand_pre_snap = True, cand_pre
    ok_rp, ref_pre = probe_effective_spec_k(ref_k0_url, eff_ref_key)
    if not ok_cp or not ok_rp:
        return {
            "id": check_id,
            "status": "NOT RUN",
            "skipped": True,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": "Cannot verify live effective sched_switches.admit_k on both endpoints; canonical parity is unverifiable.",
            "cand_pre_probe": cand_pre_snap,
            "ref_pre_probe": ref_pre,
        }
    if cand_pre_snap["admit_k"] != expected_spec_k or ref_pre["admit_k"] != 0:
        return {
            "id": check_id,
            "status": "FAIL",
            "skipped": False,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": (
                f"pre-run effective speculative depth mismatch: candidate admit_k={cand_pre_snap['admit_k']} "
                f"(expected {expected_spec_k}), reference admit_k={ref_pre['admit_k']} (expected 0)"
            ),
            "cand_admit_k_pre": cand_pre_snap["admit_k"],
            "ref_admit_k_pre": ref_pre["admit_k"],
            "ref_pre": ref_pre,
        }

    mismatches = 0
    details: list[dict[str, Any]] = []
    prompt_records: list[dict[str, Any]] = []
    for idx, prompt in enumerate(GREEDY_PROMPTS):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 12345 + idx,
            "max_tokens": 96,
            "reasoning_effort": "none",
        }
        try:
            sc_c, h_c, r_c, p_c = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", body, api_key)
            sc_r, h_r, r_r, p_r = post_json_with_peer(f"{ref_k0_url.rstrip('/')}/v1/chat/completions", body, eff_ref_key)
        except Exception as exc:
            mismatches += 1
            details.append({"prompt_idx": idx, "error": str(exc)[:160]})
            continue
        if sc_c != 200 or sc_r != 200:
            mismatches += 1
            details.append({"prompt_idx": idx, "cand_status": sc_c, "ref_status": sc_r})
            continue
        ok_c, rec_c = _build_resp_record(sc_c, h_c, r_c, p_c)
        ok_r, rec_r = _build_resp_record(sc_r, h_r, r_r, p_r)
        if not ok_c or not ok_r:
            mismatches += 1
            details.append({"prompt_idx": idx, "cand_valid": ok_c, "ref_valid": ok_r, "cand_err": rec_c, "ref_err": rec_r})
            continue
        prompt_records.append({"prompt_idx": idx, "cand": rec_c, "ref": rec_r})
        if (
            rec_c["reasoning_sha256"] != rec_r["reasoning_sha256"]
            or rec_c["content_sha256"] != rec_r["content_sha256"]
            or rec_c["finish_reason"] != rec_r["finish_reason"]
            or rec_c["completion_tokens"] != rec_r["completion_tokens"]
        ):
            mismatches += 1
            details.append({
                "prompt_idx": idx,
                "cand_content_sha": rec_c["content_sha256"][:16],
                "ref_content_sha": rec_r["content_sha256"][:16],
                "cand_reasoning_sha": rec_c["reasoning_sha256"][:16],
                "ref_reasoning_sha": rec_r["reasoning_sha256"][:16],
                "finish_reasons": [rec_c["finish_reason"], rec_r["finish_reason"]],
                "completion_tokens": [rec_c["completion_tokens"], rec_r["completion_tokens"]],
            })

    ok_cpost, cand_post = probe_effective_spec_k(cand_url, api_key)
    ok_rpost, ref_post = probe_effective_spec_k(ref_k0_url, eff_ref_key)
    if not ok_cpost or not ok_rpost:
        return {
            "id": check_id,
            "status": "FAIL",
            "skipped": False,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": "post-run /health/load sched_switches.admit_k probe failed",
            "cand_post_probe": cand_post,
            "ref_post_probe": ref_post,
            "ref_pre": ref_pre,
            "prompts": prompt_records,
        }
    if cand_post["admit_k"] != expected_spec_k or ref_post["admit_k"] != 0:
        return {
            "id": check_id,
            "status": "FAIL",
            "skipped": False,
            "requested_spec_k": expected_spec_k,
            "canonical_spec_k": is_canonical_k,
            "detail": (
                f"post-run effective speculative depth drifted: candidate admit_k={cand_post['admit_k']} "
                f"(expected {expected_spec_k}), reference admit_k={ref_post['admit_k']} (expected 0)"
            ),
            "cand_admit_k_pre": cand_pre_snap["admit_k"],
            "cand_admit_k_post": cand_post["admit_k"],
            "ref_admit_k_pre": ref_pre["admit_k"],
            "ref_admit_k_post": ref_post["admit_k"],
            "ref_pre": ref_pre,
            "ref_post": ref_post,
            "prompts": prompt_records,
        }

    return {
        "id": check_id,
        "status": "PASS" if (mismatches == 0 and len(prompt_records) == len(GREEDY_PROMPTS)) else "FAIL",
        "skipped": False,
        "requested_spec_k": expected_spec_k,
        "canonical_spec_k": is_canonical_k,
        "prompts_tested": len(GREEDY_PROMPTS),
        "mismatches": mismatches,
        "cand_admit_k_pre": cand_pre_snap["admit_k"],
        "cand_admit_k_post": cand_post["admit_k"],
        "ref_admit_k_pre": ref_pre["admit_k"],
        "ref_admit_k_post": ref_post["admit_k"],
        "ref_pre": ref_pre,
        "ref_post": ref_post,
        "prompts": prompt_records,
        "scope_note": "HTTP API text/field/usage parity with verified pre/post live sched_switches.admit_k; combine with `make test-host` for kernel-level 0-ULP checks.",
        "details": details,
    }


def check_filtered_sampling(cand_url: str, model: str, api_key: str | None) -> dict[str, Any]:
    """Verify deterministic repeatability under top_p / top_k / min_p with fixed seed."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Give four short facts about the Blackwell GPU architecture."}],
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "seed": 20261230,
        "max_tokens": 64,
        "reasoning_effort": "none",
    }
    try:
        sc1, h1, r1, p1 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", body, api_key)
        sc2, h2, r2, p2 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", body, api_key)
    except Exception as exc:
        return {"id": "T0.2_filtered_sampling", "status": "FAIL", "skipped": False, "detail": str(exc)[:160]}
    if sc1 != 200 or sc2 != 200:
        return {"id": "T0.2_filtered_sampling", "status": "FAIL", "skipped": False, "http_codes": [sc1, sc2]}
    ok1, rec1 = _build_resp_record(sc1, h1, r1, p1)
    ok2, rec2 = _build_resp_record(sc2, h2, r2, p2)
    if not ok1 or not ok2:
        return {"id": "T0.2_filtered_sampling", "status": "FAIL", "skipped": False, "valid": [ok1, ok2], "errors": [rec1, rec2]}
    exact = (
        rec1["reasoning_sha256"] == rec2["reasoning_sha256"]
        and rec1["content_sha256"] == rec2["content_sha256"]
        and rec1["finish_reason"] == rec2["finish_reason"]
        and rec1["completion_tokens"] == rec2["completion_tokens"]
    )
    return {
        "id": "T0.2_filtered_sampling",
        "status": "PASS" if exact else "FAIL",
        "skipped": False,
        "runs": [rec1, rec2],
        "content_len": rec1["content_len"],
        "completion_tokens": rec1["completion_tokens"],
        "deterministic_match": exact,
    }


def check_rdp_isolation(
    cand_url: str,
    model: str,
    rdp_model: str | None,
    api_key: str | None,
    *,
    allow_noop_rdp: bool = False,
    expected_rdp_digest16: str | None = None,
) -> dict[str, Any]:
    """Verify baseline isolation, authoritative frontend RDP echo tiers [0, 1, 0], AND active adapter effect."""
    if not rdp_model:
        return {
            "id": "T0.3_rdp_isolation",
            "status": "NOT RUN",
            "skipped": True,
            "detail": "Pass --rdp-model to verify baseline vs RDP adapter request isolation.",
        }
    if expected_rdp_digest16 is not None and (
        not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16)
    ):
        raise ValueError(f"expected_rdp_digest16 must be 16 lowercase hex chars, got {expected_rdp_digest16!r}")
    prompt = "Summarize why atomic symlinks prevent torn binary reads during upgrades."
    base_body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 77,
        "max_tokens": 64,
        "reasoning_effort": "none",
    }
    rdp_body = dict(base_body, model=rdp_model)
    try:
        sc_b1, h_b1, r_b1, p_b1 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", base_body, api_key)
        sc_r, h_r, r_r, p_r = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", rdp_body, api_key)
        sc_b2, h_b2, r_b2, p_b2 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", base_body, api_key)
    except Exception as exc:
        return {"id": "T0.3_rdp_isolation", "status": "FAIL", "skipped": False, "detail": str(exc)[:160]}
    if sc_b1 != 200 or sc_r != 200 or sc_b2 != 200:
        return {"id": "T0.3_rdp_isolation", "status": "FAIL", "skipped": False, "http_codes": [sc_b1, sc_r, sc_b2]}
    ok_b1, b1 = _build_resp_record(sc_b1, h_b1, r_b1, p_b1)
    ok_r, r = _build_resp_record(sc_r, h_r, r_r, p_r)
    ok_b2, b2 = _build_resp_record(sc_b2, h_b2, r_b2, p_b2)
    if not (ok_b1 and ok_r and ok_b2):
        return {
            "id": "T0.3_rdp_isolation",
            "status": "FAIL",
            "skipped": False,
            "valid": [ok_b1, ok_r, ok_b2],
            "errors": [
                None if ok_b1 else b1.get("error"),
                None if ok_r else r.get("error"),
                None if ok_b2 else b2.get("error"),
            ],
        }
    isolated = (
        b1["reasoning_sha256"] == b2["reasoning_sha256"]
        and b1["content_sha256"] == b2["content_sha256"]
        and b1["finish_reason"] == b2["finish_reason"]
        and b1["completion_tokens"] == b2["completion_tokens"]
    )
    rdp_diverged = (
        r["content_sha256"] != b1["content_sha256"]
        or r["reasoning_sha256"] != b1["reasoning_sha256"]
    )
    tiers_ok, tier_err = verify_t03_rdp_tiers(
        b1, r, b2, expected_rdp_digest16=expected_rdp_digest16
    )
    passed = isolated and tiers_ok and (rdp_diverged or allow_noop_rdp)
    out: dict[str, Any] = {
        "id": "T0.3_rdp_isolation",
        "status": "PASS" if passed else "FAIL",
        "skipped": False,
        "rdp_model": rdp_model,
        "allow_noop_rdp": bool(allow_noop_rdp),
        "base_before": b1,
        "rdp_run": r,
        "base_after": b2,
        "baseline_unchanged_after_rdp": isolated,
        "rdp_effect_observed": rdp_diverged,
        "rdp_tiers_verified": tiers_ok,
        "rdp_digest16": r["rdp"]["digest16"] if tiers_ok else None,
        "rdp_content_len": r["content_len"],
    }
    if expected_rdp_digest16 is not None:
        out["expected_rdp_digest16"] = expected_rdp_digest16
    if tier_err is not None:
        out["rdp_tier_error"] = tier_err
    return out


VISION_REJECTION_INDICATORS: tuple[str, ...] = (
    "invalid_image",
    "invalid image",
    "corrupt",
    "decode",
    "png",
    "jpeg",
    "base64",
    "encoder",
    "malformed",
    "failed to parse",
    "bad image",
)


_VISION_ROOT_ALLOWED_KEYS: frozenset[str] = frozenset({"code", "type", "message", "detail", "error", "param"})
_VISION_ERR_ALLOWED_KEYS: frozenset[str] = frozenset({"code", "type", "message", "detail", "param"})


def _is_explicit_vision_disabled_400(body: Any) -> bool:
    """Return True ONLY for explicit, uncontradicted disabled-vision error codes/phrases."""
    if not isinstance(body, dict):
        return False

    codes: list[str] = []
    types: list[str] = []
    messages: list[str] = []

    def _inspect_node(node: Any, allowed_keys: frozenset[str], *, depth: int) -> bool:
        if depth > 8 or not isinstance(node, dict):
            return False
        for k, v in node.items():
            if not isinstance(k, str) or k not in allowed_keys:
                if v is not None:
                    return False
                continue
            if k == "param":
                if v is not None:
                    return False
                continue
            if k == "error":
                if v is None:
                    continue
                if isinstance(v, dict):
                    if not _inspect_node(v, _VISION_ERR_ALLOWED_KEYS, depth=depth + 1):
                        return False
                elif isinstance(v, str):
                    s_err = v.strip().lower()
                    if s_err:
                        if s_err in DISABLED_VISION_CODES:
                            codes.append(s_err)
                        else:
                            messages.append(s_err)
                else:
                    return False
                continue
            if v is None:
                continue
            if not isinstance(v, str):
                return False
            s = v.strip().lower()
            if not s:
                continue
            if k == "code":
                codes.append(s)
            elif k == "type":
                types.append(s)
            else:
                messages.append(s)
        return True

    if not _inspect_node(body, _VISION_ROOT_ALLOWED_KEYS, depth=0):
        return False

    for t in types:
        if any(ind in t for ind in VISION_REJECTION_INDICATORS):
            return False
        if t in DISABLED_VISION_CODES:
            codes.append(t)
        elif t != "invalid_request_error":
            return False

    for c in codes:
        if any(ind in c for ind in VISION_REJECTION_INDICATORS):
            return False
        if c not in DISABLED_VISION_CODES:
            return False

    for m in messages:
        if any(ind in m for ind in VISION_REJECTION_INDICATORS):
            return False
        if m not in DISABLED_VISION_PHRASES:
            return False

    return bool(codes or messages)


def check_multimodal_multiturn(cand_url: str, model: str, api_key: str | None) -> dict[str, Any]:
    """Verify multimodal prefix reuse ACROSS the image boundary + strict modified-image negative control (H-11)."""
    img_a = make_test_png_b64(544, 544, seed_byte=99)
    img_b = make_test_png_b64(544, 544, seed_byte=177)
    short_intro = "Multimodal boundary reuse check: inspect the attached image and read the specification below."
    unit = "Deterministic multimodal prefix parking requires reusing KV state strictly beyond the visual token boundary. "
    filler_after = "".join(f"Section {i}: {unit}" for i in range(360))

    turn1 = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": short_intro},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_a}"}},
                    {"type": "text", "text": filler_after + " Acknowledge receipt in one short sentence."},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "reasoning_effort": "none",
    }
    try:
        sc1, h1, r1, p1 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", turn1, api_key)
    except Exception as exc:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "detail": str(exc)[:160]}
    if sc1 == 400 and _is_explicit_vision_disabled_400(r1):
        turn1_peer = [_normalize_ip_str(p1[0]), int(p1[1])]
        turn1_wid = h1.get("x-ds-worker-instance", "").strip()
        if not HEX32_RE.match(turn1_wid):
            return {
                "id": "T0.4_multimodal_reuse",
                "status": "FAIL",
                "skipped": False,
                "turn1_http": 400,
                "turn1_peer": turn1_peer,
                "turn1_worker_instance_id": turn1_wid or None,
                "turn1_error_body": r1,
                "detail": (
                    "HTTP 400 vision_disabled response missing or invalid X-DS-Worker-Instance header "
                    f"({turn1_wid!r})"
                ),
            }
        return {
            "id": "T0.4_multimodal_reuse",
            "status": "UNSUPPORTED",
            "skipped": True,
            "skip_reason": "vision_disabled",
            "turn1_http": 400,
            "turn1_peer": turn1_peer,
            "turn1_worker_instance_id": turn1_wid,
            "turn1_error_body": r1,
            "detail": "Vision disabled on target",
        }
    if sc1 != 200:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "turn1_http": sc1, "body": r1}
    ok1, s1 = extract_structured_response(r1)
    ok1_rec, rec1 = _build_resp_record(sc1, h1, r1, p1)
    if not ok1 or not ok1_rec:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "turn1_error": s1 if not ok1 else rec1}

    turn2 = {
        "model": model,
        "messages": turn1["messages"] + [
            {"role": "assistant", "content": s1["content"] or s1["reasoning"]},
            {"role": "user", "content": "Now state the number 42."},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
        "reasoning_effort": "none",
    }
    try:
        sc2, h2, r2, p2 = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", turn2, api_key)
    except Exception as exc:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "detail": str(exc)[:160]}
    if sc2 != 200:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "turn2_http": sc2, "body": r2}
    ok2, rec2 = _build_resp_record(sc2, h2, r2, p2)
    if not ok2 or rec2["prompt_tokens"] is None or rec2["cached_tokens"] is None:
        return {
            "id": "T0.4_multimodal_reuse",
            "status": "FAIL",
            "skipped": False,
            "detail": "turn2 response missing structured completion or authoritative prompt_tokens/cached_tokens",
            "turn2_parsed": rec2,
        }
    prompt_same = int(rec2["prompt_tokens"])
    cached_same = int(rec2["cached_tokens"])

    turn2_mod = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": short_intro},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b}"}},
                    {"type": "text", "text": filler_after + " Acknowledge receipt in one short sentence."},
                ],
            },
            {"role": "assistant", "content": s1["content"] or s1["reasoning"]},
            {"role": "user", "content": "Now state the number 42."},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
        "reasoning_effort": "none",
    }
    try:
        sc_mod, h_mod, r_mod, p_mod = post_json_with_peer(f"{cand_url.rstrip('/')}/v1/chat/completions", turn2_mod, api_key)
    except Exception as exc:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "detail": str(exc)[:160]}
    if sc_mod != 200:
        return {"id": "T0.4_multimodal_reuse", "status": "FAIL", "skipped": False, "neg_control_http": sc_mod}
    ok_mod, rec_mod = _build_resp_record(sc_mod, h_mod, r_mod, p_mod)
    if not ok_mod or rec_mod["prompt_tokens"] is None or rec_mod["cached_tokens"] is None:
        return {
            "id": "T0.4_multimodal_reuse",
            "status": "FAIL",
            "skipped": False,
            "detail": "negative-control response missing structured completion or authoritative cached_tokens telemetry",
            "neg_control_parsed": rec_mod,
        }
    prompt_mod = int(rec_mod["prompt_tokens"])
    cached_mod = int(rec_mod["cached_tokens"])

    prompt_tol = max(256, int(0.10 * prompt_same))
    hit_ratio = cached_same / max(1, prompt_same)
    mod_ratio = cached_mod / max(1, prompt_mod)
    passed = (
        prompt_same >= 4096
        and prompt_mod >= 4096
        and abs(prompt_mod - prompt_same) <= prompt_tol
        and 0 < cached_same <= prompt_same
        and 0 <= cached_mod <= prompt_mod
        and hit_ratio >= 0.50
        and cached_mod < cached_same
        and mod_ratio < 0.25
    )
    return {
        "id": "T0.4_multimodal_reuse",
        "status": "PASS" if passed else "FAIL",
        "skipped": False,
        "turn1": rec1,
        "turn2_same": rec2,
        "turn2_modified": rec_mod,
        "turn2_prompt_tokens": prompt_same,
        "turn2_cached_tokens": cached_same,
        "cache_hit_ratio": round(hit_ratio, 4),
        "neg_control_prompt_tokens": prompt_mod,
        "neg_control_cached_tokens": cached_mod,
        "neg_control_cache_ratio": round(mod_ratio, 4),
        "neg_control_invalidated_downstream": cached_mod < cached_same,
    }


def compute_qualification_mode(
    expected_profile: str,
    expected_spec_k: int,
    effective_required: set[str],
    rdp_required: bool,
    allow_noop_rdp: bool,
    skipped_ids: set[str],
    *,
    has_manifest_runtime_binding: bool = True,
) -> str:
    canonical_req = set(PROFILE_REQUIRED_CHECKS[expected_profile]) | ({"T0.3_rdp_isolation"} if rdp_required else set())
    if (
        has_manifest_runtime_binding
        and isinstance(expected_spec_k, int)
        and not isinstance(expected_spec_k, bool)
        and expected_spec_k == CANONICAL_SPEC_K
        and effective_required >= canonical_req
        and allow_noop_rdp is False
        and (skipped_ids & canonical_req) == set()
    ):
        return "canonical_profile"
    return "custom_diagnostic"


def allowed_skipped_specs(
    expected_profile: str,
    parity_check_id: str,
    rdp_required: bool,
    effective_required: set[str],
    require_canonical: bool,
) -> dict[str, dict[str, Any]]:
    allowed: dict[str, dict[str, Any]] = {}
    if "T0.3_rdp_isolation" not in effective_required and (not rdp_required or not require_canonical):
        allowed["T0.3_rdp_isolation"] = {"status": "NOT RUN", "skipped": True}
    if "T0.4_multimodal_reuse" not in effective_required and (
        "T0.4_multimodal_reuse" not in PROFILE_REQUIRED_CHECKS[expected_profile] or not require_canonical
    ):
        allowed["T0.4_multimodal_reuse"] = {
            "status": "UNSUPPORTED",
            "skipped": True,
            "skip_reason": "vision_disabled",
            "turn1_http": 400,
        }
    if not require_canonical and parity_check_id not in effective_required:
        allowed[parity_check_id] = {"status": "NOT RUN", "skipped": True}
    return allowed


def parse_required_checks(
    raw: str | None,
    profile: str,
    *,
    rdp_model: str | None = None,
    allow_noop_rdp: bool = False,
    expected_spec_k: int = CANONICAL_SPEC_K,
    rdp_allow: list[float] | None = None,
    require_rdp_isolation: bool | None = None,
) -> tuple[set[str], str]:
    """Validate required check list fail-closed (H-11, M-07, R9 M-2, §4.4)."""
    if profile not in PROFILE_REQUIRED_CHECKS:
        raise ValueError(f"unknown profile {profile!r}")
    rdp_required = (
        bool(rdp_model)
        or bool(require_rdp_isolation)
        or any(float(lam) != 0.0 for lam in (rdp_allow or []))
    )
    parity_id = _spec_parity_check_id(expected_spec_k)
    if raw is None:
        req = {parity_id if cid == "T0.1_spec_k5_vs_k0" else cid for cid in PROFILE_REQUIRED_CHECKS[profile]}
        if rdp_required:
            req.add("T0.3_rdp_isolation")
    else:
        parsed = [x.strip() for x in raw.split(",") if x.strip()]
        if not parsed:
            raise ValueError("--required-checks must contain at least one valid check ID (cannot be empty)")
        allowed_ids = set(ALL_CHECK_IDS)
        if isinstance(expected_spec_k, int) and not isinstance(expected_spec_k, bool) and expected_spec_k > 0:
            allowed_ids.add(parity_id)
        unknown = sorted(set(parsed) - allowed_ids)
        if unknown:
            raise ValueError(f"--required-checks contains unknown check ID(s): {unknown} (allowed: {sorted(allowed_ids)})")
        req = set(parsed)
    mode = compute_qualification_mode(profile, expected_spec_k, req, rdp_required, bool(allow_noop_rdp), set())
    return req, mode


def evaluate_qualification(results: list[dict[str, Any]], required_ids: set[str]) -> tuple[str, int]:
    if not required_ids:
        raise ValueError("required_ids cannot be empty")
    by_id = {c["id"]: c["status"] for c in results}
    if any(st == "FAIL" for st in by_id.values()):
        return "FAIL", 1
    missing_or_unrun = [cid for cid in sorted(required_ids) if by_id.get(cid) != "PASS"]
    if missing_or_unrun:
        return "INCOMPLETE", 2
    return "PASS", 0


RAW_RECORD_FIELDS = frozenset({
    "prompts", "runs", "base_before", "rdp_run", "base_after", "turn1", "turn2_same", "turn2_modified",
})


def reconstruct_t0_report(
    report: Any,
    expected_profile: str,
    profile_spec: dict[str, Any],
    *,
    require_rdp_isolation_override: bool | None = None,
    require_canonical: bool = True,
    expected_build_manifest: dict[str, Any] | None = None,
    expected_rdp_digest16: str | None = None,
) -> dict[str, Any]:
    """Strictly reconstruct & verify a raw T0 report field-by-field from RespRecords and live attestations (§4.4)."""
    if not isinstance(report, dict):
        raise ValueError("T0 report must be a JSON object")
    if report.get("schema_version") != 1 or report.get("track") != "T0":
        raise ValueError(
            f"T0 report invalid schema_version={report.get('schema_version')!r} or track={report.get('track')!r}"
        )
    if expected_profile not in PROFILE_REQUIRED_CHECKS:
        raise ValueError(f"unknown expected_profile {expected_profile!r}")
    validate_profile_spec(expected_profile, profile_spec)

    recomputed_hash = _report_content_hash(report)
    if report.get("content_sha256") != recomputed_hash:
        raise ValueError(
            f"T0 report content_sha256 mismatch (stored={report.get('content_sha256')!r}, recomputed={recomputed_hash!r})"
        )

    run_cfg = report.get("run_config")
    if not isinstance(run_cfg, dict):
        raise ValueError("T0 report missing run_config object")
    if report.get("profile") != expected_profile or run_cfg.get("profile") != expected_profile:
        raise ValueError(
            f"T0 profile mismatch: expected={expected_profile!r}, report={report.get('profile')!r}, "
            f"run_config={run_cfg.get('profile')!r}"
        )

    expected_spec_k = _strict_pos_int(run_cfg.get("expected_spec_k"))
    if expected_spec_k is None:
        raise ValueError(f"T0 run_config.expected_spec_k must be positive int, got {run_cfg.get('expected_spec_k')!r}")
    if report.get("requested_spec_k") != expected_spec_k or isinstance(report.get("requested_spec_k"), bool):
        raise ValueError(
            f"T0 requested_spec_k={report.get('requested_spec_k')!r} != run_config.expected_spec_k={expected_spec_k!r}"
        )
    parity_check_id = _spec_parity_check_id(expected_spec_k)

    allow_noop_rdp = run_cfg.get("allow_noop_rdp")
    if not isinstance(allow_noop_rdp, bool):
        raise ValueError(f"T0 run_config.allow_noop_rdp must be bool, got {allow_noop_rdp!r}")
    if require_canonical and allow_noop_rdp is not False:
        raise ValueError("canonical_profile T0 qualification unconditionally requires allow_noop_rdp=False")

    cand_pre = _validate_attested_snapshot_against_profile(
        report.get("cand_pre"), profile_spec, role="cand_pre", expected_admit_k=expected_spec_k, expected_copy=True
    )
    cand_post = _validate_attested_snapshot_against_profile(
        report.get("cand_post"), profile_spec, role="cand_post", expected_admit_k=expected_spec_k, expected_copy=True
    )
    if cand_pre["peer"] != cand_post["peer"]:
        raise ValueError(f"T0 candidate peer drifted: pre={cand_pre['peer']!r} != post={cand_post['peer']!r}")
    if cand_pre["worker_instance_id"] != cand_post["worker_instance_id"]:
        raise ValueError(
            f"T0 candidate worker_instance_id drifted: pre={cand_pre['worker_instance_id']!r} != "
            f"post={cand_post['worker_instance_id']!r}"
        )

    rdp_model_cfg = run_cfg.get("rdp_model")
    if rdp_model_cfg is not None and not isinstance(rdp_model_cfg, str):
        raise ValueError(f"T0 run_config.rdp_model must be string or null, got {rdp_model_cfg!r}")
    rdp_model_nonempty = isinstance(rdp_model_cfg, str) and bool(rdp_model_cfg.strip())
    exp_digest_cfg = run_cfg.get("expected_rdp_digest16")
    if exp_digest_cfg is not None and (not isinstance(exp_digest_cfg, str) or not HEX16_RE.match(exp_digest_cfg)):
        raise ValueError(f"T0 run_config.expected_rdp_digest16 must be null or 16-hex string, got {exp_digest_cfg!r}")
    if expected_rdp_digest16 is not None:
        if not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16):
            raise ValueError(f"expected_rdp_digest16 must be 16-hex string, got {expected_rdp_digest16!r}")
        if exp_digest_cfg is not None and exp_digest_cfg != expected_rdp_digest16:
            raise ValueError(
                f"T0 run_config.expected_rdp_digest16={exp_digest_cfg!r} != expected {expected_rdp_digest16!r}"
            )
    effective_rdp_digest16 = expected_rdp_digest16 if expected_rdp_digest16 is not None else exp_digest_cfg
    rdp_required = (
        (profile_spec["require_rdp_isolation"] is True)
        or any(float(lam) != 0.0 for lam in profile_spec["rdp_allow"])
        or any(float(lam) != 0.0 for lam in cand_pre["rdp_allow"])
        or rdp_model_nonempty
        or (require_rdp_isolation_override is True)
    )

    allowed_ids = {parity_check_id, "T0.2_filtered_sampling", "T0.3_rdp_isolation", "T0.4_multimodal_reuse"}
    rc_list = run_cfg.get("required_checks")
    rep_list = report.get("required_checks")
    if not isinstance(rc_list, list) or not rc_list or not all(isinstance(x, str) for x in rc_list):
        raise ValueError("T0 run_config.required_checks must be a non-empty list of strings")
    if not isinstance(rep_list, list) or not rep_list or not all(isinstance(x, str) for x in rep_list):
        raise ValueError("T0 required_checks must be a non-empty list of strings")
    if len(set(rc_list)) != len(rc_list) or len(set(rep_list)) != len(rep_list):
        raise ValueError("T0 required_checks must not contain duplicates")
    effective_required = set(rc_list)
    if effective_required != set(rep_list):
        raise ValueError(f"T0 required_checks={rep_list!r} != run_config.required_checks={rc_list!r}")
    if not (effective_required <= allowed_ids):
        raise ValueError(f"T0 required_checks has invalid check ID(s): {sorted(effective_required - allowed_ids)}")

    checks = report.get("checks")
    if not isinstance(checks, list):
        raise ValueError("T0 checks must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for item in checks:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("T0 checks entry missing string 'id'")
        cid = item["id"]
        if cid in by_id:
            raise ValueError(f"T0 duplicate check id {cid!r}")
        by_id[cid] = item
    if set(by_id) != allowed_ids:
        raise ValueError(f"T0 checks must cover exact 4 check slots {sorted(allowed_ids)}, got {sorted(by_id)}")

    executed: dict[str, dict[str, Any]] = {}
    skipped: dict[str, dict[str, Any]] = {}
    for cid, c in by_id.items():
        sk = c.get("skipped")
        st = c.get("status")
        if sk is False and st not in ("NOT RUN", "UNSUPPORTED"):
            executed[cid] = c
        elif sk is True and st in ("NOT RUN", "UNSUPPORTED"):
            skipped[cid] = c
        else:
            raise ValueError(f"T0 check {cid!r} has inconsistent skipped={sk!r} and status={st!r}")

    skipped_ids = set(skipped)
    allowed_skip = allowed_skipped_specs(
        expected_profile, parity_check_id, rdp_required, effective_required, require_canonical
    )
    for cid, c in skipped.items():
        if cid not in allowed_skip:
            raise ValueError(
                f"T0 check {cid!r} is NOT permitted to be skipped "
                f"(profile={expected_profile}, rdp_required={rdp_required}, require_canonical={require_canonical})"
            )
        spec_sk = allowed_skip[cid]
        for k, v in spec_sk.items():
            if c.get(k) != v:
                raise ValueError(f"T0 skipped check {cid!r} field {k}={c.get(k)!r} != required {v!r}")
        if cid == "T0.4_multimodal_reuse" and not _is_explicit_vision_disabled_400(c.get("turn1_error_body")):
            raise ValueError(
                f"T0 skipped check {cid!r} turn1_error_body={c.get('turn1_error_body')!r} "
                "does not prove explicit disabled-vision error (invalid_image / ambiguous 400 rejected)"
            )
        present_raw = sorted(RAW_RECORD_FIELDS & set(c))
        if present_raw:
            raise ValueError(f"T0 skipped check {cid!r} must not carry raw RespRecord fields {present_raw}")
    if skipped_ids & effective_required:
        raise ValueError(f"T0 required checks {sorted(skipped_ids & effective_required)} were skipped")

    c_bm_sha = report.get("candidate_build_manifest_sha256")
    c_commit = report.get("candidate_commit")
    c_att_pre = report.get("candidate_pre_attestation")
    c_att_post = report.get("candidate_post_attestation")
    mrb = report.get("manifest_runtime_binding")
    has_any_rt = any(x is not None for x in (c_bm_sha, c_commit, c_att_pre, c_att_post, mrb))
    has_full_rt = all(x is not None for x in (c_bm_sha, c_commit, c_att_pre, c_att_post, mrb))
    if has_any_rt and not has_full_rt:
        raise ValueError(
            "T0 report has incomplete candidate build manifest / runtime attestation binding "
            "(all of candidate_commit, candidate_build_manifest_sha256, candidate_pre_attestation, "
            "candidate_post_attestation, manifest_runtime_binding are required together)"
        )
    if require_canonical and not has_full_rt:
        raise ValueError(
            "canonical_profile T0 qualification requires verified candidate_build_manifest + "
            "live candidate_pre_attestation, candidate_post_attestation, and manifest_runtime_binding"
        )
    if require_canonical and expected_build_manifest is None:
        raise ValueError(
            "canonical_profile T0 qualification unconditionally requires expected_build_manifest to be supplied and independently validated"
        )

    recomputed_mode = compute_qualification_mode(
        expected_profile,
        expected_spec_k,
        effective_required,
        rdp_required,
        allow_noop_rdp,
        skipped_ids,
        has_manifest_runtime_binding=has_full_rt,
    )
    if report.get("qualification_mode") != recomputed_mode:
        raise ValueError(
            f"T0 qualification_mode={report.get('qualification_mode')!r} != recomputed {recomputed_mode!r}"
        )
    canonical_req = set(PROFILE_REQUIRED_CHECKS[expected_profile]) | ({"T0.3_rdp_isolation"} if rdp_required else set())
    if require_canonical:
        if recomputed_mode != "canonical_profile":
            raise ValueError(
                f"T0 canonical qualification rejected report with qualification_mode={recomputed_mode!r}"
            )
        if skipped_ids & canonical_req:
            raise ValueError(
                f"T0 canonical qualification rejected skipped canonical checks {sorted(skipped_ids & canonical_req)}"
            )

    cand_peer = (cand_pre["peer"][0], cand_pre["peer"][1])
    cand_wid = cand_pre["worker_instance_id"]
    observed_cand_peers: set[tuple[str, int]] = {(_normalize_ip_str(cand_peer[0]), int(cand_peer[1]))}
    observed_cand_peers.add((_normalize_ip_str(cand_post["peer"][0]), int(cand_post["peer"][1])))

    if "T0.4_multimodal_reuse" in skipped:
        c04_sk = skipped["T0.4_multimodal_reuse"]
        t1_peer = c04_sk.get("turn1_peer")
        if (
            not isinstance(t1_peer, list)
            or len(t1_peer) != 2
            or not isinstance(t1_peer[0], str)
            or not t1_peer[0].strip()
            or isinstance(t1_peer[1], bool)
            or not isinstance(t1_peer[1], int)
            or not (1 <= t1_peer[1] <= 65535)
        ):
            raise ValueError(f"T0 skipped check 'T0.4_multimodal_reuse' missing/invalid turn1_peer ({t1_peer!r})")
        try:
            t1_norm_peer = (_normalize_ip_str(t1_peer[0]), int(t1_peer[1]))
        except ValueError as exc:
            raise ValueError(f"T0 skipped check 'T0.4_multimodal_reuse' invalid turn1_peer IP {t1_peer!r}") from exc
        norm_cand_peer = (_normalize_ip_str(cand_peer[0]), int(cand_peer[1]))
        if t1_norm_peer != norm_cand_peer:
            raise ValueError(
                f"T0 skipped check 'T0.4_multimodal_reuse' turn1_peer={t1_norm_peer!r} != cand_peer={norm_cand_peer!r}"
            )
        t1_wid = c04_sk.get("turn1_worker_instance_id")
        if not isinstance(t1_wid, str) or not HEX32_RE.match(t1_wid) or t1_wid != cand_wid:
            raise ValueError(
                f"T0 skipped check 'T0.4_multimodal_reuse' turn1_worker_instance_id={t1_wid!r} != cand_wid={cand_wid!r}"
            )
        observed_cand_peers.add(t1_norm_peer)

    t01_executed = parity_check_id in executed
    need_ref = t01_executed or (parity_check_id in effective_required) or require_canonical
    ref_pre: dict[str, Any] | None = None
    ref_post: dict[str, Any] | None = None
    if need_ref:
        ref_pre = _validate_attested_snapshot_against_profile(
            report.get("ref_pre"), profile_spec, role="ref_pre", expected_admit_k=0, expected_copy=None
        )
        ref_post = _validate_attested_snapshot_against_profile(
            report.get("ref_post"), profile_spec, role="ref_post", expected_admit_k=0, expected_copy=None
        )
        if ref_pre["peer"] != ref_post["peer"]:
            raise ValueError(f"T0 ref peer drifted: pre={ref_pre['peer']!r} != post={ref_post['peer']!r}")
        if ref_pre["worker_instance_id"] != ref_post["worker_instance_id"]:
            raise ValueError(
                f"T0 ref worker_instance_id drifted: pre={ref_pre['worker_instance_id']!r} != "
                f"post={ref_post['worker_instance_id']!r}"
            )
        if ref_pre["sched_switches"]["copy"] != ref_post["sched_switches"]["copy"]:
            raise ValueError("T0 ref sched_switches.copy drifted between pre and post")
        if ref_pre["peer"] == cand_pre["peer"] or ref_pre["worker_instance_id"] == cand_wid:
            raise ValueError("T0 candidate and reference K=0 must be distinct endpoints and worker instances")
    else:
        if report.get("ref_pre") is not None or report.get("ref_post") is not None:
            raise ValueError("T0 ref_pre and ref_post must be null when T0.1 is skipped")

    # Reconstruct EVERY executed check field-by-field from raw RespRecords!
    if t01_executed:
        assert ref_pre is not None
        ref_peer = (ref_pre["peer"][0], ref_pre["peer"][1])
        ref_wid = ref_pre["worker_instance_id"]
        c01 = executed[parity_check_id]
        prompts = c01.get("prompts")
        if not isinstance(prompts, list) or len(prompts) != len(GREEDY_PROMPTS):
            raise ValueError(f"T0.1 expected {len(GREEDY_PROMPTS)} prompt records, got {len(prompts) if isinstance(prompts, list) else type(prompts).__name__}")
        for idx, item in enumerate(prompts):
            if not isinstance(item, dict) or item.get("prompt_idx") != idx or isinstance(item.get("prompt_idx"), bool):
                raise ValueError(f"T0.1 prompts[{idx}] invalid prompt_idx={item.get('prompt_idx') if isinstance(item, dict) else None!r}")
            rc = validate_resp_record(item.get("cand"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
            observed_cand_peers.add((_normalize_ip_str(rc["peer"][0]), int(rc["peer"][1])))
            rr = validate_resp_record(item.get("ref"), expected_peer=ref_peer, expected_worker_instance_id=ref_wid)
            if (
                rc["reasoning_sha256"] != rr["reasoning_sha256"]
                or rc["content_sha256"] != rr["content_sha256"]
                or rc["finish_reason"] != rr["finish_reason"]
                or rc["completion_tokens"] != rr["completion_tokens"]
            ):
                raise ValueError(f"T0.1 prompt {idx} failed exact K={expected_spec_k} vs K=0 parity reconstruction")
        if c01.get("status") != "PASS":
            raise ValueError(f"T0.1 check status must be 'PASS', got {c01.get('status')!r}")

    if "T0.2_filtered_sampling" in executed:
        c02 = executed["T0.2_filtered_sampling"]
        runs = c02.get("runs")
        if not isinstance(runs, list) or len(runs) != 2:
            raise ValueError("T0.2_filtered_sampling requires exactly 2 RespRecords in 'runs'")
        r0 = validate_resp_record(runs[0], expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        r1 = validate_resp_record(runs[1], expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        observed_cand_peers.add((_normalize_ip_str(r0["peer"][0]), int(r0["peer"][1])))
        observed_cand_peers.add((_normalize_ip_str(r1["peer"][0]), int(r1["peer"][1])))
        if (
            r0["reasoning_sha256"] != r1["reasoning_sha256"]
            or r0["content_sha256"] != r1["content_sha256"]
            or r0["finish_reason"] != r1["finish_reason"]
            or r0["completion_tokens"] != r1["completion_tokens"]
        ):
            raise ValueError("T0.2_filtered_sampling failed repeatability reconstruction")
        if c02.get("status") != "PASS":
            raise ValueError(f"T0.2 check status must be 'PASS', got {c02.get('status')!r}")

    t03_executed = "T0.3_rdp_isolation" in executed
    if t03_executed or ("T0.3_rdp_isolation" in effective_required) or (rdp_required and require_canonical):
        if not t03_executed:
            raise ValueError("T0.3_rdp_isolation must be executed (not skipped) under this configuration")
        if not rdp_model_nonempty:
            raise ValueError("T0.3_rdp_isolation requires non-empty run_config.rdp_model")
        c03 = executed["T0.3_rdp_isolation"]
        if c03.get("rdp_model") != rdp_model_cfg:
            raise ValueError(f"T0.3 rdp_model={c03.get('rdp_model')!r} != run_config {rdp_model_cfg!r}")
        if c03.get("allow_noop_rdp") is not allow_noop_rdp:
            raise ValueError(f"T0.3 allow_noop_rdp={c03.get('allow_noop_rdp')!r} != run_config {allow_noop_rdp!r}")
        if c03.get("expected_rdp_digest16") != exp_digest_cfg:
            raise ValueError(
                f"T0.3 expected_rdp_digest16={c03.get('expected_rdp_digest16')!r} != run_config {exp_digest_cfg!r}"
            )
        b1 = validate_resp_record(c03.get("base_before"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        rr = validate_resp_record(c03.get("rdp_run"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        b2 = validate_resp_record(c03.get("base_after"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        for rec_x in (b1, rr, b2):
            observed_cand_peers.add((_normalize_ip_str(rec_x["peer"][0]), int(rec_x["peer"][1])))
        tiers_ok, tier_err = verify_t03_rdp_tiers(
            b1, rr, b2, expected_rdp_digest16=effective_rdp_digest16
        )
        if not tiers_ok:
            raise ValueError(f"T0.3_rdp_isolation RDP echo tier verification failed: {tier_err}")
        isolated = (
            b1["reasoning_sha256"] == b2["reasoning_sha256"]
            and b1["content_sha256"] == b2["content_sha256"]
            and b1["finish_reason"] == b2["finish_reason"]
            and b1["completion_tokens"] == b2["completion_tokens"]
        )
        rdp_diverged = (
            rr["content_sha256"] != b1["content_sha256"]
            or rr["reasoning_sha256"] != b1["reasoning_sha256"]
        )
        if not (isolated and (rdp_diverged or allow_noop_rdp)):
            raise ValueError(
                f"T0.3_rdp_isolation reconstruction failed (isolated={isolated}, rdp_diverged={rdp_diverged}, allow_noop_rdp={allow_noop_rdp})"
            )
        if c03.get("status") != "PASS":
            raise ValueError(f"T0.3 check status must be 'PASS', got {c03.get('status')!r}")

    if "T0.4_multimodal_reuse" in executed:
        c04 = executed["T0.4_multimodal_reuse"]
        _t1 = validate_resp_record(c04.get("turn1"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid)
        t2_same = validate_resp_record(
            c04.get("turn2_same"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid, require_cached_tokens=True
        )
        t2_mod = validate_resp_record(
            c04.get("turn2_modified"), expected_peer=cand_peer, expected_worker_instance_id=cand_wid, require_cached_tokens=True
        )
        for rec_x in (_t1, t2_same, t2_mod):
            observed_cand_peers.add((_normalize_ip_str(rec_x["peer"][0]), int(rec_x["peer"][1])))
        prompt_same = int(t2_same["prompt_tokens"])
        cached_same = int(t2_same["cached_tokens"])
        prompt_mod = int(t2_mod["prompt_tokens"])
        cached_mod = int(t2_mod["cached_tokens"])
        prompt_tol = max(256, int(0.10 * prompt_same))
        ok_t04 = (
            prompt_same >= 4096
            and prompt_mod >= 4096
            and abs(prompt_mod - prompt_same) <= prompt_tol
            and 0 < cached_same <= prompt_same
            and 0 <= cached_mod <= prompt_mod
            and (cached_same / prompt_same) >= 0.50
            and cached_mod < cached_same
            and (cached_mod / prompt_mod) < 0.25
        )
        if not ok_t04:
            raise ValueError(
                f"T0.4_multimodal_reuse reconstruction failed: same=({cached_same}/{prompt_same}), mod=({cached_mod}/{prompt_mod})"
            )
        if c04.get("status") != "PASS":
            raise ValueError(f"T0.4 check status must be 'PASS', got {c04.get('status')!r}")

    if has_full_rt:
        if not isinstance(c_commit, str) or not HEX40_RE.match(c_commit):
            raise ValueError(f"T0 candidate_commit must be 40-hex string, got {c_commit!r}")
        if not isinstance(c_bm_sha, str) or not HEX64_RE.match(c_bm_sha):
            raise ValueError(f"T0 candidate_build_manifest_sha256 must be 64-hex string, got {c_bm_sha!r}")
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import bench_vs_upstream
        run_s_utc = report.get("run_started_at_utc")
        run_e_utc = report.get("run_finished_at_utc")
        target_u = report.get("target_url")
        if not isinstance(target_u, str) or not target_u.strip():
            raise ValueError("T0 report missing target_url for candidate runtime attestation")
        if require_canonical and expected_build_manifest is None:
            raise ValueError(
                "canonical_profile T0 qualification unconditionally requires expected_build_manifest to be supplied and independently validated"
            )
        if expected_build_manifest is not None:
            bench_vs_upstream.validate_build_manifest_obj(
                expected_build_manifest, expected_kind="candidate_build_manifest", require_canonical=True
            )
            if c_commit != expected_build_manifest["git_commit"]:
                raise ValueError(
                    f"T0 candidate_commit={c_commit!r} != candidate_build_manifest {expected_build_manifest['git_commit']!r}"
                )
            exp_bm_sha = bench_vs_upstream._build_manifest_content_hash(expected_build_manifest)
            if c_bm_sha != exp_bm_sha:
                raise ValueError(
                    f"T0 candidate_build_manifest_sha256={c_bm_sha!r} != candidate_build_manifest {exp_bm_sha!r}"
                )
        pre_sha, post_sha, pair_sha = bench_vs_upstream.validate_runtime_attestation_pair(
            c_att_pre,
            c_att_post,
            base_url=target_u,
            run_started_at_utc=run_s_utc,
            run_finished_at_utc=run_e_utc,
            build_manifest=expected_build_manifest,
            expected_kind="candidate_runtime_attestation",
            observed_peer_ips={p[0] for p in observed_cand_peers},
            observed_peer_ports={p[1] for p in observed_cand_peers},
        )
        if not isinstance(mrb, dict):
            raise ValueError("T0 manifest_runtime_binding must be an object")
        if mrb.get("candidate_commit") != c_commit:
            raise ValueError("T0 manifest_runtime_binding.candidate_commit mismatch")
        if mrb.get("candidate_build_manifest_sha256") != c_bm_sha:
            raise ValueError("T0 manifest_runtime_binding.candidate_build_manifest_sha256 mismatch")
        for hk in ("expected_exe_sha256", "observed_exe_sha256", "expected_lib_sha256", "observed_lib_sha256"):
            hv = mrb.get(hk)
            if not isinstance(hv, str) or not HEX64_RE.match(hv):
                raise ValueError(f"T0 manifest_runtime_binding invalid {hk}={hv!r}")
        if mrb["observed_exe_sha256"] != c_att_pre["exe_sha256"] or mrb["expected_exe_sha256"] != mrb["observed_exe_sha256"]:
            raise ValueError(
                f"T0 candidate exe_sha256 mismatch against manifest_runtime_binding: "
                f"expected={mrb['expected_exe_sha256']!r}, observed={c_att_pre['exe_sha256']!r}"
            )
        if mrb["observed_lib_sha256"] != c_att_pre["lib_sha256"] or mrb["expected_lib_sha256"] != mrb["observed_lib_sha256"]:
            raise ValueError(
                f"T0 candidate lib_sha256 mismatch against manifest_runtime_binding: "
                f"expected={mrb['expected_lib_sha256']!r}, observed={c_att_pre['lib_sha256']!r}"
            )
        if mrb.get("runtime_attestation_pre_sha256") != pre_sha:
            raise ValueError("T0 manifest_runtime_binding.runtime_attestation_pre_sha256 mismatch")
        if mrb.get("runtime_attestation_post_sha256") != post_sha:
            raise ValueError("T0 manifest_runtime_binding.runtime_attestation_post_sha256 mismatch")
        if mrb.get("runtime_attestation_sha256") != pair_sha:
            raise ValueError("T0 manifest_runtime_binding.runtime_attestation_sha256 mismatch")

    missing_exec = [cid for cid in sorted(effective_required) if cid not in executed]
    if missing_exec:
        raise ValueError(f"T0 missing executed required checks: {missing_exec}")
    if require_canonical:
        missing_canon = [cid for cid in sorted(canonical_req) if cid not in executed]
        if missing_canon:
            raise ValueError(f"T0 missing executed canonical checks: {missing_canon}")
    if report.get("overall") != "PASS":
        raise ValueError(f"T0 report overall must be 'PASS', got {report.get('overall')!r}")

    return {
        "profile": expected_profile,
        "qualification_mode": recomputed_mode,
        "expected_spec_k": expected_spec_k,
        "executed_checks": sorted(executed),
        "skipped_checks": sorted(skipped_ids),
        "candidate_worker_instance_id": cand_wid,
        "candidate_commit": report.get("candidate_commit"),
        "candidate_build_manifest_sha256": report.get("candidate_build_manifest_sha256"),
    }


def run_t0(
    *,
    url: str,
    ref_k0_url: str | None = None,
    model: str = "deepseek-v4.1-flash-1214",
    rdp_model: str | None = None,
    allow_noop_rdp: bool = False,
    expected_rdp_digest16: str | None = None,
    profile: str = "tp4-strict-decode-reuse",
    required_checks: str | None = None,
    api_key: str | None = None,
    ref_api_key: str | None = None,
    expected_spec_k: int = CANONICAL_SPEC_K,
    candidate_build_manifest: pathlib.Path | dict[str, Any] | None = None,
    candidate_pid: int | None = None,
    candidate_ssh_host: str | None = None,
    candidate_attester_fn: Callable[[str], dict[str, Any]] | None = None,
    headline_toml: pathlib.Path = BENCH_DIR / "headline.toml",
    out: pathlib.Path | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Execute T0 checks, bind candidate runtime attestation to manifest, and self-verify via reconstruct_t0_report."""
    cm_obj: dict[str, Any] | None = None
    cand_commit: str | None = None
    cand_bm_sha: str | None = None
    if candidate_build_manifest is not None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import bench_vs_upstream
        raw_cm = (
            json.loads(candidate_build_manifest.read_text(encoding="utf-8"))
            if isinstance(candidate_build_manifest, pathlib.Path)
            else candidate_build_manifest
        )
        cm_obj = bench_vs_upstream.validate_build_manifest_obj(
            raw_cm, expected_kind="candidate_build_manifest", require_canonical=True
        )
        cand_commit = str(cm_obj["git_commit"])
        cand_bm_sha = bench_vs_upstream._build_manifest_content_hash(cm_obj)
        if candidate_pid is None and candidate_attester_fn is None:
            raise ValueError(
                "--candidate-build-manifest requires --candidate-pid for live pre/post candidate runtime attestation"
            )
    elif candidate_pid is not None or candidate_attester_fn is not None:
        raise ValueError("--candidate-pid requires --candidate-build-manifest")

    profile_specs = load_t0_profile_specs(headline_toml)
    profile_spec = profile_specs[profile]

    if expected_rdp_digest16 is not None and (
        not isinstance(expected_rdp_digest16, str) or not HEX16_RE.match(expected_rdp_digest16)
    ):
        raise ValueError(f"--expected-rdp-digest16 must be 16 lowercase hex chars, got {expected_rdp_digest16!r}")

    ok_cpre, cand_pre = probe_effective_spec_k(url, api_key)
    if not ok_cpre:
        sys.stderr.write(f"ERROR: candidate /health/load pre-run attestation failed: {cand_pre}\n")
        return None, 2

    required, _ = parse_required_checks(
        required_checks,
        profile,
        rdp_model=rdp_model,
        allow_noop_rdp=allow_noop_rdp,
        expected_spec_k=expected_spec_k,
        rdp_allow=cand_pre["rdp_allow"],
        require_rdp_isolation=profile_spec["require_rdp_isolation"],
    )

    cand_pre_att: dict[str, Any] | None = None
    cand_post_att: dict[str, Any] | None = None
    manifest_runtime_binding: dict[str, Any] | None = None
    att_error: str | None = None
    if cm_obj is not None:
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import bench_vs_upstream
        try:
            if candidate_attester_fn is not None:
                cand_pre_att = bench_vs_upstream.validate_runtime_attestation_obj(
                    candidate_attester_fn("pre"), expected_kind="candidate_runtime_attestation"
                )
            else:
                assert candidate_pid is not None
                cand_pre_att = bench_vs_upstream.probe_candidate_runtime_attestation(
                    url, candidate_pid, ssh_host=candidate_ssh_host
                )
            if cand_pre_att["base_url"].rstrip("/") != url.strip().rstrip("/"):
                raise ValueError(f"pre-run candidate attestation base_url={cand_pre_att['base_url']!r} != {url!r}")
            if cand_pre_att["exe_sha256"] != cm_obj["artifacts"]["ds41-serve"]["sha256"]:
                raise ValueError("pre-run candidate exe_sha256 disagrees with candidate_build_manifest ds41-serve sha256")
            if cand_pre_att["lib_sha256"] != cm_obj["artifacts"]["libds41_fast.so"]["sha256"]:
                raise ValueError("pre-run candidate lib_sha256 disagrees with candidate_build_manifest libds41_fast.so sha256")
        except Exception as exc:
            sys.stderr.write(f"ERROR: candidate pre-run runtime attestation failed: {exc}\n")
            return None, 1

    def _local_utc_iso_now() -> str:
        ns = time.time_ns()
        sec, rem_ns = divmod(ns, 1_000_000_000)
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(sec)) + f".{rem_ns // 1000:06d}Z"

    run_started_at_utc = _local_utc_iso_now()
    if cand_pre_att is not None:
        run_started_at_utc = bench_vs_upstream._max_iso_utc(run_started_at_utc, cand_pre_att["captured_at_utc"])

    t0 = time.time()
    spec_res = check_spec_parity(
        url, ref_k0_url, model, api_key,
        ref_api_key=ref_api_key, expected_spec_k=expected_spec_k, cand_pre=cand_pre,
    )
    ref_pre = spec_res.pop("ref_pre", None)
    ref_post = spec_res.pop("ref_post", None)

    results = [
        spec_res,
        check_filtered_sampling(url, model, api_key),
        check_rdp_isolation(
            url, model, rdp_model, api_key,
            allow_noop_rdp=allow_noop_rdp,
            expected_rdp_digest16=expected_rdp_digest16,
        ),
        check_multimodal_multiturn(url, model, api_key),
    ]

    ok_cpost, cand_post = probe_effective_spec_k(url, api_key)
    if not ok_cpost:
        sys.stderr.write(f"ERROR: candidate /health/load post-run attestation failed: {cand_post}\n")
        return None, 1

    run_finished_at_utc = _local_utc_iso_now()
    if cand_pre_att is not None:
        run_finished_at_utc = bench_vs_upstream._max_iso_utc(run_finished_at_utc, run_started_at_utc)
    elif run_finished_at_utc < run_started_at_utc:
        run_finished_at_utc = run_started_at_utc

    if cm_obj is not None:
        assert cand_pre_att is not None
        if str(BENCH_DIR) not in sys.path:
            sys.path.insert(0, str(BENCH_DIR))
        import bench_vs_upstream
        try:
            if candidate_attester_fn is not None:
                cand_post_att = bench_vs_upstream.validate_runtime_attestation_obj(
                    candidate_attester_fn("post"), expected_kind="candidate_runtime_attestation"
                )
            else:
                assert candidate_pid is not None
                cand_post_att = bench_vs_upstream.probe_candidate_runtime_attestation(
                    url, candidate_pid, ssh_host=candidate_ssh_host
                )
            obs_peers: set[tuple[str, int]] = set()
            for snap in (cand_pre, cand_post):
                if isinstance(snap, dict) and isinstance(snap.get("peer"), list) and len(snap["peer"]) == 2:
                    obs_peers.add((_normalize_ip_str(str(snap["peer"][0])), int(snap["peer"][1])))
            for chk in results:
                for p_it in chk.get("prompts") or ():
                    if isinstance(p_it, dict) and isinstance(p_it.get("cand"), dict) and isinstance(p_it["cand"].get("peer"), list):
                        cp = p_it["cand"]["peer"]
                        obs_peers.add((_normalize_ip_str(str(cp[0])), int(cp[1])))
                for r_it in chk.get("runs") or ():
                    if isinstance(r_it, dict) and isinstance(r_it.get("peer"), list):
                        obs_peers.add((_normalize_ip_str(str(r_it["peer"][0])), int(r_it["peer"][1])))
                for rk in ("base_before", "rdp_run", "base_after", "turn1", "turn2_same", "turn2_modified"):
                    r_sub = chk.get(rk)
                    if isinstance(r_sub, dict) and isinstance(r_sub.get("peer"), list):
                        obs_peers.add((_normalize_ip_str(str(r_sub["peer"][0])), int(r_sub["peer"][1])))
                t1_p = chk.get("turn1_peer")
                if isinstance(t1_p, list) and len(t1_p) == 2:
                    obs_peers.add((_normalize_ip_str(str(t1_p[0])), int(t1_p[1])))

            pre_sha, post_sha, pair_sha = bench_vs_upstream.validate_runtime_attestation_pair(
                cand_pre_att,
                cand_post_att,
                base_url=url,
                run_started_at_utc=run_started_at_utc,
                run_finished_at_utc=run_finished_at_utc,
                build_manifest=cm_obj,
                expected_kind="candidate_runtime_attestation",
                observed_peer_ips={p[0] for p in obs_peers} if obs_peers else None,
                observed_peer_ports={p[1] for p in obs_peers} if obs_peers else None,
            )
            manifest_runtime_binding = {
                "candidate_commit": cand_commit,
                "candidate_build_manifest_sha256": cand_bm_sha,
                "expected_exe_sha256": cm_obj["artifacts"]["ds41-serve"]["sha256"],
                "expected_lib_sha256": cm_obj["artifacts"]["libds41_fast.so"]["sha256"],
                "observed_exe_sha256": cand_pre_att["exe_sha256"],
                "observed_lib_sha256": cand_pre_att["lib_sha256"],
                "runtime_attestation_pre_sha256": pre_sha,
                "runtime_attestation_post_sha256": post_sha,
                "runtime_attestation_sha256": pair_sha,
            }
        except Exception as exc:
            att_error = str(exc)

    rdp_required = (
        (profile_spec["require_rdp_isolation"] is True)
        or any(float(lam) != 0.0 for lam in cand_pre["rdp_allow"])
        or bool(rdp_model)
    )
    skipped_ids = {c["id"] for c in results if c.get("skipped") is True}
    has_rt_binding = (
        cm_obj is not None
        and cand_pre_att is not None
        and cand_post_att is not None
        and manifest_runtime_binding is not None
        and att_error is None
    )
    qual_mode = compute_qualification_mode(
        profile, expected_spec_k, required, rdp_required, bool(allow_noop_rdp), skipped_ids,
        has_manifest_runtime_binding=has_rt_binding,
    )
    overall, exit_code = evaluate_qualification(results, required)
    report: dict[str, Any] = {
        "schema_version": 1,
        "track": "T0",
        "profile": profile,
        "qualification_mode": qual_mode,
        "run_config": {
            "profile": profile,
            "expected_spec_k": expected_spec_k,
            "rdp_model": rdp_model,
            "allow_noop_rdp": bool(allow_noop_rdp),
            "expected_rdp_digest16": expected_rdp_digest16,
            "required_checks": sorted(required),
        },
        "requested_spec_k": expected_spec_k,
        "cand_pre": cand_pre,
        "cand_post": cand_post,
        "ref_pre": ref_pre,
        "ref_post": ref_post,
        "observed_cand_admit_k_pre": spec_res.get("cand_admit_k_pre", cand_pre.get("admit_k")),
        "observed_cand_admit_k_post": spec_res.get("cand_admit_k_post", cand_post.get("admit_k")),
        "observed_ref_admit_k_pre": spec_res.get("ref_admit_k_pre"),
        "observed_ref_admit_k_post": spec_res.get("ref_admit_k_post"),
        "required_checks": sorted(required),
        "candidate_commit": cand_commit,
        "candidate_build_manifest_sha256": cand_bm_sha,
        "candidate_pre_attestation": cand_pre_att,
        "candidate_post_attestation": cand_post_att,
        "manifest_runtime_binding": manifest_runtime_binding,
        "run_started_at_utc": run_started_at_utc,
        "run_finished_at_utc": run_finished_at_utc,
        "timestamp_utc": run_finished_at_utc,
        "elapsed_s": round(time.time() - t0, 2),
        "target_url": url,
        "ref_k0_url": ref_k0_url,
        "checks": results,
        "overall": overall,
    }
    report["content_sha256"] = _report_content_hash(report)
    if att_error is not None:
        report["overall"] = "FAIL"
        report["reconstruction_error"] = att_error
        exit_code = 1
        report["content_sha256"] = _report_content_hash(report)
    elif overall == "PASS":
        try:
            reconstruct_t0_report(
                report,
                profile,
                profile_spec,
                require_canonical=(qual_mode == "canonical_profile"),
                expected_build_manifest=cm_obj,
                expected_rdp_digest16=expected_rdp_digest16,
            )
        except ValueError as exc:
            report["overall"] = "FAIL"
            report["reconstruction_error"] = str(exc)
            exit_code = 1
            report["content_sha256"] = _report_content_hash(report)

    text = json.dumps(report, indent=2) + "\n"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return report, exit_code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track T0 parity, sampling, RDP isolation & multimodal checks")
    ap.add_argument("--url", help="Candidate OpenAI-compatible base URL (e.g. http://127.0.0.1:8199)")
    ap.add_argument("--ref-k0-url", help="Reference K=0 base URL for canonical greedy parity (T0.1)")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--rdp-model", help="Optional RDP adapter model alias for T0.3 isolation check")
    ap.add_argument("--expected-rdp-digest16", default=None, help="Optional expected 16-hex RDP adapter digest16 echoed in T0.3 steered response")
    ap.add_argument("--allow-noop-rdp", action="store_true", help="Diagnostic only: allow T0.3 when RDP output matches baseline")
    ap.add_argument("--profile", choices=sorted(PROFILE_REQUIRED_CHECKS.keys()), default="tp4-strict-decode-reuse")
    ap.add_argument("--required-checks", default=None, help="Comma-separated diagnostic override of required check IDs")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-file", type=pathlib.Path, default=None, help="Read candidate bearer API key from file in-process (preferred over --api-key)")
    ap.add_argument("--ref-api-key", default=None, help="Optional distinct API key for --ref-k0-url")
    ap.add_argument("--ref-api-key-file", type=pathlib.Path, default=None, help="Read distinct --ref-k0-url bearer API key from file in-process")
    ap.add_argument("--expected-spec-k", type=int, default=5, help="Expected live sched_switches.admit_k on candidate endpoint (default: 5)")
    ap.add_argument("--candidate-build-manifest", type=pathlib.Path, default=None, help="Optional canonical candidate build manifest JSON to bind commit & manifest SHA-256")
    ap.add_argument("--candidate-pid", type=int, default=None, help="Running rank-0 candidate ds41-serve PID for live pre/post runtime attestation (required with --candidate-build-manifest)")
    ap.add_argument("--candidate-ssh-host", default=None, help="Optional SSH host where --candidate-pid runs (loopback URLs rejected)")
    ap.add_argument("--headline-toml", type=pathlib.Path, default=BENCH_DIR / "headline.toml")
    ap.add_argument("--out", type=pathlib.Path, help="Write JSON report to path")
    ap.add_argument("--self-test", action="store_true", help="Run offline helper & qualification policy checks")
    args = ap.parse_args(argv)

    if args.self_test:
        b64 = make_test_png_b64(64, 64)
        assert base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"
        assert not extract_structured_response({"choices": [{"message": {"content": ""}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}})[0]
        assert not extract_structured_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "error"}], "usage": {"completion_tokens": 5}})[0]
        assert not extract_structured_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})[0]
        assert not extract_structured_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 0}})[0]
        ok, fields = extract_structured_response({
            "choices": [{"message": {"reasoning_content": "r", "content": "c"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 80}},
        })
        assert ok and fields["reasoning"] == "r" and fields["content"] == "c" and fields["cached_tokens"] == 80
        for bad_req in ("", " , ", "T0.99_nonexistent"):
            try:
                parse_required_checks(bad_req, "tp4-strict-decode-reuse")
                raise AssertionError(f"must reject {bad_req!r}")
            except ValueError:
                pass
        req_d, mode_d = parse_required_checks("T0.2_filtered_sampling", "tp4-strict-decode-reuse")
        assert req_d == {"T0.2_filtered_sampling"} and mode_d == "custom_diagnostic"
        st, rc = evaluate_qualification(
            [{"id": "T0.1_spec_k5_vs_k0", "status": "NOT RUN"}, {"id": "T0.2_filtered_sampling", "status": "PASS"}],
            {"T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling"},
        )
        assert st == "INCOMPLETE" and rc == 2
        assert _is_explicit_vision_disabled_400({"error": {"code": "vision_disabled", "message": "vision is disabled"}})
        assert _is_explicit_vision_disabled_400({"error": {"code": "vision_disabled"}})
        for bad_400 in (
            {"error": {"code": "vision_disabled", "message": "invalid_image: corrupt PNG"}},
            {"code": "vision_disabled", "error": {"code": "invalid_image", "message": "vision is disabled"}},
            {"error": "vision_disabled", "detail": "failed to decode PNG"},
        ):
            assert not _is_explicit_vision_disabled_400(bad_400), f"must reject {bad_400!r}"
        # Verify skipped T0.4 peer/worker_instance_id enforcement in reconstruct_t0_report
        specs = load_t0_profile_specs(BENCH_DIR / "headline.toml")
        cold_spec = specs["tp4-strict-cold"]
        st_wid = "a" * 32
        st_snap = {
            "peer": ["127.0.0.1", 8199],
            "worker_instance_id": st_wid,
            "admit_k": 5,
            "engine_gen": "0000000000000001",
            "frontend": "ds41-serve",
            "math_prov_sig": cold_spec["math_prov_sig"],
            "max_slots": cold_spec["max_slots"],
            "rdp_allow": list(cold_spec["rdp_allow"]),
            "rdp_selector_contract": cold_spec["rdp_selector_contract"],
            "sched_switches": {
                "admit_k": 5,
                "copy": True,
                "early_done": cold_spec["early_done"],
                "late_pause": cold_spec["late_pause"],
                "nested_prefill_enabled": cold_spec["nested_prefill_enabled"],
                "admit_ms": cold_spec["admit_ms"],
                "pf_yield_new": cold_spec["pf_yield_new"],
                "pf_merge": cold_spec["pf_merge"],
                "slice": cold_spec["slice"],
                "reuse_exact": cold_spec["reuse_exact"],
                "bgate_a": cold_spec["bgate_a"],
                "bgate_b": cold_spec["bgate_b"],
                "pf_yield_ms": cold_spec["pf_yield_ms"],
            },
        }
        st_rec = {
            "http_status": 200,
            "peer": ["127.0.0.1", 8199],
            "worker_instance_id": st_wid,
            "reasoning_sha256": SHA256_EMPTY,
            "reasoning_len": 0,
            "content_sha256": "b" * 64,
            "content_len": 4,
            "finish_reason": "stop",
            "prompt_tokens": 100,
            "completion_tokens": 4,
            "cached_tokens": 0,
        }
        st_rep = {
            "schema_version": 1,
            "track": "T0",
            "profile": "tp4-strict-cold",
            "qualification_mode": "custom_diagnostic",
            "run_config": {
                "profile": "tp4-strict-cold",
                "expected_spec_k": 5,
                "rdp_model": None,
                "allow_noop_rdp": False,
                "required_checks": ["T0.2_filtered_sampling"],
            },
            "requested_spec_k": 5,
            "cand_pre": st_snap,
            "cand_post": dict(st_snap),
            "ref_pre": None,
            "ref_post": None,
            "required_checks": ["T0.2_filtered_sampling"],
            "checks": [
                {"id": "T0.1_spec_k5_vs_k0", "status": "NOT RUN", "skipped": True},
                {"id": "T0.2_filtered_sampling", "status": "PASS", "skipped": False, "runs": [st_rec, dict(st_rec)]},
                {"id": "T0.3_rdp_isolation", "status": "NOT RUN", "skipped": True},
                {
                    "id": "T0.4_multimodal_reuse",
                    "status": "UNSUPPORTED",
                    "skipped": True,
                    "skip_reason": "vision_disabled",
                    "turn1_http": 400,
                    "turn1_peer": ["127.0.0.1", 8199],
                    "turn1_worker_instance_id": st_wid,
                    "turn1_error_body": {"error": {"code": "vision_disabled", "message": "vision is disabled"}},
                },
            ],
            "overall": "PASS",
        }
        st_rep["content_sha256"] = _report_content_hash(st_rep)
        reconstruct_t0_report(st_rep, "tp4-strict-cold", cold_spec, require_canonical=False)
        for bad_field, bad_val in (("turn1_peer", ["127.0.0.1", 9999]), ("turn1_worker_instance_id", "0" * 32)):
            bad_rep = json.loads(json.dumps(st_rep))
            bad_rep["checks"][3][bad_field] = bad_val
            bad_rep["content_sha256"] = _report_content_hash(bad_rep)
            try:
                reconstruct_t0_report(bad_rep, "tp4-strict-cold", cold_spec, require_canonical=False)
                raise AssertionError(f"must reject tampered skipped T0.4 {bad_field}")
            except ValueError:
                pass
        print("Self-test OK: strict schema validation, negative-control checks & qualification policy verified.")
        return 0

    if not args.url:
        ap.error("--url is required unless --self-test is set")

    try:
        api_key = _resolve_secret_arg(args.api_key, args.api_key_file, flag="--api-key", file_flag="--api-key-file")
        ref_api_key = _resolve_secret_arg(args.ref_api_key, args.ref_api_key_file, flag="--ref-api-key", file_flag="--ref-api-key-file")
        _, exit_code = run_t0(
            url=args.url,
            ref_k0_url=args.ref_k0_url,
            model=args.model,
            rdp_model=args.rdp_model,
            allow_noop_rdp=args.allow_noop_rdp,
            expected_rdp_digest16=args.expected_rdp_digest16,
            profile=args.profile,
            required_checks=args.required_checks,
            api_key=api_key,
            ref_api_key=ref_api_key,
            expected_spec_k=args.expected_spec_k,
            candidate_build_manifest=args.candidate_build_manifest,
            candidate_pid=args.candidate_pid,
            candidate_ssh_host=args.candidate_ssh_host,
            headline_toml=args.headline_toml,
            out=args.out,
        )
    except ValueError as e:
        ap.error(str(e))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
