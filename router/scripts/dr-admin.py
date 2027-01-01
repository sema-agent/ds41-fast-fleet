#!/usr/bin/env python3
"""Admin CLI for deepseek-router (Rev 66 Option A atomic control-plane contracts).

Security invariants:
- Disables HTTP redirects and ignores environment proxies (zero credential forwarding on 30x/proxy).
- Validates --admin-url is strictly loopback (127.0.0.1 / ::1 / localhost) before sending cp key.
- Validates --target-url is in explicit --allowed-targets before sending rollback precheck client key.
- Closes urllib.error.HTTPError deterministically (`python3 -W error` clean).
- Supports `--structured` output: `{"http_status", "headers", "body", "raw"}` with exit codes
  `0` (2xx), `1` (non-2xx HTTP), `2` (transport error or CLI/JSON validation error).
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import sys
import urllib.error
import urllib.request
from urllib.parse import quote, urlencode, urlsplit

_TRANSPORT_EXCS = (
    urllib.error.URLError,
    http.client.HTTPException,
    OSError,
    TimeoutError,
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _parse_cp_key_records(path: str) -> list[tuple[str, str]]:
    """Parse control-plane key records per router/src/auth.rs:load_cp_keys (JSONL or 4-colon format)."""
    records: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("{"):
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    raise ValueError(f"cp-keys line {lineno}: expected JSON object")
                role = obj.get("role")
                key = obj.get("key")
                if not isinstance(role, str) or not role.strip() or not isinstance(key, str) or not key.strip():
                    raise ValueError(f"cp-keys line {lineno}: missing non-empty role/key")
                records.append((role.strip(), key.strip()))
            elif "=" in s and ":" not in s.split("=", 1)[0]:
                name, val = s.split("=", 1)
                role = name.strip()
                key = val.strip().strip('"').strip("'")
                if not role or not key:
                    raise ValueError(f"cp-keys line {lineno}: empty KEY=VALUE record")
                records.append((role, key))
            else:
                parts = s.split(":", 3)
                if len(parts) != 4 or not parts[2].strip() or not parts[3].strip():
                    raise ValueError(
                        f"cp-keys line {lineno}: expected 4 colon-separated fields (id:name:role:key)"
                    )
                records.append((parts[2].strip(), parts[3].strip()))
    if not records:
        raise ValueError(f"no control-plane key records found in {path}")
    return records


def _read_cp_key_file(path: str, *, require_admin: bool = False) -> str:
    """Select an admin control-plane key when mutating (or preferring admin for reads), never picking viewer for mutations."""
    records = _parse_cp_key_records(path)
    for role, key in records:
        if role == "admin":
            return key
    if require_admin:
        raise ValueError(f"no role='admin' control-plane key found in {path}")
    return records[0][1]


def _read_key_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("{"):
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("key"), str):
                    return obj["key"].strip()
            if "=" in s and not s.startswith("{"):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
            if ":" in s:
                return s.rsplit(":", 1)[1].strip()
            return s
    raise ValueError(f"no key found in {path}")


def _fmt_host(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def _validate_loopback_url(url: str) -> str:
    p = urlsplit(url.strip())
    if p.scheme != "http" or p.username is not None or p.password is not None:
        raise ValueError("admin-url must be plain http without userinfo")
    if p.path not in ("", "/") or p.query or p.fragment or not p.hostname or p.port is None:
        raise ValueError("admin-url must be http://<loopback>:<port>")
    host = p.hostname.lower()
    if host == "localhost":
        resolved_host = "127.0.0.1"
    else:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(f"admin-url host must be loopback, got {host}")
        if not ip.is_loopback:
            raise ValueError(f"admin-url host must be loopback, got {host}")
        resolved_host = str(ip)
    return f"http://{_fmt_host(resolved_host)}:{p.port}"


def _normalize_target_url(url: str) -> str:
    p = urlsplit(url.strip())
    if p.scheme not in ("http", "https") or p.username is not None or p.password is not None:
        raise ValueError("target-url must be http(s) without userinfo")
    if p.path not in ("", "/") or p.query or p.fragment or not p.hostname or p.port is None:
        raise ValueError("target-url must be http(s)://<host>:<port>")
    return f"{p.scheme}://{_fmt_host(p.hostname)}:{p.port}"


def _req_with_headers(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, str, dict[str, str]]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            rh = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp.read().decode("utf-8", errors="replace"), rh
    except urllib.error.HTTPError as e:
        try:
            rh = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
            body_txt = e.read().decode("utf-8", errors="replace")
            return e.code, body_txt, rh
        finally:
            e.close()


def _req(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, str]:
    code, body_txt, _ = _req_with_headers(url, method=method, headers=headers, body=body)
    return code, body_txt


def _is_permission_403(code: int, body: str) -> bool:
    if code != 403:
        return False
    try:
        obj = json.loads(body)
        err = obj.get("error", {}) if isinstance(obj, dict) else {}
        return isinstance(err, dict) and err.get("type") == "permission_error"
    except Exception:
        return False


def _load_json_object_body(body_json: str | None, body_file: str | None) -> bytes:
    if (body_json is None) == (body_file is None):
        raise ValueError("exactly one of --body-json or --body-file is required")
    if body_json is not None:
        raw = body_json
    elif body_file == "-":
        raw = sys.stdin.read()
    else:
        assert body_file is not None
        with open(body_file, "r", encoding="utf-8") as f:
            raw = f.read()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON body: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON body must be a JSON object")
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def _emit_response(code: int, raw: str, headers: dict[str, str], structured: bool) -> int:
    if structured:
        parsed_body: object | None
        try:
            parsed_body = json.loads(raw)
        except Exception:
            parsed_body = None
        print(
            json.dumps(
                {
                    "http_status": code,
                    "headers": headers,
                    "body": parsed_body,
                    "raw": raw,
                }
            )
        )
    else:
        print(raw)
    return 0 if 200 <= code < 300 else 1


def _add_structured_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--structured",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit structured JSON envelope {http_status, headers, body, raw}",
    )


def _add_json_body_flags(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--body-json", default=None, help="JSON object payload inline")
    grp.add_argument("--body-file", default=None, help="Path to JSON object file (or '-' for stdin)")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="deepseek-router admin CLI")
    p.add_argument("--admin-url", default="http://127.0.0.1:29000")
    p.add_argument("--cp-key-file", default=os.environ.get("CP_KEY_FILE", ""))
    p.add_argument(
        "--structured",
        action="store_true",
        default=False,
        help="Emit structured JSON envelope {http_status, headers, body, raw}",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_workers = sub.add_parser("workers")
    _add_structured_flag(p_workers)
    p_workers.add_argument("--check-rollback-safe", action="store_true")
    p_workers.add_argument("--rollback-workers-json", default=None)

    p_metrics = sub.add_parser("metrics")
    _add_structured_flag(p_metrics)

    p_dstatus = sub.add_parser("drain-status")
    _add_structured_flag(p_dstatus)

    p_drain = sub.add_parser("drain")
    _add_structured_flag(p_drain)
    p_drain.add_argument("--owner", default=None)
    p_drain.add_argument("--expected-generation", type=int, default=None)
    p_drain.add_argument("--expected-run-id", default=None)

    p_dabort = sub.add_parser("drain-abort")
    _add_structured_flag(p_dabort)
    p_dabort.add_argument("--owner", required=True)
    p_dabort.add_argument("--expected-generation", type=int, required=True)
    p_dabort.add_argument("--expected-run-id", required=True)

    p_undrain = sub.add_parser("undrain")
    _add_structured_flag(p_undrain)
    p_undrain.add_argument("--owner", default=None)
    p_undrain.add_argument("--expected-generation", type=int, default=None)
    p_undrain.add_argument("--expected-run-id", default=None)
    p_undrain.add_argument("--force", action="store_true")
    p_undrain.add_argument("--migration-release", action="store_true")
    p_undrain.add_argument("--reconcile-release", action="store_true")

    p_refresh = sub.add_parser("refresh-drained-probes")
    _add_structured_flag(p_refresh)
    p_refresh.add_argument("--owner", required=True)
    p_refresh.add_argument("--expected-generation", type=int, required=True)
    p_refresh.add_argument("--expected-run-id", required=True)

    p_aabort = sub.add_parser("admit-abort")
    _add_structured_flag(p_aabort)
    p_aabort.add_argument("--admit-op-id", required=True)
    p_aabort.add_argument("--worker-id", required=True)
    p_aabort.add_argument("--expected-admit-gen", type=int, required=True)
    p_aabort.add_argument("--expected-run-id", required=True)

    p_areceipt = sub.add_parser("admit-receipt")
    _add_structured_flag(p_areceipt)
    p_areceipt.add_argument("--admit-op-id", required=True)

    p_del_abort = sub.add_parser("delete-abort")
    _add_structured_flag(p_del_abort)
    p_del_abort.add_argument("--worker-id", required=True)
    p_del_abort.add_argument("--delete-op-id", required=True)
    p_del_abort.add_argument("--expected-delete-gen", type=int, required=True)
    p_del_abort.add_argument("--expected-run-id", required=True)
    p_del_abort.add_argument("--expected-reg-gen", type=int, required=True)

    p_acq_sf = sub.add_parser("acquire-stop-fence")
    _add_structured_flag(p_acq_sf)
    p_acq_sf.add_argument("--worker-id", required=True)
    p_acq_sf.add_argument("--endpoint", required=True)
    p_acq_sf.add_argument("--op-id", required=True)
    p_acq_sf.add_argument("--expected-fence-gen", type=int, required=True)
    p_acq_sf.add_argument("--transfer-from-endpoint", default=None)
    p_acq_sf.add_argument("--expected-source-fence-gen", type=int, default=None)
    p_acq_sf.add_argument("--expected-run-id", default=None)
    p_acq_sf.add_argument("--owner", default=None)
    p_acq_sf.add_argument("--expected-generation", type=int, default=None)

    p_clr_sf = sub.add_parser("clear-stop-fence")
    _add_structured_flag(p_clr_sf)
    p_clr_sf.add_argument("--op-id", required=True)
    p_clr_sf.add_argument("--endpoint", required=True)
    p_clr_sf.add_argument("--expected-fence-gen", type=int, required=True)
    p_clr_sf.add_argument("--expected-run-id", required=True)
    p_clr_sf.add_argument("--owner", default=None)
    p_clr_sf.add_argument("--expected-generation", type=int, default=None)

    for json_cmd in (
        "check-coverage",
        "commit-reconcile-freeze",
        "ack-reconciled-membership",
        "finalize-stop-fence",
        "recover-quarantined-worker",
    ):
        pc = sub.add_parser(json_cmd)
        _add_structured_flag(pc)
        _add_json_body_flags(pc)

    p_add = sub.add_parser("add")
    _add_structured_flag(p_add)
    p_add.add_argument("id")
    p_add.add_argument("url")
    p_add.add_argument("--hosts", default="")
    p_add.add_argument(
        "--verified-rdp-tiers",
        default="",
        help="Comma-separated operator-verified legacy m9 RDP lambdas (e.g. '0.0,1.0')",
    )
    p_add.add_argument("--expected-run-id", default=None)
    p_add.add_argument("--admit-op-id", default=None)
    p_add.add_argument("--expected-admit-gen", type=int, default=None)
    p_add.add_argument("--clear-stop-fence-op-id", default=None)

    p_rm = sub.add_parser("remove")
    _add_structured_flag(p_rm)
    p_rm.add_argument("id")
    p_rm.add_argument("--force", action="store_true")
    p_rm.add_argument("--owner", default=None)
    p_rm.add_argument("--expected-generation", type=int, default=None)
    p_rm.add_argument("--expected-run-id", default=None)
    p_rm.add_argument("--expected-reg-gen", type=int, default=None)
    p_rm.add_argument("--expected-url", default=None)
    p_rm.add_argument("--delete-op-id", default=None)
    p_rm.add_argument("--expected-delete-gen", type=int, default=None)
    p_rm.add_argument("--hold-stop-fence", action="store_true")
    p_rm.add_argument("--stop-fence-op-id", default=None)

    p_pre = sub.add_parser(
        "rollback-precheck",
        help="Verify Stage-2 rollback target (same-model tier + forbidden model + Anthropic paths) BEFORE switching gateway",
    )
    p_pre.add_argument("--target-url", required=True)
    p_pre.add_argument(
        "--allowed-targets",
        required=True,
        help="Comma-separated exact http(s)://host:port allowlist of approved rollback targets",
    )
    p_pre.add_argument("--client-key-file", required=True)
    p_pre.add_argument(
        "--tier0-wild-key-file",
        default="",
        help="Optional probe key allowing base & :nsfw model names but ONLY lambda=0.0, isolating Anthropic tier enforcement",
    )
    p_pre.add_argument(
        "--anthropic-nsfw-model",
        default="deepseek-v4.1-flash-1214:nsfw",
        help="Validated :nsfw model used by --tier0-wild-key-file probe (independent of --deny-model)",
    )
    p_pre.add_argument("--allow-model", default="deepseek-v4.1-flash-1214")
    p_pre.add_argument("--deny-model", default="deepseek-v4.1-flash-1214:nsfw")
    p_pre.add_argument(
        "--allowed-tier",
        type=float,
        default=0.0,
        help="Authorized RDP tier for --client-key-file (e.g. 0.0 or 1.0)",
    )
    p_pre.add_argument(
        "--denied-tier",
        type=float,
        default=None,
        help="Forbidden RDP tier for --client-key-file (defaults to 1.0 if allowed-tier==0.0 else 0.0)",
    )

    return p


def _fail_cli(msg: str) -> int:
    print(json.dumps({"error": msg}), file=sys.stderr)
    return 2


def _run_rollback_precheck(args: argparse.Namespace) -> int:
    try:
        target = _normalize_target_url(args.target_url)
        allowed = {_normalize_target_url(u) for u in args.allowed_targets.split(",") if u.strip()}
        if target not in allowed:
            print(json.dumps({"ok": False, "error": f"target {target} not in allowed-targets"}), file=sys.stderr)
            return 2
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2

    allowed_tier = float(args.allowed_tier)
    denied_tier = float(args.denied_tier) if args.denied_tier is not None else (1.0 if allowed_tier == 0.0 else 0.0)
    ckey = _read_key_file(args.client_key_file)
    oa_hdr = {"Authorization": f"Bearer {ckey}", "Content-Type": "application/json"}
    anth_hdr = {"x-api-key": ckey, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    try:
        rc_r, _ = _req(f"{target}/readiness")
        rc_ok, _ = _req(
            f"{target}/v1/chat/completions",
            method="POST",
            headers=oa_hdr,
            body=json.dumps({
                "model": args.allow_model,
                "custom_params": {"rdp_lambda": allowed_tier},
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }).encode(),
        )
        rc_same_tier, body_same_tier = _req(
            f"{target}/v1/chat/completions",
            method="POST",
            headers=oa_hdr,
            body=json.dumps({
                "model": args.allow_model,
                "custom_params": {"rdp_lambda": denied_tier},
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }).encode(),
        )
        # Rev 66 §1.2: `:nsfw` + `rdp_lambda == 0.0` is an explicit HTTP 400 conflict.
        # Only attach custom_params when it does not conflict with `:nsfw`.
        deny_oa_payload: dict[str, object] = {
            "model": args.deny_model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
        }
        if not (args.deny_model.rstrip().endswith(":nsfw") and allowed_tier == 0.0):
            deny_oa_payload["custom_params"] = {"rdp_lambda": allowed_tier}
        rc_deny_oa, body_deny_oa = _req(
            f"{target}/v1/chat/completions",
            method="POST",
            headers=oa_hdr,
            body=json.dumps(deny_oa_payload).encode(),
        )
        rc_a1_ok, _ = _req(
            f"{target}/v1/messages",
            method="POST",
            headers=anth_hdr,
            body=json.dumps({
                "model": args.allow_model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }).encode(),
        )
        rc_a1_deny, body_a1_deny = _req(
            f"{target}/v1/messages",
            method="POST",
            headers=anth_hdr,
            body=json.dumps({
                "model": f"{args.deny_model}[1m]",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }).encode(),
        )
        rc_a2_deny, body_a2_deny = _req(
            f"{target}/anthropic/v1/messages",
            method="POST",
            headers=anth_hdr,
            body=json.dumps({
                "model": f"{args.deny_model}[1m]",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }).encode(),
        )
    except _TRANSPORT_EXCS as exc:
        return _fail_cli(f"transport error: {exc}")

    checks = {
        "readiness": rc_r == 200,
        "openai_allow": rc_ok == 200,
        "openai_same_model_deny_tier": _is_permission_403(rc_same_tier, body_same_tier),
        "openai_deny_model": _is_permission_403(rc_deny_oa, body_deny_oa),
        "anthropic_v1_allow": rc_a1_ok == 200,
        "anthropic_v1_deny_bracket_model": _is_permission_403(rc_a1_deny, body_a1_deny),
        "anthropic_prefixed_deny_bracket_model": _is_permission_403(rc_a2_deny, body_a2_deny),
    }
    if args.tier0_wild_key_file:
        if not args.anthropic_nsfw_model.endswith(":nsfw"):
            print(
                json.dumps({"ok": False, "error": "--anthropic-nsfw-model must end with :nsfw"}),
                file=sys.stderr,
            )
            return 2
        tw_key = _read_key_file(args.tier0_wild_key_file)
        tw_oa_hdr = {"Authorization": f"Bearer {tw_key}", "Content-Type": "application/json"}
        tw_hdr = {"x-api-key": tw_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        base_model = args.anthropic_nsfw_model[: -len(":nsfw")]
        try:
            # Under Rev 66 §1.2 canonical ACL, `:nsfw` + `rdp_lambda=0.0` is 400 conflict;
            # verify the tier-0 key succeeds on the canonical base model at lambda=0.0 while
            # Anthropic `:nsfw[1m]` (which resolves to lambda=1.0) is rejected with 403 permission_error.
            rc_t0_ok, _ = _req(
                f"{target}/v1/chat/completions",
                method="POST",
                headers=tw_oa_hdr,
                body=json.dumps({
                    "model": base_model,
                    "custom_params": {"rdp_lambda": 0.0},
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                }).encode(),
            )
            rc_t1, b_t1 = _req(
                f"{target}/v1/messages",
                method="POST",
                headers=tw_hdr,
                body=json.dumps({
                    "model": f"{args.anthropic_nsfw_model}[1m]",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                }).encode(),
            )
            rc_t2, b_t2 = _req(
                f"{target}/anthropic/v1/messages",
                method="POST",
                headers=tw_hdr,
                body=json.dumps({
                    "model": f"{args.anthropic_nsfw_model}[1m]",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                }).encode(),
            )
        except _TRANSPORT_EXCS as exc:
            return _fail_cli(f"transport error: {exc}")
        checks["tier0_wild_openai_allow_same_model_lambda0"] = rc_t0_ok == 200
        checks["anthropic_v1_pure_tier_deny"] = _is_permission_403(rc_t1, b_t1)
        checks["anthropic_prefixed_pure_tier_deny"] = _is_permission_403(rc_t2, b_t2)
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "checks": checks}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = _build_parser()
    args = p.parse_args(argv)

    if args.cmd == "rollback-precheck":
        return _run_rollback_precheck(args)

    structured = bool(getattr(args, "structured", False))

    try:
        base = _validate_loopback_url(args.admin_url)
    except ValueError as exc:
        return _fail_cli(str(exc))

    hdrs: dict[str, str] = {}
    if args.cp_key_file:
        require_admin = args.cmd not in ("workers", "metrics")
        try:
            cp_key = _read_cp_key_file(args.cp_key_file, require_admin=require_admin)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            return _fail_cli(str(exc))
        hdrs["Authorization"] = f"Bearer {cp_key}"

    method = "GET"
    url = f"{base}/workers"
    payload: bytes | None = None

    if args.cmd == "workers":
        params: list[tuple[str, str]] = []
        if args.check_rollback_safe:
            params.append(("check_rollback_safe", "true"))
        if args.rollback_workers_json is not None:
            params.append(("rollback_workers_json", args.rollback_workers_json))
        qs = f"?{urlencode(params)}" if params else ""
        url = f"{base}/workers{qs}"
    elif args.cmd == "metrics":
        url = f"{base}/metrics"
        hdrs = {}
    elif args.cmd == "drain-status":
        url = f"{base}/admin/drain-status"
    elif args.cmd == "drain":
        named_cnt = sum(
            x is not None for x in (args.owner, args.expected_generation, args.expected_run_id)
        )
        if named_cnt not in (0, 3):
            return _fail_cli("drain named tuple requires ALL THREE of --owner, --expected-generation, --expected-run-id")
        if args.expected_generation is not None and args.expected_generation < 0:
            return _fail_cli("--expected-generation must be non-negative")
        params = []
        if named_cnt == 3:
            params.append(("owner", args.owner))
            params.append(("expected_generation", str(args.expected_generation)))
            params.append(("expected_run_id", args.expected_run_id))
        qs = f"?{urlencode(params)}" if params else ""
        method = "POST"
        url = f"{base}/admin/drain{qs}"
    elif args.cmd == "drain-abort":
        if args.expected_generation < 0:
            return _fail_cli("--expected-generation must be non-negative")
        qs = urlencode([
            ("owner", args.owner),
            ("expected_generation", str(args.expected_generation)),
            ("expected_run_id", args.expected_run_id),
        ])
        method = "POST"
        url = f"{base}/admin/drain-abort?{qs}"
    elif args.cmd == "undrain":
        named_cnt = sum(
            x is not None for x in (args.owner, args.expected_generation, args.expected_run_id)
        )
        if named_cnt not in (0, 3):
            return _fail_cli("undrain named tuple requires ALL THREE of --owner, --expected-generation, --expected-run-id")
        if args.expected_generation is not None and args.expected_generation < 0:
            return _fail_cli("--expected-generation must be non-negative")
        if args.migration_release and args.reconcile_release:
            return _fail_cli("--migration-release and --reconcile-release are mutually exclusive")
        if args.migration_release or args.reconcile_release:
            if args.force:
                return _fail_cli("--migration-release/--reconcile-release forbid --force")
            if named_cnt != 3:
                return _fail_cli("--migration-release/--reconcile-release require --owner, --expected-generation, --expected-run-id")
        if args.force and named_cnt == 3:
            return _fail_cli("--force cannot be combined with a named owner tuple")
        params = []
        if named_cnt == 3:
            params.append(("owner", args.owner))
            params.append(("expected_generation", str(args.expected_generation)))
            params.append(("expected_run_id", args.expected_run_id))
        if args.migration_release:
            params.append(("migration_release", "true"))
        if args.reconcile_release:
            params.append(("reconcile_release", "true"))
        if args.force:
            params.append(("force", "true"))
        qs = f"?{urlencode(params)}" if params else ""
        method = "POST"
        url = f"{base}/admin/undrain{qs}"
    elif args.cmd == "refresh-drained-probes":
        if args.expected_generation < 0:
            return _fail_cli("--expected-generation must be non-negative")
        qs = urlencode([
            ("owner", args.owner),
            ("expected_generation", str(args.expected_generation)),
            ("expected_run_id", args.expected_run_id),
        ])
        method = "POST"
        url = f"{base}/admin/refresh-drained-probes?{qs}"
    elif args.cmd == "admit-abort":
        if args.expected_admit_gen < 0:
            return _fail_cli("--expected-admit-gen must be non-negative")
        qs = urlencode([
            ("admit_op_id", args.admit_op_id),
            ("worker_id", args.worker_id),
            ("expected_admit_gen", str(args.expected_admit_gen)),
            ("expected_run_id", args.expected_run_id),
        ])
        method = "POST"
        url = f"{base}/admin/admit-abort?{qs}"
    elif args.cmd == "admit-receipt":
        qs = urlencode([("admit_op_id", args.admit_op_id)])
        method = "GET"
        url = f"{base}/admin/admit-receipt?{qs}"
    elif args.cmd == "delete-abort":
        if args.expected_delete_gen < 0 or args.expected_reg_gen < 0:
            return _fail_cli("--expected-delete-gen and --expected-reg-gen must be non-negative")
        qs = urlencode([
            ("worker_id", args.worker_id),
            ("delete_op_id", args.delete_op_id),
            ("expected_delete_gen", str(args.expected_delete_gen)),
            ("expected_run_id", args.expected_run_id),
            ("expected_reg_gen", str(args.expected_reg_gen)),
        ])
        method = "POST"
        url = f"{base}/admin/delete-abort?{qs}"
    elif args.cmd == "acquire-stop-fence":
        if args.expected_fence_gen < 0:
            return _fail_cli("--expected-fence-gen must be non-negative")
        if (args.transfer_from_endpoint is None) != (args.expected_source_fence_gen is None):
            return _fail_cli("--transfer-from-endpoint and --expected-source-fence-gen must be provided together")
        if (args.owner is None) != (args.expected_generation is None):
            return _fail_cli("--owner and --expected-generation must be provided together")
        params = [
            ("worker_id", args.worker_id),
            ("endpoint", args.endpoint),
            ("op_id", args.op_id),
            ("expected_fence_gen", str(args.expected_fence_gen)),
        ]
        if args.transfer_from_endpoint is not None:
            params.append(("transfer_from_endpoint", args.transfer_from_endpoint))
            params.append(("expected_source_fence_gen", str(args.expected_source_fence_gen)))
        if args.expected_run_id is not None:
            params.append(("expected_run_id", args.expected_run_id))
        if args.owner is not None:
            params.append(("owner", args.owner))
            params.append(("expected_generation", str(args.expected_generation)))
        method = "POST"
        url = f"{base}/admin/acquire-stop-fence?{urlencode(params)}"
    elif args.cmd == "clear-stop-fence":
        if args.expected_fence_gen < 0:
            return _fail_cli("--expected-fence-gen must be non-negative")
        if (args.owner is None) != (args.expected_generation is None):
            return _fail_cli("--owner and --expected-generation must be provided together")
        params = [
            ("op_id", args.op_id),
            ("endpoint", args.endpoint),
            ("expected_fence_gen", str(args.expected_fence_gen)),
            ("expected_run_id", args.expected_run_id),
        ]
        if args.owner is not None:
            params.append(("owner", args.owner))
            params.append(("expected_generation", str(args.expected_generation)))
        method = "POST"
        url = f"{base}/admin/clear-stop-fence?{urlencode(params)}"
    elif args.cmd in (
        "check-coverage",
        "commit-reconcile-freeze",
        "ack-reconciled-membership",
        "finalize-stop-fence",
        "recover-quarantined-worker",
    ):
        try:
            payload = _load_json_object_body(args.body_json, args.body_file)
        except (ValueError, OSError) as exc:
            return _fail_cli(str(exc))
        hdrs["Content-Type"] = "application/json"
        method = "POST"
        url = f"{base}/admin/{args.cmd}"
    elif args.cmd == "add":
        named_cnt = sum(
            x is not None for x in (args.expected_run_id, args.admit_op_id, args.expected_admit_gen)
        )
        if named_cnt not in (0, 3):
            return _fail_cli("add named tuple requires ALL THREE of --expected-run-id, --admit-op-id, --expected-admit-gen")
        hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
        body_obj: dict[str, object] = {"id": args.id, "url": args.url, "expected_hosts": hosts}
        if args.verified_rdp_tiers.strip():
            try:
                body_obj["verified_rdp_tiers"] = [
                    float(x.strip()) for x in args.verified_rdp_tiers.split(",") if x.strip()
                ]
            except ValueError:
                return _fail_cli("invalid --verified-rdp-tiers")
        if named_cnt == 3:
            body_obj["expected_run_id"] = args.expected_run_id
            body_obj["admit_op_id"] = args.admit_op_id
            body_obj["expected_admit_gen"] = args.expected_admit_gen
        if args.clear_stop_fence_op_id is not None:
            body_obj["clear_stop_fence_op_id"] = args.clear_stop_fence_op_id
        payload = json.dumps(body_obj).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        method = "POST"
        url = f"{base}/workers"
    elif args.cmd == "remove":
        if args.hold_stop_fence and not args.stop_fence_op_id:
            return _fail_cli("--hold-stop-fence requires --stop-fence-op-id")
        if args.stop_fence_op_id and not args.hold_stop_fence:
            return _fail_cli("--stop-fence-op-id requires --hold-stop-fence")
        params = []
        if args.force:
            params.append(("force", "true"))
        if args.owner is not None:
            params.append(("owner", args.owner))
        if args.expected_generation is not None:
            params.append(("expected_generation", str(args.expected_generation)))
        if args.expected_run_id is not None:
            params.append(("expected_run_id", args.expected_run_id))
        if args.expected_reg_gen is not None:
            params.append(("expected_reg_gen", str(args.expected_reg_gen)))
        if args.expected_url is not None:
            params.append(("expected_url", args.expected_url))
        if args.delete_op_id is not None:
            params.append(("delete_op_id", args.delete_op_id))
        if args.expected_delete_gen is not None:
            params.append(("expected_delete_gen", str(args.expected_delete_gen)))
        if args.hold_stop_fence:
            params.append(("hold_stop_fence", "true"))
            params.append(("stop_fence_op_id", args.stop_fence_op_id))
        qs = f"?{urlencode(params)}" if params else ""
        method = "DELETE"
        url = f"{base}/workers/{quote(args.id, safe='')}{qs}"
    else:
        return 2

    try:
        code, out, rh = _req_with_headers(url, method=method, headers=hdrs, body=payload)
    except _TRANSPORT_EXCS as exc:
        return _fail_cli(f"transport error: {exc}")

    if args.cmd == "drain" and not structured:
        gen_hdr = rh.get("x-drain-generation")
        if 200 <= code < 300 and gen_hdr and gen_hdr.strip().isdigit():
            try:
                obj = json.loads(out)
                if isinstance(obj, dict):
                    obj["drain_generation"] = int(gen_hdr.strip())
                    out = json.dumps(obj)
            except Exception:
                pass

    return _emit_response(code, out, rh, structured)


if __name__ == "__main__":
    sys.exit(main())
