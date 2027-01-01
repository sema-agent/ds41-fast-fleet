#!/usr/bin/env python3
"""Unified recovery guard for ds41-fast-fleet Step B3 and Path C operations.

Provides two auditable, zero-dependency subcommands that share ONE canonical
endpoint normalizer, ONE URL-less reservation resolver, and ONE strict
live-vs-durable inventory reconciler aligned with router/src/store.rs,
router/src/engine.rs, and router/src/server.rs:

  - check-b3:     Verifies refreshed non-target survivor coverage before undrain
                  (Step B4) in either `post-b2-fence` mode (requiring matching
                  finalized live+durable stop fences and a retired durable
                  record) or `path-c-batch` mode (evaluating all durable
                  epoch-0 targets in a Path C batch and emitting a bound JSON
                  attestation for `build-path-c`).
  - build-path-c: Re-verifies live and durable inventory parity immediately
                  before submission, decides `allow_maintenance_drain` at batch
                  level, enforces a verified `check-b3 --mode path-c-batch`
                  attestation whenever `allow_maintenance_drain` is enabled for
                  a batch containing any durable target, and emits the exact
                  atomic `ack-reconciled-membership` JSON payload.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import ipaddress
import json
import math
import re
import sys
from typing import Any

MIN_COLD_CREDIT_GIB = (16 * 1024 * 1024) / (1024 * 1024 * 1024)  # Exact 16 MiB (router/src/engine.rs:8308-8313)
ENGINE_RANKS = 4          # router/src/engine.rs:119
MAX_PROBE_RDP_TIERS = 32  # router/src/engine.rs:120, 6190
MAX_U64 = (1 << 64) - 1
OP_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
VALID_MAINT_AUTH_SOURCES = frozenset({"allow_maintenance_drain", "delete_terminal_removed_200"})


def canon_ep(raw: Any) -> str | None:
    """Router-equivalent canonical HTTP endpoint normalizer (router/src/auth.rs)."""
    if not isinstance(raw, str):
        return None
    u = raw.strip().rstrip("/")
    if not u or len(u) > 256 or "://" not in u:
        return None
    sch, rest = u.split("://", 1)
    if (
        sch.lower() != "http"
        or not rest
        or any(ord(c) <= 32 or ord(c) >= 127 for c in rest)
        or any(c in rest for c in "?#/\\@")
    ):
        return None
    if rest.startswith("["):
        eb = rest.find("]")
        if eb < 0 or eb + 1 >= len(rest) or rest[eb + 1] != ":":
            return None
        inner, pstr = rest[1:eb], rest[eb + 2:]
        if "%" in inner:
            return None
        try:
            ip6 = ipaddress.IPv6Address(inner)
        except ValueError:
            return None
        ch = str(ip6.ipv4_mapped) if ip6.ipv4_mapped is not None else str(ip6)
        hp = f"[{ch}]" if ":" in ch else ch
    else:
        if rest.count(":") != 1:
            return None
        h, pstr = rest.split(":", 1)
        if not h:
            return None
        hl = h.lower()
        try:
            hp = str(ipaddress.IPv4Address(hl))
        except ValueError:
            hp = hl
    if not pstr.isdigit() or not (0 <= int(pstr) <= 65535):
        return None
    return f"http://{hp}:{int(pstr)}"


def _parse_optional_entry_ep(ent: dict[str, Any], ctx: str) -> str | None:
    """Parse an optional endpoint from `url`/`endpoint` fields.

    Returns `None` ONLY when both fields are absent/null/empty string (a valid
    URL-less standalone RESERVED admission per router/src/store.rs:12540-12546).
    Raises SystemExit on any malformed non-empty endpoint or conflicting pair.
    """
    vals: list[str] = []
    for k in ("url", "endpoint"):
        if k not in ent:
            continue
        raw = ent[k]
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            continue
        c = canon_ep(raw)
        if c is None:
            raise SystemExit(f"{ctx} has malformed {k}={raw!r}")
        vals.append(c)
    if not vals:
        return None
    if len(vals) == 2 and vals[0] != vals[1]:
        raise SystemExit(f"{ctx} has conflicting url/endpoint ({vals[0]!r} != {vals[1]!r})")
    return vals[0]


def _parse_required_entry_ep(ent: dict[str, Any], ctx: str) -> str:
    ep = _parse_optional_entry_ep(ent, ctx)
    if ep is None:
        raise SystemExit(f"{ctx} missing required endpoint/url")
    return ep


def _unwrap_structured(raw_s: str, ctx: str) -> dict[str, Any]:
    try:
        env = json.loads(raw_s)
    except Exception as exc:
        raise SystemExit(f"{ctx} invalid JSON: {exc}") from exc
    if not isinstance(env, dict) or env.get("http_status") != 200 or not isinstance(env.get("body"), dict):
        st = env.get("http_status") if isinstance(env, dict) else None
        raise SystemExit(f"{ctx} --structured envelope invalid or non-200: {st!r}")
    return env["body"]


def _parse_json_obj(raw_s: str, ctx: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw_s)
    except Exception as exc:
        raise SystemExit(f"{ctx} invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise SystemExit(f"{ctx} must be a JSON object")
    return obj


def _pos_int(v: Any) -> int | None:
    return v if (isinstance(v, int) and not isinstance(v, bool) and v >= 1) else None


def _nonneg_int(v: Any) -> int | None:
    return v if (isinstance(v, int) and not isinstance(v, bool) and v >= 0) else None


def _u64(v: Any) -> int | None:
    return v if (isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_U64) else None


def _finite_num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return float(v)
    return None


def _parse_engine_gen(v: Any) -> int | None:
    """Exact mirror of router/src/engine.rs:7299-7307."""
    if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_U64:
        return v
    if isinstance(v, str) and 1 <= len(v) <= 16 and all(c in "0123456789abcdefABCDEF" for c in v):
        n = int(v, 16)
        return n if n != 0 else None
    return None


def _parse_at_unix(v: Any) -> float | None:
    n = _finite_num(v)
    if n is not None:
        return n
    if isinstance(v, str) and v.strip():
        try:
            dt = datetime.datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return None
        ts = dt.timestamp()
        return ts if math.isfinite(ts) else None
    return None


def _valid_op_token(v: Any) -> str | None:
    if isinstance(v, str) and OP_TOKEN_RE.fullmatch(v):
        return v
    return None


def _parse_planned_targets(raw_json: str, ctx: str, *, allow_empty: bool) -> dict[tuple[str, str], dict[str, Any]]:
    try:
        raw_list = json.loads(raw_json) if raw_json.strip() else []
    except Exception as exc:
        raise SystemExit(f"{ctx} invalid planned targets JSON: {exc}") from exc
    if not isinstance(raw_list, list):
        raise SystemExit(f"{ctx} planned targets must be a JSON list")
    if not allow_empty and not raw_list:
        raise SystemExit(f"{ctx} planned targets must be a non-empty JSON list")

    targets: dict[tuple[str, str], dict[str, Any]] = {}
    seen_op_ids: dict[str, tuple[str, str]] = {}
    for item in raw_list:
        if not isinstance(item, dict):
            raise SystemExit(f"{ctx} planned target item must be a JSON object")
        twid = item.get("worker_id")
        if not isinstance(twid, str) or not twid.strip() or twid != twid.strip():
            raise SystemExit(f"{ctx} invalid target worker_id: {item!r}")
        tcanon = _parse_required_entry_ep(item, f"{ctx} target {twid!r}")
        tmode = item.get("mode")
        if tmode not in ("reservation_only", "epoch0_worker_ext"):
            raise SystemExit(f"{ctx} target {twid!r} mode must be 'reservation_only' or 'epoch0_worker_ext', got {tmode!r}")
        tops = item.get("op_ids")
        if (
            not isinstance(tops, list)
            or not tops
            or not all(_valid_op_token(op) is not None for op in tops)
            or len(set(tops)) != len(tops)
        ):
            raise SystemExit(f"{ctx} target {twid!r} op_ids must be a non-empty list of unique valid op tokens")
        tkey = (twid, tcanon)
        if tkey in targets:
            raise SystemExit(f"{ctx} duplicate planned target {tkey!r}")
        for op in tops:
            if op in seen_op_ids:
                raise SystemExit(f"{ctx} duplicate op_id {op!r} across targets {seen_op_ids[op]!r} and {tkey!r}")
            seen_op_ids[op] = tkey
        targets[tkey] = {
            "worker_id": twid,
            "url": tcanon,
            "mode": tmode,
            "op_ids": sorted(tops),
        }
    return targets


def _planned_targets_sha256(targets: dict[tuple[str, str], dict[str, Any]]) -> str:
    canonical = [
        {
            "worker_id": s["worker_id"],
            "url": s["url"],
            "mode": s["mode"],
            "op_ids": sorted(s["op_ids"]),
        }
        for _, s in sorted(targets.items())
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _ent_matches_target(ent: Any, wid: str, ep: str) -> bool:
    if not isinstance(ent, dict):
        return False
    ew = ent.get("worker_id") if "worker_id" in ent else ent.get("id")
    if ew == wid:
        return True
    for ek in ("url", "endpoint"):
        raw = ent.get(ek)
        if isinstance(raw, str) and raw.strip():
            ec = canon_ep(raw)
            if ec is not None and ec == ep:
                return True
    return False


def _extract_durable_obligation(rec: dict[str, Any], wid: str, ep: str, ctx: str) -> dict[str, Any]:
    for bk in ("last_eligible_before_drain", "cumulative_need_auth", "cumulative_had_confirmed_v2"):
        if not isinstance(rec.get(bk), bool):
            raise SystemExit(f"{ctx} missing or malformed boolean {bk!r} in durable record for {wid} ({ep})")
    sc = _nonneg_int(rec.get("last_confirmed_rdp_selector_contract"))
    if sc is None:
        raise SystemExit(f"{ctx} missing or malformed integer last_confirmed_rdp_selector_contract for {wid} ({ep})")
    raw_tiers = rec.get("cumulative_protected_tiers")
    if (
        not isinstance(raw_tiers, list)
        or not all(_finite_num(v) is not None for v in raw_tiers)
    ):
        raise SystemExit(f"{ctx} missing or malformed cumulative_protected_tiers list for {wid} ({ep})")
    cov_rev = _nonneg_int(rec.get("coverage_rev"))
    return {
        "worker_id": wid,
        "url": ep,
        "coverage_rev": cov_rev,
        "pending_admit_op": rec.get("pending_admit_op"),
        "is_eligible": rec["last_eligible_before_drain"],
        "need_auth": rec["cumulative_need_auth"],
        "protected_tiers": sorted({float(v) for v in raw_tiers if float(v) != 0.0}),
        "had_confirmed_v2": rec["cumulative_had_confirmed_v2"] or (sc >= 2),
    }


def reconcile_inventories(
    *,
    raw_wk_list: Any,
    raw_wk_unsettled: Any,
    raw_wk_fences: Any,
    raw_st_recs: Any,
    raw_st_par: Any,
    raw_st_fences: Any,
    planned_targets: dict[tuple[str, str], dict[str, Any]],
    ctx: str,
    post_b2_target_key: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Strictly cross-check live /workers vs durable --inspect-safety-store inventories.

    Never unions missing observations:
      1. Requires exact 1-to-1 parity between durable `records[]` (pending_admit_op,
         pending_admit_run_id, committed_registered, committed_reg_epoch, coverage_rev)
         and `pending_admit_records[]` (router/src/store.rs:13458-13489).
      2. Resolves BOTH URL-bearing and URL-less (`url=""`/`None`) standalone RESERVED
         admissions in live `unsettled_worker_writes[]`, requiring a unique
         `(worker_id, op_id)` target mapping and rejecting ambiguous mappings.
      3. Requires every durable `epoch0_worker_ext` `pending_admit_op` to ALSO be
         present with matching canonical URL in live `unsettled_worker_writes[]`,
         and requires exact equality between planned `op_ids` and mapped live ops.
      4. Rejects unaccounted live reservations, unaccounted durable pending rows,
         and unaccounted absent/pending durable `records[]` rows globally.
    """
    if not isinstance(raw_wk_list, list) or not isinstance(raw_wk_unsettled, list):
        raise SystemExit(f"{ctx} /workers missing required list(s) (workers, unsettled_worker_writes)")
    if not isinstance(raw_st_recs, list) or not isinstance(raw_st_par, list) or not isinstance(raw_st_fences, list):
        raise SystemExit(
            f"{ctx} --inspect-safety-store missing required durable inventory list(s) "
            "(records, pending_admit_records, active_stop_fences)"
        )
    if raw_wk_fences is not None and not isinstance(raw_wk_fences, list):
        raise SystemExit(f"{ctx} /workers endpoint_stop_fences is not a list")

    # 1. Index live workers cleanly.
    live_worker_ids: set[str] = set()
    live_worker_urls: set[str] = set()
    live_worker_keys: set[tuple[str, str]] = set()
    for w in raw_wk_list:
        if not isinstance(w, dict):
            raise SystemExit(f"{ctx} malformed worker entry in /workers: {w!r}")
        wid = w.get("id")
        wep = _parse_required_entry_ep(w, f"{ctx} live worker {wid!r}")
        if not isinstance(wid, str) or not wid.strip():
            raise SystemExit(f"{ctx} live worker missing valid id: {w!r}")
        live_worker_ids.add(wid)
        live_worker_urls.add(wep)
        live_worker_keys.add((wid, wep))

    # 2. Parse durable records[] and pending_admit_records[] and enforce exact 1-to-1 parity.
    recs_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for r in raw_st_recs:
        if not isinstance(r, dict):
            raise SystemExit(f"{ctx} malformed durable records[] entry: {r!r}")
        rwid = r.get("worker_id")
        if not isinstance(rwid, str) or not rwid.strip():
            raise SystemExit(f"{ctx} durable records[] entry missing valid worker_id: {r!r}")
        rep = _parse_required_entry_ep(r, f"{ctx} durable record {rwid!r}")
        rkey = (rwid, rep)
        if rkey in recs_by_key:
            raise SystemExit(f"{ctx} duplicate durable records[] entry for {rkey!r}")
        if not isinstance(r.get("committed_registered"), bool):
            raise SystemExit(f"{ctx} durable records[] entry {rkey!r} missing boolean committed_registered")
        if _nonneg_int(r.get("committed_reg_epoch")) is None:
            raise SystemExit(f"{ctx} durable records[] entry {rkey!r} missing non-negative int committed_reg_epoch")
        rpop = r.get("pending_admit_op")
        if rpop is not None:
            if _valid_op_token(rpop) is None:
                raise SystemExit(f"{ctx} durable records[] entry {rkey!r} has malformed pending_admit_op={rpop!r}")
            if _nonneg_int(r.get("coverage_rev")) is None:
                raise SystemExit(f"{ctx} durable records[] entry {rkey!r} missing non-negative int coverage_rev")
            if not isinstance(r.get("pending_admit_run_id"), str) or not r["pending_admit_run_id"]:
                raise SystemExit(f"{ctx} durable records[] entry {rkey!r} missing non-empty pending_admit_run_id")
        recs_by_key[rkey] = r

    par_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for p in raw_st_par:
        if not isinstance(p, dict):
            raise SystemExit(f"{ctx} malformed durable pending_admit_records[] entry: {p!r}")
        pwid = p.get("worker_id")
        if not isinstance(pwid, str) or not pwid.strip():
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry missing valid worker_id: {p!r}")
        pep = _parse_required_entry_ep(p, f"{ctx} durable pending_admit_records[] {pwid!r}")
        pop = _valid_op_token(p.get("pending_admit_op"))
        if pop is None:
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry {(pwid, pep)!r} missing valid pending_admit_op")
        if not isinstance(p.get("pending_admit_run_id"), str) or not p["pending_admit_run_id"]:
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry {(pwid, pep)!r} missing non-empty pending_admit_run_id")
        if not isinstance(p.get("committed_registered"), bool):
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry {(pwid, pep)!r} missing boolean committed_registered")
        if _nonneg_int(p.get("committed_reg_epoch")) is None:
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry {(pwid, pep)!r} missing non-negative int committed_reg_epoch")
        if _nonneg_int(p.get("coverage_rev")) is None:
            raise SystemExit(f"{ctx} durable pending_admit_records[] entry {(pwid, pep)!r} missing non-negative int coverage_rev")
        pkey = (pwid, pep)
        if pkey in par_by_key:
            raise SystemExit(f"{ctx} duplicate durable pending_admit_records[] entry for {pkey!r}")
        par_by_key[pkey] = p

    # Exact bijective parity between records[].pending_admit_op and pending_admit_records[] (router/src/store.rs:13458-13489)
    for rkey, rec in sorted(recs_by_key.items()):
        rpop = rec.get("pending_admit_op")
        par = par_by_key.get(rkey)
        if rpop is not None:
            if par is None:
                raise SystemExit(
                    f"{ctx} contradictory durable inventory: records[] for {rkey!r} has "
                    f"pending_admit_op={rpop!r} but no matching pending_admit_records[] row"
                )
            for fk in ("pending_admit_op", "pending_admit_run_id", "committed_registered", "committed_reg_epoch", "coverage_rev"):
                if par.get(fk) != rec.get(fk):
                    raise SystemExit(
                        f"{ctx} contradictory durable inventory for {rkey!r}: "
                        f"pending_admit_records.{fk}={par.get(fk)!r} != records.{fk}={rec.get(fk)!r}"
                    )
        elif par is not None:
            raise SystemExit(
                f"{ctx} contradictory durable inventory: pending_admit_records[] has row for {rkey!r} "
                "but records[].pending_admit_op is null"
            )
    orphan_par = sorted(set(par_by_key) - set(recs_by_key))
    if orphan_par:
        raise SystemExit(f"{ctx} contradictory durable inventory: orphan pending_admit_records[] missing from records[]: {orphan_par!r}")

    # 3. Parse live unsettled_worker_writes[] and resolve BOTH URL-bearing and URL-less reservations.
    planned_by_wid: dict[str, list[tuple[str, str]]] = {}
    for tkey in sorted(planned_targets):
        planned_by_wid.setdefault(tkey[0], []).append(tkey)

    live_mapped: dict[tuple[str, str], set[tuple[str, bool]]] = {}
    seen_live_ops: set[str] = set()
    for u in raw_wk_unsettled:
        if not isinstance(u, dict):
            raise SystemExit(f"{ctx} malformed unsettled_worker_writes entry: {u!r}")
        if u.get("kind") != "pending_admit" or u.get("reason") != "unresolved_named_prepub_reservation":
            raise SystemExit(
                f"{ctx} refused: non-reservation unsettled_worker_writes entry "
                f"({u.get('kind')!r}/{u.get('reason')!r})"
            )
        uwid = u.get("worker_id")
        uop = _valid_op_token(u.get("op_id"))
        if not isinstance(uwid, str) or not uwid.strip() or uop is None:
            raise SystemExit(f"{ctx} malformed reservation entry in unsettled_worker_writes: {u!r}")
        if uop in seen_live_ops:
            raise SystemExit(f"{ctx} duplicate op_id {uop!r} in live unsettled_worker_writes")
        seen_live_ops.add(uop)

        ucanon = _parse_optional_entry_ep(u, f"{ctx} unsettled_worker_writes[{uwid!r}/{uop!r}]")
        if ucanon is not None:
            ukey = (uwid, ucanon)
            if ukey not in planned_targets:
                raise SystemExit(f"{ctx} refused: unaccounted/unplanned live unsettled_worker_writes target {ukey!r} (op_id={uop!r})")
            live_mapped.setdefault(ukey, set()).add((uop, False))
        else:
            # URL-less standalone RESERVED admission (router/src/store.rs:12540-12546, router/src/server.rs:13347-13357):
            # requires a UNIQUE planned target for worker_id AND explicit op_id authorization on that target!
            if uwid in live_worker_ids:
                raise SystemExit(f"{ctx} refused: URL-less reservation op_id={uop!r} belongs to live worker {uwid!r}")
            cands = planned_by_wid.get(uwid, [])
            if len(cands) != 1:
                raise SystemExit(
                    f"{ctx} refused: URL-less reservation for worker_id={uwid!r} (op_id={uop!r}) requires "
                    f"an unambiguous unique planned target (found {len(cands)} matching target(s): {cands!r})"
                )
            ukey = cands[0]
            if uop not in planned_targets[ukey]["op_ids"]:
                raise SystemExit(
                    f"{ctx} refused: URL-less reservation op_id={uop!r} for worker_id={uwid!r} "
                    f"is not explicitly authorized in target {ukey!r} op_ids"
                )
            live_mapped.setdefault(ukey, set()).add((uop, True))

    # 4. Global durable completeness + bidirectional live-to-durable parity checks.
    unaccounted_par = sorted(set(par_by_key) - set(planned_targets))
    if unaccounted_par:
        raise SystemExit(f"{ctx} refused: unaccounted target(s) in durable pending_admit_records[]: {unaccounted_par!r}")
    all_fences: list[Any] = list(raw_st_fences) + (list(raw_wk_fences) if raw_wk_fences is not None else [])
    for lkey in sorted(live_worker_keys):
        lrec = recs_by_key.get(lkey)
        if lrec is None:
            raise SystemExit(f"{ctx} contradictory inventory: live worker {lkey!r} is missing from durable records[]")
        if lrec["committed_registered"] is not True or _pos_int(lrec.get("committed_reg_epoch")) is None:
            raise SystemExit(
                f"{ctx} contradictory inventory: live worker {lkey!r} has non-committed durable record "
                f"(committed_registered={lrec['committed_registered']!r}, epoch={lrec.get('committed_reg_epoch')!r})"
            )
        if lrec.get("pending_admit_op") is not None:
            raise SystemExit(
                f"{ctx} contradictory inventory: live worker {lkey!r} still has durable pending_admit_op={lrec.get('pending_admit_op')!r}"
            )
        if any(_ent_matches_target(f, lkey[0], lkey[1]) for f in all_fences):
            raise SystemExit(f"{ctx} contradictory inventory: live worker {lkey!r} has a conflicting active stop fence")
    for rkey, rec in sorted(recs_by_key.items()):
        if rkey in live_worker_keys or rkey in planned_targets or (post_b2_target_key is not None and rkey == post_b2_target_key):
            continue
        if rec["committed_registered"] is True or rec.get("pending_admit_op") is not None:
            raise SystemExit(
                f"{ctx} refused: unaccounted absent/pending durable records[] row for {rkey!r} "
                "(must reconcile together or via Path 0/A/B)"
            )

    # 5. Per-target strict parity validation (NO unioning of missing live or durable observations!).
    epoch0_recs: dict[tuple[str, str], dict[str, Any]] = {}
    for tkey, spec in sorted(planned_targets.items()):
        twid, tep, tmode, tops = spec["worker_id"], spec["url"], spec["mode"], spec["op_ids"]
        if twid in live_worker_ids or tep in live_worker_urls:
            raise SystemExit(f"{ctx} refused: planned target {tkey!r} is currently live in /workers")
        if any(_ent_matches_target(f, twid, tep) for f in all_fences):
            raise SystemExit(f"{ctx} refused: planned target {tkey!r} has an active stop fence")

        matching_recs = [(rk, rv) for rk, rv in recs_by_key.items() if rk[0] == twid or rk[1] == tep]
        matching_par_any = [pk for pk in par_by_key if pk[0] == twid or pk[1] == tep]
        mapped_entries = live_mapped.get(tkey, set())
        live_ops_all = {op for op, _ul in mapped_entries}
        live_ops_with_url = {op for op, ul in mapped_entries if not ul}

        if tmode == "reservation_only":
            if matching_recs:
                raise SystemExit(
                    f"{ctx} reservation_only refused for {tkey!r}: durable records[] has an existing row "
                    "(use epoch0_worker_ext or Path B!)"
                )
            if matching_par_any:
                raise SystemExit(
                    f"{ctx} reservation_only refused for {tkey!r}: durable pending_admit_records[] has a row "
                    "(use epoch0_worker_ext!)"
                )
            if not live_ops_all:
                raise SystemExit(f"{ctx} reservation_only found zero live unsettled_worker_writes entries for {tkey!r}")
            if set(tops) != live_ops_all:
                raise SystemExit(
                    f"{ctx} reservation_only op_ids mismatch for {tkey!r}: "
                    f"authorized={sorted(tops)!r} != live={sorted(live_ops_all)!r}"
                )
        else:
            if len(matching_recs) != 1 or matching_recs[0][0] != tkey:
                raise SystemExit(
                    f"{ctx} epoch0_worker_ext requires exact 1 durable records[] row for {tkey!r}, "
                    f"found {[rk for rk, _ in matching_recs]!r}"
                )
            rec = matching_recs[0][1]
            if rec["committed_registered"] is not False:
                raise SystemExit(
                    f"{ctx} epoch0_worker_ext refused for {tkey!r}: "
                    f"committed_registered={rec['committed_registered']!r} != false"
                )
            if rec["committed_reg_epoch"] != 0:
                raise SystemExit(
                    f"{ctx} epoch0_worker_ext refused for {tkey!r}: "
                    f"committed_reg_epoch={rec['committed_reg_epoch']!r} != 0 "
                    "(previously committed worker must use Path 0/A/B!)"
                )
            dur_op = rec.get("pending_admit_op")
            if not isinstance(dur_op, str) or not dur_op:
                raise SystemExit(f"{ctx} epoch0_worker_ext target {tkey!r} missing durable pending_admit_op")
            # Durable pending_admit_op MUST ALSO exist in live unsettled_worker_writes with matching URL!
            if dur_op not in live_ops_with_url:
                raise SystemExit(
                    f"{ctx} contradictory inventory for epoch0_worker_ext target {tkey!r}: "
                    f"durable pending_admit_op={dur_op!r} is missing from live URL-bearing unsettled_worker_writes[] "
                    f"(live_with_url={sorted(live_ops_with_url)!r}, live_all={sorted(live_ops_all)!r})"
                )
            if set(tops) != live_ops_all:
                raise SystemExit(
                    f"{ctx} epoch0_worker_ext op_ids mismatch for {tkey!r}: "
                    f"authorized={sorted(tops)!r} != live={sorted(live_ops_all)!r}"
                )
            epoch0_recs[tkey] = rec

    return {
        "live_worker_ids": live_worker_ids,
        "live_worker_urls": live_worker_urls,
        "live_worker_keys": live_worker_keys,
        "recs_by_key": recs_by_key,
        "par_by_key": par_by_key,
        "live_mapped": {k: sorted(v) for k, v in live_mapped.items()},
        "epoch0_recs": epoch0_recs,
    }


def _validate_post_b2_stop_fence(
    *,
    fence_list: Any,
    lbl: str,
    tid: str,
    tep: str,
    want_op_id: str,
    want_fence_gen: int,
    want_reg_epoch: int,
    want_rid: str,
    want_owner: str,
    want_gen: int,
    is_durable: bool,
) -> tuple[Any, ...]:
    if not isinstance(fence_list, list):
        raise SystemExit(f"B3 {lbl} stop fence list is not a list")
    matches = [f for f in fence_list if _ent_matches_target(f, tid, tep)]
    if len(matches) != 1:
        raise SystemExit(
            f"B3 post-b2-fence requires exact 1 finalized stop fence for {(tid, tep)!r} in {lbl}, found {len(matches)}"
        )
    f = matches[0]
    if not isinstance(f, dict):
        raise SystemExit(f"B3 {lbl} stop fence entry is not an object")
    fwid = f.get("worker_id")
    fep = _parse_required_entry_ep(f, f"B3 {lbl} stop fence")
    if fwid != tid or fep != tep:
        raise SystemExit(f"B3 {lbl} stop fence identity mismatch: got {(fwid, fep)!r} != want {(tid, tep)!r}")
    fop = f.get("op_id")
    if fop != want_op_id:
        raise SystemExit(f"B3 {lbl} stop fence op_id={fop!r} != expected {want_op_id!r}")
    fgen = _pos_int(f.get("fence_gen"))
    if fgen != want_fence_gen:
        raise SystemExit(f"B3 {lbl} stop fence fence_gen={f.get('fence_gen')!r} != expected {want_fence_gen!r}")
    if f.get("removal_committed") is not True:
        raise SystemExit(f"B3 {lbl} stop fence removal_committed={f.get('removal_committed')!r} != true")
    f_mode = f.get("auth_mode")
    if not isinstance(f_mode, str) or not f_mode.strip():
        raise SystemExit(f"B3 {lbl} stop fence missing valid auth_mode={f_mode!r}")
    cov_v = f.get("coverage_verified")
    if f_mode == "maintenance_force_lease":
        if cov_v is not False:
            raise SystemExit(
                f"B3 {lbl} maintenance_force_lease stop fence expected coverage_verified=false, got {cov_v!r}"
            )
    elif cov_v is not True:
        raise SystemExit(f"B3 {lbl} stop fence coverage_verified={cov_v!r} != true (auth_mode={f_mode!r})")
    f_ep = _pos_int(f.get("committed_reg_epoch"))
    if f_ep != want_reg_epoch:
        raise SystemExit(
            f"B3 {lbl} stop fence committed_reg_epoch={f.get('committed_reg_epoch')!r} != durable record {want_reg_epoch!r}"
        )
    if f.get("committed_run_id") != want_rid:
        raise SystemExit(f"B3 {lbl} stop fence committed_run_id={f.get('committed_run_id')!r} != {want_rid!r}")
    f_src = f.get("auth_source")
    if f_src not in VALID_MAINT_AUTH_SOURCES:
        raise SystemExit(f"B3 {lbl} stop fence auth_source={f_src!r} not in {sorted(VALID_MAINT_AUTH_SOURCES)!r}")
    if f.get("auth_drain_owner") != want_owner:
        raise SystemExit(f"B3 {lbl} stop fence auth_drain_owner={f.get('auth_drain_owner')!r} != {want_owner!r}")
    if _pos_int(f.get("auth_drain_gen")) != want_gen:
        raise SystemExit(f"B3 {lbl} stop fence auth_drain_gen={f.get('auth_drain_gen')!r} != {want_gen!r}")
    if is_durable:
        if f.get("active") is not True:
            raise SystemExit(f"B3 {lbl} durable stop fence active={f.get('active')!r} != true")
    else:
        if f.get("clearing_by") is not None:
            raise SystemExit(f"B3 {lbl} live stop fence clearing_by={f.get('clearing_by')!r} != null")
    return (fwid, fep, fop, fgen, f_mode, f_src, want_owner, want_gen, f_ep, want_rid)


def _live_load_ranks_fresh(
    w: dict[str, Any],
    entry: Any,
    *,
    load_stale_s: float,
    mem_low_hard_gib: float,
) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    fetch_ts = _finite_num(entry.get("fetch_unix_ts"))
    hdr_wi = entry.get("header_worker_instance_id")
    ld = entry.get("body")
    if fetch_ts is None or not isinstance(ld, dict):
        return None
    sv = ld.get("schema_version")
    if not isinstance(sv, int) or isinstance(sv, bool) or sv != 2:
        return None
    if ld.get("engine_load_supported") is not True or ld.get("maint") is not False or ld.get("engine_stats") != "live":
        return None
    if ld.get("credit_unverified") is True:
        return None
    # Mirror router Stage A/B mandatory v2 schema (router/src/engine.rs:6190, 6273-6280, 6337-6366, 6411-6412):
    max_s = _u64(ld.get("max_slots"))
    if max_s is None or max_s == 0:
        return None
    if _u64(ld.get("active_slots")) is None or _u64(ld.get("queued_reqs")) is None:
        return None
    if _parse_engine_gen(ld.get("engine_gen")) is None:
        return None
    if "rdp_allow" in ld:
        ra = ld.get("rdp_allow")
        if (
            not isinstance(ra, list)
            or len(ra) > MAX_PROBE_RDP_TIERS
            or not all(_finite_num(x) is not None for x in ra)
        ):
            return None
    wi = w.get("last_worker_instance_id")
    if not isinstance(wi, str) or not wi or ld.get("worker_instance_id") != wi or hdr_wi != wi:
        return None
    raw_hosts = ld.get("hosts")
    if isinstance(raw_hosts, list) and len(raw_hosts) == ENGINE_RANKS:
        rank_items = [(h.get("host"), h) for h in raw_hosts if isinstance(h, dict)]
        if len(rank_items) != ENGINE_RANKS:
            return None
    elif isinstance(raw_hosts, dict) and len(raw_hosts) == ENGINE_RANKS:
        rank_items = list(raw_hosts.items())
    else:
        return None
    seen_hosts: set[str] = set()
    credits: list[float] = []
    for h_key, h_obj in rank_items:
        if not isinstance(h_key, str) or not h_key or h_key in seen_hosts or not isinstance(h_obj, dict):
            return None
        if h_obj.get("host") not in (None, h_key) or h_obj.get("fresh") is not True:
            return None
        at_s = _parse_at_unix(h_obj.get("at"))
        if at_s is None:
            return None
        age_s = fetch_ts - at_s
        if age_s > load_stale_s or age_s < -30.0:
            return None
        avail = _finite_num(h_obj.get("mem_avail_gib"))
        cred = _finite_num(h_obj.get("mem_credit_gib"))
        if avail is None or avail < mem_low_hard_gib or cred is None or cred < MIN_COLD_CREDIT_GIB:
            return None
        seen_hosts.add(h_key)
        credits.append(cred)
    if len(seen_hosts) != ENGINE_RANKS:
        return None
    exp_hosts = w.get("expected_hosts")
    if isinstance(exp_hosts, list) and exp_hosts:
        if len(exp_hosts) != ENGINE_RANKS or len(set(exp_hosts)) != ENGINE_RANKS or seen_hosts != set(exp_hosts):
            return None
    min_c = _finite_num(ld.get("min_mem_credit_gib"))
    if min_c is None or min_c < MIN_COLD_CREDIT_GIB or abs(min_c - min(credits)) > 1e-4:
        return None
    return ld


def _is_v2_usable(w: dict[str, Any], ld: dict[str, Any]) -> bool:
    rsc_w = w.get("rdp_selector_contract")
    rsc_ld = ld.get("rdp_selector_contract")
    return (
        w.get("v2_transport_verified") is True
        and w.get("v2_handshake_transport_veto") is False
        and isinstance(rsc_w, int) and not isinstance(rsc_w, bool) and rsc_w >= 2
        and isinstance(rsc_ld, int) and not isinstance(rsc_ld, bool) and rsc_ld >= 2
    )


def _exact_tier_in_table(table: list[float], lam: float) -> bool:
    """Exact match + 1e-6*(1+1e-9) ambiguity rejection matching router/src/engine.rs:5731-5741."""
    if not any(t == lam for t in table):
        return False
    eps = 1e-6 * (1.0 + 1e-9)
    return not any(t != lam and abs(t - lam) <= eps for t in table)


def _supports_fresh_tier(w: dict[str, Any], ld: dict[str, Any], lam: float, need_auth: bool) -> bool:
    if need_auth and w.get("has_seen_authoritative_rdp_allow") is not True:
        return False
    raw_allow = ld.get("rdp_allow")
    if not isinstance(raw_allow, list) or len(raw_allow) > MAX_PROBE_RDP_TIERS or not all(_finite_num(x) is not None for x in raw_allow):
        return False
    return _exact_tier_in_table([float(x) for x in raw_allow], lam)


def cmd_check_b3(args: argparse.Namespace) -> int:
    ref_b = _unwrap_structured(args.refresh_json, "B3 refresh-drained-probes")
    dr = _unwrap_structured(args.drain_json, "B3 drain-status")
    wk_pre = _unwrap_structured(args.workers_pre_json, "B3 workers-pre")
    wk_post = _unwrap_structured(args.workers_post_json, "B3 workers-post")
    st = _parse_json_obj(args.safety_store_json, "B3 --inspect-safety-store")
    live_loads = _parse_json_obj(args.live_loads_json, "B3 live_loads")

    want_owner = args.drain_owner
    want_gen = _pos_int(args.drain_gen)
    if want_gen is None:
        raise SystemExit(f"B3 invalid --drain-gen={args.drain_gen!r}")
    want_rid = args.router_run_id
    want_ssid = args.safety_store_id
    want_db = args.state_path
    if args.approved_reduced_coverage not in ("yes", "no"):
        raise SystemExit(f"B3 --approved-reduced-coverage must be 'yes' or 'no', got {args.approved_reduced_coverage!r}")
    approved = (args.approved_reduced_coverage == "yes")
    load_stale_s = float(args.load_stale_secs)
    mem_low_hard_gib = float(args.mem_low_hard_gib)
    if not math.isfinite(load_stale_s) or load_stale_s <= 0.0:
        raise SystemExit(f"B3 invalid LOAD_STALE_SECS={load_stale_s!r}")
    if not math.isfinite(mem_low_hard_gib) or mem_low_hard_gib <= 0.0:
        raise SystemExit(f"B3 invalid MEM_LOW_HARD_GIB={mem_low_hard_gib!r} (must be positive finite GiB)")

    if (
        st.get("db_exists") is not True
        or st.get("safety_store_persistent") is not True
        or st.get("active_run") is not True
        or st.get("store_lock_uncontested") is not False
    ):
        raise SystemExit("B3 --inspect-safety-store reports missing/non-persistent/inactive or uncontested safety store")
    if ref_b.get("ok") is not True or ref_b.get("router_run_id") != want_rid:
        raise SystemExit(f"B3 refresh-drained-probes response invalid or router_run_id mismatch: {ref_b!r}")
    ref_workers = ref_b.get("refreshed_workers")
    if not isinstance(ref_workers, list) or not all(isinstance(x, str) for x in ref_workers):
        raise SystemExit(f"B3 refresh-drained-probes missing refreshed_workers list: {ref_b!r}")
    ref_inv = _nonneg_int(ref_b.get("inventory_epoch"))
    pre_inv = _nonneg_int(wk_pre.get("inventory_epoch"))
    post_inv = _nonneg_int(wk_post.get("inventory_epoch"))
    if ref_inv is None or pre_inv != ref_inv or post_inv != ref_inv:
        raise SystemExit(f"B3 inventory_epoch drifted across refresh/pre/post snapshots ({ref_inv!r}/{pre_inv!r}/{post_inv!r})")
    if (
        dr.get("safety_store_id") != want_ssid
        or wk_pre.get("safety_store_id") != want_ssid
        or wk_post.get("safety_store_id") != want_ssid
        or st.get("safety_store_id") != want_ssid
    ):
        raise SystemExit("B3 safety_store_id mismatch across snapshots (Rule 0.1 hard-stop!)")
    if st.get("resolved_db_path") != want_db:
        raise SystemExit(f"B3 resolved_db_path mismatch: got={st.get('resolved_db_path')!r} want={want_db!r}")
    if (
        dr.get("draining") is not True
        or dr.get("owner") != want_owner
        or _pos_int(dr.get("generation")) != want_gen
        or dr.get("router_run_id") != want_rid
    ):
        raise SystemExit(f"B3 drain-status lease mismatch: {dr!r}")
    for ck in ("active_requests", "active_streams", "parse_inflight", "upstream_inflight", "pending_settlement"):
        if dr.get(ck) != 0:
            raise SystemExit(f"B3 non-quiescent counter {ck}={dr.get(ck)!r}")
    if wk_pre.get("router_run_id") != want_rid or wk_post.get("router_run_id") != want_rid:
        raise SystemExit("B3 router_run_id drifted across pre/post /workers snapshots")
    if wk_pre.get("draining") is not True or wk_post.get("draining") is not True:
        raise SystemExit("B3 /workers draining is not true across pre/post snapshots")
    if wk_pre.get("safety_store_dirty") is not False or wk_post.get("safety_store_dirty") is not False:
        raise SystemExit("B3 safety_store_dirty is not false")

    excluded_ids: set[str] = set()
    excluded_eps: set[str] = set()
    target_obligations: list[dict[str, Any]] = []
    planned_sha: str | None = None

    if args.mode == "post-b2-fence":
        coexisting_planned = (
            _parse_planned_targets(args.planned_targets_json, "B3 post-b2-fence", allow_empty=True)
            if (args.planned_targets_json and args.planned_targets_json.strip() not in ("", "[]"))
            else {}
        )
        tid = args.target_id
        tep = canon_ep(args.target_url) if args.target_url is not None else None
        want_op = _valid_op_token(args.expected_stop_fence_op_id)
        want_fgen = _pos_int(args.expected_fence_gen)
        if not isinstance(tid, str) or not tid.strip() or tep is None:
            raise SystemExit("B3 post-b2-fence requires valid --target-id and --target-url")
        if want_op is None or want_fgen is None:
            raise SystemExit("B3 post-b2-fence requires valid --expected-stop-fence-op-id and positive --expected-fence-gen")

        inv_pre = reconcile_inventories(
            raw_wk_list=wk_pre.get("workers"),
            raw_wk_unsettled=wk_pre.get("unsettled_worker_writes"),
            raw_wk_fences=wk_pre.get("endpoint_stop_fences"),
            raw_st_recs=st.get("records"),
            raw_st_par=st.get("pending_admit_records"),
            raw_st_fences=st.get("active_stop_fences"),
            planned_targets=coexisting_planned,
            ctx="B3 post-b2-fence pre",
            post_b2_target_key=(tid, tep),
        )
        inv_post = reconcile_inventories(
            raw_wk_list=wk_post.get("workers"),
            raw_wk_unsettled=wk_post.get("unsettled_worker_writes"),
            raw_wk_fences=wk_post.get("endpoint_stop_fences"),
            raw_st_recs=st.get("records"),
            raw_st_par=st.get("pending_admit_records"),
            raw_st_fences=st.get("active_stop_fences"),
            planned_targets=coexisting_planned,
            ctx="B3 post-b2-fence post",
            post_b2_target_key=(tid, tep),
        )
        # Target MUST be absent from BOTH pre and post live /workers snapshots (by ID and canonical endpoint)!
        if (
            tid in inv_pre["live_worker_ids"]
            or tep in inv_pre["live_worker_urls"]
            or tid in inv_post["live_worker_ids"]
            or tep in inv_post["live_worker_urls"]
        ):
            raise SystemExit(
                f"B3 post-b2-fence refused: excluded target {(tid, tep)!r} is still present in live /workers snapshot"
            )
        recs_by_key = inv_pre["recs_by_key"]
        m_recs = [(rk, rv) for rk, rv in recs_by_key.items() if rk[0] == tid or rk[1] == tep]
        if len(m_recs) != 1 or m_recs[0][0] != (tid, tep):
            raise SystemExit(
                f"B3 post-b2-fence missing unique durable record for {(tid, tep)!r}, found {[rk for rk, _ in m_recs]!r}"
            )
        rec = m_recs[0][1]
        if rec["committed_registered"] is not False:
            raise SystemExit(
                f"B3 post-b2-fence refused: durable record for {(tid, tep)!r} still has "
                f"committed_registered={rec['committed_registered']!r} != false"
            )
        rec_epoch = _pos_int(rec.get("committed_reg_epoch"))
        if rec_epoch is None:
            raise SystemExit(
                f"B3 post-b2-fence refused: durable record for {(tid, tep)!r} has "
                f"committed_reg_epoch={rec.get('committed_reg_epoch')!r} < 1 (epoch-0 targets use --mode path-c-batch)"
            )
        if rec.get("pending_admit_op") is not None:
            raise SystemExit(
                f"B3 post-b2-fence refused: durable record for {(tid, tep)!r} has unexpected "
                f"pending_admit_op={rec.get('pending_admit_op')!r}"
            )
        # Require exact finalized fence parity across wk_pre, wk_post, and durable --inspect-safety-store!
        f_pre_sig = _validate_post_b2_stop_fence(
            fence_list=wk_pre.get("endpoint_stop_fences"),
            lbl="workers-pre",
            tid=tid,
            tep=tep,
            want_op_id=want_op,
            want_fence_gen=want_fgen,
            want_reg_epoch=rec_epoch,
            want_rid=want_rid,
            want_owner=want_owner,
            want_gen=want_gen,
            is_durable=False,
        )
        f_post_sig = _validate_post_b2_stop_fence(
            fence_list=wk_post.get("endpoint_stop_fences"),
            lbl="workers-post",
            tid=tid,
            tep=tep,
            want_op_id=want_op,
            want_fence_gen=want_fgen,
            want_reg_epoch=rec_epoch,
            want_rid=want_rid,
            want_owner=want_owner,
            want_gen=want_gen,
            is_durable=False,
        )
        f_dur_sig = _validate_post_b2_stop_fence(
            fence_list=st.get("active_stop_fences"),
            lbl="safety-store",
            tid=tid,
            tep=tep,
            want_op_id=want_op,
            want_fence_gen=want_fgen,
            want_reg_epoch=rec_epoch,
            want_rid=want_rid,
            want_owner=want_owner,
            want_gen=want_gen,
            is_durable=True,
        )
        if not (f_pre_sig == f_post_sig == f_dur_sig):
            raise SystemExit(
                f"B3 post-b2-fence stop fence parity mismatch across pre/post/durable: "
                f"{f_pre_sig!r} vs {f_post_sig!r} vs {f_dur_sig!r}"
            )
        excluded_ids.add(tid)
        excluded_eps.add(tep)
        target_obligations.append(_extract_durable_obligation(rec, tid, tep, "B3 post-b2-fence"))
    elif args.mode == "path-c-batch":
        if args.expected_stop_fence_op_id is not None or args.expected_fence_gen is not None:
            raise SystemExit("B3 path-c-batch mode does not accept stop-fence flags")
        planned = _parse_planned_targets(args.planned_targets_json or "", "B3 path-c-batch", allow_empty=False)
        inv_pre = reconcile_inventories(
            raw_wk_list=wk_pre.get("workers"),
            raw_wk_unsettled=wk_pre.get("unsettled_worker_writes"),
            raw_wk_fences=wk_pre.get("endpoint_stop_fences"),
            raw_st_recs=st.get("records"),
            raw_st_par=st.get("pending_admit_records"),
            raw_st_fences=st.get("active_stop_fences"),
            planned_targets=planned,
            ctx="B3 path-c-batch pre",
        )
        inv_post = reconcile_inventories(
            raw_wk_list=wk_post.get("workers"),
            raw_wk_unsettled=wk_post.get("unsettled_worker_writes"),
            raw_wk_fences=wk_post.get("endpoint_stop_fences"),
            raw_st_recs=st.get("records"),
            raw_st_par=st.get("pending_admit_records"),
            raw_st_fences=st.get("active_stop_fences"),
            planned_targets=planned,
            ctx="B3 path-c-batch post",
        )
        if inv_pre["live_mapped"] != inv_post["live_mapped"]:
            raise SystemExit(
                f"B3 path-c-batch live unsettled_worker_writes changed between pre/post /workers: "
                f"{inv_pre['live_mapped']!r} != {inv_post['live_mapped']!r}"
            )
        for tkey, spec in sorted(planned.items()):
            excluded_ids.add(spec["worker_id"])
            excluded_eps.add(spec["url"])
            if spec["mode"] == "epoch0_worker_ext":
                rec = inv_pre["epoch0_recs"][tkey]
                target_obligations.append(_extract_durable_obligation(rec, spec["worker_id"], spec["url"], "B3 path-c-batch"))
        if not target_obligations:
            raise SystemExit("B3 path-c-batch requires at least one epoch0_worker_ext target (pure reservation_only batches do not run B3)")
        planned_sha = _planned_targets_sha256(planned)
    else:
        raise SystemExit(f"B3 unsupported mode: {args.mode!r}")

    # Evaluate refreshed NON-TARGET survivors across pre/post /workers + live /load telemetry.
    ref_set = set(ref_workers)
    post_by_id = {w.get("id"): w for w in (wk_post.get("workers") or []) if isinstance(w, dict)}
    survivors: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for w in (wk_pre.get("workers") or []):
        if not isinstance(w, dict):
            continue
        wid = w.get("id")
        wep = canon_ep(w.get("url") or w.get("endpoint"))
        # Explicitly exclude every planned/fenced target by BOTH ID and canonical endpoint!
        if wid in excluded_ids or (wep is not None and wep in excluded_eps):
            raise SystemExit(f"B3 excluded target {(wid, wep)!r} must not appear in survivor pool")
        if not (w.get("routable_cold") is True and w.get("eligible") is True):
            continue
        wp = post_by_id.get(wid)
        if not isinstance(wp, dict) or wp.get("eligible") is not True or wp.get("routable_cold") is not True:
            raise SystemExit(f"B3 survivor {wid!r} became ineligible between pre/post /workers")
        for sk in (
            "url", "reg_gen", "last_worker_instance_id", "v2_transport_verified",
            "v2_handshake_transport_veto", "rdp_selector_contract",
            "has_seen_authoritative_rdp_allow", "maint", "zero_capacity_latched",
        ):
            if wp.get(sk) != w.get(sk):
                raise SystemExit(f"B3 survivor {wid!r} field {sk!r} changed between pre/post /workers")
        pre_clean = (
            w.get("load_stale") is False
            and w.get("uncertain_safety") is False
            and w.get("uncertain_tier_safety") is False
            and w.get("maint") is False
            and w.get("zero_capacity_latched") is not True
        )
        post_clean = (
            wp.get("load_stale") is False
            and wp.get("uncertain_safety") is False
            and wp.get("uncertain_tier_safety") is False
            and wp.get("maint") is False
            and wp.get("zero_capacity_latched") is not True
        )
        if pre_clean and not post_clean:
            raise SystemExit(
                f"B3 survivor {wid!r} safety/staleness degraded between pre/post /workers "
                f"(load_stale={wp.get('load_stale')!r}, uncertain_safety={wp.get('uncertain_safety')!r}, "
                f"uncertain_tier_safety={wp.get('uncertain_tier_safety')!r}, maint={wp.get('maint')!r})"
            )
        if not pre_clean or not post_clean:
            continue
        if wid not in ref_set:
            raise SystemExit(f"B3 survivor {wid!r} was not refreshed by refresh-drained-probes")
        ld = _live_load_ranks_fresh(
            w,
            live_loads.get(wid),
            load_stale_s=load_stale_s,
            mem_low_hard_gib=mem_low_hard_gib,
        )
        if ld is None:
            continue
        survivors.append((w, ld))

    gaps: list[str] = []
    for ob in target_obligations:
        ob_wid = ob["worker_id"]
        ob_elig = ob["is_eligible"]
        ob_need_auth = ob["need_auth"]
        ob_tiers = ob["protected_tiers"]
        ob_v2 = ob["had_confirmed_v2"]
        if ob_elig and not survivors:
            gaps.append(f"{ob_wid}:last_eligible_worker (zero fresh correlated cold-routable survivors)")
        if ob_v2 and survivors and not any(_is_v2_usable(w, ld) for w, ld in survivors):
            gaps.append(f"{ob_wid}:last_v2_rdp_worker (independent of protected_tiers)")
        for lam in ob_tiers:
            if not any(
                (not ob_v2 or _is_v2_usable(w, ld)) and _supports_fresh_tier(w, ld, lam, ob_need_auth)
                for w, ld in survivors
            ):
                gaps.append(f"{ob_wid}:uncovered_protected_tier={lam}")
    if gaps and not approved:
        raise SystemExit(
            f"B3 uncovered survivor obligation(s) {gaps!r}; restore survivor or record explicit APPROVED_REDUCED_COVERAGE=yes"
        )

    attestation: dict[str, Any] = {
        "schema_version": 1,
        "mode": args.mode,
        "passed": True,
        "router_run_id": want_rid,
        "safety_store_id": want_ssid,
        "resolved_db_path": want_db,
        "drain_generation": want_gen,
        "inventory_epoch": pre_inv,
        "approved_reduced_coverage": approved,
        "evaluated_targets": target_obligations,
        "survivor_identities": sorted(
            [
                {
                    "id": w["id"],
                    "url": canon_ep(w.get("url") or w.get("endpoint")),
                    "reg_gen": w.get("reg_gen"),
                    "last_worker_instance_id": w.get("last_worker_instance_id"),
                }
                for w, _ld in survivors
            ],
            key=lambda x: str(x["id"]),
        ),
    }
    if planned_sha is not None:
        attestation["planned_targets_sha256"] = planned_sha
    print(json.dumps(attestation, sort_keys=True, separators=(",", ":")))
    return 0


def _verify_b3_attestation(
    *,
    raw_attest_json: str,
    want_rid: str,
    want_ssid: str,
    want_db: str,
    undrained_gen: int | None,
    wk_inv_epoch: int | None,
    planned_sha: str,
    expected_obligations: list[dict[str, Any]],
    raw_wk_list: list[dict[str, Any]],
    excluded_ids: set[str],
    excluded_eps: set[str],
    approved_reduced_cov: bool,
) -> None:
    if not raw_attest_json.strip():
        raise SystemExit(
            "Path-C refused: batch uses allow_maintenance_drain=true with durable epoch0_worker_ext target(s); "
            "run `recovery_guard.py check-b3 --mode path-c-batch` first and pass --b3-attestation-json"
        )
    att = _parse_json_obj(raw_attest_json, "Path-C --b3-attestation-json")
    if att.get("schema_version") != 1 or att.get("mode") != "path-c-batch" or att.get("passed") is not True:
        raise SystemExit(f"Path-C invalid B3 attestation header: {att!r}")
    if (
        att.get("router_run_id") != want_rid
        or att.get("safety_store_id") != want_ssid
        or att.get("resolved_db_path") != want_db
    ):
        raise SystemExit("Path-C B3 attestation identity mismatch (router_run_id / safety_store_id / resolved_db_path)")
    att_dgen = _pos_int(att.get("drain_generation"))
    if att_dgen is not None and undrained_gen is not None and undrained_gen != att_dgen + 1:
        raise SystemExit(
            f"Path-C B3 attestation drain_generation={att_dgen!r} does not immediately precede "
            f"undrained generation={undrained_gen!r} (expected {att_dgen + 1}; re-run Step B3)"
        )
    att_inv = _nonneg_int(att.get("inventory_epoch"))
    if wk_inv_epoch is None or att_inv != wk_inv_epoch:
        raise SystemExit(
            f"Path-C B3 attestation inventory_epoch={att_inv!r} != current /workers inventory_epoch={wk_inv_epoch!r} "
            "(re-run Step B3)"
        )
    if att.get("planned_targets_sha256") != planned_sha:
        raise SystemExit("Path-C B3 attestation planned_targets_sha256 does not match current AUTH_TARGETS_JSON batch")
    if att.get("evaluated_targets") != expected_obligations:
        raise SystemExit("Path-C B3 attestation evaluated_targets drifted from current durable records[] obligations")
    att_approved = att.get("approved_reduced_coverage")
    if not isinstance(att_approved, bool):
        raise SystemExit("Path-C B3 attestation missing boolean approved_reduced_coverage")
    if att_approved and not approved_reduced_cov:
        raise SystemExit(
            "Path-C B3 attestation relied on approved_reduced_coverage=true; "
            "pass --approved-reduced-coverage yes explicitly to confirm"
        )
    att_surv = att.get("survivor_identities")
    if not isinstance(att_surv, list) or not all(isinstance(s, dict) for s in att_surv):
        raise SystemExit("Path-C B3 attestation missing valid survivor_identities list")
    if not att_approved:
        any_need_surv = any(ob["is_eligible"] or ob["had_confirmed_v2"] or ob["protected_tiers"] for ob in expected_obligations)
        if any_need_surv and not att_surv:
            raise SystemExit("Path-C B3 attestation has empty survivor_identities for covered durable target(s)")
        live_by_id = {w.get("id"): w for w in raw_wk_list if isinstance(w, dict)}
        for s in att_surv:
            sid = s.get("id")
            sep = canon_ep(s.get("url"))
            if not isinstance(sid, str) or sep is None or sid in excluded_ids or sep in excluded_eps:
                raise SystemExit(f"Path-C B3 attestation contains invalid or excluded survivor {s!r}")
            lw = live_by_id.get(sid)
            if not isinstance(lw, dict):
                raise SystemExit(f"Path-C B3 attested survivor {sid!r} is no longer live in /workers")
            if (
                canon_ep(lw.get("url") or lw.get("endpoint")) != sep
                or lw.get("reg_gen") != s.get("reg_gen")
                or lw.get("last_worker_instance_id") != s.get("last_worker_instance_id")
            ):
                raise SystemExit(f"Path-C B3 attested survivor {sid!r} identity/generation drifted since B3")
            if not (
                lw.get("eligible") is True
                and lw.get("routable_cold") is True
                and lw.get("maint") is False
                and lw.get("load_stale") is False
                and lw.get("uncertain_safety") is False
                and lw.get("uncertain_tier_safety") is False
                and lw.get("zero_capacity_latched") is not True
            ):
                raise SystemExit(f"Path-C B3 attested survivor {sid!r} degraded since B3 (re-run Step B3)")
        attested_live = [live_by_id[s["id"]] for s in att_surv]
        for ob in expected_obligations:
            if ob["had_confirmed_v2"] and not any(
                lw.get("v2_transport_verified") is True
                and lw.get("v2_handshake_transport_veto") is False
                and isinstance(lw.get("rdp_selector_contract"), int)
                and not isinstance(lw.get("rdp_selector_contract"), bool)
                and lw["rdp_selector_contract"] >= 2
                for lw in attested_live
            ):
                raise SystemExit(
                    f"Path-C B3 attested survivors no longer satisfy v2 RDP capability for {ob['worker_id']!r} (re-run Step B3)"
                )
            if ob["need_auth"] and ob["protected_tiers"] and not any(
                lw.get("has_seen_authoritative_rdp_allow") is True
                and (
                    not ob["had_confirmed_v2"]
                    or (
                        lw.get("v2_transport_verified") is True
                        and lw.get("v2_handshake_transport_veto") is False
                        and isinstance(lw.get("rdp_selector_contract"), int)
                        and not isinstance(lw.get("rdp_selector_contract"), bool)
                        and lw["rdp_selector_contract"] >= 2
                    )
                )
                for lw in attested_live
            ):
                raise SystemExit(
                    f"Path-C B3 attested survivors no longer satisfy authoritative RDP allow for {ob['worker_id']!r} (re-run Step B3)"
                )


def cmd_build_path_c(args: argparse.Namespace) -> int:
    dr = _unwrap_structured(args.drain_json, "Path-C drain-status")
    wk = _unwrap_structured(args.workers_json, "Path-C workers")
    st = _parse_json_obj(args.safety_store_json, "Path-C --inspect-safety-store")

    want_rid = args.router_run_id
    want_ssid = args.safety_store_id
    want_db = args.state_path
    if args.allow_maint_override not in ("yes", "no"):
        raise SystemExit(f"Path-C ALLOW_MAINT_OVERRIDE must be 'yes' or 'no', got {args.allow_maint_override!r}")
    if args.approved_downtime not in ("yes", "no"):
        raise SystemExit(f"Path-C APPROVED_DOWNTIME must be 'yes' or 'no', got {args.approved_downtime!r}")
    if args.approved_reduced_coverage not in ("yes", "no"):
        raise SystemExit(f"Path-C APPROVED_REDUCED_COVERAGE must be 'yes' or 'no', got {args.approved_reduced_coverage!r}")
    allow_maint = (args.allow_maint_override == "yes")
    allow_dt = (args.approved_downtime == "yes")
    approved_reduced_cov = (args.approved_reduced_coverage == "yes")

    if (
        st.get("db_exists") is not True
        or st.get("safety_store_persistent") is not True
        or st.get("active_run") is not True
        or st.get("store_lock_uncontested") is not False
    ):
        raise SystemExit("Path-C --inspect-safety-store reports missing/non-persistent/inactive or uncontested safety store")
    if dr.get("draining") is not False or wk.get("draining") is not False:
        raise SystemExit("Path-C ack-reconciled-membership requires undrained router (draining == false)")
    if dr.get("router_run_id") != want_rid or wk.get("router_run_id") != want_rid:
        raise SystemExit("Path-C router_run_id mismatch")
    if (
        dr.get("safety_store_id") != want_ssid
        or wk.get("safety_store_id") != want_ssid
        or st.get("safety_store_id") != want_ssid
    ):
        raise SystemExit("Path-C safety_store_id mismatch")
    if st.get("resolved_db_path") != want_db:
        raise SystemExit(f"Path-C resolved_db_path mismatch: {st.get('resolved_db_path')!r} != {want_db!r}")
    if wk.get("safety_store_dirty") is not False:
        raise SystemExit(f"Path-C live /workers safety_store_dirty={wk.get('safety_store_dirty')!r} != false")

    planned = _parse_planned_targets(args.targets_json, "Path-C", allow_empty=False)
    inv = reconcile_inventories(
        raw_wk_list=wk.get("workers"),
        raw_wk_unsettled=wk.get("unsettled_worker_writes"),
        raw_wk_fences=wk.get("endpoint_stop_fences"),
        raw_st_recs=st.get("records"),
        raw_st_par=st.get("pending_admit_records"),
        raw_st_fences=st.get("active_stop_fences"),
        planned_targets=planned,
        ctx="Path-C",
    )

    st_uce = _nonneg_int(st.get("unclean_crash_epoch"))
    st_ure = _nonneg_int(st.get("unclean_coverage_reconciled_epoch"))
    wk_uce = _nonneg_int(wk.get("unclean_crash_epoch"))
    wk_ure = _nonneg_int(wk.get("unclean_coverage_reconciled_epoch"))
    clean_epochs_verified = (
        st_uce is not None
        and st_ure is not None
        and wk_uce is not None
        and wk_ure is not None
        and st_uce == st_ure == wk_uce == wk_ure
        and st.get("unattributable_legacy_safety") is False
    )

    raw_wk_list = wk["workers"]
    any_resv_only = any(s["mode"] == "reservation_only" for s in planned.values())
    epoch0_recs = inv["epoch0_recs"]
    any_epoch0 = bool(epoch0_recs)
    any_uncertain_target = any(
        rec.get("uncertain_safety") is not False or rec.get("uncertain_tier_safety") is not False
        for rec in epoch0_recs.values()
    )
    any_uncertain_live = any(
        isinstance(lw, dict)
        and (lw.get("uncertain_safety") is not False or lw.get("uncertain_tier_safety") is not False)
        for lw in raw_wk_list
    )

    # Batch-level allow_maintenance_drain decision (router/src/server.rs:19523-19540 applies the flag to the ENTIRE batch!).
    batch_requires_maint = any_resv_only or (not clean_epochs_verified) or any_uncertain_target or any_uncertain_live
    if batch_requires_maint and not allow_maint:
        raise SystemExit(
            "Path-C refused: batch requires ALLOW_MAINT_OVERRIDE=yes "
            "(reservation_only target, unclean/unverified crash epoch, or uncertain safety)"
        )

    epoch0_obligations: list[dict[str, Any]] = []
    authorized_excluded: list[dict[str, Any]] = []
    for tkey, spec in sorted(planned.items()):
        twid, tep, tmode, tops = spec["worker_id"], spec["url"], spec["mode"], spec["op_ids"]
        if tmode == "reservation_only":
            authorized_excluded.append({
                "target": {
                    "worker_id": twid,
                    "url": tep,
                    "committed_reg_epoch": 0,
                    "coverage_rev": 0,
                    "stale_pending_admit_op": None,
                },
                "coverage_snapshot": {
                    "worker_id": twid,
                    "url": tep,
                    "is_eligible": False,
                    "need_auth": False,
                    "protected_tiers": [],
                    "had_confirmed_v2": False,
                },
                "authorized_admit_op_ids": tops,
            })
        else:
            rec = epoch0_recs[tkey]
            ob = _extract_durable_obligation(rec, twid, tep, "Path-C epoch0_worker_ext")
            if ob["coverage_rev"] is None:
                raise SystemExit(f"Path-C epoch0_worker_ext missing non-negative integer coverage_rev for {tkey!r}")
            epoch0_obligations.append(ob)
            rec_pop = rec.get("pending_admit_op")
            stale_op = rec_pop if (isinstance(rec_pop, str) and rec.get("pending_admit_run_id") != want_rid) else None
            authorized_excluded.append({
                "target": {
                    "worker_id": twid,
                    "url": tep,
                    "committed_reg_epoch": 0,
                    "coverage_rev": ob["coverage_rev"],
                    "stale_pending_admit_op": stale_op,
                },
                "coverage_snapshot": {
                    "worker_id": twid,
                    "url": tep,
                    "is_eligible": ob["is_eligible"],
                    "need_auth": ob["need_auth"],
                    "protected_tiers": ob["protected_tiers"],
                    "had_confirmed_v2": ob["had_confirmed_v2"],
                },
                "authorized_admit_op_ids": tops,
            })

    # Whenever allow_maintenance_drain=true is sent AND ANY target in the batch has durable obligations
    # (including a clean-epoch epoch0_worker_ext target paired with a reservation_only sibling!),
    # require a verified Step B3 path-c-batch attestation bound to this exact batch and inventory_epoch!
    excluded_ids = {s["worker_id"] for s in planned.values()}
    excluded_eps = {s["url"] for s in planned.values()}
    if allow_maint and any_epoch0:
        _verify_b3_attestation(
            raw_attest_json=args.b3_attestation_json or "",
            want_rid=want_rid,
            want_ssid=want_ssid,
            want_db=want_db,
            undrained_gen=_nonneg_int(dr.get("generation")),
            wk_inv_epoch=_nonneg_int(wk.get("inventory_epoch")),
            planned_sha=_planned_targets_sha256(planned),
            expected_obligations=epoch0_obligations,
            raw_wk_list=raw_wk_list,
            excluded_ids=excluded_ids,
            excluded_eps=excluded_eps,
            approved_reduced_cov=approved_reduced_cov,
        )

    healthy_sibs = [
        w for w in raw_wk_list
        if isinstance(w, dict)
        and w.get("id") not in excluded_ids
        and canon_ep(w.get("url") or w.get("endpoint")) not in excluded_eps
        and w.get("eligible") is True
        and w.get("routable_cold") is True
    ]
    if not healthy_sibs and not allow_dt:
        raise SystemExit("Path-C reconciliation found zero healthy survivors; restore survivor or set APPROVED_DOWNTIME=yes")

    print(
        json.dumps(
            {
                "expected_run_id": want_rid,
                "allow_maintenance_drain": allow_maint,
                "authorized_excluded": authorized_excluded,
                "intended_restored": [],
            },
            separators=(",", ":"),
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified Step B3 survivor coverage gate & Path C atomic reconciliation builder."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb3 = sub.add_parser("check-b3", help="Verify refreshed non-target survivor coverage before Step B4 undrain.")
    pb3.add_argument("--mode", required=True, choices=("post-b2-fence", "path-c-batch"))
    pb3.add_argument("--refresh-json", required=True)
    pb3.add_argument("--drain-json", required=True)
    pb3.add_argument("--workers-pre-json", required=True)
    pb3.add_argument("--workers-post-json", required=True)
    pb3.add_argument("--safety-store-json", required=True)
    pb3.add_argument("--live-loads-json", required=True)
    pb3.add_argument("--drain-owner", required=True)
    pb3.add_argument("--drain-gen", required=True, type=int)
    pb3.add_argument("--router-run-id", required=True)
    pb3.add_argument("--safety-store-id", required=True)
    pb3.add_argument("--state-path", required=True)
    pb3.add_argument("--load-stale-secs", required=True, type=float)
    pb3.add_argument("--mem-low-hard-gib", required=True, type=float)
    pb3.add_argument("--approved-reduced-coverage", default="no")
    pb3.add_argument("--target-id", default=None)
    pb3.add_argument("--target-url", default=None)
    pb3.add_argument("--expected-stop-fence-op-id", default=None)
    pb3.add_argument("--expected-fence-gen", type=int, default=None)
    pb3.add_argument("--planned-targets-json", default="")

    ppc = sub.add_parser("build-path-c", help="Verify live+durable parity and build atomic ack-reconciled-membership JSON.")
    ppc.add_argument("--drain-json", required=True)
    ppc.add_argument("--workers-json", required=True)
    ppc.add_argument("--safety-store-json", required=True)
    ppc.add_argument("--router-run-id", required=True)
    ppc.add_argument("--safety-store-id", required=True)
    ppc.add_argument("--state-path", required=True)
    ppc.add_argument("--targets-json", required=True)
    ppc.add_argument("--allow-maint-override", required=True)
    ppc.add_argument("--approved-downtime", default="no")
    ppc.add_argument("--approved-reduced-coverage", default="no")
    ppc.add_argument("--b3-attestation-json", default="")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "check-b3":
        return cmd_check_b3(args)
    if args.cmd == "build-path-c":
        return cmd_build_path_c(args)
    raise SystemExit(f"unknown subcommand: {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
