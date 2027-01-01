#!/usr/bin/env python3
"""Reproducible 0-GPU offline TPOT audit & Wave 1 counterfactual replay for DeepSeek Router.

Reads anonymous numerical `route` / `done` JSONL events from `diag-72h` (never reads or
prints prompt text or auth data) and computes:
  1. Per-concurrency streaming (`is_stream=true` AND `exit=="sse_eof"`, `status==200`,
     `output_tokens>=100`) TPOT medians & sample counts labeled explicitly as dispatch-slot /
     downstream-EOF proxies, filtering downstream backpressure stalls `> 80 ms/tok`.
  2. Wave 1 counterfactual replay comparing BASE (current) vs Wave 1 (calibrated 7-point
     GB10 `v3.1+m19` TPOT curve + strictly monotone `[256, 450, 600]` priors + `[512, 1200, 1500]`
     winsorization + runtime cross-bucket monotone `OutputTokenEstimator`).
     - Handles both legacy `0..=16` AND extrapolated `>16` decode-slot inversion; retains
       recorded `decode_contention_ms` (and counts occurrences) whenever inversion is unresolved.
     - Skips and counts orphan completions lacking route bucket metadata.
     - Explicitly discloses timestamp-ordered (`done.ts_ms < route.ts_ms`) offline approximation.
  3. Analytical verification of S7 (`engine.rs:13551`) and direct-load (`engine.rs:10761`) crossovers.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

PTS_OLD = [(1.0, 7.25), (2.0, 11.38), (4.0, 17.18), (8.0, 23.98), (16.0, 33.33)]
PTS_NEW = [
    (1.0, 8.10),
    (2.0, 9.66),
    (3.0, 12.52),
    (4.0, 14.63),
    (5.0, 16.63),
    (8.0, 22.50),
    (16.0, 32.00),
]

# Hardware ceiling at 16 concurrent decodes is ~32 ms/tok; > 80 ms/tok indicates downstream stall.
DOWNSTREAM_STALL_TPOT_CEILING_MS = 80.0
POST_BASELINE_VERSIONS = ("wave1-20261212", "wave2-20261212")


def tpot(c: int, pts: list[tuple[float, float]]) -> float:
    cf = float(max(1, int(c)))
    if cf <= 1.0:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if cf <= x1:
            return y0 + (cf - x0) / (x1 - x0) * (y1 - y0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (cf - x1) * (y1 - y0) / (x1 - x0)


EXPLICIT_CLEAN_DELIVERY_EXITS = ("sse_eof", "buffered", "ok", "eof", "buffered_ok")
CLEAN_DELIVERY_EXITS = (*EXPLICIT_CLEAN_DELIVERY_EXITS, "", None)
# Legacy fallback in-flight cutoff (ms) ONLY for older unpaired native probe records that lack an
# explicit `req_deadline_ts_ms` field; new `probe_attempt` and `route` records carry the request's
# wall-clock `req_deadline_ts_ms` (from router `req_deadline`, default `total_timeout=14,400s`) so
# live generations older than 10 minutes stay excluded until `ref_ts_ms >= req_deadline_ts_ms`,
# while `--probe-inflight-cutoff-ms 0` forces offline audit of all unpaired probes (Review Opt-A R25/R26 M2).
DEFAULT_PROBE_INFLIGHT_CUTOFF_MS = 600_000


def is_unpaired_probe_expired(rec: dict, ref_ts_ms: int, fallback_cutoff_ms: int) -> bool:
    """Determine whether an unpaired probe (`route` or `probe_attempt` without `done`) can no
    longer legitimately be live.
    - `fallback_cutoff_ms <= 0`: offline audit mode — treat every unpaired probe as unresolved.
    - If `req_deadline_ts_ms` is a valid positive integer, treat the request as still live until
      `ref_ts_ms >= req_deadline_ts_ms`.
    - Otherwise (legacy record lacking `req_deadline_ts_ms`), fall back to `fallback_cutoff_ms`."""
    if fallback_cutoff_ms <= 0:
        return True
    dl_raw = rec.get("req_deadline_ts_ms")
    if isinstance(dl_raw, int) and not isinstance(dl_raw, bool) and dl_raw > 0:
        return ref_ts_ms >= dl_raw
    rec_ts = int(rec.get("ts_ms") or 0)
    return rec_ts <= ref_ts_ms - fallback_cutoff_ms


def is_clean_completion(cp: dict) -> bool:
    """Match runtime `OutputTokenEstimator::observe` clean-completion eligibility strictly from
    the actual completion outcome (HTTP 200, positive output tokens, clean exit; independent of
    requested `is_stream`). Streaming TPOT audit separately requires BOTH `is_stream` and `sse_eof`."""
    if cp.get("status") != 200:
        return False
    if int(cp.get("output_tokens") or 0) <= 0:
        return False
    return cp.get("exit") in CLEAN_DELIVERY_EXITS


def load_events(
    diag_dir: str,
    since_ts_ms: int,
    probe_inflight_cutoff_ms: int = DEFAULT_PROBE_INFLIGHT_CUTOFF_MS,
    now_ts_ms: int | None = None,
) -> tuple[list[tuple[dict, dict | None]], dict[object, list[tuple[int, bool, int | None, int]]], int, dict[object, int], int]:
    """Load paired 2+-candidate scored routes (`>= since_ts_ms`), unpaired native Wave 2 probe
    `route` or `probe_attempt` records past their recorded `req_deadline_ts_ms` (or legacy fallback
    in-flight cutoff; `(rt, None)`, reported as `ram_probe_unresolved`; Review Opt-A R25/R26),
    paired per-`run_id` clean completions (skipping & counting orphan `done` records whose route
    record was dropped), per-`run_id` minimum observed `req_seq` across the full log window
    (Review W1-Indep-R6 M1), and count of still-live unpaired probes excluded as in-flight."""
    files = sorted(glob.glob(str(Path(diag_dir) / "events-*.jsonl")))
    routes: dict[tuple, dict] = {}
    probe_attempts: dict[tuple, dict] = {}
    dones: dict[tuple, dict] = {}
    run_min_seq: dict[object, int] = {}
    max_obs_ts_ms = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec_ts = int(rec.get("ts_ms") or 0)
                if rec_ts > max_obs_ts_ms:
                    max_obs_ts_ms = rec_ts
                key = (rec.get("run_id"), rec.get("req_seq"))
                ev = rec.get("event")
                if ev == "route":
                    routes[key] = rec
                    rid, sq = key
                    if sq is not None:
                        sq_i = int(sq)
                        if rid not in run_min_seq or sq_i < run_min_seq[rid]:
                            run_min_seq[rid] = sq_i
                elif ev == "probe_attempt":
                    probe_attempts[key] = rec
                    rid, sq = key
                    if sq is not None:
                        sq_i = int(sq)
                        if rid not in run_min_seq or sq_i < run_min_seq[rid]:
                            run_min_seq[rid] = sq_i
                elif ev == "done":
                    dones[key] = rec

    ref_ts_ms = max(max_obs_ts_ms, now_ts_ms if now_ts_ms is not None else int(time.time() * 1000))

    # A final `route` record with the same `(run_id, req_seq)` supersedes its earlier first-write
    # `probe_attempt` stub (zero double counting); an interrupted pre-response-head `probe_attempt`
    # lacking a `route` is retained so crashes before the upstream response head remain visible
    # in `ram_probe_attempts` / `ram_probe_unresolved` (Review Opt-A R26 M1).
    effective_routes: dict[tuple, dict] = dict(routes)
    for key, pa in probe_attempts.items():
        if key not in effective_routes:
            effective_routes[key] = pa

    scored: list[tuple[dict, dict | None]] = []
    inflight_unpaired_probes_excluded = 0
    for key, rt in sorted(effective_routes.items(), key=lambda kv: (kv[1].get("ts_ms", 0), kv[0][1] or 0)):
        rt_ts = int(rt.get("ts_ms") or 0)
        if rt_ts < since_ts_ms:
            continue
        cp = dones.get(key)
        cands = rt.get("candidates") or []
        is_native_w2 = rt.get("cost_scoring_version") == "wave2-20261212"
        is_probe_row = (
            bool(rt.get("warm_nest_probe_sent"))
            or bool(rt.get("warm_nest_probe_reject_reason"))
            or bool(rt.get("warm_nest_probe_failover_from"))
        )
        if cp is not None:
            if len(cands) >= 2 or (is_native_w2 and (len(cands) >= 1 or is_probe_row)):
                scored.append((rt, cp))
        elif is_native_w2 and is_probe_row:
            if is_unpaired_probe_expired(rt, ref_ts_ms, probe_inflight_cutoff_ms):
                scored.append((rt, None))
            else:
                inflight_unpaired_probes_excluded += 1

    clean_by_run: dict[object, list[tuple[int, bool, int | None, int]]] = defaultdict(list)
    orphan_completions_skipped = 0
    for key, cp in dones.items():
        if not is_clean_completion(cp):
            continue
        rt = routes.get(key)
        if rt is None:
            orphan_completions_skipped += 1
            continue
        done_ts = cp.get("ts_ms")
        if done_ts is None:
            done_ts = int(rt.get("ts_ms") or 0) + int(cp.get("total_ms") or 0)
        clean_by_run[key[0]].append(
            (int(done_ts), bool(rt.get("has_enabled_tools")), rt.get("max_tokens"), int(cp.get("output_tokens") or 0))
        )
    for run_id in clean_by_run:
        clean_by_run[run_id].sort(key=lambda item: item[0])
    return scored, clean_by_run, orphan_completions_skipped, run_min_seq, inflight_unpaired_probes_excluded


def invert_legacy_decode_slots(ch: dict) -> tuple[int | None, str]:
    """Resolve decode concurrency strictly per-request (including extrapolated `s > 16` legacy tail)
    without ever misclassifying Warning-tier zeroed contention or unresolved tails into `c=1`."""
    if ch.get("safety_tier") == "warning":
        return None, "excluded:warning_tier"
    if "decode_slots" in ch and "decode_slots_source" in ch:
        if ch.get("decode_contention_applied") is False:
            return None, "excluded:contention_disabled"
        src = ch.get("decode_slots_source")
        if src == "active_decode_reqs":
            return int(ch["decode_slots"]), "explicit_decode_reqs"
        if src == "effective_active_slots_proxy":
            return int(ch["decode_slots"]), "explicit_proxy"
        return None, f"excluded:{src}"

    eo = float(ch.get("est_out_tokens") or 0.0)
    if eo <= 0.0:
        return None, "excluded:zero_est_out"
    dc = float(ch.get("decode_contention_ms") or 0.0)
    if dc <= 0.01:
        ds = 0
    else:
        td = dc / eo
        base_1 = PTS_OLD[0][1]
        tail_x0, tail_y0 = PTS_OLD[-2]
        tail_x1, tail_y1 = PTS_OLD[-1]
        tail_slope = (tail_y1 - tail_y0) / (tail_x1 - tail_x0)
        if td <= (tail_y1 - base_1) + 0.05:
            ds = min(range(17), key=lambda s: abs((tpot(s + 1, PTS_OLD) - base_1) - td))
        else:
            # Invert legacy linear extrapolation tail above `c = 16` (Review R10 M2).
            c_est = max(16, int(round(tail_x1 + (td + base_1 - tail_y1) / tail_slope)))
            ds = min(range(max(15, c_est - 2), c_est + 3), key=lambda s: abs((tpot(s + 1, PTS_OLD) - base_1) - td))
        err = abs((tpot(ds + 1, PTS_OLD) - base_1) - td)
        if err > 0.05:
            return None, "excluded:inversion_residual"
    eff_act = ch.get("effective_active_slots")
    if eff_act is not None and ds != int(eff_act):
        return ds, "legacy_provably_decode_reqs"
    return ds, "legacy_unverified_source"


def print_tpot_breakdown(evs: list[tuple[dict, dict | None]]) -> None:
    """Audit streaming `sse_eof` TPOT cohorts explicitly labeled as dispatch-slot / downstream-EOF
    proxies (`diag-72h` logs dispatch-time slots and downstream `(total_ms - ttft_ms)/(out-1)`)."""
    by_dec_verified: dict[int, list[float]] = defaultdict(list)
    by_dec_legacy_unverified: dict[int, list[float]] = defaultdict(list)
    by_dec_proxy: dict[int, list[float]] = defaultdict(list)
    excluded: dict[str, int] = defaultdict(int)
    for rt, cp in evs:
        if cp is None:
            continue
        ot = cp.get("output_tokens") or 0
        tot = cp.get("total_ms") or 0
        ttft = cp.get("ttft_ms")
        if cp.get("status") != 200 or ot < 100:
            continue
        if not rt.get("is_stream") or ttft is None or ttft <= 0:
            excluded["buffered_or_no_ttft"] += 1
            continue
        if cp.get("exit") != "sse_eof":
            excluded[f"incomplete_sse:{cp.get('exit')}"] += 1
            continue
        if tot <= ttft + 50:
            continue
        cands = rt.get("candidates") or []
        if len(cands) < 2:
            continue
        if all(c.get("safety_tier") == "warning" for c in cands):
            excluded["all_warning_tier"] += 1
            continue
        if any(c.get("raw_est_wait_ms") is None for c in cands):
            excluded["non_v2_candidate"] += 1
            continue
        ch = next((c for c in cands if c["worker_id"] == rt.get("worker")), None)
        if not ch:
            continue
        v = (tot - ttft) / max(1, ot - 1)
        if v < 2.0:
            excluded["implausible_fast_lt2ms"] += 1
            continue
        if v > DOWNSTREAM_STALL_TPOT_CEILING_MS:
            excluded["downstream_stall_gt80ms"] += 1
            continue
        ds, tag = invert_legacy_decode_slots(ch)
        if ds is None:
            excluded[tag] += 1
            continue
        if tag in ("explicit_decode_reqs", "legacy_provably_decode_reqs"):
            by_dec_verified[ds].append(v)
        elif tag == "explicit_proxy":
            by_dec_proxy[ds].append(v)
        else:
            by_dec_legacy_unverified[ds].append(v)

    total_v = sum(len(v) for v in by_dec_verified.values())
    total_u = sum(len(v) for v in by_dec_legacy_unverified.values())
    total_p = sum(len(v) for v in by_dec_proxy.values())
    print(
        f"TPOT_SSE_EOF_DISPATCH_PROXY_BREAKDOWN verified_dispatch_proxy={total_v} "
        f"legacy_unverified_dispatch_proxy={total_u} explicit_active_slots_proxy={total_p} "
        f"stall_cap_ms={DOWNSTREAM_STALL_TPOT_CEILING_MS:.0f} excluded={dict(sorted(excluded.items()))}"
    )
    for s in sorted(by_dec_verified):
        vals = sorted(by_dec_verified[s])
        print(f"  [verified_dispatch_proxy]          dec_s={s:2d} (c={s+1:2d}): n={len(vals):4d} med={statistics.median(vals):6.2f} p90={vals[int(0.9 * len(vals))]:6.2f}")
    for s in sorted(by_dec_legacy_unverified):
        vals = sorted(by_dec_legacy_unverified[s])
        print(f"  [legacy_unverified_dispatch_proxy] dec_s={s:2d} (c={s+1:2d}): n={len(vals):4d} med={statistics.median(vals):6.2f} p90={vals[int(0.9 * len(vals))]:6.2f}")
    for s in sorted(by_dec_proxy):
        vals = sorted(by_dec_proxy[s])
        print(f"  [explicit_active_slots_proxy]      dec_s={s:2d} (c={s+1:2d}): n={len(vals):4d} med={statistics.median(vals):6.2f}")
    all_keys = sorted(set(by_dec_verified) | set(by_dec_legacy_unverified))
    if by_dec_verified and by_dec_legacy_unverified:
        print("  [combined dispatch-slot proxy (excluding explicit_active_slots_proxy & stalls)]:")
        for s in all_keys:
            vals = sorted(by_dec_verified[s] + by_dec_legacy_unverified[s])
            print(
                f"    dec_s={s:2d} (c={s+1:2d}): n={len(vals):4d} med={statistics.median(vals):6.2f} "
                f"p90={vals[int(0.9 * len(vals))]:6.2f}"
            )


class EmptyHistoricalCohortError(RuntimeError):
    """Raised ONLY when historical active-cohort filtering leaves 0 reconstructible text routes
    (e.g., retention-truncated legacy runs), distinct from baseline verification failures."""


def run_wave1_replay(
    evs: list[tuple[dict, dict | None]],
    label: str,
    use_new_tpot: bool,
    priors: tuple[list[float], list[float]],
    winsor: list[float],
    runtime_monotone: bool,
    clean_by_run: dict[object, list[tuple[int, bool, int | None, int]]] | None = None,
    require_nonempty_cohort: bool = True,
    verified_baseline_active_runs: set[str] | None = None,
    run_min_seq: dict[object, int] | None = None,
) -> None:
    pts = PTS_NEW if use_new_tpot else PTS_OLD
    ewma_by_run: dict[object, list[list[float]]] = {}
    comp_idx_by_run: dict[object, int] = defaultdict(int)

    if clean_by_run is None:
        clean_by_run = defaultdict(list)
        for rt, cp in evs:
            if cp is None or not is_clean_completion(cp):
                continue
            done_ts = cp.get("ts_ms")
            if done_ts is None:
                done_ts = int(rt.get("ts_ms") or 0) + int(cp.get("total_ms") or 0)
            clean_by_run[rt.get("run_id")].append(
                (int(done_ts), bool(rt.get("has_enabled_tools")), rt.get("max_tokens"), int(cp.get("output_tokens") or 0))
            )
        for rid in clean_by_run:
            clean_by_run[rid].sort(key=lambda item: item[0])

    def get_ewma(run_id: object) -> list[list[float]]:
        if run_id not in ewma_by_run:
            ewma_by_run[run_id] = [list(priors[0]), list(priors[1])]
        return ewma_by_run[run_id]

    def cap_b(mt: int | None) -> int:
        if mt is not None and mt <= 512:
            return 0
        if mt is not None and mt <= 2048:
            return 1
        return 2

    def est_out(run_id: object, tools: bool, mt: int | None) -> float:
        row = get_ewma(run_id)[1 if tools else 0]
        b = cap_b(mt)
        if runtime_monotone:
            e = row[0] if b == 0 else (max(row[0], row[1]) if b == 1 else max(row[0], row[1], row[2]))
        else:
            e = row[b]
        return max(1.0, min(float(mt), e)) if mt is not None else max(1.0, e)

    def advance_completions(run_id: object, up_to_ts_ms: int) -> None:
        comps = clean_by_run.get(run_id)
        if not comps:
            return
        idx = comp_idx_by_run[run_id]
        ewma = get_ewma(run_id)
        while idx < len(comps) and comps[idx][0] < up_to_ts_ms:
            _, c_tools, c_mt, actual = comps[idx]
            if actual > 0:
                b = cap_b(c_mt)
                s = min(max(float(actual), 32.0), winsor[b])
                ewma[1 if c_tools else 0][b] = ewma[1 if c_tools else 0][b] * 0.92 + s * 0.08
            idx += 1
        comp_idx_by_run[run_id] = idx

    # Net-impact audit over the EXACT SAME score-reconstructible fixed cohort across BASE and Wave 1
    # (Review W1-R1 M1 + W1-R2 M2/M3 + W1-R3 M2/M3 + W1-R4 M4):
    # 1. Exclude & count vision-bearing rows (`est_img_rows > 0`, `canonical_image_bytes > 0`, or any
    #    candidate `new_rows > 0` / `vision_queue_wait_ms > 0`) because runtime vision diversion gates
    #    (permit saturation, body budget, idle connection) are not yet logged per candidate.
    # 2. Mirror EXACT production `select_cost_winner` comparator & thresholds (`engine.rs:57,69,100,148-160,9608-9695`):
    #    - `MIN_PREFIX_HIT_BYTES = 2048`, `DEEP_PREAMBLE_MIN_BYTES = 32768`, `SCORE_TIE_EPS_MS = 10.0`;
    #    - `SCORE_TIE_EPS_MS = 10.0` ONLY when `best_tier == "healthy_funded"` AND `not tier_longest_is_deep`
    #      AND `not tier_tiebreak_present`;
    #    - Exact float comparator (`score_a < score_b`, ZERO `1e-6` fuzz) when `tier_longest_is_deep` OR
    #      `best_tier == "warning"`, with downstream tie-breaks (`is_deep`, `matched_bytes > 0`, `decode_slots`,
    #      `effective_active_slots`) applied where the trace provides them, and explicit `unresolved_tie_excl`
    #      whenever missing tie-break inputs (e.g. `session_hash_present` within `<= 10 ms` shallow gap or exact
    #      downstream ties requiring RR/recency/credit-deadband) cannot be reconstructed from the trace;
    #    - Require `BASE` to reproduce 100.00% of the FULL retained fixed cohort (`agree_clear == orig_clear_routes`,
    #      ZERO newly tied rows dropped from the BASE denominator).
    # 3. Require explicit `prompt_tokens is not None and cached_tokens is not None` for severe-spill
    #    classification and historical uncached-token exposure; count `unknown_cache_spills` separately.
    SCORE_TIE_EPS_MS = 10.0
    MIN_PREFIX_HIT_BYTES = 2048
    DEEP_PREAMBLE_MIN_BYTES = 32768

    def is_deep_prefix_match(matched_bytes: int, preamble_end_bytes: int, text_bytes: int) -> bool:
        if matched_bytes == 0:
            return False
        if preamble_end_bytes > 0 and matched_bytes > preamble_end_bytes:
            return True
        if preamble_end_bytes == 0:
            return matched_bytes >= MIN_PREFIX_HIT_BYTES
        return matched_bytes >= DEEP_PREAMBLE_MIN_BYTES and matched_bytes * 2 >= text_bytes

    def resolve_winner(
        rt: dict,
        cands: list[dict],
        score_by_wid: dict[str, float],
        dec_by_wid: dict[str, int | None],
        text_bytes: int,
    ) -> tuple[str | None, str]:
        """Mirror production `select_cost_winner`. Returns `(winner_id, status)` where status is
        `'clear'` if production winner is strictly reconstructible from trace, else `'tie_rr'` or `'unresolved'`."""
        ranked = sorted(
            (
                0 if c["safety_tier"] == "healthy_funded" else 1,
                score_by_wid[c["worker_id"]],
                c["worker_id"],
                c,
            )
            for c in cands
        )
        best_tier_rank = ranked[0][0]
        tier_items = [item for item in ranked if item[0] == best_tier_rank]
        if len(tier_items) == 1:
            return tier_items[0][2], "clear"

        max_mb = max(int(item[3].get("matched_bytes") or 0) for item in tier_items)
        peb = int(tier_items[0][3].get("preamble_end_bytes") or 0)
        tier_longest_is_deep = is_deep_prefix_match(max_mb, peb, text_bytes)
        # Derive best-tier LWW tie-break presence directly from `tier_items` (matching `engine.rs:9937-9977`,
        # NOT global `match_set_bucket`, which can be "1" when a warning worker has a longer prefix while
        # two healthy workers share a deep prefix; Review W1-Indep M3).
        longest_count_in_tier = sum(
            1 for item in tier_items if int(item[3].get("matched_bytes") or 0) == max_mb
        )
        tier_lww_possible = max_mb > 0 and tier_longest_is_deep and longest_count_in_tier >= 2
        maybe_tiebreak = bool(rt.get("session_hash_present")) or tier_lww_possible

        s0, s1 = tier_items[0][1], tier_items[1][1]
        if best_tier_rank == 0 and not tier_longest_is_deep:
            if (s1 - s0) > SCORE_TIE_EPS_MS:
                return tier_items[0][2], "clear"
            # Within `<= 10.0 ms` in HealthyFunded shallow/cold:
            if maybe_tiebreak:
                return None, "unresolved"
            # Production absorbs `<= 10.0 ms` into base_tied, then breaks by `(is_deep, decode_slots, eff_active_slots, RR)`:
            tied_band = [it for it in tier_items if (it[1] - s0) <= SCORE_TIE_EPS_MS]
            def tie_key(it: tuple) -> tuple[int, int, int] | None:
                c = it[3]
                is_d = 0 if is_deep_prefix_match(int(c.get("matched_bytes") or 0), int(c.get("preamble_end_bytes") or 0), text_bytes) else 1
                ds = dec_by_wid.get(c["worker_id"])
                if ds is None:
                    return None
                return (is_d, ds, int(c.get("effective_active_slots") or 0))
            keys = [(tie_key(it), it[2]) for it in tied_band]
            if any(k is None for k, _ in keys):
                return None, "unresolved"
            keys.sort(key=lambda kv: kv[0])
            if len(keys) >= 2 and keys[0][0] < keys[1][0]:
                return keys[0][1], "clear"
            return None, "tie_rr"

        # Deep prefix OR Warning tier: production uses EXACT float comparison (`s0 < s1`, zero epsilon)!
        if s0 < s1:
            return tier_items[0][2], "clear"
        # Exact score equality (`s0 == s1`): check deterministic `compare_base` tie-breaks (without RR/recency):
        exact_tied = [it for it in tier_items if it[1] == s0]
        if maybe_tiebreak or best_tier_rank != 0:
            # Warning tier has `WARNING_CREDIT_TIE_GIB = 0.05` deadband; session/LWW prefers unknown recency.
            return None, "unresolved"
        base_keys = []
        for it in exact_tied:
            c = it[3]
            mb = int(c.get("matched_bytes") or 0)
            is_d = 0 if is_deep_prefix_match(mb, int(c.get("preamble_end_bytes") or 0), text_bytes) else 1
            has_p = 0 if mb > 0 else 1
            ds = dec_by_wid.get(c["worker_id"])
            if ds is None:
                return None, "unresolved"
            base_keys.append(((is_d, has_p, ds, int(c.get("effective_active_slots") or 0)), it[2]))
        base_keys.sort(key=lambda kv: kv[0])
        if len(base_keys) >= 2 and base_keys[0][0] < base_keys[1][0]:
            return base_keys[0][1], "clear"
        return None, "tie_rr"

    total_routes = 0
    vision_excluded = 0
    orig_tie_excluded = 0
    orig_unresolved_excluded = 0
    orig_nonscore_excluded = 0
    orig_post_base_excluded = 0
    orig_trunc_hist_excluded = 0
    unscorable_rows = 0
    orig_clear_routes = 0
    orig_clear_mismatches = 0
    unscorable_clear_mismatches = 0
    eo_abs_diffs: list[float] = []
    if run_min_seq is None:
        run_min_seq = {}
        for rt_i, _ in evs:
            rid_i = rt_i.get("run_id")
            sq_i = rt_i.get("req_seq")
            if sq_i is not None:
                sq_v = int(sq_i)
                if rid_i not in run_min_seq or sq_v < run_min_seq[rid_i]:
                    run_min_seq[rid_i] = sq_v
    became_tie_total = 0
    became_tie_from_kept_deep = 0
    became_tie_from_spill_deep = 0
    agree_clear = 0

    hurt_tot = hurt_recovered = 0
    unknown_cache_spills = 0
    hist_exp_ttft_s = 0.0
    hist_exp_uncached_tok = 0
    modeled_recomp_delta_s = 0.0
    modeled_score_delta_s = 0.0
    new_deep_spills_idle = 0   # recorded kept bm (mb>=64KiB, raw_w<500ms) -> clearly spilled away
    new_deep_spills_busy = 0   # recorded kept bm (mb>=64KiB, raw_w>=500ms) -> clearly spilled away
    new_warm_spills_all = 0    # recorded kept ANY unique warm bm (>16KiB) -> clearly spilled away
    pp_tot = pp_recovered = pp_introduced = 0
    deep_kept_recorded = deep_kept_replay_clear = 0
    warm_kept_recorded = warm_kept_replay_clear = 0
    cold_cnt: dict[str, int] = {}

    for rt, cp in evs:
        if cp is None:
            continue
        run_id = rt.get("run_id")
        advance_completions(run_id, int(rt.get("ts_ms") or 0))
        cands = rt.get("candidates") or []
        if len(cands) < 2:
            continue
        total_routes += 1
        # Exclude & count vision-bearing rows (Review W1-R2 M2):
        if (
            int(rt.get("est_img_rows") or 0) > 0
            or int(rt.get("canonical_image_bytes") or 0) > 0
            or any(
                int(c.get("new_rows") or 0) > 0 or float(c.get("vision_queue_wait_ms") or 0.0) > 0.0
                for c in cands
            )
        ):
            vision_excluded += 1
            continue

        # Determine active dispatch & scoring-version provenance strictly BEFORE comparing winners
        # (Review W1-Indep-R3 M1 + W1-Indep-R4 M1 + W1-Indep-R5 M1):
        # - Exclude proven shadow / off / legacy_fallback rows (even if a shadow row agreed!).
        # - Exclude known post-baseline scoring versions (`wave1-20261212`) from pre-Wave-1 BASE
        #   counterfactual validation so mixed rolling logs neither reject valid Wave 1 dispatches
        #   nor silently mix Wave 1 traffic into pre-Wave-1 impact estimates.
        # - Fail validation on any score-bearing row with missing/unknown routing_mode, cost_choice,
        #   or cost_scoring_version.
        is_verified_hist = bool(verified_baseline_active_runs and rt.get("run_id") in verified_baseline_active_runs)
        mode = rt.get("cost_routing_mode")
        if mode is None and is_verified_hist:
            mode = "active"
        if mode in ("shadow", "off"):
            orig_nonscore_excluded += 1
            continue
        if mode != "active":
            raise RuntimeError(
                f"{label}: missing/unknown routing_mode provenance on score-bearing route "
                f"(run_id={rt.get('run_id')!r}, req_seq={rt.get('req_seq')!r}, cost_routing_mode={mode!r}); "
                f"pass --verified-baseline-active-run-id only after verifying pre-Wave-1 --cost-routing-mode=active"
            )
        cc = rt.get("cost_choice")
        if cc == "legacy_fallback":
            orig_nonscore_excluded += 1
            continue
        if cc not in ("prefix_hit", "session_hit", "cold"):
            raise RuntimeError(
                f"{label}: missing/unknown cost_choice provenance on active score-bearing route "
                f"(run_id={rt.get('run_id')!r}, req_seq={rt.get('req_seq')!r}, cost_choice={cc!r})"
            )
        sver = rt.get("cost_scoring_version")
        if sver is None and is_verified_hist:
            sver = "pre-wave1-baseline"
        if sver in POST_BASELINE_VERSIONS:
            orig_post_base_excluded += 1
            continue
        if sver != "pre-wave1-baseline":
            raise RuntimeError(
                f"{label}: missing/unknown cost_scoring_version provenance on active route "
                f"(run_id={rt.get('run_id')!r}, req_seq={rt.get('req_seq')!r}, cost_scoring_version={sver!r}); "
                f"pass --verified-baseline-active-run-id for verified pre-Wave-1 historical runs"
            )
        # Helper for baseline winner verification when prompt-byte metadata (`canonical_prompt_bytes` /
        # `body_bytes` / `canonical_prompt_lossy`) is absent: single best-tier candidate, Warning tier
        # exact score inequality (no 10 ms tie band; Review R9 M2), HealthyFunded `> 10 ms` gap, or
        # HealthyFunded deep prefix provable without `text_bytes` (`max_mb > peb` or `peb == 0 && max_mb >= 64 KiB`).
        def _resolve_missing_bytes_baseline(
            row_cands: list[dict], row_scores: dict[str, float]
        ) -> tuple[str | None, str]:
            ranked_m = sorted(
                (0 if c["safety_tier"] == "healthy_funded" else 1, row_scores[c["worker_id"]], c["worker_id"], c)
                for c in row_cands
            )
            best_tr = ranked_m[0][0]
            tier_m = [it for it in ranked_m if it[0] == best_tr]
            if len(tier_m) == 1:
                return tier_m[0][2], "clear"
            s0_m, s1_m = tier_m[0][1], tier_m[1][1]
            if best_tr != 0:
                return (tier_m[0][2], "clear") if s0_m < s1_m else (None, "unresolved")
            if (s1_m - s0_m) > SCORE_TIE_EPS_MS:
                return tier_m[0][2], "clear"
            max_mb_m = max(int(it[3].get("matched_bytes") or 0) for it in tier_m)
            peb_m = int(tier_m[0][3].get("preamble_end_bytes") or 0)
            provably_deep = max_mb_m > 0 and (
                (peb_m > 0 and max_mb_m > peb_m) or (peb_m == 0 and max_mb_m >= MIN_PREFIX_HIT_BYTES)
            )
            if provably_deep and s0_m < s1_m:
                return tier_m[0][2], "clear"
            return None, "unresolved"

        # Require completion history coverage from process startup (`min_req_seq == 1`) for
        # counterfactual EWMA/TPOT scoring (`Review W1-Indep-R6 M1`), BUT STILL validate any
        # determinable recorded-score baseline winner FIRST so wrong winners in truncated logs
        # are never silently downgraded as an empty cohort in mixed Wave 2 dirs (Review R8 M2 + R9 M2).
        orig_w = rt.get("worker")
        if run_min_seq.get(run_id, 0) != 1:
            cpb_t = rt.get("canonical_prompt_bytes")
            bb_t = rt.get("body_bytes")
            lossy_t = rt.get("canonical_prompt_lossy")
            orig_scores_t = {c["worker_id"]: float(c["score_ms"]) for c in cands}
            dec_t: dict[str, int | None] = {}
            for c in cands:
                if c["safety_tier"] == "warning":
                    dec_t[c["worker_id"]] = None
                else:
                    ds_opt, _ = invert_legacy_decode_slots(c)
                    dec_t[c["worker_id"]] = ds_opt
            if cpb_t is not None and bb_t is not None and lossy_t is not None:
                tb_t = max(int(bb_t), int(cpb_t)) if (bool(lossy_t) or int(cpb_t) == 0) else int(cpb_t)
                pred_t, status_t = resolve_winner(rt, cands, orig_scores_t, dec_t, tb_t)
            else:
                pred_t, status_t = _resolve_missing_bytes_baseline(cands, orig_scores_t)
            if status_t == "clear" and pred_t != orig_w:
                orig_clear_mismatches += 1
                unscorable_clear_mismatches += 1
            orig_trunc_hist_excluded += 1
            continue

        tools = bool(rt.get("has_enabled_tools"))
        mt = rt.get("max_tokens")
        eo = est_out(run_id, tools, mt)
        if not use_new_tpot and not runtime_monotone:
            logged_eos = [
                float(c["est_out_tokens"])
                for c in cands
                if c.get("safety_tier") != "warning" and c.get("est_out_tokens") is not None
            ]
            if logged_eos:
                eo_abs_diffs.append(abs(eo - logged_eos[0]))
        # Mirror `request_cost_text_bytes` (`server.rs:3530-3538`) for text-only routes; check any
        # determinable baseline winner even when byte metadata is missing before excluding (Review R9 M2).
        cpb_raw = rt.get("canonical_prompt_bytes")
        bb_raw = rt.get("body_bytes")
        lossy_raw = rt.get("canonical_prompt_lossy")
        if cpb_raw is None or bb_raw is None or lossy_raw is None:
            orig_scores_m = {c["worker_id"]: float(c["score_ms"]) for c in cands}
            pred_m, status_m = _resolve_missing_bytes_baseline(cands, orig_scores_m)
            if status_m == "clear" and pred_m != orig_w:
                orig_clear_mismatches += 1
                unscorable_clear_mismatches += 1
            orig_unresolved_excluded += 1
            continue
        cpb = int(cpb_raw)
        bb = int(bb_raw)
        text_bytes = max(bb, cpb) if (bool(lossy_raw) or cpb == 0) else cpb

        ch_orig = next((c for c in cands if c["worker_id"] == orig_w), None)
        bm = max(cands, key=lambda c: c["matched_bytes"])
        other_max_mb = max((c["matched_bytes"] for c in cands if c["worker_id"] != bm["worker_id"]), default=0)
        bm_is_unique_warm = bm["matched_bytes"] > other_max_mb + 16384
        orig_ttft = float(cp.get("ttft_ms") or 0.0)
        pt_raw = cp.get("prompt_tokens")
        ct_raw = cp.get("cached_tokens")
        has_cache_counts = pt_raw is not None and ct_raw is not None
        pt = int(pt_raw) if has_cache_counts else 0
        ct = int(ct_raw) if has_cache_counts else 0

        orig_score_by_wid: dict[str, float] = {}
        new_score_by_wid: dict[str, float] = {}
        dec_by_wid: dict[str, int | None] = {}
        row_unscorable = False
        for c in cands:
            orig_score_by_wid[c["worker_id"]] = float(c["score_ms"])
            if c["safety_tier"] == "warning":
                dec_by_wid[c["worker_id"]] = None
                new_dec = 0.0
            else:
                ds_opt, _ = invert_legacy_decode_slots(c)
                if ds_opt is None:
                    # Wave 2 DESIGN §4.4 (Review R2 M6): exclude uninvertible rows from
                    # counterfactual TPOT recomputation, but finish collecting recorded
                    # scores/slots first so determinable baseline winner mismatches are
                    # still caught (Review R7 Medium #2).
                    dec_by_wid[c["worker_id"]] = None
                    row_unscorable = True
                    continue
                dec_by_wid[c["worker_id"]] = ds_opt
                new_dec = (tpot(ds_opt + 1, pts) - tpot(1, pts)) * eo
            if not row_unscorable:
                old_base = (
                    float(c["wait_ms"])
                    + float(c["unreported_wait_ms"])
                    + float(c["decode_contention_ms"])
                    + float(c["recompute_ms"])
                )
                extra = float(c["score_ms"]) - old_base
                new_score_by_wid[c["worker_id"]] = (
                    float(c["wait_ms"])
                    + float(c["unreported_wait_ms"])
                    + new_dec
                    + float(c["recompute_ms"])
                    + extra
                )

        orig_pred_w, orig_status = resolve_winner(rt, cands, orig_score_by_wid, dec_by_wid, text_bytes)
        if row_unscorable:
            if orig_status == "clear" and orig_pred_w != orig_w:
                orig_clear_mismatches += 1
                unscorable_clear_mismatches += 1
            unscorable_rows += 1
            continue
        if orig_status == "tie_rr":
            orig_tie_excluded += 1
            continue
        if orig_status == "unresolved":
            orig_unresolved_excluded += 1
            continue

        orig_clear_routes += 1
        if orig_pred_w != orig_w:
            orig_clear_mismatches += 1
        new_w, new_status = resolve_winner(rt, cands, new_score_by_wid, dec_by_wid, text_bytes)
        is_spill_rec = ch_orig is not None and bm["worker_id"] != orig_w and bm_is_unique_warm
        is_kept_rec = ch_orig is not None and bm["worker_id"] == orig_w and bm_is_unique_warm
        bm_idle = float(bm.get("raw_est_wait_ms") or 0.0) < 500.0
        bm_deep = bm["matched_bytes"] >= 65536 and bm_is_unique_warm
        if is_spill_rec and orig_ttft >= 3000.0 and not has_cache_counts:
            unknown_cache_spills += 1
        is_hurt = is_spill_rec and orig_ttft >= 3000.0 and has_cache_counts and (pt - ct) >= 16384

        if is_hurt:
            hurt_tot += 1
        if bm_deep and bm_idle and is_spill_rec:
            pp_tot += 1
        if bm_deep and is_kept_rec:
            deep_kept_recorded += 1
        if bm_is_unique_warm and is_kept_rec:
            warm_kept_recorded += 1

        if new_status != "clear" or new_w is None:
            became_tie_total += 1
            if bm_deep and is_kept_rec:
                became_tie_from_kept_deep += 1
            elif bm_deep and is_spill_rec:
                became_tie_from_spill_deep += 1
            continue

        if new_w == orig_w:
            agree_clear += 1

        if bm_deep and new_w == bm["worker_id"]:
            deep_kept_replay_clear += 1
        if bm_is_unique_warm and new_w == bm["worker_id"]:
            warm_kept_replay_clear += 1

        if is_hurt and new_w == bm["worker_id"]:
            hurt_recovered += 1
            hist_exp_ttft_s += orig_ttft / 1000.0
            hist_exp_uncached_tok += max(0, pt - ct)
            if ch_orig is not None:
                modeled_recomp_delta_s += max(0.0, float(ch_orig["recompute_ms"]) - float(bm["recompute_ms"])) / 1000.0
                modeled_score_delta_s += max(0.0, new_score_by_wid[orig_w] - new_score_by_wid[bm["worker_id"]]) / 1000.0

        if bm_is_unique_warm and is_kept_rec and new_w != bm["worker_id"]:
            new_warm_spills_all += 1

        if bm_deep and bm_idle:
            if is_spill_rec and new_w == bm["worker_id"]:
                pp_recovered += 1
            elif is_kept_rec and new_w != bm["worker_id"]:
                pp_introduced += 1
                new_deep_spills_idle += 1
        elif bm_deep and is_kept_rec and new_w != bm["worker_id"]:
            new_deep_spills_busy += 1

        if all(c["matched_bytes"] == 0 for c in cands):
            cold_cnt[new_w] = cold_cnt.get(new_w, 0) + 1

    s7 = (tpot(7, pts) - tpot(1, pts)) * 594.7
    t10761 = (tpot(6, pts) - tpot(1, pts)) * priors[0][2]
    clear_both = orig_clear_routes - became_tie_total
    # Fail FIRST if ANY eligible clear route (including rows with uninvertible `decode_slots`
    # whose recorded scores/tiers still determine a clear winner; Review R7 Medium #2) disagrees
    # with its recorded baseline winner (prevents mixed Wave 2 runs from downgrading a real
    # baseline mismatch as an empty cohort!).
    if orig_clear_mismatches != 0:
        raise RuntimeError(
            f"{label}: deterministic baseline mismatch on eligible cost-scored cohort: "
            f"clear_mismatches={orig_clear_mismatches}/{orig_clear_routes + unscorable_clear_mismatches} "
            f"(scored_clear={orig_clear_routes}, unscorable_rows={unscorable_rows}, "
            f"agree_clear={agree_clear}, nonscore_excl={orig_nonscore_excluded})"
        )
    # Fail normal CLI validation if zero reconstructible text routes were retained (Review W1-Indep-R2 M2):
    if require_nonempty_cohort and orig_clear_routes == 0:
        raise EmptyHistoricalCohortError(
            f"{label}: retained 0 reconstructible text routes (total={total_routes}, vis_excl={vision_excluded}, "
            f"orig_tie_excl={orig_tie_excluded}, orig_unres_excl={orig_unresolved_excluded}, nonscore_excl={orig_nonscore_excluded})"
        )
    if not use_new_tpot and not runtime_monotone and (agree_clear != orig_clear_routes or became_tie_total != 0):
        raise RuntimeError(
            f"BASE pass failed to reproduce full retained fixed cohort: "
            f"agree_clear={agree_clear}/{orig_clear_routes}, became_tie={became_tie_total}"
        )
    net_pp_clear = pp_recovered - pp_introduced
    # Conservative lower bound for kept_delta counts `became_tie_from_kept_deep` as NOT kept:
    net_deep_worst = deep_kept_replay_clear - deep_kept_recorded
    net_warm_worst = warm_kept_replay_clear - warm_kept_recorded
    eo_diag = ""
    if eo_abs_diffs:
        eo_diag = f" eo_mae={sum(eo_abs_diffs)/len(eo_abs_diffs):.2f} eo_max={max(eo_abs_diffs):.2f}"
    print(
        f"{label:24s} | text_cohort={orig_clear_routes} (vis_excl={vision_excluded},orig_tie_excl={orig_tie_excluded},orig_unres_excl={orig_unresolved_excluded},nonscore_excl={orig_nonscore_excluded},post_base_excl={orig_post_base_excluded},trunc_hist_excl={orig_trunc_hist_excluded},unscorable_excl={unscorable_rows}) "
        f"agree_clear={agree_clear}/{clear_both} ({100.0*agree_clear/max(1,clear_both):5.2f}%) "
        f"became_tie={became_tie_total}(kept_deep={became_tie_from_kept_deep},spill_deep={became_tie_from_spill_deep}) | "
        f"hurt_rec={hurt_recovered:2d}/{hurt_tot} (unk_cache_spills={unknown_cache_spills} hist_exp_ttft={hist_exp_ttft_s:5.1f}s "
        f"hist_uncached={hist_exp_uncached_tok/1e6:4.2f}M modeled_recomp_delta={modeled_recomp_delta_s:5.1f}s modeled_score_delta={modeled_score_delta_s:4.1f}s) | "
        f"new_spill(idle={new_deep_spills_idle},busy={new_deep_spills_busy},all_warm={new_warm_spills_all}) | "
        f"pp_net={net_pp_clear:+3d} (rec={pp_recovered:2d}/{pp_tot},intro={pp_introduced:2d}) | "
        f"kept_delta_worst(deep={net_deep_worst:+4d},warm={net_warm_worst:+4d}) | "
        f"unscorable_rows={unscorable_rows}{eo_diag} | cold={dict(sorted(cold_cnt.items()))} | S7={s7:6.1f} 10761={t10761:6.1f}"
    )


WARM_NEST_MIN_MATCHED_BYTES = 65_536
WARM_NEST_MAX_RAW_WAIT_MS = 90_000.0
WARM_NEST_MISS_PROB = 0.15
WARM_NEST_DEFAULT_YIELD_MS = 200.0
MIN_PREFIX_HIT_BYTES = 2048
DEEP_PREAMBLE_MIN_BYTES = 32_768
PREFIX_HYSTERESIS_MS = 150.0
HEALTHY_AMPLE_HEADROOM_GIB = 0.25
TIGHT_CREDIT_MAX_PENALTY_MS = 500.0


def run_wave2_warm_nest_replay(
    evs: list[tuple[dict, dict]],
    label: str = "Wave 2 (Causal Warm-Nest)",
    verified_baseline_active_runs: set[str] | None = None,
) -> int:
    """Evaluate Wave 2 pure-text `PF_YIELD` causal warm-nest impact cleanly separated by log schema:
    - Native `wave2-20261212` logs carrying per-candidate `warm_nest_eligible`/`warm_nest_reject_reason`
      are summarized verbatim (`method=exact_wave2_trace`).
    - Pre-Wave-2 historical logs lacking causal coverage, slot-ctx, disk-tier, and queue-depth fields
      are evaluated ONLY as an explicit opportunity upper bound (`method=upper_bound_assuming_causal_acked`),
      never claiming exact causal reproduction (DESIGN.md §4.4 / Review R2 M6 / Indep M5).
    """
    native_routes = 0
    native_eligible_routes = 0
    native_used_routes = 0
    native_changed_winner_routes = 0
    native_causal_unacked_cands = 0
    native_rejects: dict[str, int] = defaultdict(int)
    native_used_ttfts: list[float] = []
    native_used_hurt = 0
    native_probe_attempts = 0
    native_probe_accepted = 0
    native_probe_replay_backup = 0
    native_probe_replay_fallback = 0
    native_probe_failed = 0
    native_probe_unresolved = 0
    native_probe_rejects: dict[str, int] = defaultdict(int)
    native_probe_reject_ms: list[float] = []

    hist_text_routes = 0
    hist_wait_spills = 0
    hist_rec_spills = 0
    hist_hurt_wait_spills = 0
    hist_rec_hurt_spills = 0
    hist_unresolved_ties = 0
    hist_unresolved_hurt = 0
    hist_excl_raw_gt90s = 0
    hist_exp_ttft_s = 0.0
    hist_exp_uncached_tok = 0

    for rt, cp in evs:
        cands = rt.get("candidates") or []
        is_native_w2 = rt.get("cost_scoring_version") == "wave2-20261212"
        probe_sent = bool(rt.get("warm_nest_probe_sent"))
        probe_rej_reason = rt.get("warm_nest_probe_reject_reason")
        probe_failover_from = rt.get("warm_nest_probe_failover_from")
        probe_attempted = is_native_w2 and (
            probe_sent or bool(probe_rej_reason) or bool(probe_failover_from)
        )
        if not cands and not probe_attempted:
            continue
        if (
            int(rt.get("est_img_rows") or 0) > 0
            or int(rt.get("canonical_image_bytes") or 0) > 0
            or any(
                int(c.get("new_rows") or 0) > 0 or float(c.get("vision_queue_wait_ms") or 0.0) > 0.0
                for c in cands
            )
        ):
            continue
        is_verified_hist = bool(verified_baseline_active_runs and rt.get("run_id") in verified_baseline_active_runs)
        mode = rt.get("cost_routing_mode")
        if mode is None and is_verified_hist:
            mode = "active"
        if mode != "active":
            continue
        # Native Wave 2 probe rows that replayed through `legacy_fallback` (e.g. admissible backup
        # lacked fresh v2 cost telemetry during reselection, emitting `candidates=[]`) MUST retain
        # their top-level RAM-probe attempt/rejection/replay metrics (Review Opt-A R19 M2).
        if rt.get("cost_choice") == "legacy_fallback" and not probe_attempted:
            continue

        if cp is None and not probe_attempted:
            continue
        orig_w = rt.get("worker")
        ch_orig = next((c for c in cands if c.get("worker_id") == orig_w), None)
        orig_ttft = float(cp.get("ttft_ms") or 0.0) if cp is not None else 0.0
        pt_raw = cp.get("prompt_tokens") if cp is not None else None
        ct_raw = cp.get("cached_tokens") if cp is not None else None
        has_cache_counts = pt_raw is not None and ct_raw is not None
        pt = int(pt_raw) if has_cache_counts else 0
        ct = int(ct_raw) if has_cache_counts else 0

        has_native_trace = rt.get("cost_scoring_version") == "wave2-20261212" and (
            (bool(cands) and all("warm_nest_eligible" in c for c in cands)) or probe_attempted
        )
        if has_native_trace:
            native_routes += 1
            if any(bool(c.get("warm_nest_eligible")) for c in cands) or probe_attempted:
                native_eligible_routes += 1
            if probe_attempted:
                native_probe_attempts += 1
                if probe_rej_reason:
                    native_probe_rejects[str(probe_rej_reason)] += 1
                if rt.get("warm_nest_probe_reject_ms") is not None:
                    native_probe_reject_ms.append(float(rt["warm_nest_probe_reject_ms"]))
                if cp is None:
                    # Missing terminal `done` record past the in-flight cutoff (e.g. queue
                    # saturation, shutdown, or interrupted capture): retain in denominator and
                    # report explicitly as unresolved (Review Opt-A R25 M2).
                    native_probe_unresolved += 1
                else:
                    cp_status_raw = cp.get("status")
                    cp_exit = cp.get("exit")
                    # Require BOTH exact HTTP 200 (the only status validated as generation JSON
                    # by `deliver_buffered`; rejects 204 bodyless, 302 redirects, absent, null,
                    # bool, 0, non-int, and 4xx/5xx) AND an explicit non-empty clean terminal
                    # delivery exit (rejects absent, null, empty, buffered_incomplete, and
                    # incomplete/disconnected SSE exits; Review Opt-A R21–R25).
                    cp_status_ok = (
                        isinstance(cp_status_raw, int)
                        and not isinstance(cp_status_raw, bool)
                        and cp_status_raw == 200
                    )
                    cp_ok_delivery = cp_status_ok and (
                        isinstance(cp_exit, str) and cp_exit in EXPLICIT_CLEAN_DELIVERY_EXITS
                    )
                    if probe_rej_reason or probe_failover_from:
                        if rt.get("reason") == "warm_nest_probe_failover_failed" or orig_w == "none" or not cp_ok_delivery:
                            native_probe_failed += 1
                        elif probe_failover_from and orig_w == probe_failover_from:
                            native_probe_replay_fallback += 1
                        else:
                            native_probe_replay_backup += 1
                    elif not cp_ok_delivery:
                        native_probe_failed += 1
                    elif rt.get("event") == "probe_attempt":
                        # Final `route` record was dropped while first-write `probe_attempt` and a
                        # clean `done` survived: cannot distinguish direct RAM-probe acceptance
                        # from rejected-then-replayed completion (on either a backup worker or the
                        # original worker), so keep in denominator as unresolved instead of
                        # inflating `ram_probe_accepted` (Review Opt-A R27 M1).
                        native_probe_unresolved += 1
                    else:
                        native_probe_accepted += 1
            for c in cands:
                if int(c.get("warm_nest_causal_unacked") or 0) > 0:
                    native_causal_unacked_cands += 1
                rr = c.get("warm_nest_reject_reason")
                if rr:
                    native_rejects[str(rr)] += 1
            # Distinguish actual warm-nest discount adoption (`warm_nest_used == True`, i.e. discount > 0)
            # from zero-wait eligibility (`warm_nest_eligible == True, warm_nest_used == False`) and
            # also report counterfactual `changed_winner` by adding back `warm_nest_discount_ms` on the
            # same snapshot (Review Surface B R1 Medium #3; single-ring native routes report changed_winner=0,
            # Review Surface B R3 Medium #2).
            if ch_orig is not None:
                # Prefer top-level post-revocation `rt["warm_nest_used"]` (Review Opt-A R11 M2):
                # when a disk-tier candidate had its Option A discount revoked (e.g. single-ring
                # or no-probe win), its candidate trace preserves counterfactual trial fields
                # while the dispatched route records `warm_nest_used: False`.
                if "warm_nest_used" in rt and rt.get("warm_nest_used") is not None:
                    used = bool(rt.get("warm_nest_used"))
                elif "warm_nest_used" in ch_orig:
                    used = bool(ch_orig.get("warm_nest_used"))
                else:
                    used = bool(ch_orig.get("warm_nest_eligible")) and float(ch_orig.get("warm_nest_discount_ms") or 0.0) > 0.0
                if used:
                    native_used_routes += 1
                    if orig_ttft > 0.0:
                        native_used_ttfts.append(orig_ttft)
                    if orig_ttft >= 3000.0 and has_cache_counts and (pt - ct) >= 16384:
                        native_used_hurt += 1
                    if len(cands) >= 2:
                        if "warm_nest_changed_winner" in rt:
                            if bool(rt.get("warm_nest_changed_winner")):
                                native_changed_winner_routes += 1
                        else:
                            orig_tier = ch_orig.get("safety_tier")
                            same_tier = [c for c in cands if c.get("safety_tier") == orig_tier]
                            def _no_disc_key(c: dict[str, Any]) -> tuple[float, int, int, str]:
                                sc = float(c.get("score_ms") or 0.0) + float(c.get("warm_nest_discount_ms") or 0.0)
                                dec = int(c.get("decode_slots") or 0)
                                eff = int(c.get("effective_active_slots") or 0)
                                return (round(sc, 6), dec, eff, str(c.get("worker_id") or ""))
                            alt_best = min(same_tier, key=_no_disc_key)
                            if alt_best.get("worker_id") != orig_w:
                                native_changed_winner_routes += 1
            continue

        if len(cands) < 2:
            continue

        hist_text_routes += 1
        if ch_orig is None:
            continue
        # Review Indep3 Medium #2: enforce runtime `max_tokens` gate (`engine.rs:11533-11535`):
        # explicit `None` or `<= 0` fails `no_max_tokens` -> exclude; missing key cannot confirm a
        # win -> downgrade to `unresolved`.
        if "max_tokens" in rt:
            mt_raw = rt.get("max_tokens")
            if mt_raw is None or isinstance(mt_raw, bool) or int(mt_raw) <= 0:
                continue
            max_tokens_confirmed = True
        else:
            max_tokens_confirmed = False

        # Match production `request_cost_text_bytes` (`server.rs:3641-3650`) and `is_deep_prefix_match`
        # (`engine.rs:57,100,185-197`) BEFORE discounting so shallow preambles >= 64 KiB are excluded
        # up front and missing `canonical_prompt_lossy` stays conservatively range-bounded rather
        # than assuming `False` (Review Indep Medium #5 + Indep2 Medium #2 + Indep3 Medium #2).
        rt_canon_raw = rt.get("canonical_prompt_bytes")
        rt_body_raw = rt.get("body_bytes")
        rt_canon_int = int(rt_canon_raw) if rt_canon_raw is not None else None
        rt_body_int = int(rt_body_raw) if rt_body_raw is not None else None
        has_explicit_lossy = "canonical_prompt_lossy" in rt and isinstance(rt.get("canonical_prompt_lossy"), bool)
        if has_explicit_lossy:
            rt_lossy = bool(rt["canonical_prompt_lossy"])
            if not rt_lossy and rt_canon_int is not None and rt_canon_int > 0:
                rt_text_bytes_lo: int | None = rt_canon_int
                rt_text_bytes_hi: int | None = rt_canon_int
            elif rt_body_int is not None and (rt_body_int > 0 or (rt_canon_int is not None and rt_canon_int > 0)):
                tb = max(rt_body_int, rt_canon_int or 0)
                rt_text_bytes_lo, rt_text_bytes_hi = tb, tb
            elif rt.get("prompt_bytes") is not None:
                tb = int(rt["prompt_bytes"])
                rt_text_bytes_lo, rt_text_bytes_hi = tb, tb
            else:
                rt_text_bytes_lo, rt_text_bytes_hi = None, None
        else:
            if rt_canon_int is not None and rt_canon_int > 0 and rt_body_int is not None:
                rt_text_bytes_lo = rt_canon_int
                rt_text_bytes_hi = max(rt_canon_int, rt_body_int)
            elif rt_canon_int is not None and rt_canon_int > 0:
                rt_text_bytes_lo = rt_canon_int
                rt_text_bytes_hi = None
            elif rt.get("prompt_bytes") is not None:
                tb = int(rt["prompt_bytes"])
                rt_text_bytes_lo, rt_text_bytes_hi = tb, tb
            else:
                # Body-only row without `canonical_prompt_bytes` / `canonical_prompt_lossy`
                # (Review Indep4 Medium #2): runtime non-lossy canonical text can be strictly
                # smaller than `body_bytes`, so keep the deep-match interval unknown (`None, None`)
                # while still using `rt_body_int` in `upper_text_lo` for legacy `short_wait` bounds!
                rt_text_bytes_lo, rt_text_bytes_hi = None, None
        upper_text_lo: int | None = None
        if rt_text_bytes_lo is not None or rt_body_int is not None:
            upper_text_lo = max(rt_text_bytes_lo or 0, rt_body_int or 0)

        def _exact_deep(cand_obj: dict[str, Any], mb: int) -> bool | None:
            if mb == 0:
                return False
            pre_raw = cand_obj.get("preamble_end_bytes")
            if pre_raw is None:
                pre_raw = ch_orig.get("preamble_end_bytes")
            if pre_raw is None:
                pre_raw = rt.get("preamble_end_bytes")
            if pre_raw is None:
                return None
            pre = int(pre_raw)
            if pre > 0 and mb > pre:
                return True
            if pre == 0:
                return mb >= MIN_PREFIX_HIT_BYTES
            if mb < DEEP_PREAMBLE_MIN_BYTES:
                return False
            if rt_text_bytes_lo is not None and mb * 2 < rt_text_bytes_lo:
                return False
            if rt_text_bytes_hi is not None and mb * 2 >= rt_text_bytes_hi:
                return True
            return None

        best_tier_cands = [c for c in cands if c.get("safety_tier") == "healthy_funded"]
        tier_longest = max((int(c.get("matched_bytes") or 0) for c in best_tier_cands), default=0)
        tier_longest_count = (
            sum(1 for c in best_tier_cands if int(c.get("matched_bytes") or 0) == tier_longest)
            if tier_longest > 0
            else 0
        )

        # Evaluate EVERY `healthy_funded` non-original candidate that could satisfy the runtime
        # warm-nest gates (including production `is_deep_prefix_match`, Review Indep Medium #5 +
        # Indep2 Medium #2 + Indep3 Medium #2/#3). Only compute Wave 2 discounts when uncapped
        # wait components are provided OR legacy `short_wait` clamping is provably ruled out;
        # otherwise classify potentially clamped rows as `unresolved`.
        qual_cands: list[tuple[float | None, dict[str, Any], bool, bool, float]] = []
        had_raw_gt90s = False
        for cand in cands:
            if cand.get("worker_id") == orig_w or cand.get("safety_tier") != "healthy_funded":
                continue
            cand_mb = int(cand.get("matched_bytes") or 0)
            if cand_mb < WARM_NEST_MIN_MATCHED_BYTES:
                continue
            cand_deep = _exact_deep(cand, cand_mb)
            if cand_deep is False:
                # Provably shallow shared preamble (`<= preamble_end_bytes` and `< 50%` or `< 32 KiB`):
                # production `evaluate_warm_nest_candidate` rejects with `no_deep_warm_match`.
                continue
            raw_w = cand.get("raw_est_wait_ms")
            if raw_w is None or float(raw_w) > WARM_NEST_MAX_RAW_WAIT_MS:
                had_raw_gt90s = True
                continue
            orig_wait = float(cand.get("wait_ms") or 0.0)
            orig_unrep = float(cand.get("unreported_wait_ms") or 0.0)
            logged_wait = orig_wait + orig_unrep
            has_uncapped = (
                cand.get("raw_probe_wait_ms") is not None
                and cand.get("raw_pending_wait_ms") is not None
            )
            if has_uncapped:
                raw_probe = float(cand["raw_probe_wait_ms"])
                raw_pending = float(cand["raw_pending_wait_ms"])
                cand_full_wait = raw_probe + raw_pending
                uncapped_wait_ok = True
            else:
                raw_probe = orig_wait
                raw_pending = orig_unrep
                cand_full_wait = logged_wait
                uncapped_wait_ok = (
                    rt.get("has_enabled_tools") is True
                    or cand.get("nested_prefill_enabled") is False
                    or cand.get("short_wait_clamped") is False
                    or (
                        cand.get("pf_yield_new") is not None
                        and upper_text_lo is not None
                        and upper_text_lo > int(cand["pf_yield_new"])
                    )
                    or (
                        cand.get("pf_yield_ms") is not None
                        and logged_wait > float(cand["pf_yield_ms"])
                    )
                )
            if not uncapped_wait_ok:
                # Review Indep4 Medium #3: even when both logged `wait_ms` and `raw_est_wait_ms` are
                # `<= 200 ms`, unobserved local pending prefill could have exceeded `200 ms` before
                # legacy `short_wait` clamping; keep EVERY potentially clamped candidate `unresolved`!
                qual_cands.append((None, cand, False, False, 0.0))
                continue
            if cand_full_wait <= WARM_NEST_DEFAULT_YIELD_MS:
                continue
            disc_w = WARM_NEST_DEFAULT_YIELD_MS + WARM_NEST_MISS_PROB * cand_full_wait
            if disc_w + 1e-6 >= cand_full_wait:
                continue
            orig_cand_score = float(cand.get("score_ms") or 0.0)
            disc_eff = min(cand_full_wait, disc_w)
            exact_prod_order = False
            cand_new_score = orig_cand_score - logged_wait + disc_eff
            if (
                cand.get("decode_contention_ms") is not None
                and cand.get("recompute_ms") is not None
            ):
                dec_cont = float(cand["decode_contention_ms"])
                recomp = float(cand["recompute_ms"])
                tight_pen: float | None = None
                if cand.get("tight_credit_penalty_ms") is not None:
                    tight_pen = float(cand["tight_credit_penalty_ms"])
                elif cand.get("min_mem_credit_gib") is not None and rt_body_int is not None:
                    peak_gib = max(float(rt_body_int) * 1.5, float(16 << 20)) / float(1 << 30)
                    headroom_gib = float(cand["min_mem_credit_gib"]) - peak_gib
                    if headroom_gib < HEALTHY_AMPLE_HEADROOM_GIB:
                        tight_pen = (
                            min(
                                max((HEALTHY_AMPLE_HEADROOM_GIB - headroom_gib) / HEALTHY_AMPLE_HEADROOM_GIB, 0.0),
                                1.0,
                            )
                            * TIGHT_CREDIT_MAX_PENALTY_MS
                        )
                    else:
                        tight_pen = 0.0
                hyst: float | None = None
                if cand.get("hysteresis_ms") is not None:
                    hyst = float(cand["hysteresis_ms"])
                elif cand_deep is True:
                    if tier_longest_count <= 1:
                        hyst = PREFIX_HYSTERESIS_MS
                    elif isinstance(cand.get("preferred_tiebreak"), bool):
                        hyst = PREFIX_HYSTERESIS_MS if cand["preferred_tiebreak"] else 0.0
                if tight_pen is not None and hyst is not None:
                    orig_rebuilt = ((((orig_wait + orig_unrep) + dec_cont) + recomp) + tight_pen) - hyst
                    if orig_rebuilt == orig_cand_score:
                        pw = min(raw_probe, disc_eff)
                        uw = max(disc_eff - pw, 0.0)
                        cand_new_score = ((((pw + uw) + dec_cont) + recomp) + tight_pen) - hyst
                        exact_prod_order = True
            round_tol = max(
                1e-9,
                64.0 * math.ulp(max(abs(orig_cand_score), abs(float(ch_orig.get("score_ms") or 0.0)), abs(logged_wait), abs(cand_full_wait), 1.0)),
            )
            qual_cands.append((cand_new_score, cand, cand_deep is True, exact_prod_order, round_tol))
        if not qual_cands:
            if had_raw_gt90s:
                hist_excl_raw_gt90s += 1
            continue

        hist_wait_spills += 1
        is_hurt = orig_ttft >= 3000.0 and has_cache_counts and (pt - ct) >= 16384
        if is_hurt:
            hist_hurt_wait_spills += 1
        orig_tier_rank = 0 if ch_orig.get("safety_tier") == "healthy_funded" else 1
        orig_score = float(ch_orig.get("score_ms") or 0.0)
        orig_mb = int(ch_orig.get("matched_bytes") or 0)

        def _eval_hist_cand(
            cand_new_score: float | None,
            cand: dict[str, Any],
            deep_confirmed: bool,
            exact_prod_order: bool,
            round_tol: float,
        ) -> str:
            """Return `'win'` (provable runtime winner flip), `'unresolved'` (missing deep-gate,
            missing `max_tokens`, potential legacy `short_wait` clamp, rounding-sensitive
            approximate score, or equal-score tie-break evidence), or `'lose'` (provably loses
            to `ch_orig`), matching runtime exact-float deep scoring & `compare_base` +
            `select_cost_winner` (Review Redesign-R2 M2 + Redesign-R3 M2 + Indep M5 + Indep2 M2 +
            Indep3 M2/M3)."""
            def _confirm(res: str) -> str:
                if res == "win" and (not deep_confirmed or not max_tokens_confirmed):
                    return "unresolved"
                return res

            if cand_new_score is None:
                return "unresolved"
            if orig_tier_rank > 0:
                return _confirm("win")
            if exact_prod_order:
                if cand_new_score < orig_score:
                    return _confirm("win")
                if cand_new_score > orig_score:
                    return "lose"
            else:
                if cand_new_score < orig_score - round_tol:
                    return _confirm("win")
                if cand_new_score > orig_score + round_tol:
                    return "lose"
                return "unresolved"
            cand_mb = int(cand.get("matched_bytes") or 0)
            orig_might_lead_earlier = False

            # Step 1: `preferred_tiebreak` inside `best_tier` (`engine.rs:12093-12133, 12338-12339`).
            c_pref = cand.get("preferred_tiebreak")
            o_pref = ch_orig.get("preferred_tiebreak")
            if isinstance(c_pref, bool) and isinstance(o_pref, bool):
                if c_pref != o_pref:
                    return _confirm("win") if c_pref else "lose"
            elif tier_longest_count > 1:
                cand_at_longest = cand_mb == tier_longest
                orig_at_longest = orig_mb == tier_longest
                tier_longest_deep = _exact_deep(cand, tier_longest)
                sess_present = rt.get("session_hash_present")
                can_have_tiebreak = (sess_present is not False) or (tier_longest_deep is not False)
                if can_have_tiebreak:
                    if cand_at_longest:
                        return "unresolved"
                    if orig_at_longest:
                        orig_might_lead_earlier = True

            # Step 2: `is_deep_prefix` (`compare_base`).
            c_deep = _exact_deep(cand, cand_mb)
            o_deep = _exact_deep(ch_orig, orig_mb)
            if c_deep is not None and o_deep is not None:
                if c_deep != o_deep:
                    if c_deep:
                        return "unresolved" if orig_might_lead_earlier else _confirm("win")
                    return "lose"
            elif cand_mb > orig_mb:
                return "unresolved"
            elif orig_mb > cand_mb:
                orig_might_lead_earlier = True

            # Step 3: `prefix.is_some()` (`compare_base`).
            c_has_pfx = cand_mb > 0
            o_has_pfx = orig_mb > 0
            if c_has_pfx != o_has_pfx:
                if c_has_pfx:
                    return "unresolved" if orig_might_lead_earlier else _confirm("win")
                return "lose"

            # Step 4: `decode_slots` (`select_cost_winner`).
            c_dec = cand.get("decode_slots")
            o_dec = ch_orig.get("decode_slots")
            if c_dec is None or o_dec is None:
                return "unresolved"
            if int(c_dec) != int(o_dec):
                if int(c_dec) < int(o_dec):
                    return "unresolved" if orig_might_lead_earlier else _confirm("win")
                return "lose"

            # Step 5: `effective_active_slots` (`select_cost_winner`).
            c_eff = cand.get("effective_active_slots")
            o_eff = ch_orig.get("effective_active_slots")
            if c_eff is None or o_eff is None:
                return "unresolved"
            if int(c_eff) != int(o_eff):
                if int(c_eff) < int(o_eff):
                    return "unresolved" if orig_might_lead_earlier else _confirm("win")
                return "lose"

            # Step 6: `last_selected_seq` / `rr_counter` (`select_cost_winner`).
            c_seq = cand.get("last_selected_seq")
            o_seq = ch_orig.get("last_selected_seq")
            if c_seq is None or o_seq is None:
                return "unresolved"
            if int(c_seq) < int(o_seq):
                return "unresolved" if orig_might_lead_earlier else _confirm("win")
            if int(c_seq) > int(o_seq):
                return "lose"
            return "unresolved"

        outcomes = [
            _eval_hist_cand(sc, cand, dconf, exact_p, rtol)
            for sc, cand, dconf, exact_p, rtol in qual_cands
        ]
        if "win" in outcomes:
            hist_rec_spills += 1
            if is_hurt:
                hist_rec_hurt_spills += 1
                hist_exp_ttft_s += orig_ttft / 1000.0
                hist_exp_uncached_tok += max(0, pt - ct)
        elif "unresolved" in outcomes:
            hist_unresolved_ties += 1
            if is_hurt:
                hist_unresolved_hurt += 1

    if native_routes > 0:
        med_ttft = statistics.median(native_used_ttfts) if native_used_ttfts else 0.0
        med_probe_rej_ms = statistics.median(native_probe_reject_ms) if native_probe_reject_ms else 0.0
        print(
            f"{label:24s} | method=exact_wave2_trace routes={native_routes} eligible={native_eligible_routes} "
            f"used={native_used_routes}/{native_eligible_routes} changed_winner={native_changed_winner_routes} "
            f"used_med_ttft={med_ttft:.1f}ms used_hurt={native_used_hurt} "
            f"causal_unacked_cands={native_causal_unacked_cands} "
            f"rejects={dict(sorted(native_rejects.items()))} "
            f"ram_probe_attempts={native_probe_attempts} "
            f"ram_probe_accepted={native_probe_accepted} "
            f"ram_probe_replay_backup={native_probe_replay_backup} "
            f"ram_probe_replay_fallback={native_probe_replay_fallback} "
            f"ram_probe_failed={native_probe_failed} "
            f"ram_probe_unresolved={native_probe_unresolved} "
            f"ram_probe_reject_med_ms={med_probe_rej_ms:.1f}ms "
            f"ram_probe_rejects={dict(sorted(native_probe_rejects.items()))}"
        )
    if hist_text_routes > 0 or native_routes == 0:
        print(
            f"{label:24s} | method=upper_bound_assuming_causal_acked "
            f"(opportunity_upper_bound_only; assumes_causal_acked_and_slot_ctx_disk0_qle4; yield_ms={WARM_NEST_DEFAULT_YIELD_MS:.0f}) | "
            f"hist_text_routes={hist_text_routes} rec_spills={hist_rec_spills}/{hist_wait_spills} "
            f"rec_hurt={hist_rec_hurt_spills}/{hist_hurt_wait_spills} excl_raw_gt90s={hist_excl_raw_gt90s} "
            f"unresolved_ties={hist_unresolved_ties}(hurt={hist_unresolved_hurt}) | "
            f"hist_exp_ttft={hist_exp_ttft_s:5.1f}s hist_uncached={hist_exp_uncached_tok/1e6:4.2f}M"
        )
    return native_routes


def run_self_test() -> None:
    """Offline synthetic fixture verifying Review W1-Indep M2 (lossy text `request_cost_text_bytes`)
    and M3 (mixed-tier best-tier LWW tie-break detection independent of global `match_set_bucket`)."""
    import io
    from contextlib import redirect_stdout

    # Fixture 1 (W1-Indep M2): 40 KiB preamble, 70 KiB lossy canonical text, 100 KiB body.
    # Production `request_cost_text_bytes` = max(100K, 70K) = 100 KiB -> 40 KiB * 2 < 100 KiB ->
    # SHALLOW (10 ms tie band applies!), NOT deep. With a 5 ms score gap and equal decode/slots,
    # both BASE and Wave 1 must classify as `tie_rr` (not a deterministic warm spill!).
    rt_lossy = {
        "run_id": "t1", "req_seq": 1, "ts_ms": 1000, "worker": "w0",
        "cost_routing_mode": "active", "cost_scoring_version": "pre-wave1-baseline", "cost_choice": "prefix_hit",
        "has_enabled_tools": False, "max_tokens": 256, "est_img_rows": 0,
        "canonical_image_bytes": 0, "canonical_prompt_bytes": 70_000,
        "body_bytes": 100_000, "canonical_prompt_lossy": True,
        "session_hash_present": False, "match_set_bucket": "1",
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 40_960,
             "preamble_end_bytes": 40_960, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
             "decode_contention_ms": 0.0, "decode_slots": 0, "decode_slots_source": "active_decode_reqs",
             "decode_contention_applied": True, "recompute_ms": 1000.0, "score_ms": 1000.0,
             "effective_active_slots": 0, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
             "preamble_end_bytes": 40_960, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
             "decode_contention_ms": 0.0, "decode_slots": 0, "decode_slots_source": "active_decode_reqs",
             "decode_contention_applied": True, "recompute_ms": 1005.0, "score_ms": 1005.0,
             "effective_active_slots": 0, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    cp_ok = {"status": 200, "output_tokens": 100, "prompt_tokens": 25000, "cached_tokens": 0, "ttft_ms": 500.0, "exit": "sse_eof"}
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_wave1_replay([(rt_lossy, cp_ok)], "SELF_M2", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]), [2400.0, 2400.0, 4096.0], False, clean_by_run={}, require_nonempty_cohort=False)
    out_m2 = buf.getvalue()
    assert "text_cohort=0 (vis_excl=0,orig_tie_excl=1,orig_unres_excl=0,nonscore_excl=0,post_base_excl=0,trunc_hist_excl=0,unscorable_excl=0)" in out_m2, out_m2

    # Fixture 2 (W1-Indep M3): Mixed-tier pool where TWO healthy workers share a 64 KiB deep prefix
    # with EXACT score equality while a warning-tier worker has a 96 KiB prefix (so global
    # `match_set_bucket == "1"`, yet best-tier healthy workers have a 2-way LWW tie-break!).
    # Replay MUST mark this row `orig_unres_excl=1` instead of picking the lower-decode healthy worker!
    rt_mixed_lww = {
        "run_id": "t2", "req_seq": 1, "ts_ms": 2000, "worker": "h1",
        "cost_routing_mode": "active", "cost_scoring_version": "pre-wave1-baseline", "cost_choice": "prefix_hit",
        "has_enabled_tools": False, "max_tokens": 256, "est_img_rows": 0,
        "canonical_image_bytes": 0, "canonical_prompt_bytes": 100_000,
        "body_bytes": 100_000, "canonical_prompt_lossy": False,
        "session_hash_present": False, "match_set_bucket": "1",
        "candidates": [
            {"worker_id": "h0", "safety_tier": "healthy_funded", "matched_bytes": 65_536,
             "preamble_end_bytes": 4096, "wait_ms": 100.0, "unreported_wait_ms": 0.0,
             "decode_contention_ms": 0.0, "decode_slots": 0, "decode_slots_source": "active_decode_reqs",
             "decode_contention_applied": True, "recompute_ms": 500.0, "score_ms": 600.0,
             "effective_active_slots": 0, "raw_est_wait_ms": 100.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "h1", "safety_tier": "healthy_funded", "matched_bytes": 65_536,
             "preamble_end_bytes": 4096, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
             "decode_contention_ms": 100.0, "decode_slots": 1, "decode_slots_source": "active_decode_reqs",
             "decode_contention_applied": True, "recompute_ms": 500.0, "score_ms": 600.0,
             "effective_active_slots": 1, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w_warn", "safety_tier": "warning", "matched_bytes": 98_304,
             "preamble_end_bytes": 4096, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
             "decode_contention_ms": 0.0, "decode_slots": 0, "decode_slots_source": "active_decode_reqs",
             "decode_contention_applied": False, "recompute_ms": 50.0, "score_ms": 50.0,
             "effective_active_slots": 0, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        run_wave1_replay([(rt_mixed_lww, cp_ok)], "SELF_M3", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]), [2400.0, 2400.0, 4096.0], False, clean_by_run={}, require_nonempty_cohort=False)
    out_m3 = buf2.getvalue()
    assert "text_cohort=0 (vis_excl=0,orig_tie_excl=0,orig_unres_excl=1,nonscore_excl=0,post_base_excl=0,trunc_hist_excl=0,unscorable_excl=0)" in out_m3, out_m3

    # Fixture 3 (W1-Indep-R2 M2): Normal mode (`require_nonempty_cohort=True`) MUST fail on empty cohort:
    try:
        with redirect_stdout(io.StringIO()):
            run_wave1_replay([], "SELF_EMPTY", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]), [2400.0, 2400.0, 4096.0], False, clean_by_run={})
    except RuntimeError as exc:
        assert "retained 0 reconstructible text routes" in str(exc), str(exc)
    else:
        raise AssertionError("empty cohort must raise RuntimeError when require_nonempty_cohort=True")

    # Fixture 4 (W1-Indep-R3 M1 + R4 M1 + R5 M1): Active dispatch & scoring-version provenance
    # (100% in-memory so `--self-test` runs cleanly in read-only sandboxes without touching disk).
    def _mk_route(
        seq: int, worker: str, cost_choice: str | None, mode: str | None,
        sver: str | None = "pre-wave1-baseline", run_id: str = "t4",
        w0_score: float = 500.0, w0_dec: float = 0.0, w0_ds: int = 0, w1_score: float = 700.0,
    ) -> dict:
        row = {
            "event": "route", "run_id": run_id, "req_seq": seq, "ts_ms": 3000 + seq, "worker": worker,
            "has_enabled_tools": False, "max_tokens": 256,
            "est_img_rows": 0, "canonical_image_bytes": 0, "canonical_prompt_bytes": 10_000,
            "body_bytes": 10_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "match_set_bucket": "0",
            "candidates": [
                {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 0,
                 "preamble_end_bytes": 0, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
                 "decode_contention_ms": w0_dec, "decode_slots": w0_ds, "decode_slots_source": "active_decode_reqs",
                 "decode_contention_applied": True, "recompute_ms": w0_score - w0_dec, "score_ms": w0_score,
                 "effective_active_slots": w0_ds, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
                {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                 "preamble_end_bytes": 0, "wait_ms": 0.0, "unreported_wait_ms": 0.0,
                 "decode_contention_ms": 0.0, "decode_slots": 0, "decode_slots_source": "active_decode_reqs",
                 "decode_contention_applied": True, "recompute_ms": w1_score, "score_ms": w1_score,
                 "effective_active_slots": 0, "raw_est_wait_ms": 0.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            ],
        }
        if mode is not None:
            row["cost_routing_mode"] = mode
        if sver is not None:
            row["cost_scoring_version"] = sver
        if cost_choice is not None:
            row["cost_choice"] = cost_choice
        return row

    rt_agree = _mk_route(1, "w0", "cold", "active", "pre-wave1-baseline")
    rt_mismatch = _mk_route(2, "w1", "cold", "active", "pre-wave1-baseline")
    rt_legacy = _mk_route(3, "w1", "legacy_fallback", "active", "pre-wave1-baseline")
    rt_shadow_agree = _mk_route(4, "w0", "cold", "shadow", "pre-wave1-baseline")
    rt_missing_mode = _mk_route(5, "w0", "cold", None, None, run_id="hist-unverified")
    rt_missing_choice = _mk_route(6, "w0", None, "active", "pre-wave1-baseline")
    rt_missing_sver = _mk_route(7, "w0", "cold", "active", None, run_id="unattested-sver")
    # Valid Wave 1 active dispatch where Wave 1 curve gives w0=499.36 ms (< 700 ms -> w0 wins)
    # while BASE curve would have penalized w0 above 700 ms (flipping the winner between curves!):
    rt_wave1_flipped = _mk_route(
        8, "w0", "cold", "active", "wave1-20261212", run_id="w1-roll",
        w0_score=499.36, w0_dec=399.36, w0_ds=1, w1_score=700.0,
    )

    buf4_ok = io.StringIO()
    with redirect_stdout(buf4_ok):
        run_wave1_replay(
            [(rt_agree, cp_ok), (rt_legacy, cp_ok), (rt_shadow_agree, cp_ok), (rt_wave1_flipped, cp_ok)],
            "SELF_PROV_EXCL", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]),
            [2400.0, 2400.0, 4096.0], False, clean_by_run={},
        )
    out4_ok = buf4_ok.getvalue()
    assert "text_cohort=1 (vis_excl=0,orig_tie_excl=0,orig_unres_excl=0,nonscore_excl=2,post_base_excl=1,trunc_hist_excl=0,unscorable_excl=0)" in out4_ok, out4_ok

    for bad_name, bad_row, needle in [
        ("SELF_NO_MODE", rt_missing_mode, "missing/unknown routing_mode provenance"),
        ("SELF_NO_CHOICE", rt_missing_choice, "missing/unknown cost_choice provenance"),
        ("SELF_NO_SVER", rt_missing_sver, "missing/unknown cost_scoring_version provenance"),
        ("SELF_MISMATCH", rt_mismatch, "clear_mismatches=1/2"),
    ]:
        try:
            with redirect_stdout(io.StringIO()):
                run_wave1_replay(
                    [(rt_agree, cp_ok), (bad_row, cp_ok)],
                    bad_name, False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]),
                    [2400.0, 2400.0, 4096.0], False, clean_by_run={},
                )
        except RuntimeError as exc:
            assert needle in str(exc), f"{bad_name}: {exc}"
        else:
            raise AssertionError(f"{bad_name} must raise RuntimeError")

    # Verified historical pre-Wave-1 active run passes cleanly when matching (from req_seq=1):
    rt_hist_seq1 = _mk_route(1, "w0", "cold", None, None, run_id="hist-unverified")
    buf4_hist = io.StringIO()
    with redirect_stdout(buf4_hist):
        run_wave1_replay(
            [(rt_hist_seq1, cp_ok)],
            "SELF_HIST_OK", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]),
            [2400.0, 2400.0, 4096.0], False, clean_by_run={},
            verified_baseline_active_runs={"hist-unverified"},
        )
    assert "text_cohort=1 " in buf4_hist.getvalue(), buf4_hist.getvalue()

    # Fixture 5 (W1-Indep-R6 M1): Truncated completion history (`min_req_seq > 1`) MUST be excluded
    # from both BASE and Wave 1 passes so cold priors cannot fabricate Wave 1 flips:
    rt_trunc = _mk_route(50, "w0", "cold", "active", "pre-wave1-baseline", run_id="trunc-run")
    buf5 = io.StringIO()
    with redirect_stdout(buf5):
        run_wave1_replay(
            [(rt_agree, cp_ok), (rt_trunc, cp_ok)],
            "SELF_TRUNC", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]),
            [2400.0, 2400.0, 4096.0], False, clean_by_run={},
        )
    assert "text_cohort=1 (vis_excl=0,orig_tie_excl=0,orig_unres_excl=0,nonscore_excl=0,post_base_excl=0,trunc_hist_excl=1,unscorable_excl=0)" in buf5.getvalue(), buf5.getvalue()

    # Fixture 6 (Wave 2 DESIGN §4.4 / Review R2 M6): Uninvertible non-warning decode_slots MUST be
    # excluded via `unscorable_rows` + `continue` (NEVER retained with legacy `decode_contention_ms`),
    # and `wave2-20261212` is recognized as post-baseline alongside `wave1-20261212`:
    rt_unscorable = _mk_route(1, "w0", "cold", "active", "pre-wave1-baseline", run_id="t6")
    rt_unscorable["candidates"][0]["decode_contention_applied"] = False
    rt_wave2_post = _mk_route(1, "w0", "cold", "active", "wave2-20261212", run_id="t6-w2")
    buf6 = io.StringIO()
    with redirect_stdout(buf6):
        run_wave1_replay(
            [(rt_unscorable, cp_ok), (rt_wave2_post, cp_ok)],
            "SELF_UNSCORABLE", True, ([256.0, 450.0, 600.0], [256.0, 450.0, 600.0]),
            [512.0, 1200.0, 1500.0], True, clean_by_run={}, require_nonempty_cohort=False,
        )
    out6 = buf6.getvalue()
    assert "text_cohort=0 (vis_excl=0,orig_tie_excl=0,orig_unres_excl=0,nonscore_excl=0,post_base_excl=1,trunc_hist_excl=0,unscorable_excl=1)" in out6, out6
    assert "unscorable_rows=1" in out6, out6

    # Fixture 7 (Wave 2 DESIGN §4.4 / Indep M5): Historical pre-Wave-2 logs emit explicit
    # `method=upper_bound_assuming_causal_acked` and exclude `raw_est_wait_ms > 90000`, while native
    # Wave 2 logs carrying `warm_nest_eligible` emit `method=exact_wave2_trace`:
    rt_hist_spill = {
        "run_id": "w2-hist", "req_seq": 1, "ts_ms": 5000, "worker": "w1",
        "cost_routing_mode": "active", "cost_scoring_version": "wave1-20261212", "cost_choice": "cold",
        "max_tokens": 512, "has_enabled_tools": True,
        "est_img_rows": 0, "canonical_image_bytes": 0,
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "preamble_end_bytes": 16_384,
             "wait_ms": 12_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 12_000.0,
             "score_ms": 12_500.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
             "preamble_end_bytes": 16_384,
             "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
             "score_ms": 5_000.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    rt_hist_gt90 = {
        "run_id": "w2-hist", "req_seq": 2, "ts_ms": 6000, "worker": "w1",
        "cost_routing_mode": "active", "cost_scoring_version": "wave1-20261212", "cost_choice": "cold",
        "max_tokens": 512, "has_enabled_tools": True,
        "est_img_rows": 0, "canonical_image_bytes": 0,
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "preamble_end_bytes": 16_384,
             "wait_ms": 89_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 92_000.0,
             "score_ms": 89_500.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
             "preamble_end_bytes": 16_384,
             "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
             "score_ms": 5_000.0, "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    cp_hurt = {"status": 200, "output_tokens": 100, "prompt_tokens": 30_000, "cached_tokens": 0, "ttft_ms": 5_500.0, "exit": "sse_eof"}
    rt_native_w2 = {
        "run_id": "w2-nat", "req_seq": 1, "ts_ms": 7000, "worker": "w0",
        "cost_routing_mode": "active", "cost_scoring_version": "wave2-20261212", "cost_choice": "prefix_hit",
        "est_img_rows": 0, "canonical_image_bytes": 0,
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "score_ms": 1_500.0, "warm_nest_eligible": True, "warm_nest_used": True,
             "warm_nest_discount_ms": 10_000.0, "warm_nest_reject_reason": None, "warm_nest_causal_unacked": 0,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
             "score_ms": 5_000.0, "warm_nest_eligible": False, "warm_nest_used": False,
             "warm_nest_discount_ms": 0.0, "warm_nest_reject_reason": "causal_unacked", "warm_nest_causal_unacked": 1,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    # Fixture 8 (Review Surface B R1 Medium #3): zero-wait native Wave 2 route (`warm_nest_eligible=True`,
    # `warm_nest_used=False`, `warm_nest_discount_ms=0.0`) counts toward `eligible`, NEVER `used` or `changed_winner`!
    rt_native_zero_wait = {
        "run_id": "w2-nat", "req_seq": 2, "ts_ms": 7001, "worker": "w0",
        "cost_routing_mode": "active", "cost_scoring_version": "wave2-20261212", "cost_choice": "prefix_hit",
        "est_img_rows": 0, "canonical_image_bytes": 0,
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "score_ms": 200.0, "warm_nest_eligible": True, "warm_nest_used": False,
             "warm_nest_discount_ms": 0.0, "warm_nest_reject_reason": None, "warm_nest_causal_unacked": 0,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
             "score_ms": 5_000.0, "warm_nest_eligible": False, "warm_nest_used": False,
             "warm_nest_discount_ms": 0.0, "warm_nest_reject_reason": "no_deep_warm_match", "warm_nest_causal_unacked": 0,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    buf7 = io.StringIO()
    with redirect_stdout(buf7):
        run_wave2_warm_nest_replay(
            [(rt_hist_spill, cp_hurt), (rt_hist_gt90, cp_hurt), (rt_native_w2, cp_ok), (rt_native_zero_wait, cp_ok)],
            "SELF_W2",
        )
    out7 = buf7.getvalue()
    assert "method=exact_wave2_trace routes=2 eligible=2 used=1/2 changed_winner=1" in out7, out7
    assert "causal_unacked_cands=1" in out7, out7
    assert "method=upper_bound_assuming_causal_acked" in out7, out7
    assert "rec_spills=1/1 rec_hurt=1/1 excl_raw_gt90s=1" in out7, out7
    # Fixture 9 (Review Surface B R2 Medium #3/#4):
    # - Equal post-removal score tie-break (`decode_slots`: w1=0 < w0=2) counts as `changed_winner=1`
    #   even without `warm_nest_changed_winner` field; explicit router flag takes precedence.
    # - Pure Wave 2 log directory invoked end-to-end via CLI (`main()`) succeeds without throwing
    #   on empty historical Wave 1 cohort and prints `method=exact_wave2_trace`!
    rt_tie_changed = {
        "run_id": "w2-tie", "req_seq": 1, "ts_ms": 8000, "worker": "w0",
        "cost_routing_mode": "active", "cost_scoring_version": "wave2-20261212", "cost_choice": "prefix_hit",
        "est_img_rows": 0, "canonical_image_bytes": 0,
        "candidates": [
            {"worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "score_ms": 1_000.0, "decode_slots": 2, "effective_active_slots": 2,
             "warm_nest_eligible": True, "warm_nest_used": True, "warm_nest_discount_ms": 500.0,
             "warm_nest_reject_reason": None, "warm_nest_causal_unacked": 0,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
            {"worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 131_072,
             "score_ms": 1_500.0, "decode_slots": 0, "effective_active_slots": 0,
             "warm_nest_eligible": False, "warm_nest_used": False, "warm_nest_discount_ms": 0.0,
             "warm_nest_reject_reason": "causal_unacked", "warm_nest_causal_unacked": 1,
             "new_rows": 0, "vision_queue_wait_ms": 0.0},
        ],
    }
    buf9 = io.StringIO()
    with redirect_stdout(buf9):
        run_wave2_warm_nest_replay([(rt_tie_changed, cp_ok)], "SELF_W2_TIE")
    out9 = buf9.getvalue()
    assert "routes=1 eligible=1 used=1/1 changed_winner=1" in out9, out9

    import os, sys, tempfile, shutil
    tmp_cli = tempfile.mkdtemp(prefix="replay-w2-cli-")
    try:
        rt_cli = dict(rt_native_w2, event="route", warm_nest_changed_winner=True)
        cp_cli = dict(cp_ok, event="done", run_id=rt_cli["run_id"], req_seq=rt_cli["req_seq"], ts_ms=7050)
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_cli = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1"]
            with redirect_stdout(buf_cli):
                main()
        finally:
            sys.argv = old_argv
        out_cli = buf_cli.getvalue()
        assert "method=exact_wave2_trace routes=1 eligible=1 used=1/1 changed_winner=1" in out_cli, out_cli

        # Fixture 10 (Review Surface B R3 Medium #2): single-ring pure Wave 2 log via CLI
        # must NOT fail with `loaded 0 paired routes`; reports `routes=1 eligible=1 used=1/1 changed_winner=0`.
        rt_single = dict(rt_cli, req_seq=2, warm_nest_changed_winner=False, candidates=[rt_cli["candidates"][0]])
        cp_single = dict(cp_cli, req_seq=2, ts_ms=7150)

        # Fixture 11 (Review Opt-A R11 M2 & R12 M2): top-level `warm_nest_used=False` overrides
        # candidate counterfactual `warm_nest_used=True` when Option A discount was revoked before
        # dispatch (single-ring & multi-ring) OR when an initial probe failed before the first byte
        # (`sent_any=False`, e.g. pre-write TotalTimeout -> 504).
        rt_revoked_single = dict(
            rt_cli,
            req_seq=3,
            warm_nest_used=False,
            warm_nest_changed_winner=False,
            candidates=[rt_cli["candidates"][0]],
        )
        rt_revoked_multi = dict(
            rt_cli,
            req_seq=4,
            warm_nest_used=False,
            warm_nest_changed_winner=False,
        )
        rt_zero_byte_timeout = dict(
            rt_cli,
            req_seq=5,
            warm_nest_used=False,
            warm_nest_changed_winner=False,
            warm_nest_probe_sent=False,
        )
        cp_zero_byte_timeout = dict(
            cp_ok,
            req_seq=5,
            status=504,
            exit="upstream_timeout",
            ttft_ms=None,
            prompt_tokens=None,
            cached_tokens=None,
        )
        buf11 = io.StringIO()
        with redirect_stdout(buf11):
            run_wave2_warm_nest_replay(
                [
                    (rt_revoked_single, cp_ok),
                    (rt_revoked_multi, cp_ok),
                    (rt_zero_byte_timeout, cp_zero_byte_timeout),
                ],
                "SELF_W2_OPT_A_REVOKED",
            )
        out11 = buf11.getvalue()
        assert "routes=3 eligible=3 used=0/3 changed_winner=0" in out11, out11

        # Fixture 11b (Review Opt-A R18 M2 & R19 M2): run end-to-end through the CLI (`main()` ->
        # `load_events()` -> `run_wave1_replay()` -> `run_wave2_warm_nest_replay()`) so empty-candidate
        # probe rows (aborted failover AND `cost_choice="legacy_fallback"` replay to backup or fallback
        # to original worker) are NEVER dropped by `load_events` or `legacy_fallback` filtering, while
        # non-probe `legacy_fallback` rows remain excluded!
        rt_probe_ok = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=6,
            ts_ms=8900,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        rt_probe_replay_cold = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 7,
            "ts_ms": 9000,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "cold",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 18.0,
            "candidates": [
                {
                    "worker_id": "w1",
                    "safety_tier": "healthy_funded",
                    "matched_bytes": 0,
                    "score_ms": 1_200.0,
                    "decode_slots": 0,
                    "effective_active_slots": 0,
                    "warm_nest_eligible": False,
                    "warm_nest_used": False,
                    "warm_nest_discount_ms": 0.0,
                    "warm_nest_reject_reason": "no_prefix",
                }
            ],
        }
        rt_probe_replay_legacy_backup = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 8,
            "ts_ms": 9050,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 16.0,
            "candidates": [],
        }
        rt_probe_replay_legacy_orig = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 9,
            "ts_ms": 9080,
            "worker": "w0",
            "reason": "warm_nest_probe_fallback",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        rt_probe_abort = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 10,
            "ts_ms": 9100,
            "worker": "none",
            "reason": "warm_nest_probe_failover_failed",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "cold",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 22.0,
            "candidates": [],
        }
        rt_nonprobe_legacy = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 11,
            "ts_ms": 9200,
            "worker": "w1",
            "reason": "cold",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": False,
            "candidates": [],
        }
        rt_probe_incomplete_sse = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=12,
            ts_ms=9250,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        rt_probe_replay_disconnected_sse = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 13,
            "ts_ms": 9300,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 24.0,
            "candidates": [],
        }
        rt_probe_statusless_direct = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=14,
            ts_ms=9350,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        rt_probe_statusless_replay = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 15,
            "ts_ms": 9400,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        cp_statusless_absent = {
            k: v for k, v in dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=14, ts_ms=9370, exit="buffered").items()
            if k != "status"
        }
        rt_probe_exit_absent = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=16,
            ts_ms=9450,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        cp_exit_absent = {
            k: v for k, v in dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=16, ts_ms=9470, status=200).items()
            if k != "exit"
        }
        rt_probe_exit_null_replay = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 17,
            "ts_ms": 9500,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        rt_probe_exit_empty_fallback = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 18,
            "ts_ms": 9550,
            "worker": "w0",
            "reason": "warm_nest_probe_fallback",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        rt_probe_buffered_incomplete = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 19,
            "ts_ms": 9600,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        rt_probe_http_204 = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=20,
            ts_ms=9650,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        rt_probe_http_302_replay = {
            "event": "route",
            "run_id": "w2-r19m2",
            "req_seq": 21,
            "ts_ms": 9700,
            "worker": "w1",
            "reason": "warm_nest_probe_replay",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "cost_choice": "legacy_fallback",
            "est_img_rows": 0,
            "canonical_image_bytes": 0,
            "warm_nest_used": False,
            "warm_nest_changed_winner": False,
            "warm_nest_probe_sent": True,
            "warm_nest_probe_failover_from": "w0",
            "warm_nest_probe_reject_reason": "on_disk",
            "warm_nest_probe_reject_ms": 20.0,
            "candidates": [],
        }
        # R25 M2: unpaired probe route past the 600s in-flight cutoff -> retained as unresolved!
        rt_probe_unpaired_past_cutoff = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=22,
            ts_ms=9750,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        # R25 M2: legacy unpaired probe route (no `req_deadline_ts_ms`) within the 600s fallback
        # cutoff (`995_000 > 1_000_000 - 600_000`) -> excluded as still potentially in flight!
        rt_probe_unpaired_inflight = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=23,
            ts_ms=995_000,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        # R26 M2: unpaired probe route OLDER than 10 minutes (`1_000_000 - 100_000 = 900_000 ms > 600_000`)
        # carrying an explicit 4-hour `req_deadline_ts_ms=14_500_000` -> STILL LIVE (excluded as
        # in-flight, NOT miscounted as unresolved)!
        rt_probe_live_gt10m = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=24,
            ts_ms=100_000,
            req_deadline_ts_ms=14_500_000,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        # R26 M2: unpaired probe route YOUNGER than 10 minutes (`500_000`), yet PAST its recorded
        # `req_deadline_ts_ms=900_000` at `now_ts_ms=1_000_000` -> EXPIRED / UNRESOLVED!
        rt_probe_expired_short_dl = dict(
            rt_cli,
            event="route",
            run_id="w2-r19m2",
            req_seq=25,
            ts_ms=500_000,
            req_deadline_ts_ms=900_000,
            worker="w0",
            warm_nest_used=True,
            warm_nest_changed_winner=True,
            warm_nest_probe_sent=True,
            warm_nest_probe_failover_from=None,
            warm_nest_probe_reject_reason=None,
            warm_nest_probe_reject_ms=None,
        )
        # R26 M1: `probe_attempt` written at first byte with NO `route` and NO `done` (interrupted
        # before upstream response head), past its recorded `req_deadline_ts_ms=900_000` -> retained
        # in `ram_probe_attempts` and `ram_probe_unresolved`!
        pa_interrupted_expired = {
            "event": "probe_attempt",
            "run_id": "w2-r19m2",
            "req_seq": 26,
            "ts_ms": 100_000,
            "req_deadline_ts_ms": 900_000,
            "endpoint": "/v1/chat/completions",
            "worker": "w0",
            "reason": "prefix_cost",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "warm_nest_probe_sent": True,
        }
        # R26 M1+M2: `probe_attempt` >10 min old still before `req_deadline_ts_ms=14_500_000` ->
        # excluded as still live in flight!
        pa_interrupted_still_live = {
            "event": "probe_attempt",
            "run_id": "w2-r19m2",
            "req_seq": 27,
            "ts_ms": 100_000,
            "req_deadline_ts_ms": 14_500_000,
            "endpoint": "/v1/chat/completions",
            "worker": "w0",
            "reason": "prefix_cost",
            "cost_routing_mode": "active",
            "cost_scoring_version": "wave2-20261212",
            "warm_nest_probe_sent": True,
        }
        # R26 M1: Correlated `probe_attempt` records sharing the exact `(run_id, req_seq)` of
        # completed probes (`req_seq=6` accepted, `req_seq=7` replayed) -> superseded by `route`
        # with ZERO double counting!
        pa_corr_6 = dict(pa_interrupted_expired, req_seq=6, ts_ms=8895, req_deadline_ts_ms=14_408_895)
        pa_corr_7 = dict(pa_interrupted_expired, req_seq=7, ts_ms=8995, req_deadline_ts_ms=14_408_995)
        # R27 M1: `probe_attempt` + clean HTTP 200 `done` with MISSING `route` (route dropped in
        # degraded capture) for BOTH a backup-worker retry (`worker="w1"`) AND an original-worker
        # retry (`worker="w0"`) -> MUST stay in denominator as `ram_probe_unresolved`, NEVER
        # miscounted as `ram_probe_accepted`!
        pa_dropped_route_backup = dict(pa_interrupted_expired, req_seq=28, ts_ms=9800, req_deadline_ts_ms=14_409_800)
        cp_dropped_route_backup = dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=28, ts_ms=9820, worker="w1", status=200, exit="buffered")
        pa_dropped_route_orig = dict(pa_interrupted_expired, req_seq=29, ts_ms=9850, req_deadline_ts_ms=14_409_850)
        cp_dropped_route_orig = dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=29, ts_ms=9870, worker="w0", status=200, exit="sse_eof")
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(pa_corr_6) + "\n")
            f.write(json.dumps(pa_corr_7) + "\n")
            for rt_item, cp_item in [
                (rt_probe_ok, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=6, ts_ms=8950, exit="sse_eof")),
                (rt_probe_replay_cold, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=7, ts_ms=9020, exit="sse_eof")),
                (rt_probe_replay_legacy_backup, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=8, ts_ms=9070, exit="buffered")),
                (rt_probe_replay_legacy_orig, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=9, ts_ms=9095, exit="buffered")),
                (rt_probe_abort, dict(cp_zero_byte_timeout, event="done", run_id="w2-r19m2", req_seq=10, ts_ms=9120, status=503)),
                (rt_nonprobe_legacy, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=11, ts_ms=9220, exit="buffered")),
                (rt_probe_incomplete_sse, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=12, ts_ms=9280, status=200, exit="sse_eof_incomplete")),
                (rt_probe_replay_disconnected_sse, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=13, ts_ms=9320, status=200, exit="sse_disconnected")),
                (rt_probe_statusless_direct, cp_statusless_absent),
                (rt_probe_statusless_replay, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=15, ts_ms=9420, status=None, exit="buffered")),
                (rt_probe_exit_absent, cp_exit_absent),
                (rt_probe_exit_null_replay, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=17, ts_ms=9520, status=200, exit=None)),
                (rt_probe_exit_empty_fallback, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=18, ts_ms=9570, status=200, exit="")),
                (rt_probe_buffered_incomplete, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=19, ts_ms=9620, status=200, exit="buffered_incomplete")),
                (rt_probe_http_204, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=20, ts_ms=9670, status=204, exit="buffered")),
                (rt_probe_http_302_replay, dict(cp_ok, event="done", run_id="w2-r19m2", req_seq=21, ts_ms=9720, status=302, exit="buffered")),
            ]:
                f.write(json.dumps(rt_item) + "\n")
                f.write(json.dumps(cp_item) + "\n")
            f.write(json.dumps(rt_probe_unpaired_past_cutoff) + "\n")
            f.write(json.dumps(rt_probe_unpaired_inflight) + "\n")
            f.write(json.dumps(rt_probe_live_gt10m) + "\n")
            f.write(json.dumps(rt_probe_expired_short_dl) + "\n")
            f.write(json.dumps(pa_interrupted_expired) + "\n")
            f.write(json.dumps(pa_interrupted_still_live) + "\n")
            f.write(json.dumps(pa_dropped_route_backup) + "\n")
            f.write(json.dumps(cp_dropped_route_backup) + "\n")
            f.write(json.dumps(pa_dropped_route_orig) + "\n")
            f.write(json.dumps(cp_dropped_route_orig) + "\n")
        buf11b = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = [
                "diag_replay_audit.py",
                "--diag-dir", tmp_cli,
                "--since-ts-ms", "1",
                "--probe-inflight-cutoff-ms", "600000",
                "--now-ts-ms", "1000000",
            ]
            with redirect_stdout(buf11b):
                main()
        finally:
            sys.argv = old_argv
        out11b = buf11b.getvalue()
        assert "INFLIGHT_UNPAIRED_PROBES_EXCLUDED=3" in out11b, out11b
        assert "routes=20 eligible=20 used=7/20 changed_winner=7" in out11b, out11b
        assert (
            "ram_probe_attempts=20 ram_probe_accepted=1 ram_probe_replay_backup=2 "
            "ram_probe_replay_fallback=1 ram_probe_failed=11 ram_probe_unresolved=5 "
            "ram_probe_reject_med_ms=20.0ms ram_probe_rejects={'on_disk': 10}"
        ) in out11b, out11b

        # Dedicated R27 M1 check: ONLY `probe_attempt` + clean `done` (no `route`) for both backup
        # and original-worker retries -> MUST yield `ram_probe_accepted=0` and `ram_probe_unresolved=2`!
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(pa_dropped_route_backup) + "\n")
            f.write(json.dumps(cp_dropped_route_backup) + "\n")
            f.write(json.dumps(pa_dropped_route_orig) + "\n")
            f.write(json.dumps(cp_dropped_route_orig) + "\n")
        buf11b_r27 = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = [
                "diag_replay_audit.py",
                "--diag-dir", tmp_cli,
                "--since-ts-ms", "1",
                "--now-ts-ms", "1000000",
            ]
            with redirect_stdout(buf11b_r27):
                main()
        finally:
            sys.argv = old_argv
        out11b_r27 = buf11b_r27.getvalue()
        assert (
            "ram_probe_attempts=2 ram_probe_accepted=0 ram_probe_replay_backup=0 "
            "ram_probe_replay_fallback=0 ram_probe_failed=0 ram_probe_unresolved=2"
        ) in out11b_r27, out11b_r27
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_single) + "\n")
            f.write(json.dumps(cp_single) + "\n")
        buf_single = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1"]
            with redirect_stdout(buf_single):
                main()
        finally:
            sys.argv = old_argv
        out_single = buf_single.getvalue()
        assert "method=exact_wave2_trace routes=1 eligible=1 used=1/1 changed_winner=0" in out_single, out_single

        # Fixture 11 (Review Surface B R4 Medium #1): mixed retention-truncated historical run (`req_seq=3`,
        # pre-Wave-1) + valid native Wave 2 route MUST still emit the valid native Wave 2 summary rather
        # than aborting early inside historical Wave 1 cohort validation!
        rt_hist_trunc = _mk_route(3, "w0", "cold", "active", "pre-wave1-baseline", run_id="hist-trunc-r4")
        rt_hist_trunc["event"] = "route"
        rt_hist_trunc["ts_ms"] = 6000
        cp_hist_trunc = dict(cp_ok, event="done", run_id="hist-trunc-r4", req_seq=3, ts_ms=6050)
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_hist_trunc) + "\n")
            f.write(json.dumps(cp_hist_trunc) + "\n")
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_mixed = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1"]
            with redirect_stdout(buf_mixed):
                main()
        finally:
            sys.argv = old_argv
        out_mixed = buf_mixed.getvalue()
        assert "method=exact_wave2_trace routes=1 eligible=1 used=1/1 changed_winner=1" in out_mixed, out_mixed
        assert "HISTORICAL_WAVE1_REPLAY_SKIPPED" in out_mixed, out_mixed

        # Fixture 12 (Review Surface B R5 Medium #1): truncated historical active run + Wave 2
        # shadow/vision/missing-field route (so 0 native Wave 2 routes are retained!) MUST FAIL
        # non-zero with `RuntimeError` instead of silently succeeding with empty results!
        for bad_name, bad_rt in [
            ("shadow", dict(rt_cli, cost_routing_mode="shadow")),
            ("vision", dict(rt_cli, est_img_rows=64)),
            ("missing_field", dict(rt_cli, candidates=[{k: v for k, v in rt_cli["candidates"][0].items() if k != "warm_nest_eligible"}])),
        ]:
            with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
                f.write(json.dumps(rt_hist_trunc) + "\n")
                f.write(json.dumps(cp_hist_trunc) + "\n")
                f.write(json.dumps(bad_rt) + "\n")
                f.write(json.dumps(cp_cli) + "\n")
            buf_bad = io.StringIO()
            old_argv = sys.argv
            failed_as_expected = False
            try:
                sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1"]
                with redirect_stdout(buf_bad):
                    main()
            except RuntimeError as exc:
                failed_as_expected = "retained 0 reconstructible text routes" in str(exc)
            finally:
                sys.argv = old_argv
            assert failed_as_expected, f"mixed truncated hist + {bad_name} Wave 2 MUST fail non-zero, got stdout={buf_bad.getvalue()!r}"

        # Fixture 13 (Review Surface B R6 Medium #2):
        #   (a) Historical baseline verification failure (wrong baseline winner) in a mixed dir
        #       with valid native Wave 2 routes MUST FAIL non-zero (never swallowed as skipped!).
        #   (b) Pure Wave 2 log with ONLY shadow/vision routes (`has_hist_baseline=False`, `native_w2_count=0`)
        #       MUST FAIL non-zero instead of succeeding silently with 0 evaluated routes!
        rt_hist_bad_winner = _mk_route(1, "w1", "prefix_hit", "active", "pre-wave1-baseline", run_id="run-bad-hist")
        rt_hist_bad_winner["event"] = "route"
        rt_hist_bad_winner["ts_ms"] = 150
        rt_hist_bad_winner["candidates"][0]["score_ms"] = 10.0
        rt_hist_bad_winner["candidates"][1]["score_ms"] = 5000.0
        cp_hist_bad_winner = dict(cp_ok, event="done", run_id="run-bad-hist", req_seq=1, ts_ms=155, worker="w1")
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_hist_bad_winner) + "\n")
            f.write(json.dumps(cp_hist_bad_winner) + "\n")
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_ver = io.StringIO()
        old_argv = sys.argv
        ver_failed = False
        try:
            sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1", "--verified-baseline-active-run-id", "run-bad-hist"]
            with redirect_stdout(buf_ver):
                main()
        except RuntimeError as exc:
            ver_failed = not isinstance(exc, EmptyHistoricalCohortError)
        finally:
            sys.argv = old_argv
        assert ver_failed, f"historical baseline mismatch MUST NOT be swallowed when Wave 2 is present: {buf_ver.getvalue()!r}"

        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(dict(rt_cli, cost_routing_mode="shadow")) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_empty_w2 = io.StringIO()
        old_argv = sys.argv
        empty_w2_failed = False
        try:
            sys.argv = ["diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1"]
            with redirect_stdout(buf_empty_w2):
                main()
        except RuntimeError as exc:
            empty_w2_failed = "0 native Wave 2 routes" in str(exc)
        finally:
            sys.argv = old_argv
        assert empty_w2_failed, f"pure Wave 2 shadow-only dir MUST fail non-zero, got stdout={buf_empty_w2.getvalue()!r}"

        # Fixture 14 (Review Surface B R7 Medium #2):
        # Mixed dir with 1 historical route whose `decode_slots` CANNOT be inverted yet whose
        # recorded scores clearly favor `w0` (10 ms vs 5000 ms) while recording wrong winner `w1`,
        # alongside 1 valid native Wave 2 route -> MUST raise plain `RuntimeError` (NOT swallowed
        # as `EmptyHistoricalCohortError`!).
        rt_uninv_bad = _mk_route(1, "w1", "prefix_hit", "active", "pre-wave1-baseline", run_id="run-bad-uninv")
        rt_uninv_bad["event"] = "route"
        rt_uninv_bad["ts_ms"] = 160
        rt_uninv_bad["candidates"][0]["score_ms"] = 10.0
        rt_uninv_bad["candidates"][1]["score_ms"] = 5000.0
        rt_uninv_bad["candidates"][0].pop("decode_slots", None)
        rt_uninv_bad["candidates"][0]["decode_contention_applied"] = True
        rt_uninv_bad["candidates"][0]["decode_contention_ms"] = 99_999.0
        cp_uninv_bad = dict(cp_ok, event="done", run_id="run-bad-uninv", req_seq=1, ts_ms=165, worker="w1")
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_uninv_bad) + "\n")
            f.write(json.dumps(cp_uninv_bad) + "\n")
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_uninv = io.StringIO()
        old_argv = sys.argv
        uninv_failed = False
        try:
            sys.argv = [
                "diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1",
                "--verified-baseline-active-run-id", "run-bad-uninv",
            ]
            with redirect_stdout(buf_uninv):
                main()
        except RuntimeError as exc:
            uninv_failed = (not isinstance(exc, EmptyHistoricalCohortError)) and ("clear_mismatches=1/1" in str(exc))
        finally:
            sys.argv = old_argv
        assert uninv_failed, f"uninvertible clear-score baseline mismatch MUST fail non-zero: {buf_uninv.getvalue()!r}"

        # Fixture 15 (Review Surface B R8 Medium #2):
        # Mixed dir with a retention-truncated historical run (`req_seq=3`, `run_min_seq=3`)
        # whose recorded scores clearly favor `w0` (10 ms vs 5000 ms) while recording wrong
        # winner `w1`, alongside 1 valid native Wave 2 route -> MUST fail non-zero with
        # `clear_mismatches=1/1` (NOT swallowed as `EmptyHistoricalCohortError`!).
        rt_trunc_bad = _mk_route(3, "w1", "prefix_hit", "active", "pre-wave1-baseline", run_id="run-trunc-bad")
        rt_trunc_bad["event"] = "route"
        rt_trunc_bad["ts_ms"] = 170
        rt_trunc_bad["candidates"][0]["score_ms"] = 10.0
        rt_trunc_bad["candidates"][1]["score_ms"] = 5000.0
        cp_trunc_bad = dict(cp_ok, event="done", run_id="run-trunc-bad", req_seq=3, ts_ms=175, worker="w1")
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_trunc_bad) + "\n")
            f.write(json.dumps(cp_trunc_bad) + "\n")
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_trunc_bad = io.StringIO()
        old_argv = sys.argv
        trunc_bad_failed = False
        try:
            sys.argv = [
                "diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1",
                "--verified-baseline-active-run-id", "run-trunc-bad",
            ]
            with redirect_stdout(buf_trunc_bad):
                main()
        except RuntimeError as exc:
            trunc_bad_failed = (not isinstance(exc, EmptyHistoricalCohortError)) and ("clear_mismatches=1/1" in str(exc))
        finally:
            sys.argv = old_argv
        assert trunc_bad_failed, f"truncated historical clear-score baseline mismatch MUST fail non-zero: {buf_trunc_bad.getvalue()!r}"

        # Fixture 16 (Review Surface B R9 Medium #2):
        # Mixed dir with a truncated historical Warning-tier row missing `canonical_prompt_bytes`
        # whose score gap is only `5 ms <= 10 ms` (`100.0` vs `105.0`, exact comparator!) yet
        # recorded wrong winner `w1`, alongside 1 valid native Wave 2 route -> MUST fail non-zero!
        rt_warn_5ms = _mk_route(4, "w1", "prefix_hit", "active", "pre-wave1-baseline", run_id="run-warn-5ms")
        rt_warn_5ms["event"] = "route"
        rt_warn_5ms["ts_ms"] = 180
        rt_warn_5ms.pop("canonical_prompt_bytes", None)
        rt_warn_5ms["candidates"][0]["safety_tier"] = "warning"
        rt_warn_5ms["candidates"][1]["safety_tier"] = "warning"
        rt_warn_5ms["candidates"][0]["score_ms"] = 100.0
        rt_warn_5ms["candidates"][1]["score_ms"] = 105.0
        cp_warn_5ms = dict(cp_ok, event="done", run_id="run-warn-5ms", req_seq=4, ts_ms=185, worker="w1")
        with open(os.path.join(tmp_cli, "events-20261212-00.jsonl"), "w") as f:
            f.write(json.dumps(rt_warn_5ms) + "\n")
            f.write(json.dumps(cp_warn_5ms) + "\n")
            f.write(json.dumps(rt_cli) + "\n")
            f.write(json.dumps(cp_cli) + "\n")
        buf_warn5 = io.StringIO()
        old_argv = sys.argv
        warn5_failed = False
        try:
            sys.argv = [
                "diag_replay_audit.py", "--diag-dir", tmp_cli, "--since-ts-ms", "1",
                "--verified-baseline-active-run-id", "run-warn-5ms",
            ]
            with redirect_stdout(buf_warn5):
                main()
        except RuntimeError as exc:
            warn5_failed = (not isinstance(exc, EmptyHistoricalCohortError)) and ("clear_mismatches=1/1" in str(exc))
        finally:
            sys.argv = old_argv
        assert warn5_failed, f"truncated Warning-tier 5ms wrong-winner row missing byte fields MUST fail non-zero: {buf_warn5.getvalue()!r}"

        # Fixture 17 (Review Surface B Redesign-R1 M4):
        # Two workers with nearly equal deep prefix matches (`w0` 100 KiB busy wait=12000ms vs
        # `w1` 96 KiB idle, margin 4 KiB < 16 KiB) where `w1` originally won (`score_ms=6000` vs
        # `w0` `score_ms=13000`) yet `w0` qualifies for warm-nest (`13000 - 12000 + 200 + 0.15*12000 = 3000 < 6000`):
        # historical `upper_bound_assuming_causal_acked` MUST count this winner flip!
        rt_eq_prefix = {
            "event": "route", "run_id": "run-eq17", "req_seq": 1, "ts_ms": 200,
            "worker": "w1", "reason": "cost_routing", "cost_routing_mode": "active",
            "cost_scoring_version": "pre-wave1-baseline",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 120_000, "est_img_rows": 0, "is_forced_candidate": False,
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 100_000,
                    "preamble_end_bytes": 16_384,
                    "wait_ms": 12_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 12_000.0,
                    "score_ms": 13_000.0, "decode_slots": 1, "effective_active_slots": 1,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 96_000,
                    "preamble_end_bytes": 16_384,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "score_ms": 6_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        cp_eq_prefix = {
            "event": "done", "run_id": "run-eq17", "req_seq": 1, "ts_ms": 250,
            "worker": "w1", "status": 200, "ttft_ms": 4_500.0, "prompt_tokens": 30_000,
            "cached_tokens": 10_000,
        }
        buf_eq17 = io.StringIO()
        with redirect_stdout(buf_eq17):
            run_wave2_warm_nest_replay(
                [(rt_eq_prefix, cp_eq_prefix)], "Wave 2 eq17",
                verified_baseline_active_runs={"run-eq17"},
            )
        out_eq17 = buf_eq17.getvalue()
        assert "rec_spills=1/1 rec_hurt=1/1" in out_eq17, (
            f"nearly-equal deep-match candidate MUST be counted in historical upper bound: {out_eq17!r}"
        )

        # Fixture 18 (Review Redesign-R2 M2 + Redesign-R3 M2): emitted-JSONL-shaped fixtures
        # exercising (a) provable equal-score prefix win (deep cand vs cold orig), (b) provable
        # equal-score loss when both are deep and alternate is unique-longest (`tier_longest_count==1`
        # -> `preferred_tiebreak==False` for BOTH!) while orig has fewer `decode_slots`, and
        # (c) separate `unresolved_ties` count when both tie at `tier_longest` (LWW/session tiebreak).
        # `wait_ms=10000`, `disc = 200 + 0.15*10000 = 1700`, `new_score = 13300 - 10000 + 1700 = 5000 == orig 5000`.
        rt_tie18_win = {
            "event": "route", "run_id": "run-tie18", "req_seq": 1, "ts_ms": 200,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "images": 0, "cost_routing_mode": "active",
            "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 3_450.0,
                    "score_ms": 13_300.0, "decode_slots": 1, "effective_active_slots": 1,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_000.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        cp_tie18_win = {
            "event": "done", "run_id": "run-tie18", "req_seq": 1, "ts_ms": 260,
            "worker": "w1", "status": 200, "ttft_ms": 4_200.0, "prompt_tokens": 30_000,
            "cached_tokens": 2_000,
        }
        # Two deep healthy candidates with `w0` unique longest (`96_000 > 80_000 > preamble 12_000`):
        # runtime assigns `preferred_tiebreak=False` to BOTH (`tier_longest_count==1`), both are
        # deep & have prefix, so `w1` (`decode_slots=0 < 2`) PROVABLY wins -> NOT counted as flip
        # or unresolved!
        rt_tie18_lose = {
            "event": "route", "run_id": "run-tie18", "req_seq": 2, "ts_ms": 300,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "images": 0, "cost_routing_mode": "active",
            "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 96_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 3_450.0,
                    "score_ms": 13_300.0, "decode_slots": 2, "effective_active_slots": 2,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_150.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        cp_tie18_lose = {
            "event": "done", "run_id": "run-tie18", "req_seq": 2, "ts_ms": 360,
            "worker": "w1", "status": 200, "ttft_ms": 4_200.0, "prompt_tokens": 30_000,
            "cached_tokens": 2_000,
        }
        # Two deep healthy candidates tied at `tier_longest == 80_000`: runtime LWW (`last_touch_ts`)
        # is unrecorded in JSONL -> MUST be reported separately under `unresolved_ties=1(hurt=1)`!
        rt_tie18_unres = {
            "event": "route", "run_id": "run-tie18", "req_seq": 3, "ts_ms": 400,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "images": 0, "cost_routing_mode": "active",
            "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 3_450.0,
                    "score_ms": 13_300.0, "decode_slots": 2, "effective_active_slots": 2,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_150.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        cp_tie18_unres = {
            "event": "done", "run_id": "run-tie18", "req_seq": 3, "ts_ms": 460,
            "worker": "w1", "status": 200, "ttft_ms": 4_200.0, "prompt_tokens": 30_000,
            "cached_tokens": 2_000,
        }
        buf_tie18 = io.StringIO()
        with redirect_stdout(buf_tie18):
            run_wave2_warm_nest_replay(
                [
                    (rt_tie18_win, cp_tie18_win),
                    (rt_tie18_lose, cp_tie18_lose),
                    (rt_tie18_unres, cp_tie18_unres),
                ],
                "Wave 2 tie18",
                verified_baseline_active_runs={"run-tie18"},
            )
        out_tie18 = buf_tie18.getvalue()
        assert "rec_spills=1/3 rec_hurt=1/3 excl_raw_gt90s=0 unresolved_ties=1(hurt=1)" in out_tie18, (
            f"equal-score replay must separate proven win, proven loss (unique-longest deep with worse decode_slots), and unresolved LWW tie: {out_tie18!r}"
        )

        # Fixture 19 (Review Indep Medium #5):
        # (a) Shallow shared preamble >= 64 KiB (`80_000 <= preamble 90_000` and `80_000*2 < 200_000`)
        #     fails runtime `is_deep_prefix_match` -> MUST be excluded before discounting (not a spill);
        # (b) Near-equal discounted score strictly > orig (`5000.0000005 > 5000.0`) MUST lose (not a tie!);
        # (c) Missing `preamble_end_bytes` on an otherwise winning candidate MUST go to `unresolved_ties`,
        #     NEVER confirmed `rec_spills`!
        rt_f19_shallow = {
            "event": "route", "run_id": "run-f19", "req_seq": 1, "ts_ms": 100,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 200_000, "body_bytes": 205_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 90_000,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "score_ms": 11_000.0, "decode_slots": 1, "effective_active_slots": 1,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 90_000,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f19_eps = {
            "event": "route", "run_id": "run-f19", "req_seq": 2, "ts_ms": 200,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "score_ms": 13_300.0000005, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f19_missing_pre = {
            "event": "route", "run_id": "run-f19", "req_seq": 3, "ts_ms": 300,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "score_ms": 11_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        cp_f19 = {
            "event": "done", "run_id": "run-f19", "req_seq": 1, "ts_ms": 260,
            "worker": "w1", "status": 200, "ttft_ms": 4_200.0, "prompt_tokens": 30_000,
            "cached_tokens": 2_000,
        }
        buf_f19 = io.StringIO()
        with redirect_stdout(buf_f19):
            run_wave2_warm_nest_replay(
                [
                    (rt_f19_shallow, cp_f19),
                    (rt_f19_eps, cp_f19),
                    (rt_f19_missing_pre, cp_f19),
                ],
                "Wave 2 f19",
                verified_baseline_active_runs={"run-f19"},
            )
        out_f19 = buf_f19.getvalue()
        assert "rec_spills=0/2 rec_hurt=0/2 excl_raw_gt90s=0 unresolved_ties=1(hurt=1)" in out_f19, (
            f"shallow preamble must be excluded, +5e-7 score must lose, and missing preamble must stay unresolved: {out_f19!r}"
        )

        # Fixture 20 (Review Indep2 Medium #2):
        # (a) Zero-preamble (`preamble_end_bytes=0`) 3 KiB incumbent (`3072 >= 2048 < 4096`) with
        #     exact equal production-order score and fewer `decode_slots` MUST keep incumbent (`lose`,
        #     NOT win on depth!);
        # (b) Lossy request size uses `max(body_bytes, canonical_prompt_bytes)` (`server.rs:3646`):
        #     `body=100_000, canon=160_000, lossy=True` -> `text_bytes=160_000`; `matched=70_000 <= pre 90_000`
        #     and `70_000 * 2 = 140_000 < 160_000` -> SHALLOW -> excluded before discounting!
        # (c) Missing score components (`decode_contention_ms`/`recompute_ms` absent) with approximate
        #     score within IEEE-754 rounding band (`orig_score - 1e-11` or exact `orig_score`) MUST
        #     classify as `unresolved_ties`, NEVER a confirmed win or loss!
        # (d) Exact production-order float sum (`engine.rs:12434`): pick IEEE-754 values where naive
        #     `orig_score - old_wait + disc_w` lands strictly `< orig_score` due to rounding drift while
        #     exact production order `((((pw + uw) + dec_cont) + recomp) + 0.0) - 150.0` lands `> orig_score`!
        rt_f20_3kib = {
            "event": "route", "run_id": "run-f20", "req_seq": 1, "ts_ms": 100,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 0, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 3_450.0,
                    "score_ms": 13_300.0, "decode_slots": 2, "effective_active_slots": 2,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 3_072,
                    "preamble_end_bytes": 0, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_150.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f20_lossy_max = {
            "event": "route", "run_id": "run-f20", "req_seq": 2, "ts_ms": 200,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 160_000, "body_bytes": 100_000, "canonical_prompt_lossy": True,
            "session_hash_present": False, "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 70_000,
                    "preamble_end_bytes": 90_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 1_150.0,
                    "score_ms": 11_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 90_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_000.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f20_ulp_unres = {
            "event": "route", "run_id": "run-f20", "req_seq": 3, "ts_ms": 300,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    # Missing `decode_contention_ms`/`recompute_ms`: approximate score = 5000.0 - 1e-11
                    # lies inside IEEE-754 rounding band -> MUST be `unresolved`, NOT confirmed win!
                    "score_ms": 13_300.0 - 1e-11, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        # Exact IEEE-754 production-order check:
        # With `orig_wait=70000.3`, `dec_cont=0.1`, `recomp=0.2`, `hyst=150.0`:
        # `orig_score_w0` rounds `70000.3 + 0.1 + 0.2 - 150.0`, losing low fractional bits;
        # `disc_w = 200.0 + 0.15 * 70000.3 = 10700.045`, so exact production order
        # `((10700.045 + 0.0) + 0.1) + 0.2 - 150.0` vs naive `orig_score_w0 - 70000.3 + 10700.045`
        # differ by 1 ULP! Set `w1.score_ms` to the exact midpoint so naive flips the wrong way while
        # production-order reconstruction matches Rust `engine.rs:12434` bit-for-bit!
        w_f20 = 70_000.3
        dec_f20 = 0.1
        rec_f20 = 0.2
        disc_f20 = WARM_NEST_DEFAULT_YIELD_MS + WARM_NEST_MISS_PROB * w_f20
        orig_w0_f20 = ((((w_f20 + 0.0) + dec_f20) + rec_f20) + 0.0) - PREFIX_HYSTERESIS_MS
        prod_w0_f20 = ((((disc_f20 + 0.0) + dec_f20) + rec_f20) + 0.0) - PREFIX_HYSTERESIS_MS
        naive_w0_f20 = orig_w0_f20 - w_f20 + disc_f20
        assert prod_w0_f20 != naive_w0_f20, f"expected 1-ULP IEEE-754 difference: {prod_w0_f20!r} vs {naive_w0_f20!r}"
        # Set `w1` score to exact `prod_w0_f20` and give `w1` deep 80k vs `w0` 96k (unique longest)
        # with `w1.decode_slots=0 < w0.decode_slots=2` -> under exact production-order equality, `w1`
        # keeps the win (`lose`), whereas if naive `< prod_w0_f20`, naive would falsely report `win`!
        rt_f20_prod_order = {
            "event": "route", "run_id": "run-f20", "req_seq": 4, "ts_ms": 400,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "session_hash_present": False, "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 96_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": w_f20, "unreported_wait_ms": 0.0, "raw_est_wait_ms": w_f20,
                    "decode_contention_ms": dec_f20, "recompute_ms": rec_f20,
                    "score_ms": orig_w0_f20, "decode_slots": 2, "effective_active_slots": 2,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": prod_w0_f20 + PREFIX_HYSTERESIS_MS,
                    "score_ms": prod_w0_f20, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        buf_f20 = io.StringIO()
        with redirect_stdout(buf_f20):
            run_wave2_warm_nest_replay(
                [
                    (rt_f20_3kib, cp_f19),
                    (rt_f20_lossy_max, cp_f19),
                    (rt_f20_ulp_unres, cp_f19),
                    (rt_f20_prod_order, cp_f19),
                ],
                "Wave 2 f20",
                verified_baseline_active_runs={"run-f20"},
            )
        out_f20 = buf_f20.getvalue()
        assert "rec_spills=0/3 rec_hurt=0/3 excl_raw_gt90s=0 unresolved_ties=1(hurt=1)" in out_f20, (
            f"f20 must treat 3KiB pre=0 as deep (lose), exclude lossy max(body,canon) shallow, keep ULP approx unresolved, and match exact production order: {out_f20!r}"
        )

        # Fixture 21 (Review Indep3 Medium #2 + Medium #3):
        # (a) Explicit `max_tokens: None` MUST be excluded (not a spill, not unresolved);
        # (b) Missing `max_tokens` key MUST stay `unresolved` (never confirmed win);
        # (c) Missing `canonical_prompt_lossy` with `canon=100_000, body=160_000, mb=70_000 <= pre=90_000`
        #     (non-lossy says deep, lossy says shallow!) MUST stay `unresolved` (never confirmed win);
        # (d) Historical row where legacy `short_wait` clamping cannot be ruled out (`has_enabled_tools=False`,
        #     no `nested_prefill_enabled=False`, no uncapped wait components, logged `wait_ms=1000.0`,
        #     `raw_est_wait_ms=10_000.0`) MUST stay `unresolved` (never confirmed win or loss);
        # (e) Recorded legacy clamp WITH explicit uncapped `raw_probe_wait_ms=10_000.0, raw_pending_wait_ms=0.0`
        #     (legacy clamped `wait_ms=500.0`, `score_ms=5_000.0`, `w1=5_500.0`): Wave 2 discounts from
        #     10_000 -> 1_700, producing `5_000 - 500 + 1_700 = 6_200 > 5_500` -> cleanly `"lose"`!
        rt_f21_null_mt = {
            "event": "route", "run_id": "run-f21", "req_seq": 1, "ts_ms": 100,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": None, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 1_150.0,
                    "score_ms": 11_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_000.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f21_missing_mt = {
            "event": "route", "run_id": "run-f21", "req_seq": 2, "ts_ms": 200,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": rt_f21_null_mt["candidates"],
        }
        rt_f21_missing_lossy = {
            "event": "route", "run_id": "run-f21", "req_seq": 3, "ts_ms": 300,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "canonical_prompt_bytes": 100_000, "body_bytes": 160_000,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 70_000,
                    "preamble_end_bytes": 90_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 10_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 1_150.0,
                    "score_ms": 11_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 90_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_000.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f21_possible_clamp = {
            "event": "route", "run_id": "run-f21", "req_seq": 4, "ts_ms": 400,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": False,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 1_000.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 4_650.0,
                    "score_ms": 5_500.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_200.0,
                    "score_ms": 5_200.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        rt_f21_explicit_clamp_lose = {
            "event": "route", "run_id": "run-f21", "req_seq": 5, "ts_ms": 500,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": False,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 500.0, "unreported_wait_ms": 0.0,
                    "raw_probe_wait_ms": 10_000.0, "raw_pending_wait_ms": 0.0,
                    "raw_est_wait_ms": 10_000.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 4_650.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_500.0,
                    "score_ms": 5_500.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        # (f) Body-only row (`canonical_prompt_bytes` & `canonical_prompt_lossy` omitted, `body=160_000`,
        #     `mb=70_000 <= pre=90_000`): non-lossy canonical text could be 100_000 (deep!), so MUST stay
        #     `unresolved` rather than being dropped as shallow (Review Indep4 Medium #2);
        # (g) Low-probe potentially clamped row (`wait_ms=100.0`, `raw_est_wait_ms=100.0`, `has_enabled_tools=False`,
        #     unproven clamp status): unobserved local pending prefill could have been clamped down to 100 ms,
        #     so MUST stay `unresolved` rather than being dropped (Review Indep4 Medium #3)!
        rt_f21_body_only = {
            "event": "route", "run_id": "run-f21", "req_seq": 6, "ts_ms": 600,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": True,
            "body_bytes": 160_000,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": rt_f21_missing_lossy["candidates"],
        }
        rt_f21_low_probe_clamp = {
            "event": "route", "run_id": "run-f21", "req_seq": 7, "ts_ms": 700,
            "endpoint": "/v1/chat/completions", "worker": "w1",
            "max_tokens": 512, "has_enabled_tools": False,
            "canonical_prompt_bytes": 100_000, "body_bytes": 104_000, "canonical_prompt_lossy": False,
            "cost_routing_mode": "active", "cost_scoring_version": "cost_v1",
            "candidates": [
                {
                    "worker_id": "w0", "safety_tier": "healthy_funded", "matched_bytes": 80_000,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 100.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 100.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 5_050.0,
                    "score_ms": 5_000.0, "decode_slots": 0, "effective_active_slots": 0,
                },
                {
                    "worker_id": "w1", "safety_tier": "healthy_funded", "matched_bytes": 0,
                    "preamble_end_bytes": 12_000, "min_mem_credit_gib": 40.0,
                    "wait_ms": 0.0, "unreported_wait_ms": 0.0, "raw_est_wait_ms": 0.0,
                    "decode_contention_ms": 0.0, "recompute_ms": 4_900.0,
                    "score_ms": 4_900.0, "decode_slots": 0, "effective_active_slots": 0,
                },
            ],
        }
        buf_f21 = io.StringIO()
        with redirect_stdout(buf_f21):
            run_wave2_warm_nest_replay(
                [
                    (rt_f21_null_mt, cp_f19),
                    (rt_f21_missing_mt, cp_f19),
                    (rt_f21_missing_lossy, cp_f19),
                    (rt_f21_possible_clamp, cp_f19),
                    (rt_f21_explicit_clamp_lose, cp_f19),
                    (rt_f21_body_only, cp_f19),
                    (rt_f21_low_probe_clamp, cp_f19),
                ],
                "Wave 2 f21",
                verified_baseline_active_runs={"run-f21"},
            )
        out_f21 = buf_f21.getvalue()
        assert "rec_spills=0/6 rec_hurt=0/6 excl_raw_gt90s=0 unresolved_ties=5(hurt=5)" in out_f21, (
            f"f21 must exclude max_tokens=None, keep missing max_tokens/lossy/body-only/legacy-clamp/low-probe-clamp unresolved, and score explicit clamp as lose: {out_f21!r}"
        )
    finally:
        shutil.rmtree(tmp_cli, ignore_errors=True)
    print("REPLAY_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-dir", default="./diag")
    ap.add_argument("--since-ts-ms", type=int, default=0)
    ap.add_argument(
        "--verified-baseline-active-run-id",
        action="append",
        default=[],
        help="Historical pre-Wave-1 run_id (repeatable or comma-separated) externally verified to have run baseline scoring with --cost-routing-mode=active.",
    )
    ap.add_argument(
        "--probe-inflight-cutoff-ms",
        type=int,
        default=DEFAULT_PROBE_INFLIGHT_CUTOFF_MS,
        help="Fallback cutoff window (ms before reference clock) for legacy unpaired probe records lacking req_deadline_ts_ms (0 forces offline audit of all unpaired probes); new records use their recorded req_deadline_ts_ms.",
    )
    ap.add_argument(
        "--now-ts-ms",
        type=int,
        default=None,
        help="Optional reference wall clock (ms since epoch) for the unpaired-probe in-flight cutoff.",
    )
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    verified_runs: set[str] = set()
    for item in args.verified_baseline_active_run_id:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                verified_runs.add(tok)
    evs, clean_by_run, orphan_skipped, run_min_seq, inflight_probes_excluded = load_events(
        args.diag_dir,
        args.since_ts_ms,
        probe_inflight_cutoff_ms=args.probe_inflight_cutoff_ms,
        now_ts_ms=args.now_ts_ms,
    )
    if not evs:
        raise SystemExit(f"ERROR: loaded 0 paired routes from {args.diag_dir} (since_ts_ms={args.since_ts_ms})")
    print(
        f"PAIRED_EVENTS={len(evs)} CLEAN_COMPLETIONS={sum(len(v) for v in clean_by_run.values())} "
        f"ORPHAN_COMPLETIONS_SKIPPED={orphan_skipped} INFLIGHT_UNPAIRED_PROBES_EXCLUDED={inflight_probes_excluded} "
        f"RUN_MIN_SEQS={dict(sorted((str(k), v) for k, v in run_min_seq.items()))}"
    )
    print(
        "REPLAY_PROVENANCE: historical diag-72h lacks lock-ordered estimator_obs_seq; "
        "timestamp-ordered EWMA (done.ts_ms < route.ts_ms) may contain pool-wait look-ahead; offline approximation only."
    )
    print_tpot_breakdown(evs)
    has_hist_baseline = any(
        rt.get("cost_scoring_version") not in POST_BASELINE_VERSIONS for rt, _ in evs
    )
    # Run Wave 1 historical replays independently: ONLY `EmptyHistoricalCohortError` (e.g., a
    # retention-truncated legacy run in a mixed-version diag dir) may be downgraded to a diagnostic,
    # and ONLY when `native_w2_count > 0`; baseline verification errors (winner mismatch, bad
    # provenance) ALWAYS fail non-zero, and zero-route Wave 2-only logs ALSO fail non-zero
    # (Review R4 M1 + R5 M1 + R6 M2).
    empty_hist_err: EmptyHistoricalCohortError | None = None
    try:
        run_wave1_replay(
            evs, "BASE (current)", False, ([256.0, 450.0, 520.0], [256.0, 450.0, 480.0]),
            [2400.0, 2400.0, 4096.0], False, clean_by_run=clean_by_run,
            verified_baseline_active_runs=verified_runs, run_min_seq=run_min_seq,
            require_nonempty_cohort=has_hist_baseline,
        )
        run_wave1_replay(
            evs, "Wave 1 (TPOT+MonoWinsor)", True, ([256.0, 450.0, 600.0], [256.0, 450.0, 600.0]),
            [512.0, 1200.0, 1500.0], True, clean_by_run=clean_by_run,
            verified_baseline_active_runs=verified_runs, run_min_seq=run_min_seq,
            require_nonempty_cohort=has_hist_baseline,
        )
    except EmptyHistoricalCohortError as exc:
        empty_hist_err = exc
    native_w2_count = run_wave2_warm_nest_replay(
        evs, "Wave 2 (Causal Warm-Nest)",
        verified_baseline_active_runs=verified_runs,
    )
    if empty_hist_err is not None:
        if native_w2_count > 0:
            print(f"HISTORICAL_WAVE1_REPLAY_SKIPPED: {empty_hist_err}")
        else:
            raise empty_hist_err
    elif not has_hist_baseline and native_w2_count == 0:
        raise RuntimeError(
            "diag dir contained no historical baseline routes and retained 0 native Wave 2 routes"
        )


if __name__ == "__main__":
    main()
