#!/usr/bin/env python3
"""Generate Markdown benchmark tables solely from numerically re-verified evidence JSON manifests,
and enforce pre-registered headline matrix qualification (`--qualify-headline benchmarks/headline.toml`).

Enforces (R5 H-10..H-15):
  - Recursive discovery of `*.evidence.json` under `--results-dir`.
  - Strict schema_version == 1 field & type validation, unique claim_ids, and real on-disk raw files.
  - FULL NUMERICAL RECOMPUTATION directly from validated raw `request_samples` (arm role, A-B-B-A schedule,
    physical timestamps total_ms >= ttft_ms, completion_tokens <= max_tokens, reconstructed decode_tok_s,
    request-only block_wall_ms & aggregate_tok_s, T1 zero cache, T2 1:1 cold/warm parity & 100% candidate reuse).
  - `--qualify-headline benchmarks/headline.toml`: FAILS CLOSED on empty results, missing/under-sampled rows,
    concurrency mismatch (H5 C=8), profile/config-digest mismatch, expected_math_prov_sig/reuse_exact mismatch,
    upstream_base_commit mismatch, invalid H6 direct baseline, or shared raw files across distinct profiles!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tomllib
from typing import Any

BENCH_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_vs_upstream  # noqa: E402
import verify_parity  # noqa: E402

EXPECTED_SCHEMA_VERSION = 1
MIN_SAMPLE_COUNT = 3

REQUIRED_STRING_FIELDS = (
    "claim_id",
    "paired_run_id",
    "source_revision",
    "baseline_revision",
    "baseline_kind",
    "benchmark_track",
    "profile",
    "configuration_digest",
    "topology",
    "dataset_digest",
    "comparison_reference",
    "result",
    "confidence_interval",
    "limitations",
    "baseline_raw_reference",
    "raw_result_reference",
)


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_raw_path(ref: str, manifest_path: pathlib.Path, results_dir: pathlib.Path) -> pathlib.Path | None:
    p = pathlib.Path(ref)
    if p.is_absolute():
        return p if p.is_file() else None
    for base in (manifest_path.parent, results_dir, REPO_ROOT):
        cand = (base / p).resolve()
        if cand.is_file():
            return cand
    return None


def _infer_claim_metric(rec: dict[str, Any]) -> str:
    m = rec.get("metric")
    if m in ("ttft_ms", "decode_tok_s", "aggregate_tok_s"):
        return str(m)
    cid = str(rec.get("claim_id", ""))
    if cid.endswith("_ttft"):
        return "ttft_ms"
    if cid.endswith("_decode"):
        return "decode_tok_s"
    if cid.endswith("_agg_tok_s"):
        return "aggregate_tok_s"
    raise ValueError(
        f"cannot determine metric for claim_id {cid!r}; set 'metric' to 'ttft_ms', 'decode_tok_s', or 'aggregate_tok_s'"
    )


def validate_evidence_record(
    rec: dict[str, Any],
    manifest_path: pathlib.Path,
    results_dir: pathlib.Path,
    seen_claims: set[str],
) -> tuple[pathlib.Path, pathlib.Path]:
    if not isinstance(rec, dict):
        raise ValueError(f"{manifest_path}: evidence entry must be a JSON object")
    if rec.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path}: schema_version must be {EXPECTED_SCHEMA_VERSION}, got {rec.get('schema_version')!r}"
        )
    for k in REQUIRED_STRING_FIELDS:
        v = rec.get(k)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{manifest_path}: field {k!r} must be a non-empty string")
    cid = rec["claim_id"]
    if cid in seen_claims:
        raise ValueError(f"{manifest_path}: duplicate claim_id {cid!r}")
    seen_claims.add(cid)

    n = rec.get("sample_count")
    if not isinstance(n, int) or isinstance(n, bool) or n < MIN_SAMPLE_COUNT:
        raise ValueError(f"{manifest_path} ({cid}): sample_count must be integer >= {MIN_SAMPLE_COUNT}, got {n!r}")

    base_p = _resolve_raw_path(rec["baseline_raw_reference"], manifest_path, results_dir)
    cand_p = _resolve_raw_path(rec["raw_result_reference"], manifest_path, results_dir)
    if base_p is None:
        raise ValueError(f"{manifest_path} ({cid}): baseline_raw_reference not found: {rec['baseline_raw_reference']!r}")
    if cand_p is None:
        raise ValueError(f"{manifest_path} ({cid}): raw_result_reference not found: {rec['raw_result_reference']!r}")

    base_raw = json.loads(base_p.read_text(encoding="utf-8"))
    cand_raw = json.loads(cand_p.read_text(encoding="utf-8"))
    if base_raw.get("track") != rec["benchmark_track"] or cand_raw.get("track") != rec["benchmark_track"]:
        raise ValueError(f"{manifest_path} ({cid}): raw file track mismatch with benchmark_track {rec['benchmark_track']!r}")
    if base_raw.get("dataset_digest") != rec["dataset_digest"] or cand_raw.get("dataset_digest") != rec["dataset_digest"]:
        raise ValueError(f"{manifest_path} ({cid}): raw file dataset_digest mismatch with {rec['dataset_digest']!r}")

    metric = _infer_claim_metric(rec)
    base_claim_stem = cid.removesuffix("_ttft").removesuffix("_decode").removesuffix("_agg_tok_s")
    recomputed_list = bench_vs_upstream.build_comparison_evidence(
        base_raw,
        cand_raw,
        claim_id=base_claim_stem,
        source_revision=rec["source_revision"],
        baseline_revision=rec["baseline_revision"],
        configuration_digest=rec["configuration_digest"],
        topology=rec["topology"],
        limitations=rec["limitations"],
        baseline_raw_reference=rec["baseline_raw_reference"],
        raw_result_reference=rec["raw_result_reference"],
        profile=rec["profile"],
        headline_id=rec.get("headline_id"),
        baseline_kind=rec["baseline_kind"],
        baseline_commit=str(rec.get("baseline_commit", "")),
    )
    expected = next((r for r in recomputed_list if r["metric"] == metric), None)
    if expected is None:
        raise ValueError(f"{manifest_path} ({cid}): metric {metric!r} is not produced for track {rec['benchmark_track']!r}")
    # R8 M-2: Reject non-int / bool / non-positive concurrency and sample_count BEFORE equality checks
    # (prevents Python 8.0 == 8 or True == 1 from passing normal rendering or --check)!
    for int_fld in ("concurrency", "sample_count"):
        iv = rec.get(int_fld)
        if not isinstance(iv, int) or isinstance(iv, bool) or iv <= 0:
            raise ValueError(
                f"{manifest_path} ({cid}): {int_fld} must be a positive non-bool integer, got {iv!r}"
            )
    for field in (
        "paired_run_id", "sample_count", "comparison_reference", "result", "confidence_interval",
        "concurrency", "candidate_math_prov_sig", "candidate_reuse_exact",
        "candidate_commit", "candidate_build_manifest_sha256",
        "candidate_runtime_attestation_sha256",
        "candidate_runtime_attestation_pre_sha256",
        "candidate_runtime_attestation_post_sha256",
        "baseline_commit", "baseline_build_manifest_sha256",
        "baseline_runtime_attestation_sha256",
        "baseline_runtime_attestation_pre_sha256",
        "baseline_runtime_attestation_post_sha256",
    ):
        rv, ev = rec.get(field), expected.get(field)
        if type(rv) is not type(ev) or rv != ev:
            raise ValueError(
                f"{manifest_path} ({cid}): declared {field}={rv!r} ({type(rv).__name__}) does not match "
                f"raw-data recomputation {ev!r} ({type(ev).__name__})"
            )
    for sha_k in (
        "candidate_build_manifest_sha256",
        "candidate_runtime_attestation_sha256",
        "candidate_runtime_attestation_pre_sha256",
        "candidate_runtime_attestation_post_sha256",
    ):
        sv = rec.get(sha_k)
        if not isinstance(sv, str) or not bench_vs_upstream.HEX64_RE.match(sv):
            raise ValueError(f"{manifest_path} ({cid}): evidence missing valid 64-hex {sha_k}")
    if rec["baseline_kind"] == "upstream":
        for sha_k in (
            "baseline_build_manifest_sha256",
            "baseline_runtime_attestation_sha256",
            "baseline_runtime_attestation_pre_sha256",
            "baseline_runtime_attestation_post_sha256",
        ):
            sv = rec.get(sha_k)
            if not isinstance(sv, str) or not bench_vs_upstream.HEX64_RE.match(sv):
                raise ValueError(f"{manifest_path} ({cid}): upstream evidence missing valid 64-hex {sha_k}")
    return base_p, cand_p


def _discover_t0_reports(
    results_dir: pathlib.Path,
    extra_t0_paths: list[pathlib.Path] | None = None,
) -> list[tuple[pathlib.Path, dict[str, Any]]]:
    """Discover raw T0 parity reports recursively under results_dir plus explicit --t0-report paths."""
    found: dict[pathlib.Path, dict[str, Any]] = {}
    candidates: list[pathlib.Path] = []
    if results_dir.is_dir():
        for p in sorted(results_dir.rglob("*.json")):
            if p.name.endswith(".evidence.json"):
                continue
            candidates.append(p)
    for ep in extra_t0_paths or []:
        rp = ep.resolve()
        if not rp.is_file():
            raise ValueError(f"--t0-report file not found: {ep}")
        candidates.append(rp)
    seen_paths: set[pathlib.Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        doc = json.loads(rp.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("track") == "T0":
            found[rp] = doc
    return list(found.items())


def verify_headline_qualification(
    records: list[dict[str, Any]],
    headline_path: pathlib.Path,
    *,
    raw_cand_paths: dict[str, pathlib.Path] | None = None,
    t0_reports: list[dict[str, Any]] | None = None,
) -> None:
    """Enforce EVERY pre-registered row (H1–H6) AND canonical T0 parity reports against headline.toml (§4.4)."""
    if not headline_path.is_file():
        raise ValueError(f"headline matrix not found: {headline_path}")
    matrix = tomllib.loads(headline_path.read_text(encoding="utf-8"))
    if matrix.get("schema_version") != 1:
        raise ValueError(f"unsupported headline.toml schema_version: {matrix.get('schema_version')!r}")
    t0_profile_specs = verify_parity.load_t0_profile_specs(headline_path)
    min_blocks = int(matrix.get("min_headline_paired_blocks", 6))
    up_tag = str(matrix.get("upstream_base_tag", "v0.22.1"))
    up_commit = str(matrix.get("upstream_base_commit", "")).strip()
    if not bench_vs_upstream.HEX40_RE.match(up_commit):
        raise ValueError(f"headline.toml missing valid 40-hex upstream_base_commit ({up_commit!r})")
    rows = matrix.get("rows") or []
    if not rows:
        raise ValueError("headline.toml defines zero rows")
    if not records:
        raise ValueError(f"headline qualification FAILED: zero verified evidence records (requires {len(rows)} headline rows)")

    # Track candidate raw file digests per (track, profile) to forbid distinct profile/track rows sharing raw data,
    # AND enforce ONE single candidate_commit, source_revision, candidate_build_manifest_sha256 across ALL H1-H6
    # plus ONE single baseline_build_manifest_sha256 across ALL upstream rows H1-H5 (R8 M-1, R9 H-7)!
    raw_sha_to_group: dict[str, tuple[str, str]] = {}
    seen_candidate_commits: dict[str, str] = {}
    seen_source_revisions: dict[str, str] = {}
    seen_candidate_manifests: dict[str, str] = {}
    seen_baseline_manifests: dict[str, str] = {}

    for row in rows:
        rid = str(row["id"])
        want_track = str(row["track"])
        want_field = str(row["field"])
        want_profile = str(row["profile"])
        want_topo = str(row["topology"])
        want_base_kind = str(row["baseline_kind"])
        raw_want_conc = row.get("concurrency", 1)
        if not isinstance(raw_want_conc, int) or isinstance(raw_want_conc, bool) or raw_want_conc <= 0:
            raise ValueError(f"headline.toml row {rid} has non-integer concurrency {raw_want_conc!r}")
        want_conc = raw_want_conc
        want_math_prov = row.get("expected_math_prov_sig")
        want_reuse_exact = row.get("expected_reuse_exact")

        matched = [
            r for r in records
            if (r.get("headline_id") == rid or r["claim_id"].startswith(f"{rid}_") or r["claim_id"].lower().startswith(f"{rid.lower()}_"))
            and r["benchmark_track"] == want_track
            and _infer_claim_metric(r) == want_field
            and r["profile"] == want_profile
            and r["topology"] == want_topo
            and r["baseline_kind"] == want_base_kind
        ]
        if not matched:
            raise ValueError(
                f"headline qualification FAILED: missing verified record for {rid} "
                f"(track={want_track}, field={want_field}, profile={want_profile}, topology={want_topo}, baseline_kind={want_base_kind})"
            )
        if len(matched) > 1:
            raise ValueError(
                f"headline qualification FAILED: ambiguous duplicate matches ({len(matched)}) for {rid}: "
                f"{[r['claim_id'] for r in matched]}"
            )
        rec = matched[0]
        c_commit = rec.get("candidate_commit")
        s_rev = rec.get("source_revision")
        c_bm_sha = rec.get("candidate_build_manifest_sha256")
        if not isinstance(c_commit, str) or not bench_vs_upstream.HEX40_RE.match(c_commit):
            raise ValueError(f"headline qualification FAILED: {rid} missing valid 40-hex candidate_commit ({c_commit!r})")
        if not isinstance(s_rev, str) or not s_rev.strip():
            raise ValueError(f"headline qualification FAILED: {rid} missing non-empty source_revision ({s_rev!r})")
        if not isinstance(c_bm_sha, str) or not bench_vs_upstream.HEX64_RE.match(c_bm_sha):
            raise ValueError(f"headline qualification FAILED: {rid} missing valid 64-hex candidate_build_manifest_sha256 ({c_bm_sha!r})")
        seen_candidate_commits[rid] = c_commit
        seen_source_revisions[rid] = s_rev
        seen_candidate_manifests[rid] = c_bm_sha
        if want_base_kind == "upstream":
            b_bm_sha = rec.get("baseline_build_manifest_sha256")
            if not isinstance(b_bm_sha, str) or not bench_vs_upstream.HEX64_RE.match(b_bm_sha):
                raise ValueError(f"headline qualification FAILED: {rid} missing valid 64-hex baseline_build_manifest_sha256 ({b_bm_sha!r})")
            seen_baseline_manifests[rid] = b_bm_sha
        if int(rec["sample_count"]) < min_blocks:
            raise ValueError(
                f"headline qualification FAILED: {rid} sample_count={rec['sample_count']} < min_headline_paired_blocks={min_blocks}"
            )
        rec_conc = rec.get("concurrency")
        if not isinstance(rec_conc, int) or isinstance(rec_conc, bool) or rec_conc != want_conc:
            raise ValueError(
                f"headline qualification FAILED: {rid} concurrency={rec_conc!r} != required int {want_conc}"
            )
        if want_field == "ttft_ms" and "p50 " not in rec["result"]:
            raise ValueError(f"headline qualification FAILED: {rid} TTFT claim missing p50 summary ({rec['result']!r})")

        # Bind configuration_digest to actual repo deploy/profiles/<profile>.conf when present!
        prof_file = REPO_ROOT / "deploy" / "profiles" / f"{want_profile}.conf"
        if prof_file.is_file():
            exp_cfg_digest = _sha256_file(prof_file)[:16]
            if rec["configuration_digest"] != exp_cfg_digest:
                raise ValueError(
                    f"headline qualification FAILED: {rid} configuration_digest={rec['configuration_digest']!r} "
                    f"!= sha256({prof_file.name})[:16]={exp_cfg_digest!r}"
                )

        # Bind effective hardware provenance (math_prov_sig + reuse_exact) so H1 (0x0) and H2 (0x1) can NEVER be swapped!
        if want_math_prov is not None and rec.get("candidate_math_prov_sig") != want_math_prov:
            raise ValueError(
                f"headline qualification FAILED: {rid} candidate_math_prov_sig={rec.get('candidate_math_prov_sig')!r} "
                f"!= expected {want_math_prov!r}"
            )
        if want_reuse_exact is not None and (
            rec.get("candidate_reuse_exact") != want_reuse_exact or isinstance(rec.get("candidate_reuse_exact"), bool)
        ):
            raise ValueError(
                f"headline qualification FAILED: {rid} candidate_reuse_exact={rec.get('candidate_reuse_exact')!r} "
                f"!= expected {want_reuse_exact!r}"
            )

        if want_base_kind == "upstream":
            if up_tag not in rec["baseline_revision"]:
                raise ValueError(
                    f"headline qualification FAILED: {rid} baseline_revision={rec['baseline_revision']!r} does not reference {up_tag!r}"
                )
            if rec.get("baseline_commit") != up_commit:
                raise ValueError(
                    f"headline qualification FAILED: {rid} baseline_commit={rec.get('baseline_commit')!r} != {up_commit!r}"
                )
        elif want_base_kind == "direct":
            if rec["baseline_revision"] != rec["source_revision"]:
                raise ValueError(
                    f"headline qualification FAILED: {rid} direct baseline_revision={rec['baseline_revision']!r} "
                    f"must match candidate source_revision={rec['source_revision']!r} (never upstream)"
                )
            if rec.get("baseline_commit") == up_commit:
                raise ValueError(f"headline qualification FAILED: {rid} direct baseline_commit cannot be upstream commit")

        if raw_cand_paths and rec["claim_id"] in raw_cand_paths:
            cand_sha = _sha256_file(raw_cand_paths[rec["claim_id"]])
            grp = (want_track, want_profile)
            prev_grp = raw_sha_to_group.get(cand_sha)
            if prev_grp is not None and prev_grp != grp:
                raise ValueError(
                    f"headline qualification FAILED: {rid} ({grp}) reuses identical raw candidate file as {prev_grp}"
                )
            raw_sha_to_group[cand_sha] = grp

    if len(set(seen_candidate_commits.values())) != 1:
        raise ValueError(
            f"headline qualification FAILED: mixed candidate_commit across headline rows: {seen_candidate_commits!r}"
        )
    if len(set(seen_source_revisions.values())) != 1:
        raise ValueError(
            f"headline qualification FAILED: mixed source_revision across headline rows: {seen_source_revisions!r}"
        )
    if len(set(seen_candidate_manifests.values())) != 1:
        raise ValueError(
            f"headline qualification FAILED: mixed candidate_build_manifest_sha256 across headline rows: {seen_candidate_manifests!r}"
        )
    if seen_baseline_manifests and len(set(seen_baseline_manifests.values())) != 1:
        raise ValueError(
            f"headline qualification FAILED: mixed baseline_build_manifest_sha256 across upstream rows: {seen_baseline_manifests!r}"
        )

    # §4.4: Reconstruct EVERY T0 report raw from RespRecords under require_canonical=True,
    # require canonical T0 coverage for every profile used in headline.toml rows, and bind
    # T0 candidate_commit + candidate_build_manifest_sha256 + runtime exe/lib hashes to the single candidate build across H1-H6!
    expected_cand_commit = next(iter(seen_candidate_commits.values()))
    expected_cand_bm_sha = next(iter(seen_candidate_manifests.values()))
    expected_cand_bm_obj: dict[str, Any] | None = None
    if raw_cand_paths:
        for _, cand_raw_p in sorted(raw_cand_paths.items()):
            cand_raw_doc = json.loads(cand_raw_p.read_text(encoding="utf-8"))
            cand_bm = ((cand_raw_doc.get("provenance") or {}).get("build_manifest"))
            if isinstance(cand_bm, dict):
                if expected_cand_bm_obj is None:
                    expected_cand_bm_obj = cand_bm
                elif cand_bm != expected_cand_bm_obj:
                    raise ValueError("headline qualification FAILED: raw candidate build_manifest objects disagree across H1-H6")
    if not t0_reports:
        raise ValueError(
            "headline qualification FAILED: missing canonical T0 parity reports "
            "(provide T0_parity.json under --results-dir or via --t0-report)"
        )
    verified_t0_by_profile: dict[str, dict[str, Any]] = {}
    for t0_doc in t0_reports:
        prof = t0_doc.get("profile") if isinstance(t0_doc, dict) else None
        if not isinstance(prof, str) or prof not in t0_profile_specs:
            raise ValueError(f"headline qualification FAILED: T0 report has unknown profile {prof!r}")
        t0_summary = verify_parity.reconstruct_t0_report(
            t0_doc,
            prof,
            t0_profile_specs[prof],
            require_canonical=True,
            expected_build_manifest=expected_cand_bm_obj,
        )
        t0_commit = t0_summary.get("candidate_commit")
        t0_bm = t0_summary.get("candidate_build_manifest_sha256")
        if t0_commit != expected_cand_commit:
            raise ValueError(
                f"headline qualification FAILED: T0 ({prof}) candidate_commit={t0_commit!r} "
                f"!= H1-H6 candidate_commit={expected_cand_commit!r}"
            )
        if t0_bm != expected_cand_bm_sha:
            raise ValueError(
                f"headline qualification FAILED: T0 ({prof}) candidate_build_manifest_sha256={t0_bm!r} "
                f"!= H1-H6 candidate_build_manifest_sha256={expected_cand_bm_sha!r}"
            )
        verified_t0_by_profile[prof] = t0_summary
    required_t0_profiles = sorted({str(row["profile"]) for row in rows})
    missing_t0_profiles = [p for p in required_t0_profiles if p not in verified_t0_by_profile]
    if missing_t0_profiles:
        raise ValueError(
            f"headline qualification FAILED: missing canonical T0 report(s) for headline profile(s): {missing_t0_profiles}"
        )


def render_markdown(records: list[dict[str, Any]]) -> str:
    if not records:
        return (
            "_No clean-clone hardware evidence manifests published yet. "
            "Run `benchmarks/run_vs_upstream.sh` on a verified cluster and regenerate with "
            "`python3 benchmarks/render_tables.py`._\n"
        )
    lines = [
        "| Claim ID | Track | Profile | Topology | Comparison Reference | N (Paired Blocks) | Result (Paired 95% CI) | Limitations | Evidence |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |",
    ]
    for r in sorted(records, key=lambda x: (x.get("headline_id") or "ZZ", x["benchmark_track"], x["claim_id"])):
        ci = r["confidence_interval"]
        res_str = f"{r['result']} ({ci})" if ci else str(r["result"])
        lines.append(
            f"| `{r['claim_id']}` | `{r['benchmark_track']}` | `{r['profile']}` | `{r['topology']}` | "
            f"{r['comparison_reference']} | {r['sample_count']} | {res_str} | "
            f"{r['limitations']} | `{r['raw_result_reference']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render benchmark tables from strictly verified evidence manifests")
    ap.add_argument("--results-dir", type=pathlib.Path, default=BENCH_DIR / "results")
    ap.add_argument("--check", action="store_true", help="Validate all existing evidence JSON files recursively without printing")
    ap.add_argument(
        "--qualify-headline",
        type=pathlib.Path,
        default=None,
        help="Enforce complete H1–H6 + T0 release qualification against headline.toml (fails closed on empty/missing/invalid rows)",
    )
    ap.add_argument(
        "--t0-report",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Additional raw T0 parity JSON path(s) to reconstruct alongside recursive results_dir discovery",
    )
    ap.add_argument("--self-test", action="store_true", help="Run offline table-rendering & fail-closed headline checks")
    args = ap.parse_args(argv)

    if args.self_test:
        assert "No clean-clone hardware evidence" in render_markdown([])
        try:
            verify_headline_qualification([], BENCH_DIR / "headline.toml")
            raise AssertionError("empty records must fail headline qualification")
        except ValueError:
            pass
        print("Self-test OK: render_tables empty-state & fail-closed headline qualification verified.")
        return 0

    records: list[dict[str, Any]] = []
    seen_claims: set[str] = set()
    raw_cand_paths: dict[str, pathlib.Path] = {}
    if args.results_dir.is_dir():
        for p in sorted(args.results_dir.rglob("*.evidence.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else [data]
            for rec in items:
                _, cand_p = validate_evidence_record(rec, p, args.results_dir, seen_claims)
                records.append(rec)
                raw_cand_paths[rec["claim_id"]] = cand_p

    t0_discovered = _discover_t0_reports(args.results_dir, args.t0_report)
    t0_docs = [doc for _, doc in t0_discovered]

    if args.qualify_headline is not None:
        verify_headline_qualification(
            records, args.qualify_headline, raw_cand_paths=raw_cand_paths, t0_reports=t0_docs
        )
        print(
            f"Headline qualification PASS: all rows in {args.qualify_headline} + T0 verified "
            f"({len(records)} claim records, {len(t0_docs)} T0 report(s))."
        )
        return 0

    if args.check:
        if t0_docs:
            hl_for_check = BENCH_DIR / "headline.toml"
            specs = verify_parity.load_t0_profile_specs(hl_for_check)
            for t0_path, t0_doc in t0_discovered:
                prof = t0_doc.get("profile") if isinstance(t0_doc, dict) else None
                if not isinstance(prof, str) or prof not in specs:
                    raise ValueError(f"{t0_path}: invalid or unknown T0 profile {prof!r}")
                verify_parity.reconstruct_t0_report(t0_doc, prof, specs[prof], require_canonical=False)
        print(f"Evidence check OK: {len(records)} claim record(s) and {len(t0_docs)} T0 report(s) numerically re-verified in {args.results_dir}")
        return 0
    sys.stdout.write(render_markdown(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
