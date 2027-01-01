#!/usr/bin/env python3
"""Publication-closure hygiene, integrity, link, registry, and git-history audit gate.

Runs offline on any Python 3.11+ host (zero external packages). Exit 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_TAG = "v0.22.1"
UPSTREAM_COMMIT = "9812e0dacb17baf688a02325749a48e6a8707e03"

# Generic publication-safety patterns only. Organization-specific or private host/domain/user
# denylists MUST live outside the public repository and be supplied via `--extra-denylist-file`.
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_rfc1918_192_168", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("private_rfc1918_172_16_31", re.compile(r"\b172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}\b")),
    ("private_rfc1918_10_x", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("tailscale_cgnat", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("local_home_path", re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/ds/|/home/knapcio|\bSpark_0[1-6]\b)")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY")),
    ("openai_like_secret", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
    # Catch AI reviewer / assistant names even when adjacent to underscores, while not false-matching "astral".
    ("ai_reviewer_attribution", re.compile(r"(?<![A-Za-z])(?:fable|astra|codex|gemini|copilot|chatgpt|(?:claude|gpt|opus|sonnet|haiku)[ -]?[0-9][0-9.]*)(?![A-Za-z])", re.I)),
    ("ai_coauthored_trailer", re.compile(r"(?:co-authored-by:\s*(?:claude|codex|gemini|copilot|chatgpt)|generated (?:with|by) (?:an? )?(?:ai|llm|claude|chatgpt))", re.I)),
]

# Exact canonical line SHA-256 allowlist (R5 M-03): ONLY exact byte-for-byte frozen pattern-definition
# lines inside `scripts/check_public_hygiene.py` are skipped. Appending ANY character (such as a private IP,
# path, or reviewer name) OR modifying a pattern definition immediately changes its SHA-256 and FAILS!
ALLOWED_CANONICAL_LINE_SHA256: dict[str, frozenset[str]] = {
    "scripts/check_public_hygiene.py": frozenset({
        # Exact stripped-line SHA-256 digests of the 3 FORBIDDEN_PATTERNS regex lines that contain literal tokens
        "a9474928035beea3dd284ee1e29d2b8aacc370a8149db81eafdd081f29dd55b7",
        "d657ab71be840c5f86e2cc91aa711cd908f88f502d20ec961f91ac5fd38f7ad8",
        "2cc65d450d56e7b2f5aaa6b8be6af27ec0f307731364073242b7cb03911606df",
    }),
}


def _line_sha256(line: str) -> str:
    return hashlib.sha256(line.strip().encode("utf-8")).hexdigest()


def _is_exact_allowed_pattern_line(rel_path: str, line: str) -> bool:
    allowed = ALLOWED_CANONICAL_LINE_SHA256.get(rel_path)
    if not allowed:
        return False
    return _line_sha256(line) in allowed


# Narrow API-compatibility tokens (Anthropic model-ID strings in protocol tests) scrubbed ONLY
# before the AI-reviewer-name check — NEVER skips the line and NEVER affects IP/path/secret/extra-denylist checks!
ANTHROPIC_API_COMPAT_RE = re.compile(r"\bclaude-(?:opus|sonnet|haiku)-[0-9][0-9a-z._-]*\b", re.I)


def scan_line_for_forbidden(
    rel_path: str,
    line: str,
    patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> list[tuple[str, str]]:
    """Scan one line against forbidden patterns unless it matches an exact frozen canonical definition SHA-256."""
    if _is_exact_allowed_pattern_line(rel_path, line):
        return []
    pats = patterns if patterns is not None else FORBIDDEN_PATTERNS
    hits: list[tuple[str, str]] = []
    for pat_name, rx in pats:
        target = ANTHROPIC_API_COMPAT_RE.sub("", line) if pat_name == "ai_reviewer_attribution" else line
        m = rx.search(target)
        if m:
            hits.append((pat_name, m.group(0)))
    return hits


def load_extra_denylist(path: pathlib.Path | None) -> list[tuple[str, re.Pattern[str]]]:
    if path is None:
        return []
    extra: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        extra.append((f"extra_denylist_L{idx}", re.compile(line, re.I)))
    return extra


def git_out(args: list[str]) -> str:
    cp = subprocess.run(["git", "-C", str(REPO_ROOT)] + args, capture_output=True, text=True, check=True)
    return cp.stdout


def get_changed_and_untracked_files(scan_all: bool) -> list[str]:
    if scan_all:
        out = git_out(["ls-files", "-co", "--exclude-standard"])
        return sorted({line.strip() for line in out.splitlines() if line.strip()})
    diff_out = git_out(["diff", "--name-only", "--diff-filter=ACMR", UPSTREAM_TAG])
    untracked = git_out(["ls-files", "--others", "--exclude-standard"])
    files = {line.strip() for line in (diff_out + "\n" + untracked).splitlines() if line.strip()}
    return sorted(files)


def is_binary(path: pathlib.Path) -> bool:
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\x00" in chunk


def check_case_collisions() -> list[str]:
    errors: list[str] = []
    seen: dict[str, str] = {}
    out = git_out(["ls-files", "-co", "--exclude-standard"])
    for rel in out.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        low = rel.lower()
        if low in seen and seen[low] != rel:
            errors.append(f"Case-insensitive filename collision: {seen[low]} vs {rel}")
        seen[low] = rel
    return errors


def check_docs_tables() -> list[str]:
    errors: list[str] = []
    docs_dir = REPO_ROOT / "docs"
    for md in sorted(docs_dir.glob("*.md")):
        lines = md.read_text(encoding="utf-8", errors="replace").splitlines()
        in_fence = False
        header_cols: int | None = None
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                header_cols = None
                continue
            if in_fence:
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = re.split(r"(?<!\\)\|", stripped[1:-1])
                ncols = len(cells)
                if header_cols is None:
                    header_cols = ncols
                elif ncols != header_cols:
                    errors.append(
                        f"{md.relative_to(REPO_ROOT)}:{lineno}: table row has {ncols} cells, header had {header_cols}"
                    )
            else:
                header_cols = None
    return errors


def check_forbidden_in_tree(scan_all: bool) -> list[str]:
    errors: list[str] = []
    if scan_all:
        files = get_changed_and_untracked_files(True)
        for rel in files:
            p = REPO_ROOT / rel
            if not p.is_file() or is_binary(p):
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat_name, matched in scan_line_for_forbidden(rel, line):
                    errors.append(f"{rel}:{lineno}: forbidden pattern [{pat_name}] matched {matched!r}")
        return errors

    added = git_out(["diff", "--name-only", "--diff-filter=A", UPSTREAM_TAG])
    untracked = git_out(["ls-files", "--others", "--exclude-standard"])
    new_files = sorted({line.strip() for line in (added + "\n" + untracked).splitlines() if line.strip()})
    for rel in new_files:
        p = REPO_ROOT / rel
        if not p.is_file() or is_binary(p):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat_name, matched in scan_line_for_forbidden(rel, line):
                errors.append(f"{rel}:{lineno}: forbidden pattern [{pat_name}] matched {matched!r}")

    diff_txt = git_out(["diff", "-M", "--unified=0", "--diff-filter=MR", UPSTREAM_TAG])
    cur_file = "<unknown>"
    cur_line = 0
    hunk_added_rem = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in diff_txt.splitlines():
        if hunk_added_rem > 0:
            if line.startswith("+"):
                body = line[1:]
                for pat_name, matched in scan_line_for_forbidden(cur_file, body):
                    errors.append(f"{cur_file}:{cur_line}: forbidden pattern [{pat_name}] matched {matched!r}")
                cur_line += 1
                hunk_added_rem -= 1
            elif line.startswith("-") or line.startswith("\\"):
                pass
            else:
                hunk_added_rem = 0
            continue
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        hm = hunk_re.match(line)
        if hm:
            cur_line = int(hm.group(1))
            hunk_added_rem = int(hm.group(2)) if hm.group(2) is not None else 1
    return errors


EXPECTED_ORACLE_FILES = frozenset({
    "ds41_config.h",
    "ds41_force_prefill_fast.hpp",
    "ds41_l20_ckpt.hpp",
    "ds41_prefix_image.hpp",
    "ds41_prefix_resume.hpp",
    "ds41_tp_layout.hpp",
})


def check_oracle_sha256() -> list[str]:
    errors: list[str] = []
    base_dir = REPO_ROOT / "tests" / "base_c5024d82"
    if not base_dir.exists():
        # Clean v0.22.1+ distributions verify direct git ancestry against UPSTREAM_TAG instead of legacy c5024d82 snapshots.
        return []
    sums_path = base_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return ["Missing tests/base_c5024d82/SHA256SUMS"]
    seen: set[str] = set()
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {line!r}")
            continue
        expected_hex, rel_name = parts[0], parts[1].lstrip("*")
        if rel_name in seen:
            errors.append(f"Duplicate oracle entry in SHA256SUMS: {rel_name}")
            continue
        seen.add(rel_name)
        target = base_dir / rel_name
        if not target.is_file():
            errors.append(f"Missing oracle file listed in SHA256SUMS: {target.relative_to(REPO_ROOT)}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected_hex:
            errors.append(f"Oracle checksum mismatch for {rel_name}: expected {expected_hex}, got {actual}")
    missing_oracle = sorted(EXPECTED_ORACLE_FILES - seen)
    extra_oracle = sorted(seen - EXPECTED_ORACLE_FILES)
    if missing_oracle:
        errors.append(f"tests/base_c5024d82/SHA256SUMS missing required oracle header(s): {missing_oracle}")
    if extra_oracle:
        errors.append(f"tests/base_c5024d82/SHA256SUMS has unexpected entry(ies): {extra_oracle}")
    allowed_dir_entries = EXPECTED_ORACLE_FILES | {"PROVENANCE.md", "SHA256SUMS"}
    actual_dir_entries = {p.name for p in base_dir.iterdir()}
    unexpected_files = sorted(actual_dir_entries - allowed_dir_entries)
    missing_dir_files = sorted(allowed_dir_entries - actual_dir_entries)
    if unexpected_files:
        errors.append(f"tests/base_c5024d82/ contains unexpected file(s): {unexpected_files}")
    if missing_dir_files:
        errors.append(f"tests/base_c5024d82/ missing required file(s): {missing_dir_files}")
    return errors


def check_registry_and_profiles() -> list[str]:
    errors: list[str] = []
    reg_path = REPO_ROOT / "deploy" / "switch_registry.json"
    if not reg_path.is_file():
        return ["Missing deploy/switch_registry.json"]
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    switches_by_name = {s["name"]: s for s in reg.get("switches", [])}

    release_doc = (REPO_ROOT / "docs" / "release-baseline.md").read_text(encoding="utf-8")
    tuning_doc = (REPO_ROOT / "docs" / "tuning.md").read_text(encoding="utf-8")
    for name, sw in switches_by_name.items():
        tref = sw.get("test_ref")
        if tref and not (REPO_ROOT / tref).is_file():
            errors.append(f"switch_registry.json: {name} test_ref missing: {tref}")
        if name not in release_doc and name not in tuning_doc:
            errors.append(f"switch_registry.json: {name} not documented in docs/release-baseline.md or docs/tuning.md")

    for prof_name, prof_data in reg.get("profiles", {}).items():
        conf_path = REPO_ROOT / "deploy" / "profiles" / f"{prof_name}.conf"
        if not conf_path.is_file():
            errors.append(f"Missing profile file: {conf_path.relative_to(REPO_ROOT)}")
            continue
        parsed: dict[str, str] = {}
        for line in conf_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "=" not in s:
                errors.append(f"{conf_path.relative_to(REPO_ROOT)}: invalid line {s!r}")
                continue
            k, v = s.split("=", 1)
            parsed[k.strip()] = v.strip()
        expected = {k: str(v) for k, v in prof_data.get("env", {}).items()}
        if parsed != expected:
            errors.append(
                f"Profile drift in {conf_path.relative_to(REPO_ROOT)}: "
                f"extra={sorted(set(parsed) - set(expected))}, "
                f"missing={sorted(set(expected) - set(parsed))}, "
                f"diff={sorted(k for k in set(parsed) & set(expected) if parsed[k] != expected[k])}"
            )
    return errors


def check_local_markdown_links() -> list[str]:
    errors: list[str] = []
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "UPSTREAM.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "THIRD_PARTY_NOTICES.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "router" / "README.md",
        REPO_ROOT / "deploy" / "README.md",
        REPO_ROOT / "benchmarks" / "README.md",
    ] + sorted((REPO_ROOT / "docs").glob("*.md"))
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for md in md_files:
        if not md.is_file():
            continue
        text = md.read_text(encoding="utf-8", errors="replace")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in link_re.finditer(line):
                target = m.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_path = target.split("#", 1)[0]
                if not rel_path:
                    continue
                resolved = (md.parent / rel_path).resolve()
                if not resolved.exists():
                    errors.append(f"Broken local link in {md.relative_to(REPO_ROOT)}:{lineno}: {target}")
    return errors


def check_router_clean() -> list[str]:
    errors: list[str] = []
    cargo_toml = REPO_ROOT / "router" / "Cargo.toml"
    cargo_lock = REPO_ROOT / "router" / "Cargo.lock"
    main_rs = REPO_ROOT / "router" / "src" / "main.rs"
    if not cargo_toml.is_file() or not cargo_lock.is_file():
        return ["Missing router/Cargo.toml or router/Cargo.lock"]
    toml_txt = cargo_toml.read_text(encoding="utf-8")
    if 'license = "MIT"' not in toml_txt:
        errors.append('router/Cargo.toml missing license = "MIT"')
    main_txt = main_rs.read_text(encoding="utf-8")
    for banned in ("DEFAULT_ALLOWED_WORKER_URLS", "DEFAULT_WORKERS_JSON"):
        if banned in main_txt:
            errors.append(f"router/src/main.rs must not contain hardcoded {banned}")
    return errors


def check_generated_benchmarks() -> list[str]:
    errors: list[str] = []
    render_script = REPO_ROOT / "benchmarks" / "render_tables.py"
    cp_chk = subprocess.run([sys.executable, str(render_script), "--check"], capture_output=True, text=True)
    if cp_chk.returncode != 0:
        errors.append(f"render_tables.py --check failed: {cp_chk.stderr or cp_chk.stdout}")
        return errors
    cp_md = subprocess.run([sys.executable, str(render_script)], capture_output=True, text=True)
    if cp_md.returncode != 0:
        errors.append(f"render_tables.py render failed (rc={cp_md.returncode}): {cp_md.stderr or cp_md.stdout}")
        return errors
    expected_block = cp_md.stdout.strip()
    marker_re = re.compile(
        r"<!-- generated-benchmarks:begin -->\s*(.*?)\s*<!-- generated-benchmarks:end -->",
        re.S,
    )
    for rel in ("README.md", "docs/benchmarks.md"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = marker_re.search(txt)
        if not m:
            errors.append(f"{rel}: missing <!-- generated-benchmarks:begin/end --> markers")
        elif m.group(1).strip() != expected_block:
            errors.append(f"{rel}: generated benchmark block out of sync with benchmarks/render_tables.py")
    return errors


def check_upstream_ancestry() -> list[str]:
    """Verify UPSTREAM_TAG peels to the exact pinned upstream commit AND is a direct ancestor of HEAD."""
    errors: list[str] = []
    peel = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", f"{UPSTREAM_TAG}^{{commit}}"],
        capture_output=True, text=True,
    )
    peeled_sha = peel.stdout.strip()
    if peel.returncode != 0 or peeled_sha != UPSTREAM_COMMIT:
        errors.append(
            f"Baseline tag '{UPSTREAM_TAG}' resolves to {peeled_sha or '<missing>'!r}, "
            f"expected exact pinned upstream commit '{UPSTREAM_COMMIT}'"
        )
    anc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", UPSTREAM_COMMIT, "HEAD"],
        capture_output=True, text=True,
    )
    if anc.returncode != 0:
        errors.append(f"Pinned upstream commit '{UPSTREAM_COMMIT}' is not an ancestor of HEAD")
    return errors


def check_git_history() -> list[str]:
    """Scan all commits introduced after UPSTREAM_TAG (commit messages, authors, and per-parent diffs)."""
    errors: list[str] = []
    anc_errs = check_upstream_ancestry()
    if anc_errs:
        return anc_errs
    commits = [c.strip() for c in git_out(["rev-list", f"{UPSTREAM_TAG}..HEAD"]).splitlines() if c.strip()]
    for sha in commits:
        meta = git_out(["show", "-s", "--format=%an <%ae> | %cn <%ce> | %B", sha])
        for pat_name, rx in FORBIDDEN_PATTERNS:
            m = rx.search(meta)
            if m:
                errors.append(f"commit {sha[:10]} metadata matched [{pat_name}]: {m.group(0)!r}")
        diff_txt = git_out(["show", "-m", "--format=", "--unified=0", sha])
        cur_file = "<unknown>"
        hunk_added_rem = 0
        hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
        for line in diff_txt.splitlines():
            if hunk_added_rem > 0:
                if line.startswith("+"):
                    body = line[1:]
                    for pat_name, matched in scan_line_for_forbidden(cur_file, body):
                        errors.append(f"commit {sha[:10]} ({cur_file}) added line matched [{pat_name}]: {matched!r}")
                    hunk_added_rem -= 1
                elif line.startswith("-") or line.startswith("\\"):
                    pass
                else:
                    hunk_added_rem = 0
                continue
            if line.startswith("+++ b/"):
                cur_file = line[6:]
                continue
            hm = hunk_re.match(line)
            if hm:
                hunk_added_rem = int(hm.group(2)) if hm.group(2) is not None else 1
    return errors


def check_credential_gitignore() -> list[str]:
    """Verify .gitignore protects local generated key outputs/backups and zero credential files are tracked."""
    errors: list[str] = []
    gi = REPO_ROOT / ".gitignore"
    if not gi.is_file():
        return ["missing .gitignore"]
    gi_lines = {ln.strip() for ln in gi.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")}
    required_rules = (
        "keys/",
        ".ds41-keys-*/",
        ".ds41-init-keys-*.lock",
        "*.ds41-keys-prev/",
        "lane.api-key",
        "router-lane-key.env",
        "router-client-keys",
        "router-cp-keys",
        "keys-manifest.json",
    )
    for rule in required_rules:
        if rule not in gi_lines:
            errors.append(f".gitignore missing required credential protection rule {rule!r}")
    forbidden_names = {
        "lane.api-key",
        "router-lane-key.env",
        "router-client-keys",
        "router-cp-keys",
        "keys-manifest.json",
    }
    tracked = [p.strip() for p in git_out(["ls-files"]).splitlines() if p.strip()]
    for rel in tracked:
        parts = pathlib.Path(rel).parts
        if parts and (parts[0] == "keys" or parts[-1] in forbidden_names):
            errors.append(f"tracked credential/key artifact in git index: {rel}")
    for probe_rel in (
        "keys/lane.api-key",
        "keys/router-lane-key.env",
        "keys/router-client-keys",
        "keys/router-cp-keys",
        "keys/keys-manifest.json",
        ".ds41-keys-tmp/lane.api-key",
        ".keys.ds41-keys-prev/lane.api-key",
    ):
        cp = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", probe_rel],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            errors.append(f"git check-ignore does NOT ignore generated credential path {probe_rel!r}")
    return errors


def run_self_test() -> int:
    """Verify exact SHA-256 canonical exemption rejects appended forbidden content AND modified definitions (R5 M-03)."""
    self_path = REPO_ROOT / "scripts" / "check_public_hygiene.py"
    lines = self_path.read_text(encoding="utf-8").splitlines()
    # 1. Every line in the real scanner itself must produce 0 hits
    for idx, ln in enumerate(lines, 1):
        hits = scan_line_for_forbidden("scripts/check_public_hygiene.py", ln)
        assert not hits, f"check_public_hygiene.py:{idx} unexpectedly matched {hits}"
    # 2. Appending ANY forbidden token to a canonical allowlisted pattern line MUST FAIL!
    pat_line = next(ln for ln in lines if "local_home_path" in ln)
    appended = pat_line + "  # " + "192.168" + ".42.99"
    assert scan_line_for_forbidden("scripts/check_public_hygiene.py", appended), "appended IP on allowlisted pattern line MUST fail"
    # 3. Modifying an allowlisted canonical definition MUST FAIL!
    modified = pat_line + " " + "# extra"
    assert scan_line_for_forbidden("scripts/check_public_hygiene.py", modified), "modified allowlisted definition MUST fail"
    # 4. Forbidden IP inside .github/workflows/ci.yml MUST FAIL (zero exemptions in ci.yml!)
    assert scan_line_for_forbidden(".github/workflows/ci.yml", "echo " + "10.100" + ".1.2"), "forbidden IP in ci.yml MUST fail"
    # 5. Pinned UPSTREAM_COMMIT must match benchmarks/headline.toml upstream_base_commit (R6 M-3)
    import tomllib
    hl = tomllib.loads((REPO_ROOT / "benchmarks" / "headline.toml").read_text(encoding="utf-8"))
    assert hl.get("upstream_base_commit") == UPSTREAM_COMMIT, "UPSTREAM_COMMIT drifted from benchmarks/headline.toml"
    # 6. Generated credential paths MUST be ignored by .gitignore and never tracked
    cred_errs = check_credential_gitignore()
    assert not cred_errs, f"credential gitignore check failed: {cred_errs}"
    print("Self-test OK: exact SHA-256 canonical line allowlist, credential gitignore & pinned upstream commit verified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Publication-closure hygiene and integrity gate")
    ap.add_argument("--git-history", action="store_true", help="Also scan all post-upstream commits and metadata")
    ap.add_argument("--scan-all-tree", action="store_true", help="Scan full tree including untouched upstream files")
    ap.add_argument("--extra-denylist-file", type=pathlib.Path, default=None, help="Optional out-of-repo regex denylist file")
    ap.add_argument("--self-test", action="store_true", help="Verify exact-line exemption regression tests")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.extra_denylist_file is not None:
        FORBIDDEN_PATTERNS.extend(load_extra_denylist(args.extra_denylist_file))

    anc_errs = check_upstream_ancestry()
    checks: list[tuple[str, list[str]]] = [
        ("upstream_ancestry", anc_errs),
        ("case_collisions", check_case_collisions()),
        ("docs_table_columns", check_docs_tables()),
        ("working_tree_hygiene", [] if anc_errs else check_forbidden_in_tree(args.scan_all_tree)),
        ("oracle_sha256", check_oracle_sha256()),
        ("registry_and_profiles", check_registry_and_profiles()),
        ("local_markdown_links", check_local_markdown_links()),
        ("router_crate_hygiene", check_router_clean()),
        ("credential_gitignore", check_credential_gitignore()),
        ("generated_benchmarks", check_generated_benchmarks()),
    ]
    if args.git_history:
        checks.append(("post_upstream_git_history", check_git_history()))

    total_errors = 0
    for name, errs in checks:
        if errs:
            total_errors += len(errs)
            print(f"[FAIL] {name} ({len(errs)} issue(s)):")
            for e in errs[:50]:
                print(f"  - {e}")
            if len(errs) > 50:
                print(f"  ... ({len(errs) - 50} more)")
        else:
            print(f"[PASS] {name}")

    if total_errors > 0:
        print(f"\nHygiene gate FAILED with {total_errors} issue(s).", file=sys.stderr)
        return 1
    print("\nHygiene gate PASSED: 0 issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
