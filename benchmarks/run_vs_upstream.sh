#!/usr/bin/env bash
set -euo pipefail

# Reproducible balanced A-B-B-A paired-block benchmark wrapper driven by benchmarks/headline.toml.
# Emits numerically reconstructable evidence manifests that directly satisfy
# `python3 benchmarks/render_tables.py --results-dir <dir> --qualify-headline benchmarks/headline.toml`.
#
# Examples:
#   # Headline rows H3/H4 (strict-cold T1) against upstream v0.20.4:
#   benchmarks/run_vs_upstream.sh --baseline-url http://127.0.0.1:8198 --baseline-build-manifest upstream_v0.20.4.manifest.json \
#     --baseline-pid <base_rank0_pid> --candidate-url http://127.0.0.1:8199 --candidate-build-manifest candidate.manifest.json \
#     --candidate-pid <cand_rank0_pid> --ref-k0-url http://127.0.0.1:8197 \
#     --profile tp4-strict-cold --tracks "T0 T1" --out-dir results/cold
#
#   # Headline rows H1 (T2) + H5 (T5 @ C=8) against upstream v0.20.4:
#   benchmarks/run_vs_upstream.sh --baseline-url http://127.0.0.1:8198 --baseline-build-manifest upstream_v0.20.4.manifest.json \
#     --baseline-pid <base_rank0_pid> --candidate-url http://127.0.0.1:8199 --candidate-build-manifest candidate.manifest.json \
#     --candidate-pid <cand_rank0_pid> --profile tp4-strict-decode-reuse --tracks "T2 T5" --out-dir results/reuse
#
#   # Headline row H6 (T6a direct ds41-serve vs deepseek-router, distinct keys supported):
#   benchmarks/run_vs_upstream.sh --direct-url http://127.0.0.1:8199 --candidate-url http://127.0.0.1:30000 \
#     --candidate-build-manifest candidate.manifest.json --candidate-pid <direct_rank0_pid> --router-pid <router_pid> \
#     --router-admin-url http://127.0.0.1:29000 --direct-api-key-file lane.key --api-key-file client.key \
#     --profile tp4-strict-decode-reuse --tracks "T6a" --out-dir results/router

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HEADLINE_TOML="${SCRIPT_DIR}/headline.toml"

BASELINE_URL=""
CANDIDATE_URL=""
REF_K0_URL=""
DIRECT_URL=""
ROUTER_ADMIN_URL=""
API_KEY_ENV="${DS41_API_KEY:-}"
API_KEY_CLI=""
API_KEY_CLI_SET=0
API_KEY_FILE=""
REF_API_KEY_FILE=""
DIRECT_API_KEY_ENV="${DS41_DIRECT_API_KEY:-}"
DIRECT_API_KEY_CLI=""
DIRECT_API_KEY_CLI_SET=0
DIRECT_API_KEY_FILE=""
ROUTER_CP_KEY_ENV="${DS41_ROUTER_CP_KEY:-}"
ROUTER_CP_KEY_CLI=""
ROUTER_CP_KEY_CLI_SET=0
ROUTER_CP_KEY_FILE=""
MODEL="deepseek-v4.1-flash-1214"
RDP_MODEL=""
EXPECTED_RDP_DIGEST16=""
OUT_DIR=""
TRACKS="T0 T1 T2 T3 T5"
TOPOLOGY="tp4-switched"
PROFILE="tp4-strict-decode-reuse"
REPEATS=6
CONCURRENCY=8
PROMPT_TOKENS=4096
MAX_TOKENS=128
WORKLOAD_SEED=20261230
DIAGNOSTIC_SKIP_K0=0
BASELINE_BUILD_MANIFEST=""
BASELINE_PID=""
BASELINE_SSH_HOST=""
CANDIDATE_BUILD_MANIFEST=""
CANDIDATE_PID=""
CANDIDATE_SSH_HOST=""
ROUTER_PID=""
ROUTER_SSH_HOST=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline-url) BASELINE_URL="$2"; shift 2 ;;
    --candidate-url) CANDIDATE_URL="$2"; shift 2 ;;
    --ref-k0-url) REF_K0_URL="$2"; shift 2 ;;
    --direct-url) DIRECT_URL="$2"; shift 2 ;;
    --router-admin-url) ROUTER_ADMIN_URL="$2"; shift 2 ;;
    --api-key) API_KEY_CLI="$2"; API_KEY_CLI_SET=1; shift 2 ;;
    --api-key-file) API_KEY_FILE="$2"; shift 2 ;;
    --ref-api-key-file) REF_API_KEY_FILE="$2"; shift 2 ;;
    --direct-api-key) DIRECT_API_KEY_CLI="$2"; DIRECT_API_KEY_CLI_SET=1; shift 2 ;;
    --direct-api-key-file) DIRECT_API_KEY_FILE="$2"; shift 2 ;;
    --router-cp-key) ROUTER_CP_KEY_CLI="$2"; ROUTER_CP_KEY_CLI_SET=1; shift 2 ;;
    --router-cp-key-file) ROUTER_CP_KEY_FILE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --rdp-model) RDP_MODEL="$2"; shift 2 ;;
    --expected-rdp-digest16) EXPECTED_RDP_DIGEST16="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --tracks) TRACKS="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --headline-toml) HEADLINE_TOML="$2"; shift 2 ;;
    --baseline-build-manifest) BASELINE_BUILD_MANIFEST="$2"; shift 2 ;;
    --baseline-pid) BASELINE_PID="$2"; shift 2 ;;
    --baseline-ssh-host) BASELINE_SSH_HOST="$2"; shift 2 ;;
    --candidate-build-manifest) CANDIDATE_BUILD_MANIFEST="$2"; shift 2 ;;
    --candidate-pid) CANDIDATE_PID="$2"; shift 2 ;;
    --candidate-ssh-host) CANDIDATE_SSH_HOST="$2"; shift 2 ;;
    --router-pid) ROUTER_PID="$2"; shift 2 ;;
    --router-ssh-host) ROUTER_SSH_HOST="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --prompt-tokens) PROMPT_TOKENS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --workload-seed) WORKLOAD_SEED="$2"; shift 2 ;;
    --diagnostic-skip-k0) DIAGNOSTIC_SKIP_K0=1; shift ;;
    -h|--help)
      sed -n '1,24p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${CANDIDATE_URL}" || -z "${OUT_DIR}" ]]; then
  echo "Usage: $0 --candidate-url URL --out-dir DIR [--baseline-url URL] [--direct-url URL] [--router-admin-url URL] [--tracks ...]" >&2
  exit 2
fi

if [[ "${API_KEY_CLI_SET}" == "1" && -n "${API_KEY_FILE}" ]]; then
  echo "ERROR: cannot specify both --api-key and --api-key-file" >&2
  exit 2
fi
if [[ "${DIRECT_API_KEY_CLI_SET}" == "1" && -n "${DIRECT_API_KEY_FILE}" ]]; then
  echo "ERROR: cannot specify both --direct-api-key and --direct-api-key-file" >&2
  exit 2
fi
if [[ "${ROUTER_CP_KEY_CLI_SET}" == "1" && -n "${ROUTER_CP_KEY_FILE}" ]]; then
  echo "ERROR: cannot specify both --router-cp-key and --router-cp-key-file" >&2
  exit 2
fi

SECRET_TMP_DIR=""
cleanup_secret_tmp() {
  if [[ -n "${SECRET_TMP_DIR}" && -d "${SECRET_TMP_DIR}" ]]; then
    rm -rf "${SECRET_TMP_DIR}"
  fi
}
trap cleanup_secret_tmp EXIT

materialize_legacy_secret_file() {
  local out_var="$1"
  local name="$2"
  local val="$3"
  if [[ -z "${SECRET_TMP_DIR}" ]]; then
    SECRET_TMP_DIR="$(umask 077 && mktemp -d)"
  fi
  local dest="${SECRET_TMP_DIR}/${name}"
  (umask 077 && printf '%s\n' "${val}" > "${dest}")
  printf -v "${out_var}" '%s' "${dest}"
}

# NEVER read key file contents into shell variables or pass plaintext credentials via CLI argv.
# Always pass file paths (`--*-key-file`) so Python subprocesses read credentials in-process.
AUTH_ARGS=()
if [[ -n "${API_KEY_FILE}" ]]; then
  if [[ ! -r "${API_KEY_FILE}" || -d "${API_KEY_FILE}" ]]; then
    echo "ERROR: --api-key-file is not a readable file: ${API_KEY_FILE}" >&2
    exit 2
  fi
  AUTH_ARGS=(--api-key-file "${API_KEY_FILE}")
else
  EFF_API_KEY="${API_KEY_CLI:-${API_KEY_ENV}}"
  if [[ -n "${EFF_API_KEY}" ]]; then
    materialize_legacy_secret_file TMP_API_KEY_FILE "api.key" "${EFF_API_KEY}"
    AUTH_ARGS=(--api-key-file "${TMP_API_KEY_FILE}")
  fi
fi

REF_AUTH_ARGS=()
if [[ -n "${REF_API_KEY_FILE}" ]]; then
  if [[ ! -r "${REF_API_KEY_FILE}" || -d "${REF_API_KEY_FILE}" ]]; then
    echo "ERROR: --ref-api-key-file is not a readable file: ${REF_API_KEY_FILE}" >&2
    exit 2
  fi
  REF_AUTH_ARGS=(--ref-api-key-file "${REF_API_KEY_FILE}")
fi

DIRECT_AUTH_ARGS=()
if [[ -n "${DIRECT_API_KEY_FILE}" ]]; then
  if [[ ! -r "${DIRECT_API_KEY_FILE}" || -d "${DIRECT_API_KEY_FILE}" ]]; then
    echo "ERROR: --direct-api-key-file is not a readable file: ${DIRECT_API_KEY_FILE}" >&2
    exit 2
  fi
  DIRECT_AUTH_ARGS=(--baseline-api-key-file "${DIRECT_API_KEY_FILE}")
else
  EFF_DIRECT_API_KEY="${DIRECT_API_KEY_CLI:-${DIRECT_API_KEY_ENV}}"
  if [[ -n "${EFF_DIRECT_API_KEY}" ]]; then
    materialize_legacy_secret_file TMP_DIRECT_KEY_FILE "direct_api.key" "${EFF_DIRECT_API_KEY}"
    DIRECT_AUTH_ARGS=(--baseline-api-key-file "${TMP_DIRECT_KEY_FILE}")
  fi
fi

ROUTER_CP_ARGS=()
if [[ -n "${ROUTER_CP_KEY_FILE}" ]]; then
  if [[ ! -r "${ROUTER_CP_KEY_FILE}" || -d "${ROUTER_CP_KEY_FILE}" ]]; then
    echo "ERROR: --router-cp-key-file is not a readable file: ${ROUTER_CP_KEY_FILE}" >&2
    exit 2
  fi
  ROUTER_CP_ARGS=(--router-cp-key-file "${ROUTER_CP_KEY_FILE}")
else
  EFF_ROUTER_CP_KEY="${ROUTER_CP_KEY_CLI:-${ROUTER_CP_KEY_ENV}}"
  if [[ -n "${EFF_ROUTER_CP_KEY}" ]]; then
    materialize_legacy_secret_file TMP_ROUTER_CP_KEY_FILE "router_cp.key" "${EFF_ROUTER_CP_KEY}"
    ROUTER_CP_ARGS=(--router-cp-key-file "${TMP_ROUTER_CP_KEY_FILE}")
  fi
fi

mkdir -p "${OUT_DIR}"
SRC_REV="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
SRC_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
CFG_DIGEST="$(python3 -c 'import hashlib, pathlib, sys; p = pathlib.Path(sys.argv[1]); print(hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else sys.argv[2])' "${REPO_ROOT}/deploy/profiles/${PROFILE}.conf" "${PROFILE}")"

# Verified upstream & candidate provenance MUST come from canonical clean-archive build manifests (R6 H-11, R9 H-7)!
if [[ -n "${CANDIDATE_BUILD_MANIFEST}" ]]; then
  read -r SRC_REV SRC_COMMIT < <(python3 -c '
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import bench_vs_upstream
doc = bench_vs_upstream.validate_build_manifest_obj(
    json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")),
    expected_kind="candidate_build_manifest",
    require_canonical=True,
)
print(doc.get("git_tag") or doc["git_commit"][:12], doc["git_commit"])
' "${SCRIPT_DIR}" "${CANDIDATE_BUILD_MANIFEST}")
fi
EFF_UPSTREAM_TAG=""
EFF_UPSTREAM_COMMIT=""
if [[ -n "${BASELINE_BUILD_MANIFEST}" ]]; then
  read -r EFF_UPSTREAM_TAG EFF_UPSTREAM_COMMIT < <(python3 -c '
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import bench_vs_upstream
doc = bench_vs_upstream.validate_build_manifest_obj(
    json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")),
    expected_kind="upstream_build_manifest",
    require_canonical=True,
)
print(doc["git_tag"], doc["git_commit"])
' "${SCRIPT_DIR}" "${BASELINE_BUILD_MANIFEST}")
fi

lookup_headline_meta() {
  python3 -c '
import pathlib, sys, tomllib
m = tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
track, profile, topo = sys.argv[2], sys.argv[3], sys.argv[4]
matches = [r for r in m.get("rows", []) if r.get("track") == track and r.get("profile") == profile and r.get("topology") == topo]
if not matches:
    print("NONE", "upstream", "0")
else:
    ids = ",".join(str(r["id"]) for r in matches)
    concs = []
    for r in matches:
        c = r.get("concurrency", 0)
        rid = r.get("id")
        if not isinstance(c, int) or isinstance(c, bool) or c < 0:
            raise SystemExit(f"ERROR: headline.toml row {rid!r} has non-integer concurrency {c!r}")
        concs.append(c)
    if len(set(concs)) != 1:
        raise SystemExit(f"ERROR: headline.toml rows {ids} disagree on concurrency: {concs!r}")
    print(ids, str(matches[0].get("baseline_kind", "upstream")), str(concs[0]))
' "${HEADLINE_TOML}" "$1" "$2" "$3"
}

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw --format=csv > "${OUT_DIR}/gpu_pre.csv" || true
fi

for track in ${TRACKS}; do
  echo "=== Running Track ${track} (profile=${PROFILE}) ==="
  if [[ "${track}" == "T0" ]]; then
    EXTRA_ARGS=(--profile "${PROFILE}" --headline-toml "${HEADLINE_TOML}")
    if [[ -n "${CANDIDATE_BUILD_MANIFEST}" ]]; then
      EXTRA_ARGS+=(--candidate-build-manifest "${CANDIDATE_BUILD_MANIFEST}")
    fi
    if [[ -n "${CANDIDATE_PID}" ]]; then
      EXTRA_ARGS+=(--candidate-pid "${CANDIDATE_PID}")
    fi
    if [[ -n "${CANDIDATE_SSH_HOST}" ]]; then
      EXTRA_ARGS+=(--candidate-ssh-host "${CANDIDATE_SSH_HOST}")
    fi
    if [[ -n "${REF_K0_URL}" ]]; then
      EXTRA_ARGS+=(--ref-k0-url "${REF_K0_URL}")
    elif [[ "${DIAGNOSTIC_SKIP_K0}" == "1" ]]; then
      DIAG_CHECKS="T0.2_filtered_sampling"
      if [[ "${PROFILE}" != "tp4-strict-cold" ]]; then
        DIAG_CHECKS="${DIAG_CHECKS},T0.4_multimodal_reuse"
      fi
      if [[ -n "${RDP_MODEL}" ]]; then
        DIAG_CHECKS="${DIAG_CHECKS},T0.3_rdp_isolation"
      fi
      EXTRA_ARGS+=(--required-checks "${DIAG_CHECKS}")
    fi
    [[ -n "${RDP_MODEL}" ]] && EXTRA_ARGS+=(--rdp-model "${RDP_MODEL}")
    [[ -n "${EXPECTED_RDP_DIGEST16}" ]] && EXTRA_ARGS+=(--expected-rdp-digest16 "${EXPECTED_RDP_DIGEST16}")
    python3 "${SCRIPT_DIR}/verify_parity.py" \
      --url "${CANDIDATE_URL}" \
      --model "${MODEL}" \
      "${AUTH_ARGS[@]}" \
      "${REF_AUTH_ARGS[@]}" \
      "${EXTRA_ARGS[@]}" \
      --out "${OUT_DIR}/T0_parity.json"
    continue
  fi

  read -r HL_IDS HL_BKIND HL_CONC < <(lookup_headline_meta "${track}" "${PROFILE}" "${TOPOLOGY}")
  EFF_CONC="${CONCURRENCY}"
  if [[ "${HL_CONC}" != "0" ]]; then
    EFF_CONC="${HL_CONC}"
  fi
  TRACK_LOWER="$(printf '%s' "${track}" | tr '[:upper:]' '[:lower:]')"
  FIRST_HL_ID="${HL_IDS%%,*}"
  HL_ARGS=()
  if [[ "${FIRST_HL_ID}" != "NONE" ]]; then
    CLAIM_STEM="${FIRST_HL_ID}_${TRACK_LOWER}_${PROFILE}"
    HL_ARGS=(--headline-id "${FIRST_HL_ID}")
  else
    CLAIM_STEM="${TRACK_LOWER}_${PROFILE}"
  fi

  if [[ "${track}" == "T6a" && -n "${DIRECT_URL}" ]]; then
    if [[ -z "${ROUTER_ADMIN_URL}" ]]; then
      echo "ERROR: Paired T6a requires --router-admin-url for authoritative router_identity binding." >&2
      exit 2
    fi
    if [[ -z "${CANDIDATE_BUILD_MANIFEST}" || ! -f "${CANDIDATE_BUILD_MANIFEST}" ]]; then
      echo "ERROR: Paired T6a requires --candidate-build-manifest <verified_candidate_manifest.json> (R9 H-7)." >&2
      exit 2
    fi
    if [[ -z "${CANDIDATE_PID}" ]]; then
      echo "ERROR: Paired T6a requires --candidate-pid <direct_rank0_pid> for live pre/post runtime attestation (R9 H-7)." >&2
      exit 2
    fi
    if [[ -z "${ROUTER_PID}" ]]; then
      echo "ERROR: Paired T6a requires --router-pid <deepseek_router_pid> for live router runtime & net_ns attestation (§4.1)." >&2
      exit 2
    fi
    CANDIDATE_SSH_ARGS=()
    [[ -n "${CANDIDATE_SSH_HOST}" ]] && CANDIDATE_SSH_ARGS=(--candidate-ssh-host "${CANDIDATE_SSH_HOST}")
    ROUTER_SSH_ARGS=()
    [[ -n "${ROUTER_SSH_HOST}" ]] && ROUTER_SSH_ARGS=(--router-ssh-host "${ROUTER_SSH_HOST}")
    python3 "${SCRIPT_DIR}/bench_vs_upstream.py" \
      --track "T6a" \
      --paired-ab-urls "${DIRECT_URL}" "${CANDIDATE_URL}" \
      --candidate-build-manifest "${CANDIDATE_BUILD_MANIFEST}" \
      --candidate-pid "${CANDIDATE_PID}" \
      "${CANDIDATE_SSH_ARGS[@]}" \
      --router-pid "${ROUTER_PID}" \
      "${ROUTER_SSH_ARGS[@]}" \
      --router-admin-url "${ROUTER_ADMIN_URL}" \
      "${ROUTER_CP_ARGS[@]}" \
      --model "${MODEL}" \
      --repeats "${REPEATS}" \
      --concurrency 1 \
      --prompt-tokens "${PROMPT_TOKENS}" \
      --max-tokens "${MAX_TOKENS}" \
      --workload-seed "${WORKLOAD_SEED}" \
      "${AUTH_ARGS[@]}" \
      "${DIRECT_AUTH_ARGS[@]}" \
      --claim-id "${CLAIM_STEM}" \
      "${HL_ARGS[@]}" \
      --profile "${PROFILE}" \
      --source-revision "${SRC_REV}" \
      --source-commit "${SRC_COMMIT}" \
      --baseline-revision "${SRC_REV}" \
      --baseline-kind "direct" \
      --baseline-commit "${SRC_COMMIT}" \
      --configuration-digest "${CFG_DIGEST}" \
      --topology "${TOPOLOGY}" \
      --out-baseline "${OUT_DIR}/${track}_baseline.json" \
      --out-candidate "${OUT_DIR}/${track}_candidate.json"

    python3 "${SCRIPT_DIR}/bench_vs_upstream.py" \
      --compare-runs "${OUT_DIR}/${track}_baseline.json" "${OUT_DIR}/${track}_candidate.json" \
      --claim-id "${CLAIM_STEM}" \
      "${HL_ARGS[@]}" \
      --profile "${PROFILE}" \
      --source-revision "${SRC_REV}" \
      --baseline-revision "${SRC_REV}" \
      --baseline-kind "direct" \
      --baseline-commit "${SRC_COMMIT}" \
      --configuration-digest "${CFG_DIGEST}" \
      --topology "${TOPOLOGY}" \
      --limitations "Balanced A-B-B-A direct ds41-serve vs deepseek-router on ${TOPOLOGY} (${PROFILE})." \
      --emit-evidence "${OUT_DIR}/${track}.evidence.json"
    continue
  fi

  if [[ -n "${BASELINE_URL}" && ( "${track}" == "T1" || "${track}" == "T2" || "${track}" == "T3" || "${track}" == "T5" ) ]]; then
    if [[ -z "${BASELINE_BUILD_MANIFEST}" || ! -f "${BASELINE_BUILD_MANIFEST}" ]]; then
      echo "ERROR: Upstream paired track ${track} requires --baseline-build-manifest <verified_manifest.json> (R6 H-11, R8 H-9)." >&2
      exit 2
    fi
    if [[ -z "${BASELINE_PID}" ]]; then
      echo "ERROR: Upstream paired track ${track} requires --baseline-pid <rank0_pid> (plus optional --baseline-ssh-host) for live pre/post runtime attestation (R8 H-8)." >&2
      exit 2
    fi
    if [[ -z "${CANDIDATE_BUILD_MANIFEST}" || ! -f "${CANDIDATE_BUILD_MANIFEST}" ]]; then
      echo "ERROR: Paired track ${track} requires --candidate-build-manifest <verified_candidate_manifest.json> (R9 H-7)." >&2
      exit 2
    fi
    if [[ -z "${CANDIDATE_PID}" ]]; then
      echo "ERROR: Paired track ${track} requires --candidate-pid <rank0_pid> (plus optional --candidate-ssh-host) for live pre/post candidate runtime attestation (R9 H-7)." >&2
      exit 2
    fi
    BASELINE_SSH_ARGS=()
    [[ -n "${BASELINE_SSH_HOST}" ]] && BASELINE_SSH_ARGS=(--baseline-ssh-host "${BASELINE_SSH_HOST}")
    CANDIDATE_SSH_ARGS=()
    [[ -n "${CANDIDATE_SSH_HOST}" ]] && CANDIDATE_SSH_ARGS=(--candidate-ssh-host "${CANDIDATE_SSH_HOST}")
    python3 "${SCRIPT_DIR}/bench_vs_upstream.py" \
      --track "${track}" \
      --paired-ab-urls "${BASELINE_URL}" "${CANDIDATE_URL}" \
      --baseline-build-manifest "${BASELINE_BUILD_MANIFEST}" \
      --baseline-pid "${BASELINE_PID}" \
      "${BASELINE_SSH_ARGS[@]}" \
      --candidate-build-manifest "${CANDIDATE_BUILD_MANIFEST}" \
      --candidate-pid "${CANDIDATE_PID}" \
      "${CANDIDATE_SSH_ARGS[@]}" \
      --model "${MODEL}" \
      --repeats "${REPEATS}" \
      --concurrency "${EFF_CONC}" \
      --prompt-tokens "${PROMPT_TOKENS}" \
      --max-tokens "${MAX_TOKENS}" \
      --workload-seed "${WORKLOAD_SEED}" \
      "${AUTH_ARGS[@]}" \
      "${DIRECT_AUTH_ARGS[@]}" \
      --claim-id "${CLAIM_STEM}" \
      "${HL_ARGS[@]}" \
      --profile "${PROFILE}" \
      --source-revision "${SRC_REV}" \
      --source-commit "${SRC_COMMIT}" \
      --baseline-revision "${EFF_UPSTREAM_TAG}" \
      --baseline-kind "upstream" \
      --baseline-commit "${EFF_UPSTREAM_COMMIT}" \
      --configuration-digest "${CFG_DIGEST}" \
      --topology "${TOPOLOGY}" \
      --out-baseline "${OUT_DIR}/${track}_baseline.json" \
      --out-candidate "${OUT_DIR}/${track}_candidate.json"

    # If multiple headline rows share one (track, profile) (e.g. H3 ttft + H4 decode for T1), emit distinct claim records per headline row!
    if [[ "${HL_IDS}" == *","* ]]; then
      python3 -c '
import json, pathlib, sys, tomllib
sys.path.insert(0, sys.argv[1])
import bench_vs_upstream
matrix = tomllib.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
base_doc = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))
cand_doc = json.loads(pathlib.Path(sys.argv[4]).read_text(encoding="utf-8"))
track, profile, topo = sys.argv[5], sys.argv[6], sys.argv[7]
src_rev, up_tag, up_commit, cfg_dig, lim, out_ev = sys.argv[8:14]
rows = [r for r in matrix["rows"] if r["track"] == track and r["profile"] == profile and r["topology"] == topo]
all_recs = []
for row in rows:
    rid = row["id"]
    recs = bench_vs_upstream.build_comparison_evidence(
        base_doc, cand_doc,
        claim_id=f"{rid}_{track.lower()}_{profile}",
        source_revision=src_rev, baseline_revision=up_tag,
        configuration_digest=cfg_dig, topology=topo, limitations=lim,
        baseline_raw_reference=sys.argv[3], raw_result_reference=sys.argv[4],
        profile=profile, headline_id=rid, baseline_kind="upstream", baseline_commit=up_commit,
    )
    matched = [r for r in recs if r["metric"] == row["field"]]
    if not matched:
        fld = row["field"]
        raise SystemExit(f"No metric {fld} generated for {rid}")
    all_recs.extend(matched)
pathlib.Path(out_ev).write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")
' "${SCRIPT_DIR}" "${HEADLINE_TOML}" "${OUT_DIR}/${track}_baseline.json" "${OUT_DIR}/${track}_candidate.json" \
      "${track}" "${PROFILE}" "${TOPOLOGY}" "${SRC_REV}" "${EFF_UPSTREAM_TAG}" "${EFF_UPSTREAM_COMMIT}" "${CFG_DIGEST}" \
      "Balanced A-B-B-A paired blocks on ${TOPOLOGY} (${PROFILE}); see gpu_pre/post.csv." "${OUT_DIR}/${track}.evidence.json"
    else
      python3 "${SCRIPT_DIR}/bench_vs_upstream.py" \
        --compare-runs "${OUT_DIR}/${track}_baseline.json" "${OUT_DIR}/${track}_candidate.json" \
        --claim-id "${CLAIM_STEM}" \
        "${HL_ARGS[@]}" \
        --profile "${PROFILE}" \
        --source-revision "${SRC_REV}" \
        --baseline-revision "${EFF_UPSTREAM_TAG}" \
        --baseline-kind "upstream" \
        --baseline-commit "${EFF_UPSTREAM_COMMIT}" \
        --configuration-digest "${CFG_DIGEST}" \
        --topology "${TOPOLOGY}" \
        --limitations "Balanced A-B-B-A paired blocks on ${TOPOLOGY} (${PROFILE}); see gpu_pre/post.csv." \
        --emit-evidence "${OUT_DIR}/${track}.evidence.json"
    fi
  else
    EXTRA_B=()
    [[ -n "${RDP_MODEL}" ]] && EXTRA_B+=(--rdp-model "${RDP_MODEL}")
    [[ -n "${EXPECTED_RDP_DIGEST16}" ]] && EXTRA_B+=(--expected-rdp-digest16 "${EXPECTED_RDP_DIGEST16}")
    [[ -n "${DIRECT_URL}" ]] && EXTRA_B+=(--direct-url "${DIRECT_URL}")
    [[ -n "${ROUTER_ADMIN_URL}" ]] && EXTRA_B+=(--router-admin-url "${ROUTER_ADMIN_URL}")
    python3 "${SCRIPT_DIR}/bench_vs_upstream.py" \
      --track "${track}" \
      --url "${CANDIDATE_URL}" \
      --model "${MODEL}" \
      --repeats "${REPEATS}" \
      --concurrency "${EFF_CONC}" \
      --prompt-tokens "${PROMPT_TOKENS}" \
      --max-tokens "${MAX_TOKENS}" \
      --workload-seed "${WORKLOAD_SEED}" \
      "${AUTH_ARGS[@]}" \
      "${DIRECT_AUTH_ARGS[@]}" \
      "${ROUTER_CP_ARGS[@]}" \
      "${EXTRA_B[@]}" \
      --out "${OUT_DIR}/${track}_candidate.json"
  fi
done

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw --format=csv > "${OUT_DIR}/gpu_post.csv" || true
fi

python3 "${SCRIPT_DIR}/render_tables.py" --results-dir "${OUT_DIR}" --check
python3 "${SCRIPT_DIR}/render_tables.py" --results-dir "${OUT_DIR}" > "${OUT_DIR}/SUMMARY.md"
echo "Benchmark run complete. Summary written to ${OUT_DIR}/SUMMARY.md"
