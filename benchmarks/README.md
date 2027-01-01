# Reproducible Verification & Upstream Comparison Suite

This directory provides a self-contained, zero-external-dependency Python 3.11+ benchmark and verification suite comparing this release against vanilla upstream `knapcio/ds41-fast v0.22.1` on identical hardware, weights, workloads, and clock/thermal conditions.

## Tracks

| Track | Script | What It Verifies |
| :--- | :--- | :--- |
| `T0` | `verify_parity.py` | Greedy `K=5` vs `K=0` structured parity (with live `worker_instance_id`, `X-DS-Worker-Instance`, `rdp_selector_contract == 2`, and 15-field static switch checks against `[t0_profiles.<profile>]` in `headline.toml`), filtered sampling, RDP `λ=0`/`λ=1` isolation, multimodal reuse above 4,096 tokens + modified-image / `vision_disabled` handling |
| `T1` | `bench_vs_upstream.py --track T1` | Cold prefill TTFT, authoritative `usage` decode tok/s reconstructed from integer-nanosecond timestamps (`start_mono_ns`, `first_tok_offset_ns`, `end_offset_ns`, `tok_offset_ns`), and `max_inter_chunk_latency_ns` |
| `T2` | `bench_vs_upstream.py --track T2` | Multi-turn continuation TTFT and decode-checkpoint reuse preserving both Turn 1 cold and Turn 2 warm metrics |
| `T3` | `bench_vs_upstream.py --track T3` | Concurrent mixed-resolution (`544x544` / `1024x1024`) multimodal workload |
| `T4` | `bench_vs_upstream.py --track T4` | Paired A-B-B-A baseline vs `--rdp-model` overhead & divergence check (`NOT RUN` exit 2 if `--rdp-model` omitted) |
| `T5` | `bench_vs_upstream.py --track T5` | Concurrent streams (`C=4/8/16/32`) request-only integer-ns wall-interval aggregate output tok/s, `p50/p95/p99` TTFT, and `p95/p99` `max_inter_chunk_latency_ms` |
| `T6a` | `bench_vs_upstream.py --track T6a` | Paired A-B-B-A `--direct-url` (same release `ds41-serve` attested via `--candidate-pid`) vs `deepseek-router` (attested via `--router-pid`, `libsqlite3.so*`, same-host `net_ns`, cryptographic `X-DS-Worker-Instance` + `DecisionTrace.committed_worker_instance_id` & `selected_upstream_peer` binding) |
| `T6b` | `bench_vs_upstream.py --track T6b` | Router multi-ring admin telemetry verification correlated 1:1 via `X-DS-Decision-Seq: <run_id>:<req_seq>` and stable `/workers` `reg_gen` mapping (`NOT RUN` exit 2 if <2 workers or `--router-admin-url` omitted) |

## Synthetic & Conformance Helpers (Explicit Scope Boundaries)

- **`make_synthetic_rdp.py`**: Generates a valid `DSRDP001` binary adapter pack with deterministic full-rank orthonormal float32 weights across all ranks `k = 1..4` so anyone can test RDP loading, fail-closed checks, request isolation, and serving overhead without private weights. It does **not** measure alignment quality.
- **`mock_vision_encoder.py`**: Implements the TCP wire framing spoken by `front/src/external_vision.rs` (`id` probe + base64 PNG/JPEG batch -> deterministic finite BF16 rows). It validates protocol framing and external feature transport; it does **not** measure real ViT encoding latency or multimodal semantic accuracy.
- **`render_tables.py`**: Recursively validates `*.evidence.json` manifests (schema v1, strict integer-ns timestamp & token recomputation, matching `dataset_digest`, target-PID `/proc/<pid>/ns/net` + `listen_sockets` runtime attestations, hermetic 7-key sandbox `shared_native_closure` & `candidate_router_closure` provenance), renders Markdown tables with paired 95% confidence intervals, and enforces complete `H1`–`H6` + raw ordered `T0` reconstruction bound to one `candidate_build_manifest_sha256` via `--qualify-headline benchmarks/headline.toml`.

## Quick Offline Self-Test

```bash
python3 -W error -m unittest benchmarks/test_benchmarks.py
```

## Running a Balanced A-B-B-A Paired Comparison Against Upstream `v0.22.1`

Hermetic clean-archive builds run inside a private `0700` sandbox under a fixed 7-key environment (`PATH`, `HOME`, `CARGO_HOME`, `TMPDIR`, `CUDA_HOME`, `LANG`, `LC_ALL`). Candidate builds capture both the 2-step engine/frontend closure and the 3rd `deepseek-router` command (`--vendor-dir` for offline Cargo builds, or explicit `--allow-network-build`):

> **Prerequisite for `tp4-strict-decode-reuse`:** `benchmarks/headline.toml` sets `require_rdp_isolation = true` on `tp4-strict-decode-reuse` (and `tp4-low-ttft-ced128`), so canonical `T0` requires a configured RDP adapter alias (`--rdp-model <configured-rdp-alias>`, e.g., generated via `benchmarks/make_synthetic_rdp.py`). Omitting `--rdp-model` exits early with `INCOMPLETE` (exit `2`) on `T0.3_rdp_isolation`. Use `--profile tp4-strict-cold` when running without RDP.

```bash
# Write build manifests & artifacts outside the checkout so `git status --porcelain` stays clean.
python3 benchmarks/bench_vs_upstream.py \
  --write-baseline-build-manifest /tmp/ds41-bench-build/upstream_v0.22.1.manifest.json \
  --repo-dir /path/to/vanilla-ds41-fast-v0.22.1 \
  --baseline-revision v0.22.1 \
  --expected-baseline-commit 9812e0dacb17baf688a02325749a48e6a8707e03

python3 benchmarks/bench_vs_upstream.py \
  --write-candidate-build-manifest /tmp/ds41-bench-build/candidate.manifest.json \
  --repo-dir . \
  --allow-network-build

benchmarks/run_vs_upstream.sh \
  --baseline-url http://127.0.0.1:8198 \
  --baseline-build-manifest /tmp/ds41-bench-build/upstream_v0.22.1.manifest.json \
  --baseline-pid <baseline_rank0_pid> \
  --candidate-url http://127.0.0.1:8199 \
  --candidate-build-manifest /tmp/ds41-bench-build/candidate.manifest.json \
  --candidate-pid <candidate_rank0_pid> \
  --ref-k0-url http://127.0.0.1:8197 \
  --rdp-model <configured-rdp-alias> \
  --out-dir benchmarks/results/tp4-paired \
  --topology tp4-switched \
  --profile tp4-strict-decode-reuse

# Paired H6 (direct vs router) also binds live router PID + libsqlite3.so* + same-host net_ns:
benchmarks/run_vs_upstream.sh \
  --direct-url http://127.0.0.1:8199 \
  --candidate-url http://127.0.0.1:30000 \
  --candidate-build-manifest /tmp/ds41-bench-build/candidate.manifest.json \
  --candidate-pid <direct_rank0_pid> \
  --router-pid <router_pid> \
  --router-admin-url http://127.0.0.1:29000 \
  --out-dir benchmarks/results/tp4-router \
  --topology tp4-switched \
  --profile tp4-strict-decode-reuse \
  --tracks "T6a"
```

For quick diagnostic runs without a `K=0` reference endpoint, pass `--diagnostic-skip-k0` (the output `T0_parity.json` explicitly records `"qualification_mode": "custom_diagnostic"` rather than `"canonical_profile"`, so `--qualify-headline` continues to fail closed).
