# Numerical & Equivalence Contract

This release makes explicit, machine-checked distinctions between **strict 0-ULP bit-exact modes**, **within-path speculative equivalence**, and **opt-in bounded SWA replay**. No relaxed mode is ever labeled "0-ULP" or "cold-prefill bit-identical".

```mermaid
flowchart TD
  Q1{"Must a resumed session be bit-identical to a stateless cold prefill?"}
  Q1 -->|Yes| P1["tp4-strict-cold (0-ULP reference, reuse_exact=1)"]
  Q1 -->|No| Q2{"Accept a separately labeled opt-in tier for lowest short-continuation TTFT on TP4?"}
  Q2 -->|No| P2["tp4-strict-decode-reuse (default, K=5==K=0 within path)"]
  Q2 -->|Yes| P3["tp4-low-ttft-ced128 (opt-in, math_prov_sig=0x1, isolated cache)"]
```

## 1. Three-Tier Equivalence Matrix

| Property | `tp4-strict-cold` | `tp4-strict-decode-reuse` | `tp4-low-ttft-ced128` |
| :--- | :--- | :--- | :--- |
| `DS41_PREFIX_REUSE_DECODE_CKPT` | `0` | `1` | `1` |
| `DS41_CED_REPLAY_128` | `0` | `0` | `1` |
| `math_prov_sig` | `0x0` | `0x0` | `0x1` |
| Speculative `K=5` vs `K=0` (same path) | **Strict 0-ULP** | **Strict 0-ULP** | **Strict 0-ULP (within replay-128 path)** |
| Batch invariance (`C=1` vs `C=N`) | **Exact (`BINV=1`)** | **Exact (`BINV=1`)** | **Exact within replay-128 path** |
| Filtered sampling (`DS41_FILTER_SHORTLIST=1`) | **Strict 0-ULP** | **Strict 0-ULP** | **Strict 0-ULP** |
| Multi-turn reuse vs fresh cold prefill | **Strict 0-ULP (`reuse_exact=1`)** | **Within-path exact (`reuse_exact=0` vs cold prefill)** | **NOT bit-exact vs replay-off** |
| `L0..L19` encoder & global KV (`L0`/`L20`) | Exact | Exact | **Exact (unchanged from replay-off)** |
| `L20..L39` decoder SWA replay window | Exact full replay | Exact full replay | Bounded 128-row tail replay |
| NVMe-KV cache compatibility | `strict-cold-v1` | `strict-decode-reuse-v1` | `ced128-v1` (isolated) |

## 2. Why `DS41_PREFIX_REUSE_DECODE_CKPT=1` Sets `reuse_exact=0`

When `DS41_PREFIX_REUSE_DECODE_CKPT=1` (and optionally `DS41_PREFIX_REUSE_DECODE_CKPT_IMAGES=1`) is enabled:

1. At the end of a generated assistant answer, the engine snapshots the exact decode-step KV and recurrent/mHC state as a reusable checkpoint.
2. When the next conversation turn appends a user message without altering the prior history, the engine resumes directly from that decode checkpoint instead of re-prefilling the entire prior assistant answer through the batched prefill kernels.
3. Because single-step decode matrix multiplications and batched prefill matrix multiplications accumulate BF16/FP32 partial sums in different tile orders, the resumed state differs at the floating-point rounding level from a fresh cold prefill of the concatenated transcript (`reuse_exact=0`).
4. **Within the decode-reuse path itself**, speculative decoding (`K=5` vs `K=0`), filtered sampling (`DS41_FILTER_SHORTLIST=1`), and batch invariance remain strictly exact.

If your application requires strict bit-for-bit equality between a resumed multi-turn session and a stateless cold prefill, select `tp4-strict-cold` (`DS41_PREFIX_REUSE_DECODE_CKPT=0`).

## 3. Why `DS41_CED_REPLAY_128=1` Is Opt-In Only

`DS41_CED_REPLAY_128=1` eliminates ~1,100-row decoder SWA replay overhead on TP=4 short continuations by capping the `L20..L39` sliding-window replay horizon to 128 rows:

- **What stays identical:** Encoder layers `L0..L19`, global attention KV/index state (`L0`/`L20`), and all `DS41_CED_REPLAY_128=0` execution paths are completely untouched.
- **What changes:** `L20..L39` decoder SWA layers attend over the bounded 128-row tail during checkpoint resume rather than replaying the wider window. Outputs are **not** bit-identical to `DS41_CED_REPLAY_128=0`.
- **Provenance & cache isolation:** Enabling `DS41_CED_REPLAY_128=1` sets `math_prov_sig=0x1` in startup agreement and NVMe-KV cache compatibility metadata, preventing silent cross-mode cache contamination. `deploy/ds_fleet.py` automatically isolates each profile's NVMe-KV directory under `<base_dir>/<cache_compat_namespace>/`.

## 4. Verification Commands

Run offline host parity suites and live Track `T0` checks before qualifying any deployment:

```bash
# Offline C++ host tests (build machine / GB10)
make -j8 test-host

# Live Track T0 verification against candidate (and optional K=0 reference)
python3 benchmarks/verify_parity.py \
  --url http://127.0.0.1:8199 \
  --ref-k0-url http://127.0.0.1:8198 \
  --model deepseek-v4.1-flash-1214
```
