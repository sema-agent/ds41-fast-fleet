# Upstream Relationship & Cherry-Pick Index

`sema-agent/ds41-fast-fleet` is an independent, MIT-licensed downstream fleet distribution built directly on top of [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast).

## 1. Upstream Base Provenance

- **Upstream repository:** <https://github.com/knapcio/ds41-fast>
- **Upstream tag:** `v0.22.1`
- **Upstream commit:** `9812e0dacb17baf688a02325749a48e6a8707e03` (annotated tag object `72c0a8dd7c0d559c693774fa6290b66d1eb9ce77`)
- **Ancestry verification:**
  ```bash
  git merge-base --is-ancestor 9812e0dacb17baf688a02325749a48e6a8707e03 HEAD
  ```
- **License:** MIT on top of MIT. All base engine authorship and Git history from `knapcio/ds41-fast` is preserved verbatim.

## 2. Atomic Patch Structure (Cherry-Pick Friendly)

All additions above `v0.22.1` are structured into scoped, reviewable layers with zero modifications to upstream `v0.22.1`'s 0-ULP math kernels (`128` active slots, `wide_verify K<=191`, `35c_kept_end`, geometric `l20_ckpt`, `DS41_WAITLIST`, `DS41_IDX_SPLIT`):

| Layer | Scope | Key Paths | Offline Verification |
| :--- | :--- | :--- | :--- |
| 1. `feat(engine,front)` | Persistent multimodal NVMe-KV v3 (`DS41_NVME_KV_IMAGES`, online `extend()`), ABI v7 `DiskImageSpool` (128 imgs / 131K tokens) + external vision TCP offload, zero-restart runtime RDP (`DSRDP001`, `:nsfw`, `EX_CONFIG 78`), `/health/load` v2 UMA `host_credit`, `admin.sock`, streaming `LoopGuard`, `body_budget`, `rank_status`, `fwd_guard` | `include/`, `src/`, `kernels/`, `front/`, `tests/`, `Makefile` | `make test-host` & `(cd front && cargo test --bin ds41-serve)` |
| 2. `feat(router)` | Standalone MIT Rust multi-ring prefix-locality & UMA-memory-aware router + loopback `dr-admin.py` | `router/` | `(cd router && cargo test --locked)` |
| 3. `feat(deploy)` | Zero-dependency Python 3.11+ declarative fleet deployer, recovery guard, profile registry, strict fault-injection tests | `deploy/` | `python3 deploy/test_ds_fleet.py` |
| 4. `feat(benchmarks,docs)` | Balanced A-B-B-A paired comparison suite (`T0–T6b`), synthetic `k=1..4` RDP generator, conformance vision mock, 4× GB10 hardware benchmarks, CI & hygiene gate | `benchmarks/`, `docs/`, `README.md`, `scripts/check_public_hygiene.py`, `.github/` | `python3 benchmarks/test_benchmarks.py` & `python3 scripts/check_public_hygiene.py --git-history` |

## 3. Sync Policy & Bug Routing

- **Upstream sync target:** Review new `knapcio/ds41-fast` releases within 14 days (target, not SLA), re-run 4× GB10 parity & performance guards, and publish explicit upgrade impact notes.
- **Generic fixes go upstream first:** Any bug that reproduces on vanilla `knapcio/ds41-fast v0.22.1` should be reported or submitted upstream. Bugs specific to `ds41-fast-fleet` additions (`router/`, `deploy/`, multimodal NVMe-KV v3, `DiskImageSpool`, external vision, `LoopGuard`, runtime RDP) should be opened in this repository.
- **Upstream cherry-picks welcome:** Maintainers of `knapcio/ds41-fast` are welcome to cherry-pick any commit directly under MIT, or request an isolated upstream PR.
