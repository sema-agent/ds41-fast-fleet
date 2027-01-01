## Summary

- What changed and why:
- Upstream base impact (reproduces on vanilla `knapcio/ds41-fast v0.22.1`? Yes/No):

## Three-Question Engineering Check

1. **Operator Usability:** Configuration is declarative, fail-closed on invalid inputs, documented, and reversible.
2. **Numerical & Performance Contract:** State numerical tier impact (`none` / `strict-cold` / `strict-decode-reuse` / `low-ttft-ced128`) and attach paired evidence or host tests.
3. **Operational Telemetry:** Machine-readable signals exposed without leaking prompt content or secrets.

## Verification Checklist

- [ ] `python3 deploy/test_ds_fleet.py`
- [ ] `python3 benchmarks/test_benchmarks.py`
- [ ] `python3 benchmarks/make_synthetic_rdp.py --self-test`
- [ ] `python3 scripts/check_public_hygiene.py --git-history`
- [ ] `(cd router && cargo test --locked)`
- [ ] `benchmarks/render_tables.py --check`
- [ ] Eligible for upstream cherry-pick PR to `knapcio/ds41-fast`? (Yes / No)
