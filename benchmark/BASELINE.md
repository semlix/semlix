# semlix performance baseline

Reference numbers for the **core (pure-Python Whoosh) engine**, captured before
any PERFORMANCE.md optimization work. Re-run after each phase and append the new
block so deltas are visible.

**How to reproduce** (from the repo root):

```bash
python benchmark/bench_core.py --runs 5 --out BASELINE.md
```

Dataset: `benchmark/reuters21578.txt.gz` (498 documents — small; good for a fast,
deterministic signal, not for absolute throughput claims). For heavier runs use
the `enron.py` / `marc21.py` specs or a larger corpus. Numbers are
machine-dependent — only compare blocks captured on the **same** machine.

> ⚠️ Latent bug found while running this: `src/semlix/codec/whoosh3.py:1120`
> uses `elif fixedsize is 0:` (`is` with an int literal). Fix during the
> modernization phase.

---

## semlix core baseline — 2026-06-04 08:33:02

| metric | value |
|---|---|
| semlix version | 3.1.0 |
| python | 3.12.3 |
| documents indexed | 498 |
| index time | 0.35 s |
| **indexing throughput** | **1436 docs/s** |
| queries run | 65 |
| query latency p50 | 0.303 ms |
| query latency p95 | 0.612 ms |
| query latency p99 | 12.272 ms |
| query latency mean | 0.506 ms |
| peak RSS | 42.5 MiB |
## semlix core baseline — 2026-06-04 09:10:18

| metric | value |
|---|---|
| semlix version | 3.1.0 |
| python | 3.12.3 |
| documents indexed | 498 |
| index time | 0.34 s |
| **indexing throughput** | **1471 docs/s** |
| queries run | 65 |
| query latency p50 | 0.297 ms |
| query latency p95 | 0.578 ms |
| query latency p99 | 1.351 ms |
| query latency mean | 0.330 ms |
| peak RSS | 37.3 MiB |

## semlix core baseline — 2026-06-04 09:17:00

| metric | value |
|---|---|
| semlix version | 3.1.0 |
| python | 3.12.3 |
| documents indexed | 498 |
| index time | 0.33 s |
| **indexing throughput** | **1516 docs/s** |
| queries run | 65 |
| query latency p50 | 0.290 ms |
| query latency p95 | 0.574 ms |
| query latency p99 | 1.367 ms |
| query latency mean | 0.326 ms |
| peak RSS | 37.3 MiB |

