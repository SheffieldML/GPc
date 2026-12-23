# CIP-0066 Phase 1: `lq` benchmark gate (provisional)

REQ-0007 gate for the planned `lq` sparse default ([CIP-0066](../../cip/cip0066.md)). Protocol is CIP-0013: q=2, N=10000, M=200, one BLAS thread, parameters perturbed every rep, 7 reps (median), log-likelihood gate against GPy before timings count. Every row below passed the likelihood gate.

**Provisional.** These runs were taken on 2026-12-23 on an Apple M2 (8 cores) on battery with macOS Low Power Mode on (`pmset -g`: `lowpowermode 1`). Absolute timings are about 3× slower than the 2026-11-22 CIP-0056 run and repeat runs vary by up to ±30%. The gate must be re-run on AC power with Low Power Mode off before the REQ-0007 outcome is final.

Re-run (from the repo root, one thread):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# GPy main (1.20.0.dev0), lq and stable
python bench/run_bench.py --kinds dtcvar,fitc --N 10000 --M 200 --reps 7 \
  --sparse-linalg lq --gpy-sparse-linalg lq --out bench/cip0066_lq/<date>_..._gpclq_gpy120lq.csv
# GPy 1.16.1 continuity row (omit --gpy-sparse-linalg)
/tmp/gpy116/bin/python bench/run_bench.py --kinds dtcvar,fitc --N 10000 --M 200 --reps 7 \
  --sparse-linalg lq --out bench/cip0066_lq/<date>_..._gpclq_gpy1161.csv
```

## Results (median ms; ratio = `gpc` / GPy)

| `gpc` mode | GPy | VarDTC `gpc` | VarDTC GPy | VarDTC ratio | FITC `gpc` | FITC GPy | FITC ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `lq` | 1.20 `lq` (gate) | 844 | 434 | **1.95** | 737 | 584 | **1.26** |
| `lq` | 1.20 `stable` | 679 | 280 | 2.42 | 676 | 414 | 1.64 |
| `lq` | 1.16.1 `stable` | 896 | 272 | 3.29 | 844 | 290 | 2.91 |
| `stable` | 1.20 `lq` | 224 | 339 | 0.66 | 285 | 347 | 0.82 |
| `stable` | 1.20 `stable` | 209 | 275 | 0.76 | 287 | 257 | 1.12 |
| `stable` | 1.16.1 `stable` | 236 | 226 | 1.05 | 372 | 248 | 1.50 |

## Reading

- **Gate (`gpc lq` vs GPy 1.20 `lq`, bar 1.3×): VarDTC fails (≈2.0×), FITC passes narrowly (≈1.3×).** Earlier repeats on the same machine gave VarDTC 2.13 / 2.43 and FITC 1.55 / 1.64, so FITC is at the bar, not safely inside it.
- The gap is in `gpc`'s LQ path, not the protocol: `gpc lq` is 3–4× slower than `gpc stable`, while GPy's `lq` costs only about 1.2–1.5× its own `stable`.
- `gpc stable` stays inside the bar against every GPy row, as CIP-0056 found.
- The `numerical_stability/` suite passes identically under `stable` and `lq` (78 passed, 0 failed, 3 xfailed); the only trend difference is `sparse_dtc_fd_grad_relerr` 9.6e-8 → 1.5e-7. Run with `python3 numerical_stability/compare_sparse_modes.py --modes stable,lq`.

## Files

`2026-12-23_q2_sparse_N10000_M200_gpc<mode>_gpy<version><mode>.csv`; columns `gpy_version` and `gpy_sparse_linalg` record which GPy path was timed.
