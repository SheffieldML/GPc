# CIP-0056 close — shipped default `sparse_linalg=stable`

## Decision (2026-12-13)

Ship **StableFactor** as the default inducing-side factorisation. Keep **LQ**
opt-in (`--sparse-linalg lq` / `sparse_linalg="lq"`).

CIP-0013 already delivered the LQ hot-path cleanups (lazy `dorglq`, no Legacy
`A`/`Ainv` on the whitened path, `K_uf` reuse, bulk `mapR2ToK`). The residual
gap vs GPy is LQ arithmetic itself. Honest 2026-11-22 cache-busting numbers:

| Mode | VarDTC N=10k M=200 | FITC N=10k M=200 |
|------|-------------------:|-----------------:|
| GPy | 170 ms | 168 ms |
| GPc `stable` | 121 ms (**0.72×**) | 161 ms (**0.96×**) |
| GPc `lq` | 331 ms (**2.13×**) | 351 ms (**2.11×**) |

Source CSVs (unchanged protocol):  
[`../cip0013_close/2026-11-22_q2_sparse_N10000_M200_stable.csv`](../cip0013_close/2026-11-22_q2_sparse_N10000_M200_stable.csv),  
[`../cip0013_close/2026-11-22_q2_sparse_N10000_M200_lq.csv`](../cip0013_close/2026-11-22_q2_sparse_N10000_M200_lq.csv),  
full narrative in [`../cip0013_close/README.md`](../cip0013_close/README.md).

Full GP on the same rebench stays ahead of GPy (0.67–0.91×).

## REQ-0007

On the **shipped default** (`stable`), VarDTC and FITC are ≤1.3× GPy on the
published q=2, one-thread protocol. Criterion Validated via CIP-0056.
