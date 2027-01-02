# CIP-0068 Phase 0: single precision by stage

Evidence for [CIP-0068](../../cip/cip0068.md): what single precision (FP32) would gain in speed and cost in accuracy, for each stage of a sparse GP. The library is not changed. Results are in [`results/`](./results/README.md) for the M2 and [`results/2027-01-01_ubuntu.md`](./results/2027-01-01_ubuntu.md) for Ubuntu.

## How it works

GPc stores and calculates in double (FP64). [`precBlas.cpp`](./precBlas.cpp) wraps the BLAS and LAPACK routines used in the sparse paths. For `benchPrecision` only, `CMatrix.cpp` and `CLQAdjoint.cpp` are compiled a second time so that they call the wrappers. A wrapper either passes the call through or converts the inputs, calls the single-precision routine and converts back. Conversions are timed separately, because a mixed mode in `CMatrix` would have to pay for them.

| Stage | Calls |
|---|---|
| kernel | `K_uf`, including its distances (`stageKern.h`) |
| solve | triangular solves with a data dimension |
| product | SYRK, GEMM, SYMM and GEMV with a data dimension |
| factor | everything that is M by M, and the LQ factorisation |

`K_uu` is always evaluated in double.

## Running it

```bash
make RELEASE=1 bench-precision
./benchPrecision check                       # which calls were redirected
./benchPrecision speed [passes]
./benchPrecision accuracy
./benchPrecision svgp 1d 0.1 1e-6 3 1500     # problem, noise sd, jitter, seeds, steps
python3 bench/precision/svgp_table.py LOG... # table and decision rule for svgp logs
```

It sets one BLAS thread itself. In CI, [`bench-precision.yml`](../../.github/workflows/bench-precision.yml) runs `check` and `accuracy`, which can fail, and `speed`, which only warns. The SVGP runs need a manual start (`workflow_dispatch`).

## What can fail

- **Redirection.** With every stage in double the wrappers match plain BLAS bit for bit. With a stage in single, the calls redirected are that stage's and no others, for `CGp` DTCVAR and for `CSvgp` with both `natgrad_linalg` modes.
- **FP64 accuracy.** Bound within a relative 1e-10 and gradients within 1e-9 of [`reference.h`](./reference.h), an independent calculation with forward-mode derivatives and no shared code, on data with full mantissas. The `legacy` factorisation forms explicit inverses and loses digits when `K_uu` is ill conditioned, so it is held to this only in the well-conditioned (`easy`) cases and reported in the `hard` ones.
- **FP32 product.** The bound is within 0.1 nats wherever the guard allows it.

The other FP32 results are reported against the CIP's limits, not enforced. No shipped code uses them, and some are known not to meet the limits.

With the rounding fault put back into `DTRANSR` (`B`, `C` and `D` left `REAL`), `accuracy` exits with an error: gradients of every path except `legacy`, which does not use that transpose, are wrong by about 1e-6.
