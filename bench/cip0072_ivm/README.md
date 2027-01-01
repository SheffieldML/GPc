# CIP-0072: IVM selection before and after the speed fixes

Time to select M points from N=10,000, in milliseconds (wall clock, best of all repeats in four alternating runs):

| q | M | Before | After | Speed-up |
|---|---|---|---|---|
| 2 | 50 | 201 | 52 | 3.9 |
| 2 | 500 | 2,457 | 752 | 3.3 |
| 20 | 50 | 217 | 55 | 4.0 |
| 20 | 500 | 2,535 | 734 | 3.5 |
| 100 | 50 | 295 | 59 | 5.0 |
| 100 | 500 | 3,559 | 853 | 4.2 |

The active sets are identical, and a sum over 200 latent means agrees to all 12 digits printed.

`CPpa` and `CSparsePpa` share the change to `CNoise::getNuG`:

- **`CSparsePpa`**, N=10,000, M=50: an E-step goes from 17.4 to 13.6 ms
- **`CPpa`**, N=1,000: no measurable change. The fix can save about 0.3 ms of a step that takes about 300 ms, and the differences between runs are larger than that

RBF with White kernel, probit likelihood, entropy selection. Apple M2, one thread, GCC 16 `-O3`, Homebrew OpenBLAS. Other jobs were running on the machine, so single runs vary by up to about 60%; see the [full output](./results_2027-01-01_m2.txt).

## The cost of `expected`

Phase 2 adds the `expected` criterion, which scores both labels for every point. Selection takes 1.3 to 1.8 times as long as with `entropy` (milliseconds, best of nine alternating runs):

| q | M | `entropy` | `expected` | Ratio |
|---|---|---|---|---|
| 2 | 50 | 31 | 56 | 1.8 |
| 2 | 500 | 560 | 776 | 1.4 |
| 20 | 50 | 32 | 49 | 1.5 |
| 20 | 500 | 556 | 728 | 1.3 |
| 100 | 50 | 37 | 55 | 1.5 |
| 100 | 500 | 651 | 851 | 1.3 |

The machine was quieter than for the first table, so compare times only within a table. Other jobs still caused large variation between runs: see the [full output](./results_expected_2027-01-01_m2.txt).

## Running it

Build against each version of the library (here with Homebrew OpenBLAS; change the paths to suit):

```bash
g++ -O3 -std=c++17 -DNDEBUG -DGPC_CHECKS=0 -I. bench/cip0072_ivm/time_selection.cpp build/libgp.a build/libgp_fortran.a -lopenblas -lgfortran -o time_selection
g++ -O3 -std=c++17 -DNDEBUG -DGPC_CHECKS=0 -DPPA -I. bench/cip0072_ivm/time_selection.cpp CPpa.cpp CSparsePpa.cpp build/libgp.a build/libgp_fortran.a -lopenblas -lgfortran -o time_ppa
```

Add `-DCRITERION=EXPECTED` to the first command to time `expected`.
