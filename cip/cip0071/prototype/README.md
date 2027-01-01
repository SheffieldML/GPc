# CIP-0071 prototype: SVM on GPc kernels

An experiment, not part of `libgp`. It trains a binary SVM on a `CKern` and compares it with scikit-learn's `SVC`.

- `svm_smo.h`: solver, row cache and kernel rows. New code for the algorithm LIBSVM uses (Fan, Chen and Lin, 2005; Chang and Lin, 2011). Its structure and several details, such as when to restore shrunk points, follow LIBSVM's implementation
- `LIBSVM_COPYRIGHT`: LIBSVM's notice, kept for that reason
- `svm_capi.cpp`: C entry points for Python
- `compare_svc.py`: checks and timings
- `results_2027-01-01_m2.txt`: the full timing table

## Solutions

24 problems (RBF and Matérn 3/2, N of 500 and 1,500, q of 2, 20 and 100, `C` of 0.1, 1 and 100), each with default settings, without shrinking, with a minimal cache, and with element-wise rows:

- The dual objective agrees with `SVC` to a relative 2.3e-7 or better
- The KKT violation, evaluated separately in NumPy, is within the 1e-3 tolerance for both
- Decision values differ by at most 1e-2, and mostly by less than 2e-3

## Timings

Training time as a fraction of `SVC`'s (below 1 is faster). Each range covers three problems: clean labels with `C=1`, and 20% flipped labels with `C=1` and `C=10`.

| N | q=2 | q=20 | q=100 |
|---|---|---|---|
| 1,000 | 0.50 to 0.78 | 0.65 to 0.85 | 0.71 to 0.81 |
| 5,000 | 0.60 to 0.70 | 0.66 to 0.86 | 0.60 to 0.83 |
| 10,000 | 0.68 to 0.72 | 0.69 to 0.70 | 0.87 to 0.93 |

- Prediction takes about a fifth to an eighth of `SVC`'s time
- With GPc's current element-wise rows, training takes up to 3.5× as long as `SVC`

Apple M2, one thread, RBF kernel, 200 MB cache, tolerance 1e-3; scikit-learn 1.10.0; GCC 16 `-O3 -fopenmp-simd`, Homebrew OpenBLAS. Times are CPU seconds, best of 2 to 7 interleaved repeats, because other jobs were running on the machine.

## Findings for the CIP

- **Rows need a start as well as a length.** After shrinking, a cached row is often partly filled, and only the rest should be computed.
- **Pair selection is worth vectorising.** It cut total time by up to about 30% at q=2 and N=5,000, with the same iterations.
- **Swaps are not always cheap.** They take about 40% of the time at N=10,000 and q=2, against the CIP's first expectation. The timer covers the cached rows, the data and the solver's arrays together.
- **The solver is small**: about 400 lines here, without multi-class, class weights or regression.

## Limits

Synthetic data, one machine and one thread. Elementary edge cases (one class, duplicated points) and compound or White kernels have not been tested.
