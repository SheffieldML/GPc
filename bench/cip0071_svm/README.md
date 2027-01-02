# CIP-0071: `gpc.SVM` against `SVC` and `gpc.IVM`

```bash
python compare_svc.py time 2 1000 5000 10000   # q, then N...
python compare_svc.py compound 2 2000
python compare_svc.py ivm 2 5000
```

Needs `gpc` and scikit-learn. Full tables: [`results_2027-01-01_m2.txt`](./results_2027-01-01_m2.txt).

## Against `SVC`

Training time as a fraction of `SVC`'s (below 1 is faster). Each range covers three problems: clean labels with `C=1`, and 20% flipped labels with `C=1` and `C=10`.

| N | q=2 | q=20 | q=100 |
|---|---|---|---|
| 1,000 | 0.52 to 0.63 | 0.55 to 0.70 | 0.76 to 0.81 |
| 5,000 | 0.50 to 0.57 | 0.50 to 0.71 | 0.75 to 0.84 |
| 10,000 | 0.43 to 0.59 | 0.45 to 0.65 | 0.78 to 0.94 |

- The dual objectives agree to a relative 2e-7 or better. The script stops if they differ by more than 2e-5
- Prediction takes 0.12 to 0.19 of `SVC`'s time
- A sum of RBF, Matérn 3/2 and White takes 0.38 (q=2) and 0.67 (q=20) of the time of `SVC` with a precomputed kernel, N=2,000. The `SVC` time includes computing the kernel with `Kern.K`

## Against `gpc.IVM`

Same RBF kernel, parameters not learnt, N=5,000, q=2. The error is against the true boundary, as the mean over five training sets. Full output: [`ivm_2027-01-02_m2.txt`](./ivm_2027-01-02_m2.txt).

| Model | Fit (s) | Predict 5,000 (s) | Error, clean labels | Error, 10% flipped |
|---|---|---|---|---|
| `gpc.SVM`, `C` from 3 values | 0.05 / 0.21 | 0.004 / 0.03 | 0.004 | 0.008 |
| `gpc.IVM` entropy, M=50 | 0.02 | 0.004 | 0.019 | 0.595 |
| `gpc.IVM` entropy, M=200 | 0.08 | 0.02 | 0.005 | 0.500 |
| `gpc.IVM` entropy, M=500 | 0.26 | 0.09 | 0.003 | 0.388 |
| `gpc.IVM` expected, M=50 | 0.03 | 0.004 | 0.029 | 0.104 |
| `gpc.IVM` expected, M=200 | 0.13 | 0.02 | 0.010 | 0.014 |
| `gpc.IVM` expected, M=500 | 0.40 | 0.09 | 0.004 | 0.005 |
| `gpc.IVM` random, M=50 | 0.02 | 0.004 | 0.033 | 0.058 |
| `gpc.IVM` random, M=200 | 0.08 | 0.02 | 0.018 | 0.026 |
| `gpc.IVM` random, M=500 | 0.27 | 0.09 | 0.013 | 0.024 |

The SVM's two times are for clean and flipped labels. Its fit time covers all three values of `C`. Times are the best of the five training sets.

- **With enough points, the IVM matches the SVM.** At M=500, `expected` has an error of 0.004 on clean labels and 0.005 with flips, against 0.004 and 0.008. It also gives probabilities, but takes about twice as long to fit with flipped labels
- **The default `entropy` criterion fails with flipped labels,** because mislabelled points look the most informative. `expected` ([CIP-0072](../../cip/cip0072.md)) and `random` do not seek them out
- The kernel parameters suit this problem. When they have to be learnt, more points are needed: see [Choosing how the IVM selects its points](../../docs/tutorials/ivm_selection.md)

## Conditions and limits

Apple M2, one thread, 200 MB cache, tolerance 1e-3; scikit-learn 1.10.0; GCC 16 `-O3`, Homebrew OpenBLAS. Times are CPU seconds, best of at least two interleaved repeats (the best of five training sets for the comparison with the IVM), because other jobs were running on the machine. Synthetic data only, and not yet repeated on Linux.
