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

Same RBF kernel, parameters not learnt, N=5,000, q=2. The error is against the true boundary.

| Model | Fit (s) | Predict 5,000 (s) | Error, clean labels | Error, 10% flipped |
|---|---|---|---|---|
| `gpc.SVM`, `C` from 3 values | 0.09 / 0.39 | 0.02 / 0.06 | 0.005 | 0.010 |
| `gpc.IVM` entropy, M=50 | 0.08 | 0.007 | 0.024 | 0.512 |
| `gpc.IVM` entropy, M=200 | 0.34 | 0.04 | 0.005 | 0.471 |
| `gpc.IVM` entropy, M=500 | 1.07 | 0.15 | 0.005 | 0.281 |
| `gpc.IVM` random, M=50 | 0.08 | 0.007 | 0.036 | 0.111 |
| `gpc.IVM` random, M=200 | 0.34 | 0.04 | 0.007 | 0.028 |
| `gpc.IVM` random, M=500 | 1.07 | 0.15 | 0.015 | 0.017 |

The SVM's two times are for clean and flipped labels. Its fit time covers all three values of `C`.

- On clean labels the two agree. The IVM needs fewer points for prediction, and gives probabilities
- With flipped labels, the default entropy criterion does badly here: mislabelled points look the most informative, so it selects them. In a separate check at N=1,000, they were 18 of 50 active points, against 10% of the data. Random selection does not have this problem

## Conditions and limits

Apple M2, one thread, 200 MB cache, tolerance 1e-3; scikit-learn 1.10.0; GCC 16 `-O3`, Homebrew OpenBLAS. Times are CPU seconds, best of at least two interleaved repeats (the IVM rows are single runs), because other jobs were running on the machine. Synthetic data only, and not yet repeated on Linux.
