# Results: Apple M2, macOS, 2026-12-29

One thread, OpenBLAS 0.3.30, GCC 16.2, `RELEASE=1`. Method in [the README above](../README.md). Ubuntu results are in [`2027-01-01_ubuntu.md`](./2027-01-01_ubuntu.md).

**Load.** Other jobs shared the machine. Speeds are CPU time with the two precisions interleaved. Runs 4 to 6 (five passes) were taken as the one-minute load average fell to 24 to 30, and agree to about 1% in the N=10,000 rows; these are the main result. Runs 1 to 3 (six passes) had a load of 200 to 260 on 8 cores and took nearly three times longer in CPU time, and are kept as a cross-check. Accuracy does not depend on load.

## Speed

FP64 time over FP32 time for a whole evaluation with gradients: median (range) of five passes including conversions to and from FP32, then the median without them. RBF, 2 inputs. "All" adds the factorisations. The last column gives the medians for product and for kernel+product under heavy load.

| Case | FP64 ms | product | kernel+product | kernel+solve+product | all | Heavy load |
|---|---|---|---|---|---|---|
| DTCVAR N=1000 M=100 | 4 | 1.06 (1.06–1.06), 1.16 | 1.08 (1.07–1.08), 1.20 | 0.98 (0.97–0.98), 1.12 | 0.97 (0.96–0.97), 1.12 | 1.13, 1.18 |
| DTCVAR N=10000 M=200 | 101 | 1.17 (1.16–1.17), 1.26 | 1.18 (1.18–1.18), 1.31 | 1.15 (1.15–1.15), 1.32 | 1.15 (1.15–1.15), 1.32 | 1.23, 1.26 |
| DTCVAR N=10000 M=500 | 480 | 1.29 (1.29–1.29), 1.36 | 1.31 (1.30–1.32), 1.40 | 1.40 (1.40–1.41), 1.53 | 1.40 (1.40–1.41), 1.54 | 1.31, 1.33 |
| DTCVAR N=5000 M=1000 | 889 | 1.34 (1.33–1.34), 1.38 | 1.34 (1.34–1.35), 1.40 | 1.50 (1.49–1.50), 1.59 | 1.54 (1.53–1.54), 1.65 | 1.35, 1.35 |
| SVGP step, Gram, B=1000 M=100 | 9 | 1.07 (1.06–1.07), 1.15 | 1.11 (1.11–1.12), 1.25 | 0.99 (0.98–0.99), 1.15 | 0.98 (0.97–0.98), 1.15 | 1.10, 1.15 |
| SVGP step, Gram, B=1000 M=200 | 25 | 1.13 (1.13–1.14), 1.20 | 1.16 (1.16–1.16), 1.28 | 1.12 (1.12–1.12), 1.27 | 1.13 (1.12–1.13), 1.29 | 1.17, 1.21 |
| SVGP step, Gram, B=1000 M=500 | 126 | 1.23 (1.23–1.23), 1.27 | 1.25 (1.25–1.26), 1.32 | 1.31 (1.31–1.32), 1.42 | 1.31 (1.31–1.31), 1.44 | 1.25, 1.27 |
| SVGP step, LQ, B=1000 M=100 | 11 | 1.05 (1.05–1.05), 1.10 | 1.08 (1.08–1.08), 1.16 | 0.99 (0.98–0.99), 1.10 | 0.82 (0.82–0.83), 0.91 | 1.08, 1.10 |
| SVGP step, LQ, B=1000 M=200 | 32 | 1.10 (1.09–1.10), 1.14 | 1.12 (1.11–1.12), 1.19 | 1.08 (1.08–1.09), 1.19 | 1.02 (1.02–1.03), 1.13 | 1.12, 1.15 |
| SVGP step, LQ, B=1000 M=500 | 157 | 1.16 (1.16–1.16), 1.19 | 1.18 (1.17–1.18), 1.22 | 1.22 (1.21–1.22), 1.28 | 1.25 (1.25–1.25), 1.35 | 1.17, 1.17 |

Each stage alone: share of the FP64 time, speed-up with conversions, speed-up without.

| Case | kernel | solve | product | factor |
|---|---|---|---|---|
| DTCVAR N=1000 M=100 | 9%, 1.17, 1.51 | 30%, 0.76, 0.83 | 30%, 1.23, 1.79 | 9%, 0.90, 1.07 |
| DTCVAR N=10000 M=200 | 8%, 1.21, 1.61 | 32%, 0.93, 1.01 | 43%, 1.49, 1.94 | 1%, 1.18, 1.40 |
| DTCVAR N=10000 M=500 | 4%, 1.30, 1.72 | 30%, 1.20, 1.27 | 53%, 1.74, 1.99 | 2%, 0.92, 1.03 |
| DTCVAR N=5000 M=1000 | 2%, 1.28, 1.67 | 27%, 1.40, 1.47 | 56%, 1.80, 1.97 | 7%, 1.31, 1.46 |
| SVGP step, Gram, B=1000 M=100 | 21%, 1.17, 1.51 | 34%, 0.76, 0.83 | 29%, 1.30, 1.80 | 5%, 0.88, 1.05 |
| SVGP step, Gram, B=1000 M=200 | 14%, 1.19, 1.53 | 32%, 0.91, 0.99 | 36%, 1.49, 1.87 | 6%, 1.08, 1.29 |
| SVGP step, Gram, B=1000 M=500 | 7%, 1.23, 1.62 | 28%, 1.15, 1.23 | 44%, 1.73, 1.94 | 10%, 0.98, 1.10 |
| SVGP step, LQ, B=1000 M=100 | 16%, 1.17, 1.51 | 26%, 0.76, 0.83 | 19%, 1.31, 1.81 | 29%, 0.59, 0.61 |
| SVGP step, LQ, B=1000 M=200 | 11%, 1.19, 1.54 | 25%, 0.91, 1.00 | 25%, 1.51, 1.88 | 28%, 0.83, 0.86 |
| SVGP step, LQ, B=1000 M=500 | 6%, 1.23, 1.62 | 23%, 1.15, 1.23 | 32%, 1.74, 1.94 | 31%, 1.08, 1.13 |

At N=10,000 and M=500, kernel and product together are at the 1.3 threshold and the product alone just below it. At M=200 both miss it. An FP32 solve is slower than FP64 at M=200 once its conversions are counted. Logs: `2026-12-29_m2_speed_run1.md` to `run6.md`.

## Accuracy of the collapsed bound

DTCVAR with 2 inputs; RBF and Matérn-3/2; N of 500, 2,000 and 10,000; M of 50 and 200; lengthscale 0.1 and 0.5; noise sd 1, 0.3, 0.1 and 0.01. That is 96 settings for each jitter. A setting is "allowed" if the guard predicts an error below 0.1 nats, taking 7 times eta for the product and 50 times when the kernel is in FP32.

| Jitter | Stages in FP32 | Allowed | Bound off by more than 0.1 nats | Kernel and noise gradient off by more than 1e-4 | Any gradient off by more than 1e-4 | Worst error / eta |
|---|---|---|---|---|---|---|
| 0 | product | 64 | 0 | 14 | 22 | 5.27 |
| 0 | kernel | 40 | 4 | 10 | 35 | 15,000 |
| 0 | kernel+product | 40 | 4 | 10 | 35 | 15,000 |
| 0 | kernel+solve+product | 40 | 5 | 14 | 36 | 27,000 |
| 1e-6 | product | 64 | 0 | 3 | 21 | 5.04 |
| 1e-6 | kernel | 40 | 0 | 4 | 34 | 84.8 |
| 1e-6 | kernel+product | 40 | 0 | 4 | 34 | 87.3 |
| 1e-6 | kernel+solve+product | 40 | 0 | 8 | 36 | 88.7 |

GPc adds no jitter unless a factorisation fails, so jitter 0 is its default behaviour. The gradient failures for the product are mostly RBF, and with jitter most are in the gradient of the inducing inputs only. In the same run, double precision agreed with the independent reference on its four test cases. Log: `2026-12-29_m2_accuracy.txt`.

## SVGP

`CSvgp` on 50,000 points from an RBF GP, batch 1,000, 500 Adam steps, three minibatch seeds, M=60 (1-D) or 100 (2-D), inducing inputs fixed. Each entry compares a run with the FP64 run that saw the same minibatches. The CIP plans 1,500 steps, and CI uses that; 500 were used here because of the load.

| Problem | Noise sd | Jitter | Step | Between minibatch seeds, double | solve | solve+product | kernel+solve+product | all |
|---|---|---|---|---|---|---|---|---|
| 1d | 1 | 1e-04 | gram | 0.021 | 8.7e-11 | 1.6e-08 | 8.9e-06 | 0.04 |
| 1d | 1 | 1e-04 | lq | 0.021 | 1.5e-10 | 1.6e-10 | 8.8e-06 | 1e-05 |
| 1d | 1 | 1e-06 | gram | 0.021 | 1.2e-09 | 1.1e-09 | 0.00043 | 0.012 |
| 1d | 1 | 1e-06 | lq | 0.021 | 2e-09 | 1.4e-09 | 0.00042 | 0.0049 |
| 1d | 1 | 1e-08 | gram | 0.022 | 4.6e-08 | 2.2e-08 | 1.7 | 24 |
| 1d | 1 | 1e-08 | lq | 0.022 | 1.9e-08 | 9.6e-08 | 1.7 | 24 |
| 1d | 0.1 | 1e-04 | gram | 0.14 | 1e-07 | 0.0043 | 0.014 | 4e+02 |
| 1d | 0.1 | 1e-04 | lq | 0.14 | 8.6e-08 | 8.9e-08 | 0.012 | 0.014 (2 of 3 fail) |
| 1d | 0.1 | 1e-06 | gram | 0.2 | 2.6e-06 | 0.0003 | 0.1 | 66 |
| 1d | 0.1 | 1e-06 | lq | 0.2 | 1.5e-06 | 2.8e-06 | 0.1 | 2 |
| 1d | 0.1 | 1e-08 | gram | 0.21 | 2.4e-05 | 0.00011 | 2.1e+02 | 2.5e+03 |
| 1d | 0.1 | 1e-08 | lq | 0.21 | 4.7e-05 | 1.8e-05 | 2.1e+02 | 3e+03 |
| 1d | 0.01 | 1e-04 | gram | 1.4 | 0.00046 | fail | fail | fail |
| 1d | 0.01 | 1e-04 | lq | 1.4 | 0.00059 | 0.00034 | 27 | fail |
| 1d | 0.01 | 1e-06 | gram | 0.85 | 0.024 | fail | 8.7e+07 (2 of 3 fail) | 7.5e+03 |
| 1d | 0.01 | 1e-06 | lq | 0.85 | 0.023 | 0.023 | 89 | 4.8e+02 |
| 1d | 0.01 | 1e-08 | gram | 1.3 | 0.17 | 2.2e+02 | 1.7e+03 | 8.4e+04 |
| 1d | 0.01 | 1e-08 | lq | 1.3 | 0.15 | 0.14 | 1.7e+03 | 8.6e+04 |
| 2d | 1 | 1e-04 | gram | 0.034 | 5e-09 | 1.3e-08 | 2.6e-08 | 0.00051 |
| 2d | 1 | 1e-04 | lq | 0.034 | 6.6e-09 | 2.6e-09 | 1.9e-08 | 4.6e-06 |
| 2d | 1 | 1e-06 | gram | 0.032 | 2.3e-08 | 8.7e-08 | 1.3e-07 | 0.03 |
| 2d | 1 | 1e-06 | lq | 0.032 | 2.6e-08 | 2.2e-08 | 9.5e-08 | 0.026 |
| 2d | 1 | 1e-08 | gram | 0.025 | 3.8e-07 | 4.6e-07 | 0.0003 | 24 |
| 2d | 1 | 1e-08 | lq | 0.025 | 6.6e-07 | 6.4e-07 | 8.3e-05 | 23 |
| 2d | 0.1 | 1e-04 | gram | 0.17 | 2.7e-06 | 0.00012 | 0.00014 | 53 |
| 2d | 0.1 | 1e-04 | lq | 0.17 | 3.4e-06 | 2.6e-06 | 2.6e-05 | 0.00091 |
| 2d | 0.1 | 1e-06 | gram | 0.12 | 5.9e-05 | 0.0018 | 0.0018 | 7.5 |
| 2d | 0.1 | 1e-06 | lq | 0.12 | 8.1e-05 | 8.2e-05 | 0.00054 | 8.1 |
| 2d | 0.1 | 1e-08 | gram | 0.11 | 0.0004 | 0.0017 | 0.022 | 2.1e+03 |
| 2d | 0.1 | 1e-08 | lq | 0.11 | 0.00051 | 0.00042 | 0.032 | 2.4e+03 |
| 2d | 0.01 | 1e-04 | gram | 0.72 | 0.012 | 78 | 85 | fail |
| 2d | 0.01 | 1e-04 | lq | 0.72 | 0.011 | 0.0088 | 0.26 | fail |
| 2d | 0.01 | 1e-06 | gram | 0.68 | 1.2 | 5.2e+04 (1 of 3 fail) | 1.3e+02 | 7e+02 |
| 2d | 0.01 | 1e-06 | lq | 0.68 | 1.2 | 1.3 | 3.7 | 3.7e+02 |
| 2d | 0.01 | 1e-08 | gram | 0.72 | 2.2 | 3 | 4.8 | 1.2e+05 |
| 2d | 0.01 | 1e-08 | lq | 0.72 | 2.1 | 2.1 | 5 | 1.1e+05 |

Rule: noise sd of 0.1 or more and jitter of at least 1e-6, no failures, and a median at most a tenth of the median between minibatch seeds.

- gram, solve: met. 8 cells, 0 failed runs, worst ratio 0.00048 at 2d sd 0.1 jitter 1e-06
- gram, solve+product: met. 8 cells, 0 failed runs, worst ratio 0.031 at 1d sd 0.1 jitter 1e-04
- gram, kernel+solve+product: not met. 8 cells, 0 failed runs, worst ratio 0.5 at 1d sd 0.1 jitter 1e-06
- gram, all: not met. 8 cells, 0 failed runs, worst ratio 2.9e+03 at 1d sd 0.1 jitter 1e-04
- lq, solve: met. 8 cells, 0 failed runs, worst ratio 0.00065 at 2d sd 0.1 jitter 1e-06
- lq, solve+product: met. 8 cells, 0 failed runs, worst ratio 0.00067 at 2d sd 0.1 jitter 1e-06
- lq, kernel+solve+product: not met. 8 cells, 0 failed runs, worst ratio 0.52 at 1d sd 0.1 jitter 1e-06
- lq, all: not met. 8 cells, 2 failed runs, worst ratio inf at 1d sd 0.1 jitter 1e-04

Outside the rule, at noise sd 0.01, the solve alone never failed, but in 2-D with jitter of 1e-6 or less its effect was larger than changing the minibatches. The product failed there with the Gram step.

One setting was repeated with 1,500 steps (1-D, noise sd 0.1, jitter 1e-6). The verdicts are the same: against a median of 0.034 between seeds, the solve gives 2e-6, solve and product at most 3e-4, and with the kernel 0.1.

As in the prototype, the lengthscale stays near its starting value, 0.3 above the truth in the log, so large moves are not tested. Logs: `2026-12-29_m2_svgp_500.txt` and `2026-12-29_m2_svgp_1500.txt`.

## GPU

Not timed: no GPU library was installed.
