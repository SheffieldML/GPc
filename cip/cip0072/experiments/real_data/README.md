# CIP-0072 Phase 2: `expected` on real data

**Result: go.** By the [decision rule](./protocol.md) fixed beforehand, `expected` beats both `entropy` and `random` in 6 of 32 settings, covering all three data sources. The rule needed three settings from two sources.

Mean test error over the eight tasks and ten splits:

| Labels flipped | Points | `entropy` | `random` | `expected` |
|---|---|---|---|---|
| 0% | 25 | 0.210 | 0.127 | 0.133 |
| 0% | 100 | 0.064 | 0.068 | 0.056 |
| 10% | 25 | 0.401 | 0.164 | 0.221 |
| 10% | 100 | 0.432 | 0.090 | 0.071 |

## What it shows

- **`entropy` fails when labels are wrong.** With 10% flipped, 155 of 160 fits end with a model that predicts 50/50 everywhere. It also happens in 56 of 160 fits with the labels as given, mostly with 25 points. It happened to `expected` in 7 of 320 fits, and to `random` in 1
- **`expected` is best with 100 points.** With flipped labels it has the lowest mean error for `cancer` and `oil`, and is level with `random` on `digits`
- **`random` is the safer choice with 25 points.** `expected` loses to it on `digits-odd` (with and without flips) and on `oil-1` with flips
- **`entropy` is still good on clean, nearly separable data.** It beats `expected` on `digits-8` with 100 points and `oil-3` with 25

## Limits

- Only two of the six wins are with the labels as given, and the rule would not have been met on those alone. The other four have synthetic flips
- On predictive probabilities the case is weaker. `expected` wins 5 settings and loses 11, where a loss means being worse than either of the others. Against `random` alone it is better in 9 and worse in 8
- There are three small data sources, all with nearly clean labels to begin with

## Second starting point

Added after seeing the first results, to check that the failures of `entropy` were not due to the starting parameters. With twice the length scale and four times the variance, the rule is met again: 7 wins from three sources, and 155 of 160 `entropy` fits with flipped labels still fail. Four `entropy` fits stopped with a matrix that was not positive definite, and count as 50% error.

## Files

- `protocol.md`: design and decision rule, committed before the run
- `analysis.txt`, `analysis_second_start.txt`: every setting, from `results.csv` and `results_second_start.csv`
- `trial.patch`: the trial criterion, for probit only. It picked the same point as a separate NumPy calculation at all 40 steps of a test problem

The finished implementation gives the same results as the trial in the 72 fits that were repeated, apart from one of the failed fits, where all points tie and rounding decides. With it, `trial.patch` is not needed.

To run again with the earlier source: apply `trial.patch` to a copy of the source, build `fit_criteria.cpp` with the patched `CIvm.cpp` and `libgp` (add `-DSECOND_START` for the second start), then pipe `python make_data.py TASK 10` into it for each task. `make_data.py` needs scikit-learn.
