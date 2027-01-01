# CIP-0072 Phase 2: real-data test of `expected`

Written on 2027-01-01, before any of these results were seen.

## Question

Does `expected` give better predictions than both `entropy` and `random` on real data, when the kernel parameters are learnt?

## Data

Only data already available locally, in scikit-learn and in `examples/`:

| Task | Source | N | q |
|---|---|---|---|
| `cancer` | Wisconsin breast cancer | 569 | 30 |
| `cancer-pc2` | the same, first two principal components | 569 | 2 |
| `digits-odd` | 8x8 digits, odd against even | 1,797 | 64 |
| `digits-8` | 8x8 digits, eight against the rest | 1,797 | 64 |
| `digits-odd-pc2` | `digits-odd`, first two principal components | 1,797 | 2 |
| `oil-1`, `oil-2`, `oil-3` | `oilTrain.svml`, each class against the rest | 1,000 | 12 |

There are three independent sources, so tasks from the same source are not independent evidence.

## Design

- Ten stratified splits, 70% for training. Inputs are standardised on the training part, and principal components are fitted to it
- Active sets of 25 and 100 points
- Training labels as given, and with 10% flipped at random. Test labels are never flipped. Flips are synthetic, so the two are reported separately
- RBF, bias and White kernel with a probit likelihood. Each criterion learns its own parameters with `CIvm::optimise` (four outer iterations of 30), then selects once more
- The three criteria share splits, flips and starting parameters
- Measures: test error (primary), mean negative log predictive probability, and the share of active points that are mislabelled

## Decision rule

There are 32 settings (8 tasks, 2 sizes, 2 label conditions). `expected` **wins** a setting if its mean test error is lower than that of both `entropy` and `random`, with each paired difference over the ten splits significant at the two-sided 5% level (t test, 9 degrees of freedom). It **loses** if it is significantly worse than either.

- **Go** if it wins at least three settings, from at least two sources
- **Stop** otherwise

Losses, and results on labels as given, are reported whatever the outcome.
