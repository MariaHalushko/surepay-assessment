# Results in detail

The full dataset has 6,362,620 payments. The random test split has 1,272,524, of which 1,620 are fraud (0.13%).

| Random split | Model | Sort by amount only | Model, 16 seeds (mean ± standard deviation) |
|---|---|---|---|
| Average precision | 0.029 | 0.016 | 0.028 ± 0.005 |
| Precision | 0.042 | 0.041 | 0.050 ± 0.017 |
| Recall | 0.166 | 0.160 | 0.137 ± 0.061 |
| F1 (balance of precision and recall) | 0.067 (95% interval 0.060 to 0.075) | 0.065 | 0.066 ± 0.009 |

Precision, recall and F1 in the first two columns are for flagging 0.50% of payments.

## How to read it

- Average precision scores the whole ranking. A random ranking scores the fraud rate, here 0.0013.
- The model raises about 23 false alerts per fraud caught and misses 83% of fraud. That is weak, but improving it was out of scope.

## Different seeds

The 95% interval is the likely range of F1 if other test rows were drawn. The seed (the random starting point of training) matters too, so I trained 16 forests on the same split, changing only the forest's seed. All 16 beat amount on average precision. I did this afterwards and used it to choose nothing.

## Time split

Train on earlier hours, test on later ones.

- **Amount alone wins:** average precision 0.081 against 0.067, and better in 14 of 16 seeds. Unusual does not mean fraud.
- **The fraud rate rises** from 0.08% in train to 0.33% in test. Fraud stays at about 11 cases per hour, but traffic falls from about 13,500 to 3,300 payments per hour. So do not compare average precision between the two splits.
- **Best F1 is an unstable way to pick a threshold.** Here it flags 0.03% of payments; on the random split, 0.50%. A fixed alert budget (`threshold.strategy=alert_rate`) needs no labels to set, but it drifts: 0.5% on validation becomes 0.25% on test. In production it must be re-set on recent traffic.

## Fraud pairs

Fraud in PaySim comes in pairs: a transfer, then a cash-out of the same amount. In the random split, 62% of test frauds have their pair in train; in the time split, none do. This model never trains on labels, so I expect little effect. A supervised model would need a split by time or by pair.

## Same scores as the notebook

With `split.validation_size=0`, `threshold.strategy=fixed` and `threshold.value=0.0`, the pipeline gives the notebook's scores on every row. A test repeats this check on synthetic data. One difference: 37 test rows score exactly 0.0, which the notebook's `predict()` calls normal and the pipeline flags.

The default run gives different scores: it trains on 64% of the rows, not 80%, to keep a validation split.

Docker and local runs give the same model metrics; only the ends of the 95% intervals can differ, in the fourth decimal.
