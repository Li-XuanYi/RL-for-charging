# MBA-RL at 90% SOC

Each policy was trained with a 90% SOC target. All three groups used the same 12 test conditions across five independent runs.
Values are means and sample standard deviations across runs. Unsuccessful episodes receive 5400 s. Both metrics exclude the 270 s zero-current hold.

## Shared progress reference and counterfactual ranking

| Method | Time score (s) | Accumulated SOC imbalance (SOC·s) | Completed | Within limits |
|---|---:|---:|---:|---:|
| Base QMIX | 2701.50 ± 919.80 | 205.42 ± 57.03 | 60/60 | 60/60 |
| MBA-RL without ranking | 2761.50 ± 608.78 | 197.30 ± 56.12 | 59/60 | 60/60 |
| MBA-RL | 2229.00 ± 222.01 | 151.19 ± 22.28 | 60/60 | 60/60 |

## Paired comparisons

Positive percentages indicate lower values for the second method. The count gives the number of paired training runs in which the second method had a lower mean.

| First method | Second method | Change in time score | Lower time | Change in imbalance | Lower imbalance |
|---|---|---:|---:|---:|---:|
| Base QMIX | MBA-RL without ranking | -2.22% | 3/5 | +3.95% | 4/5 |
| MBA-RL without ranking | MBA-RL | +19.28% | 4/5 | +23.37% | 4/5 |
| Base QMIX | MBA-RL | +17.49% | 5/5 | +26.40% | 5/5 |

Base QMIX comes from the original 90% benchmark. Both new policies were trained from scratch with the shared progress reference. Only full MBA-RL received counterfactual ranking supervision.

The independent replay checks passed for all 120 new test records. The training logs contain 0 solver errors.
