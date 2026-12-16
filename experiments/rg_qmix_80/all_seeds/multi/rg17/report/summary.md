# MBA-RL and RG-QMIX · 80% SOC

| Metric | Cases | MBA-RL | RG-QMIX | Gain |
|---|---:|---:|---:|---:|
| Time score (s) | 12/12 | 4282.50 | 1920.00 | +55.17 % |
| Accumulated imbalance (SOC fraction s) | 12/12 | 305.13 | 136.72 | +55.19 % |
| Completed (%) | 12/12 | 100.00 | 100.00 | +0.00 pp |
| Within limits (%) | 12/12 | 100.00 | 100.00 | +0.00 pp |
| First balance (s) | 12/12 | 3927.92 | 1859.17 | +52.67 % |
| Balance retained until completion (s) | 12/12 | 4238.33 | 1859.17 | +56.13 % |
| All cells at 80% (s) | 12/12 | 3008.50 | 1277.83 | +57.53 % |
| First joint attainment before hold check (s) | 12/12 | 4238.33 | 1866.42 | +55.96 % |
| Joint attainment with successful hold (s) | 12/12 | 4282.50 | 1920.00 | +55.17 % |
| Decision time (ms per step, case means) | 0/12 | — | — | — |

Each cell must reach 80% with a population SOC standard deviation at or below 0.02 and satisfy the operating limits through a 270 s zero-current hold. The simulator supplies the peak-limit flag. Failed trials receive 5400 s. The score and the trapezoidal SOC imbalance integral exclude the hold. Early failures can shorten the recorded imbalance integral.

Event means include only cases reaching the event. A retained balance starts at the first sample of the last uninterrupted balanced interval of a successful run.

Both columns use the same paired cases per row. Gains are reductions relative to MBA-RL, except that rate changes use percentage points. Relative changes from zero are undefined.

Event times and the imbalance integral use the 1 Hz SOC traces. The charging stop is checked every 90 s.

MBA-RL used the logged actions of the original 90% policy. The 80% stop required a new SPMe hold in 1 of 12 cases. The remaining holds use the archived samples. MBA-RL was not retrained.
