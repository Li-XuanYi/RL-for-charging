# MBA-RL battery charging data

**Study** · Multi-Balancing-Agent Reinforcement Learning for Charging Control of Lithium-ion Batteries

**Local review copy** · This snapshot supports the study with a 90% minimum state-of-charge (SOC) target. It preserves unsuccessful evaluations and incomplete runs. Resolve the model-fit and historical trajectory questions below before publication.

## Start here

1. Open [Figure_Table_Index.csv](Figure_Table_Index.csv) to locate each manuscript figure, table and numerical comparison. The index distinguishes transcribed numbers from statistics calculated from the experiment records.
2. Use [Data_Dictionary.csv](Data_Dictionary.csv) for measurement, logged and summary columns. The two leading digits of a folder identify its section. CSV files use UTF-8, commas and a decimal point. Empty entries mean unavailable, inapplicable or unobserved. A blank failure reason does not establish success.
3. From this directory, run `python -B verify.py` with Python 3.9 or later. The script uses only the standard library. It checks SHA-256 digests and recomputes tables and trajectory series in memory. It does not modify files or require a GPU.

## Evidence and limitations

- **Measurements and model identification.** The source arrays contain paired voltage and temperature readings for three Samsung 40T 21700 cells. E1 reconstructed time from the sample order at an assumed one-second interval. No independent timestamps, measured current trace or instrument metadata accompany these arrays. The archive labels begin, middle and age correspond to Cells 1, 2 and 3. The manuscript reports 140 and 260 cycles for Cells 2 and 3. The 4 A and 5 A settings are hypotheses for fitting. The controller uses the 5 A fit. The file names containing “1C” in the original archive do not establish the physical test current.
- **Table 3 and Figure 5.** The manuscript reports temperature RMSE values of 0.068, 0.091 and 0.093 °C. The E1 model used in the nominal control tests gives 0.408, 0.342 and 0.414 °C over its covered discharge samples. Voltage errors differ too. We provide the manuscript transcription and recalculated values separately. The fit that produced the manuscript numbers has not been established. Cell 1 lacks a prediction at its last measurement. The calibration uses the observed discharge curve and supplies no independent physical charging validation.
- **Figure 6 and Table 4.** The six pairs of initial and terminal SOC vectors are transcribed from the manuscript. The historical per-second records for these panels have not been located. The A/B cases in the newer baseline evaluation use different controllers or runs. Their endpoints cannot be substituted for the Figure 6 traces.
- **Figure 7.** The saved E3 trajectories for seed 7 and case E3_test_000 give the three stopping times and match the plotted SOC series within plotting precision. The example illustrates one case. The full comparison uses all held-out conditions and all training runs.
- **Table 5 precision.** The discrete MAPPO imbalance standard deviation computed from unrounded seed averages is 60.744716 SOC s (60.74 to two decimal places). The manuscript prints 60.75. Rounding each seed average to two decimals before computing the standard deviation also produces 60.75. The numerical archive preserves full precision.
- **Scale study.** The E6 snapshot ends during execution. Coverage is 335 of 360 planned observations across both methods. For 12-cell MBA-RL, three complete seeds yield 29/36 successes (80.56%). Including the 11 available observations from seed 47 gives 34/47 (72.34%). Seed 7 is absent for that configuration. The 12-cell MAPPO records lack seed 27. A missing test does not count as a failed test.
- **Scope.** The archived configurations label the control runs exploratory. E2–E6 are numerical evaluations of individually controlled cell currents. They do not demonstrate physical pack operation. The data package supports statistical checks and reconstruction of selected plots. It contains neither all simulator histories nor model weights or a complete training environment.

## Files by experiment

| Section | Content and use |
|---|---|
| [01 Measurements](01_Measurements/) | Six original numeric arrays with descriptive file names, three paired CSV files and the measurement index. |
| [02 Model identification](02_Model_Identification/) | Full-record SPMe fits, measured and predicted signals, control parameters, optimizer runs, and comparison of the two assumed currents. Parameter indices start at zero. Multiply each archived optimizer coordinate by its scale to obtain the physical value. Variation across optimizer starts describes fit reproducibility. It does not measure experimental uncertainty. |
| [03 Trajectories](03_Trajectories/) | Seventeen compressed CSV traces for one fixed case. Retain the phase flag and controller index. Several samples can share a timestamp at switches. |
| [04 Baselines](04_Baselines/) | E3 contains 462 episodes. The nominal comparison uses 396 held-out episodes. The other 66 are familiar A/B diagnostics. For the six learned methods, each of five seeds has 12 test cases. Each of the three fixed rules contributes 12 cases once. |
| [05 Safety](05_Safety/) | E2 contains 182 tests. Each learned condition uses two seeds (7 and 17) and 26 cases per seed. The rule contributes 26 additional tests. The raw policy and its execution-only shield share the original weights. The screened training variant was trained separately. |
| [06 Ablation](06_Ablation/) | E4 contains 560 episodes over eight variants. The 480 held-out tests support the summary. Figure 8 uses five named variants. The additional controls remain available. |
| [07 Robustness and scaling](07_Robustness_Scaling/) | E5 contains 900 retrained sensitivity tests and 5,200 frozen-policy transfer tests. E6 logs reported metrics for complete and partial runs at 3, 6 and 12 cells. Larger packs repeat the three fitted cell models. |
| [08 Protocols](08_Protocols/) | Settings, scenario definitions, the checkpoint register, and available training and validation logs for E3, E4 and E6. Machine paths have been removed or shortened to run identifiers. Logged SHA-256 values identify archived checkpoints. E1 requirements apply to the fit environment. |
| [09 Figures and tables](09_Figures_Tables/) | Control settings, manuscript transcriptions, Figure 7 time series, Figure 8 points and means, Table 5 and the relative effect calculations. |

## Recalculation rules

1. Use state of charge on a 0–1 scale except for explicit percentage columns. At a given time, dispersion is the population standard deviation across cells. The imbalance integral uses trapezoidal integration over the observed charging phase, including failed episodes up to termination. The unit is SOC fraction times seconds.
2. The evaluation requires each cell to reach at least 0.90 SOC with dispersion no larger than 0.02. A 270 s zero-current hold checks persistence and constraints. The charging horizon is 5,400 s and the decision interval is 90 s. The physical limits are 4.2 V, 309 K and 0.95 SOC. Safety results describe sampled model outputs.
3. For Table 5, select `test_family = random_nominal` and group by `method_id` and `seed`. Successful cases contribute the charging duration without the hold. The archived failure score is 5,400 + 270 = 5,670 s. The alternative columns use 5,400 s for failures. Continuous MAPPO gives 2,698.50 s and 2,694.00 s respectively. The manuscript table matches the first convention.
4. First average the 12 cases within each training seed. Report the mean and sample standard deviation of the five seed averages. Seed −1 represents a fixed rule and has no between-seed standard deviation. Report completion and constraint rates over the cases in the named group. The 60 evaluations per learned method share the same 12 initial conditions across seeds.
5. The archived name `qmix` denotes MBA-RL in E3, E5 transfer and E6. E4 uses `qmix_reference`. The baseline keys `iql_shared`, `dqn`, `mappo`, `mappo_continuous` and `sac` denote shared IQL, centralized DQN, discrete MAPPO, continuous MAPPO and SAC. Fixed rules use `cccv`, `cccv_continuous` and `soc_rule`.
6. Relative improvement is 100 × (1 − method mean / comparator mean). The headline comparisons use accumulated imbalance for the named methods. The E2 effect uses all 52 tests per learned condition.
7. For Figure 7, take charging-phase samples, retain the last SOC per cell at each timestamp, then compute the cell mean and population standard deviation. The verifier checks the recorded charging duration, final cell SOC and cumulative imbalance against the matching E3 episodes.
8. E6 reports both complete training seeds and all observed tests. The timing column summarizes the largest within-episode mean cost per decision. Its value cannot bound the maximum duration of an individual decision.

See [Protocol_notes.md](08_Protocols/Protocol_notes.md) for the mapping between logged runs and experiment versions. Only files within this dataset directory belong to the data archive.
