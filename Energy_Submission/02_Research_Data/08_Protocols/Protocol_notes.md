# Experimental protocols and provenance

## Run identifiers

| Run | Archived experiment | Snapshot |
|---|---|---|
| E1 | 20260920_105021_516059 | Local PSO calibration with a matching parameter set in E3 |
| E2 | 20260922_114425_221647 | f6a2267 |
| E3 | 20260922_185259_914157 | f6a2267 |
| E4 | 20260924_175214_871584 | f6a2267 |
| E5 | 20260925_124626_463187 | a28dccd |
| E6 | 20260928_194517_801804 | b4910ff, incomplete at capture |
| E3 and E4 selected traces | E3_test_000 | b4910ff, learning seed 7 and rule seed −1 |

This dataset corresponds to the manuscript snapshot dccb33c. The original settings and test case files retain the run identifiers. Paths tied to a particular machine, internal reviewer mappings and snapshot hash lists were removed or shortened in settings files. Only the full evaluation records are used for comparison. Numeric fields may contain more precision than the printed paper.

## Identification

Each original array supplies one signal in sample order. The full-record fit compares predictions with measurements at covered samples. For each signal, compute the square root of the mean squared residual over those samples. Suffix forecasting reuses a different portion of the same discharge cycle. E1 retained the optimizer selection from an earlier mesh and evaluated it again. Interpret the parameter range across runs as optimizer variability.

The single particle model with electrolyte uses a lumped thermal model. The controller's eight-element scaled vector follows the row order in `../02_Model_Identification/parameters.csv`. The particle radii are fixed. Use the two diffusivities, two radii, two active-material fractions, heat-transfer coefficient and heat-capacity multiplier in that order. The last coefficient multiplies the five specific heat capacities in the model. The E1 environment file and base values are in `E1/`.

## Training and selection

The numerical training budget for the primary comparison is 2,500 pack decisions per run. A decision lasts 90 s. Hyperparameters and the distinct validation and test splits are in the experiment folders. The policy uses local SOC, voltage, temperature, agent identity and action history. Shared recurrent action values are mixed using pack information during training.

The baseline reward penalizes elapsed charging time, population SOC dispersion above 0.02, and cell voltage or temperature above their limits. The nominal weights are 0.75, 50, 20 and 2. The score in Table 5 is an evaluation metric distinct from training return. The full imbalance integral includes dispersion below the tolerance. E4 changes components and E5 changes reward weights or operating conditions as recorded in the corresponding protocol.

The validation logs describe candidate checkpoints. The archived ranking favors completion, then satisfaction of constraints, then a lower capped time. For E3 and E4 the selected entries can be joined by experiment, method ID, seed and pack size. E5 covers retrained sensitivity arms and transfer policies with frozen weights. E6 has 27 completed job summaries. The archived logs also include available rows of incomplete jobs. The register preserves the identifiers of selected weights. No checkpoint binaries are required to run the supplied numerical checks.

## Scope of the safety evidence

The learned E2 arms are raw training and deployment (`qmix_raw`), the same policy screened during deployment (`qmix_frozen_shield`), and a separate policy trained and evaluated with screening (`qmix_trained_shield`). Each condition has 52 tests. Report the constraint rate separately from task completion. An initial state or a disturbance can make the screened control infeasible. E5 includes high-temperature tests. A 100% constraint rate on a specified set of cases does not generalize to those conditions.

The pack-scale experiments retrain at each size and replicate the three cell models. The simulated currents can be set independently. Shared-power, series-circuit and intercell thermal coupling are outside this model. Keeping incomplete records visible is important because the observed completion rate changes with the set of available cases.
