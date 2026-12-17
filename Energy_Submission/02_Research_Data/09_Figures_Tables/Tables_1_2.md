# Settings for Tables 1 and 2

The source configuration for the nominal comparison is [E3 effective settings](../08_Protocols/E3/effective_config.json). The [method specifications](../08_Protocols/E3/selected_hyperparameters.json) and [control model](../02_Model_Identification/control_model.json) describe individual arms and model parameters.

| Quantity | Setting | Location |
|---|---|---|
| Cell model | SPMe with lumped thermal dynamics | control_model.json |
| Current command | 0 to 7.5 A, step of 0.5 A per cell for discrete methods | E3/protocol.json, action_authority |
| Decision period | 90 s | decision_s |
| Minimum SOC and maximum SOC dispersion | 0.90 and 0.02 | Table 1 criteria |
| Horizon and terminal hold | 5,400 s and 270 s | horizon_s, hold_s |
| Voltage, temperature and SOC limits | 4.2 V, 309 K and 0.95 | E2/protocol.json, sampled_safety and Table 1 |
| Screening margins | 0.03 V and 1 K | voltage_margin_V, temperature_margin_K |
| Nominal ambient temperature | 298.15 K | nominal_ambient_K |
| Pack training steps | 2,500 | training_steps |
| Replay capacity and batch size | 800 and 32 episodes | replay_episodes, batch_size |
| Nominal learning rate | 0.0002 | learning_rate |
| Target-network synchronization | Every 50 episodes | target_sync_every_episodes |
| Exploration | 0.50 to 0.05 over the first 80% of steps | epsilon_start, epsilon_end, epsilon_decay_fraction |
| Reward weights | Time 0.75, balance 50, voltage 20, temperature 2 | reward_weights |
| Network widths | Agent 128, mixer 256, hypernetwork 64 | Table 2 and archived E3 value network |

The comparison with continuous-action methods permits continuous requests between 0 and 7.5 A. Study-specific protocols in the other experiment directories take precedence for safety ablations and perturbations.
