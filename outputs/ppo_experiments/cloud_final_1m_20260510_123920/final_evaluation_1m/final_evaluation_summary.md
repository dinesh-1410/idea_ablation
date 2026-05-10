# Final Test-Set Evaluation of Safety-Shielded Frame-Stacked PPO Insulin Controller

## Model evaluated

- model path: `/content/IDeA/outputs/ppo_experiments/cloud_final_1m_20260510_123920/checkpoints/final_model.zip`
- checkpoint source: `final`
- validation score (if available): 57.5347
- validation checkpoint timestep (if available): 1,000,000
- generated at (UTC): `2026-05-10T12:55:59.175728+00:00`
- git commit hash: `e384f8c61673c675c053925066392953e5ecd513`

## Evaluation protocol

- test split only (no train / validation rollouts)
- 100 deterministic test patient-days
- deterministic PPO actions: True
- safety shield enabled: True
- frame stack: 48
- observation dimension: 672
- action space:
  - basal multiplier [0.00, 1.50]
  - micro-bolus [0.0, 0.20] U / 5 min
- conservative baseline action: [0.8, 0.0]

## Aggregate results

| Metric | PPO (ppo) | Baseline (conservative_baseline_0p8_0p0) |
| --- | --- | --- |
| Mean episode reward | -78.23 | -490.58 |
| TIR 70–180 (%) | 62.39% | 38.50% |
| TIR 70–250 (%) | 86.90% | 60.70% |
| TBR <70 (%) | 0.32% | 0.28% |
| TBR <54 (%) | 0.00% | 0.00% |
| TAR >180 (%) | 37.29% | 61.22% |
| TAR >250 (%) | 12.77% | 39.02% |
| Mean glucose (mg/dL) | 177.0 | 233.2 |
| Glucose CV (%) | 30.60% | 41.99% |
| Total daily insulin (U) | 17.10 | 4.32 |
| Shield intervention rate | 0.0000 | 0.0000 |
| Failure rate (%) | 3.00% | 97.00% |

## PPO minus baseline deltas

| Metric | PPO − Baseline |
| --- | --- |
| Δ TIR 70–180 (%) | 23.89 |
| Δ TIR 70–250 (%) | 26.20 |
| Δ TBR <70 (%) | 0.04 |
| Δ TBR <54 (%) | 0.00 |
| Δ TAR >180 (%) | -23.93 |
| Δ TAR >250 (%) | -26.24 |
| Δ mean glucose (mg/dL) | -56.2 |
| Δ failure rate (%) | -94.00 |
| Δ total daily insulin (U) | 12.78 |
| Δ shield intervention rate | 0.0000 |
| Δ mean episode reward | 412.35 |

## Safety summary

| Safety metric | PPO (ppo) | Baseline (conservative_baseline_0p8_0p0) |
| --- | --- | --- |
| Severe hypo episodes (TBR<54 step-count, sum) | 0 | 0 |
| Hypo episodes (TBR<70 step-count, sum) | 93 | 80 |
| Hyper >250 episodes (step-count, sum) | 3656 | 6939 |
| Total shield interventions | 0 | 0 |
| Mean shield intervention rate | 0.0000 | 0.0000 |
| Abnormal failure count | 3 | 97 |

Termination reasons across all episodes:

| Controller | Reason | Count |
| --- | --- | --- |
| conservative_baseline_0p8_0p0 | glucose_above_450 | 97 |
| conservative_baseline_0p8_0p0 | time_limit_truncation | 3 |
| ppo | time_limit_truncation | 97 |
| ppo | glucose_above_450 | 3 |

## Interpretation note

The PPO controller was evaluated only after model selection on the validation set. The test set was not used for training or checkpoint selection. Aggregate results above describe in-silico Hovorka virtual-patient performance under a fixed safety shield and are not a clinical claim.

## Plot inventory

Saved plots:

- `episode_reward_distribution`: ![episode_reward_distribution](plots/episode_reward_distribution.png)
- `glucose_traces`: ![glucose_traces](plots/glucose_traces_representative_episodes.png)
- `insulin_total_distribution`: ![insulin_total_distribution](plots/insulin_total_distribution.png)
- `mean_glucose_distribution`: ![mean_glucose_distribution](plots/mean_glucose_distribution.png)
- `ppo_vs_baseline_scatter_TIR`: ![ppo_vs_baseline_scatter_TIR](plots/ppo_vs_baseline_scatter_TIR.png)
- `ppo_vs_baseline_scatter_reward`: ![ppo_vs_baseline_scatter_reward](plots/ppo_vs_baseline_scatter_reward.png)
- `shield_intervention_distribution`: ![shield_intervention_distribution](plots/shield_intervention_distribution.png)
- `tbr_tar_comparison`: ![tbr_tar_comparison](plots/tbr_tar_comparison.png)
- `tir_comparison`: ![tir_comparison](plots/tir_comparison.png)

Generated at 2026-05-10T12:56:01.847357+00:00 (UTC).
