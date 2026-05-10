# Final Test-Set Evaluation of Safety-Shielded Frame-Stacked PPO Insulin Controller

## Model evaluated

- model path: `/content/IDeA/outputs/ppo_experiments/cloud_final_3m_20260510_160531/checkpoints/best_validation_model.zip`
- checkpoint source: `best_validation`
- validation score (if available): 72.4583
- validation checkpoint timestep (if available): 3,000,000
- generated at (UTC): `2026-05-10T16:53:51.429162+00:00`
- git commit hash: `af646310bf6ea89462dbf21258a03020f786ef99`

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
| Mean episode reward | -36.24 | -490.58 |
| TIR 70–180 (%) | 74.74% | 38.50% |
| TIR 70–250 (%) | 92.08% | 60.70% |
| TBR <70 (%) | 1.32% | 0.28% |
| TBR <54 (%) | 0.03% | 0.00% |
| TAR >180 (%) | 23.94% | 61.22% |
| TAR >250 (%) | 6.59% | 39.02% |
| Mean glucose (mg/dL) | 149.7 | 233.2 |
| Glucose CV (%) | 34.71% | 41.99% |
| Total daily insulin (U) | 18.87 | 4.32 |
| Shield intervention rate | 0.0000 | 0.0000 |
| Failure rate (%) | 1.00% | 97.00% |

## PPO minus baseline deltas

| Metric | PPO − Baseline |
| --- | --- |
| Δ TIR 70–180 (%) | 36.24 |
| Δ TIR 70–250 (%) | 31.38 |
| Δ TBR <70 (%) | 1.04 |
| Δ TBR <54 (%) | 0.03 |
| Δ TAR >180 (%) | -37.28 |
| Δ TAR >250 (%) | -32.42 |
| Δ mean glucose (mg/dL) | -83.5 |
| Δ failure rate (%) | -96.00 |
| Δ total daily insulin (U) | 14.55 |
| Δ shield intervention rate | 0.0000 |
| Δ mean episode reward | 454.34 |

## Safety summary

| Safety metric | PPO (ppo) | Baseline (conservative_baseline_0p8_0p0) |
| --- | --- | --- |
| Severe hypo episodes (TBR<54 step-count, sum) | 6 | 0 |
| Hypo episodes (TBR<70 step-count, sum) | 368 | 80 |
| Hyper >250 episodes (step-count, sum) | 1891 | 6939 |
| Total shield interventions | 0 | 0 |
| Mean shield intervention rate | 0.0000 | 0.0000 |
| Abnormal failure count | 1 | 97 |

Termination reasons across all episodes:

| Controller | Reason | Count |
| --- | --- | --- |
| conservative_baseline_0p8_0p0 | glucose_above_450 | 97 |
| conservative_baseline_0p8_0p0 | time_limit_truncation | 3 |
| ppo | time_limit_truncation | 99 |
| ppo | prolonged_below_54 | 1 |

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

Generated at 2026-05-10T16:53:53.709173+00:00 (UTC).
