# Final Test-Set Evaluation of Safety-Shielded Frame-Stacked PPO Insulin Controller

## Model evaluated

- model path: `/content/IDeA/outputs/ppo_experiments/cloud_final_1_5m_20260511_050836/checkpoints/final_model.zip`
- checkpoint source: `final`
- validation score (if available): 73.2049
- validation checkpoint timestep (if available): 1,523,712
- generated at (UTC): `2026-05-11T05:34:54.031333+00:00`
- git commit hash: `3442831a40cf7fdd882c7162590c1feb2b75b947`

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
| Mean episode reward | -37.92 | -490.58 |
| TIR 70–180 (%) | 74.88% | 38.50% |
| TIR 70–250 (%) | 92.17% | 60.70% |
| TBR <70 (%) | 0.85% | 0.28% |
| TBR <54 (%) | 0.00% | 0.00% |
| TAR >180 (%) | 24.28% | 61.22% |
| TAR >250 (%) | 6.99% | 39.02% |
| Mean glucose (mg/dL) | 152.8 | 233.2 |
| Glucose CV (%) | 33.16% | 41.99% |
| Total daily insulin (U) | 18.63 | 4.32 |
| Shield intervention rate | 0.0000 | 0.0000 |
| Failure rate (%) | 0.00% | 97.00% |

## PPO minus baseline deltas

| Metric | PPO − Baseline |
| --- | --- |
| Δ TIR 70–180 (%) | 36.38 |
| Δ TIR 70–250 (%) | 31.46 |
| Δ TBR <70 (%) | 0.56 |
| Δ TBR <54 (%) | 0.00 |
| Δ TAR >180 (%) | -36.94 |
| Δ TAR >250 (%) | -32.03 |
| Δ mean glucose (mg/dL) | -80.4 |
| Δ failure rate (%) | -97.00 |
| Δ total daily insulin (U) | 14.31 |
| Δ shield intervention rate | 0.0000 |
| Δ mean episode reward | 452.67 |

## Safety summary

| Safety metric | PPO (ppo) | Baseline (conservative_baseline_0p8_0p0) |
| --- | --- | --- |
| Severe hypo episodes (TBR<54 step-count, sum) | 0 | 0 |
| Hypo episodes (TBR<70 step-count, sum) | 244 | 80 |
| Hyper >250 episodes (step-count, sum) | 2012 | 6939 |
| Total shield interventions | 0 | 0 |
| Mean shield intervention rate | 0.0000 | 0.0000 |
| Abnormal failure count | 0 | 97 |

Termination reasons across all episodes:

| Controller | Reason | Count |
| --- | --- | --- |
| conservative_baseline_0p8_0p0 | glucose_above_450 | 97 |
| conservative_baseline_0p8_0p0 | time_limit_truncation | 3 |
| ppo | time_limit_truncation | 100 |

## Extended diagnostic statistics

The following tables mirror the diagnostic evaluation CSVs (`diagnostic_aggregate_metrics.csv`, `diagnostic_reward_components.csv`, etc.). Reward decomposition uses per-step logged components summed per episode (penalty costs: larger is worse).

### Executive summary (diagnostic)

| Metric | ppo | conservative_baseline_0p8_0p0 |
| --- | --- | --- |
| TIR 70–180 | 74.88% | 38.50% |
| TIR 70–250 | 92.17% | 60.70% |
| TBR <70 | 0.85% | 0.28% |
| TBR <54 | 0.00% | 0.00% |
| TAR >180 | 24.28% | 61.22% |
| TAR >250 | 6.99% | 39.02% |
| Mean glucose (mg/dL) | 152.8 | 233.2 |
| Mean episode reward | -37.91884757297044 | -490.58407074025655 |
| Total daily insulin (U) | 18.628252784019246 | 4.3200000643730165 |
| Failure rate | 0.00% | 97.00% |

*Automated interpretation.* PPO increased TIR 70–180 meaningfully versus baseline. Hyperglycemia exposure (TAR >180) was lower with PPO. Time below 70 mg/dL increased under PPO. Total daily insulin was higher with PPO  (mean Δ ≈ 14.31 U/day).

### Expanded aggregate metrics (per controller)

**ppo**

| Metric | Mean | SD | Median | IQR | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Mean episode reward | -37.9188 | 35.8912 | -23.7609 | 27.7494 | -161.567 | -7.02868 |
| TIR 70–180 (%) | 74.875 | 9.94299 | 75.1736 | 13.7153 | 40.625 | 98.6111 |
| TIR 70–250 (%) | 92.1667 | 7.92767 | 94.4444 | 10.1563 | 59.7222 | 100 |
| TBR <70 (%) | 0.847222 | 3.11546 | 0 | 0 | 0 | 20.8333 |
| TBR <54 (%) | 0 | 0 | 0 | 0 | 0 | 0 |
| TAR >180 (%) | 24.2778 | 8.91498 | 24.4792 | 13.5417 | 1.38889 | 44.0972 |
| TAR >250 (%) | 6.98611 | 6.50711 | 5.20833 | 9.63542 | 0 | 27.0833 |
| Mean glucose (mg/dL) | 152.792 | 11.8838 | 150.585 | 16.1474 | 127.012 | 190.692 |
| Median glucose (mg/dL) | 140.376 | 13.2798 | 140.962 | 15.38 | 105.748 | 170.74 |
| Min glucose (mg/dL) | 82.6307 | 12.3566 | 82.1554 | 14.3827 | 54.7123 | 114.104 |
| Max glucose (mg/dL) | 283.805 | 48.2745 | 281.306 | 59.5282 | 182.226 | 418.782 |
| Glucose CV (%) | 33.163 | 8.50989 | 31.3986 | 12.1454 | 16.6347 | 55.583 |
| Failure rate (fraction) | 0 | 0 | 0 | 0 | 0 | 0 |
| Mean reward per step | -0.131663 | 0.124622 | -0.0825032 | 0.0963521 | -0.560997 | -0.0244052 |
| Total daily insulin (U) | 18.6283 | 4.89522 | 17.7063 | 6.37496 | 8.98266 | 30.922 |

**conservative_baseline_0p8_0p0**

| Metric | Mean | SD | Median | IQR | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Mean episode reward | -490.584 | 177.378 | -465.542 | 288.199 | -1082.25 | -272.248 |
| TIR 70–180 (%) | 38.4995 | 14.392 | 39.5491 | 25.3568 | 10.1266 | 69.8113 |
| TIR 70–250 (%) | 60.7017 | 14.7924 | 57.3214 | 16.6348 | 31.9444 | 92.6136 |
| TBR <70 (%) | 0.282929 | 2.06996 | 0 | 0 | 0 | 18.4028 |
| TBR <54 (%) | 0 | 0 | 0 | 0 | 0 | 0 |
| TAR >180 (%) | 61.2176 | 14.2905 | 60.2887 | 24.8102 | 30.1887 | 89.8734 |
| TAR >250 (%) | 39.0153 | 14.6481 | 42.227 | 16.342 | 7.38636 | 68.0556 |
| Mean glucose (mg/dL) | 233.154 | 30.8877 | 233.493 | 42.0706 | 158.211 | 304.028 |
| Median glucose (mg/dL) | 208.376 | 52.7719 | 201.134 | 62.4154 | 88.9401 | 333.554 |
| Min glucose (mg/dL) | 111.663 | 18.7408 | 111.819 | 27.7146 | 65.0919 | 141.909 |
| Max glucose (mg/dL) | 454.412 | 10.4619 | 453.793 | 7.70014 | 384.871 | 468.256 |
| Glucose CV (%) | 41.9876 | 9.31878 | 41.3396 | 11.4372 | 26.8505 | 70.1505 |
| Failure rate (fraction) | 0.97 | 0.170587 | 1 | 0 | 0 | 1 |
| Mean reward per step | -2.93571 | 0.770936 | -2.85409 | 0.800634 | -5.18889 | -1.22347 |
| Total daily insulin (U) | 4.32 | 1.18918 | 4.4288 | 1.4272 | 2.3808 | 7.3728 |

### Reward decomposition (mean ± SD over episodes)

| Component | ppo (mean ± SD) | conservative_baseline_0p8_0p0 (mean ± SD) | Difference |
| --- | --- | --- | --- |
| Total episode reward (RL return) | -37.919 ± 35.891 | -490.584 ± 177.378 | 452.6652231672861 |
| Glucose risk component | 17.710 ± 7.208 | 37.246 ± 16.744 | -19.536726294939122 |
| Hypo penalty (<70) | 1.544 ± 7.603 | 0.113 ± 0.915 | 1.431309540122202 |
| Severe hypo penalty (<54) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 |
| Hyperglycemia >180 penalty | 6.312 ± 6.341 | 44.260 ± 25.963 | -37.94773175408277 |
| Hyperglycemia >250 penalty | 11.754 ± 21.328 | 214.965 ± 143.182 | -203.21136501377723 |
| Insulin magnitude penalty | 0.553 ± 0.235 | 0.000 ± 0.000 | 0.5528950635822215 |
| Insulin smoothness / change penalty | 0.046 ± 0.012 | 0.000 ± 0.000 | 0.04639529180851386 |
| Terminal / failure penalty | 0.000 ± 0.000 | 194.000 ± 34.117 | -194.0 |

### Reward by episode category

| category | category_key | ppo_n | ppo_mean_reward | ppo_TIR70_180 | ppo_TIR70_250 | ppo_TBR70 | ppo_TBR54 | ppo_TAR180 | ppo_TAR250 | ppo_mean_g | ppo_tdi | ppo_failrate | baseline_n | baseline_mean_reward | baseline_TIR70_180 | baseline_TIR70_250 | baseline_TBR70 | baseline_TBR54 | baseline_TAR180 | baseline_TAR250 | baseline_mean_g | baseline_tdi | baseline_failrate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All episodes | all_episodes | 100 | -37.9188 | 74.875 | 92.1667 | 0.847222 | 0 | 24.2778 | 6.98611 | 152.792 | 18.6283 | 0 | 100 | -490.584 | 38.4995 | 60.7017 | 0.282929 | 0 | 61.2176 | 39.0153 | 233.154 | 4.32 | 0.97 |
| Successful episodes only | successful_episodes | 100 | -37.9188 | 74.875 | 92.1667 | 0.847222 | 0 | 24.2778 | 6.98611 | 152.792 | 18.6283 | 0 | 100 | -490.584 | 38.4995 | 60.7017 | 0.282929 | 0 | 61.2176 | 39.0153 | 233.154 | 4.32 | 0.97 |
| Failed episodes only | failed_episodes | 0 |  |  |  |  |  |  |  |  |  |  | 0 |  |  |  |  |  |  |  |  |  |  |
| Episodes with any glucose <70 | any_glucose_lt_70 | 16 | -47.4024 | 70.8116 | 87.3481 | 5.29514 | 0 | 23.8932 | 7.35677 | 149.311 | 20.9913 | 0 | 16 | -434.881 | 33.1802 | 58.6662 | 1.76831 | 0 | 65.0515 | 39.5655 | 228.184 | 4.3328 | 0.9375 |
| Episodes with any glucose <54 | any_glucose_lt_54 | 0 |  |  |  |  |  |  |  |  |  |  | 0 |  |  |  |  |  |  |  |  |  |  |
| Episodes with TAR >250% > 10% | tar_gt250_gt_10pct | 28 | -81.6678 | 65.2034 | 82.5893 | 1.77331 | 0 | 33.0233 | 15.6374 | 164.434 | 16.1321 | 0 | 28 | -452.601 | 46.7601 | 61.559 | 1.01046 | 0 | 52.2295 | 37.4305 | 217.532 | 4.48549 | 0.964286 |
| Episodes with TIR 70–180 > 70% | tir_70_180_gt_70pct | 69 | -21.1532 | 80.0876 | 95.9843 | 0.241546 | 0 | 19.6709 | 3.77415 | 147.769 | 19.8912 | 0 | 69 | -484.524 | 35.5545 | 60.4681 | 0 | 0 | 64.4455 | 39.5319 | 238.236 | 4.15128 | 0.985507 |
| Episodes with TIR 70–180 < 50% | tir_70_180_lt_50pct | 2 | -139.62 | 44.6181 | 59.8958 | 20.1389 | 0 | 35.2431 | 19.9653 | 158.788 | 9.33481 | 0 | 2 | -498.554 | 25.0706 | 45.8295 | 14.1464 | 0 | 60.783 | 40.024 | 214.355 | 7.1808 | 0.5 |

### Insulin / action summary

| controller | n_steps | basal_mean | basal_median | basal_std | basal_min | basal_max | pct_basal_eq0 | pct_basal_lt0p5 | pct_basal_gt1 | pct_basal_gt1p2 | pct_basal_near_max | micro_mean | micro_median | micro_std | micro_min | micro_max | micro_total_U_per_day_mean | pct_micro_eq0 | pct_micro_gt0 | pct_micro_gt0p05 | pct_micro_gt0p10 | pct_micro_near_max | total_basal_U_per_day_mean | total_micro_U_per_day_mean | total_insulin_U_per_day_mean | basal_fraction_of_total | micro_fraction_of_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo | 28800 | 0.876285 | 0.874446 | 0.0707567 | 0.671573 | 1.08792 | 0 | 0 | 4.26736 | 0 | 0 | 0.0366403 | 0 | 0.058187 | 0 | 0.2 | 10.5524 | 54.7014 | 45.2986 | 25.309 | 14.1771 | 6.13194 | 8.07584 | 10.5524 | 18.6283 | 0.433526 | 0.566474 |
| conservative_baseline_0p8_0p0 | 16875 | 0.8 | 0.8 | 0 | 0.8 | 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 0 | 4.32 | 0 | 4.32 | 1 | 0 |

### Glucose-band conditional behaviour

| controller | glucose_band | n_steps | mean_glucose | mean_basal | median_basal | mean_micro_bolus | median_micro_bolus | total_insulin_band_U | mean_step_reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| conservative_baseline_0p8_0p0 | 54–70 | 80 | 66.8079 | 0.8 | 0.8 | 0 | 0 | 2.048 | -0.234486 |
| conservative_baseline_0p8_0p0 | 70–100 | 998 | 87.8947 | 0.8 | 0.8 | 0 | 0 | 25.5488 | -0.0251741 |
| conservative_baseline_0p8_0p0 | 100–140 | 3080 | 121.1 | 0.8 | 0.8 | 0 | 0 | 78.848 | -0.00468658 |
| conservative_baseline_0p8_0p0 | 140–180 | 2461 | 158.899 | 0.8 | 0.8 | 0 | 0 | 63.0016 | -0.0428707 |
| conservative_baseline_0p8_0p0 | 180–250 | 3317 | 210.882 | 0.8 | 0.8 | 0 | 0 | 84.9152 | -0.166804 |
| conservative_baseline_0p8_0p0 | >250 | 6939 | 346.965 | 0.8 | 0.8 | 0 | 0 | 177.638 | -6.96661 |
| ppo | 54–70 | 244 | 64.1268 | 0.939576 | 0.947346 | 0.00773508 | 0 | 9.22357 | -0.744199 |
| ppo | 70–100 | 3629 | 88.7276 | 0.897995 | 0.889898 | 0.0201207 | 0 | 177.301 | -0.0240424 |
| ppo | 100–140 | 10391 | 120.535 | 0.868395 | 0.868141 | 0.0326619 | 0 | 628.141 | -0.00612389 |
| ppo | 140–180 | 7544 | 158.1 | 0.866054 | 0.865973 | 0.0370474 | 0.0035032 | 488.558 | -0.0435962 |
| ppo | 180–250 | 4980 | 209.112 | 0.872093 | 0.870503 | 0.0507894 | 0 | 391.908 | -0.165217 |
| ppo | >250 | 2012 | 286.38 | 0.918935 | 0.916424 | 0.0539411 | 0 | 167.694 | -1.14699 |

### Meal / time-phase behaviour

| controller | meal_phase | n_steps | mean_glucose | TIR_70_180_pct | TBR_below_70_pct | TAR_above_180_pct | TAR_above_250_pct | mean_basal | mean_micro_bolus | total_insulin_phase_U | mean_step_reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| conservative_baseline_0p8_0p0 | overnight | 6519 | 145.499 | 78.7697 | 0.460193 | 20.7701 | 1.1198 | 0.8 | 0 | 166.886 | -0.0495685 |
| conservative_baseline_0p8_0p0 | pre-breakfast | 2400 | 176.566 | 45.6667 | 2 | 52.3333 | 11.25 | 0.8 | 0 | 61.44 | -0.154237 |
| conservative_baseline_0p8_0p0 | breakfast window | 900 | 227.096 | 26.3333 | 0.222222 | 73.4444 | 37.4444 | 0.8 | 0 | 23.04 | -0.667872 |
| conservative_baseline_0p8_0p0 | 0–1h post-breakfast | 1107 | 325.309 | 1.71635 | 0 | 98.2836 | 84.4625 | 0.8 | 0 | 28.3392 | -7.1205 |
| conservative_baseline_0p8_0p0 | 1–2h post-breakfast | 917 | 353.366 | 0 | 0 | 100 | 91.8212 | 0.8 | 0 | 23.4752 | -6.08288 |
| conservative_baseline_0p8_0p0 | 2–4h post-breakfast | 1776 | 338.633 | 0.45045 | 0 | 99.5495 | 90.259 | 0.8 | 0 | 45.4656 | -3.8385 |
| conservative_baseline_0p8_0p0 | pre-lunch | 100 | 317.053 | 0 | 0 | 100 | 85 | 0.8 | 0 | 2.56 | -2.59276 |
| conservative_baseline_0p8_0p0 | lunch window | 1809 | 312.738 | 2.43228 | 0 | 97.5677 | 82.2001 | 0.8 | 0 | 46.3104 | -4.73067 |
| conservative_baseline_0p8_0p0 | 0–1h post-lunch | 366 | 405.693 | 0 | 0 | 100 | 100 | 0.8 | 0 | 9.3696 | -30.0503 |
| conservative_baseline_0p8_0p0 | 1–2h post-lunch | 162 | 414.089 | 0 | 0 | 100 | 100 | 0.8 | 0 | 4.1472 | -12.3837 |
| conservative_baseline_0p8_0p0 | 2–4h post-lunch | 312 | 376.481 | 0 | 0 | 100 | 100 | 0.8 | 0 | 7.9872 | -5.60075 |
| conservative_baseline_0p8_0p0 | pre-dinner | 17 | 288.855 | 0 | 0 | 100 | 100 | 0.8 | 0 | 0.4352 | -1.07392 |
| conservative_baseline_0p8_0p0 | dinner window | 331 | 318.455 | 0 | 0 | 100 | 87.9154 | 0.8 | 0 | 8.4736 | -4.48284 |
| conservative_baseline_0p8_0p0 | 0–1h post-dinner | 72 | 399.059 | 0 | 0 | 100 | 100 | 0.8 | 0 | 1.8432 | -24.2874 |
| conservative_baseline_0p8_0p0 | 1–2h post-dinner | 37 | 393.069 | 0 | 0 | 100 | 100 | 0.8 | 0 | 0.9472 | -12.2316 |
| conservative_baseline_0p8_0p0 | 2–4h post-dinner | 50 | 357.922 | 0 | 0 | 100 | 100 | 0.8 | 0 | 1.28 | -4.28146 |
| ppo | overnight | 6519 | 131.274 | 97.1928 | 0.751649 | 2.05553 | 0 | 0.910402 | 0.0133267 | 276.794 | -0.0260004 |
| ppo | pre-breakfast | 2400 | 126.4 | 92.4583 | 4 | 3.54167 | 0 | 0.902687 | 0.0292113 | 139.433 | -0.0576487 |
| ppo | breakfast window | 900 | 150.618 | 76.2222 | 0.666667 | 23.1111 | 0.333333 | 0.896463 | 0.142855 | 154.387 | -0.0646303 |
| ppo | 0–1h post-breakfast | 1200 | 215.611 | 21.8333 | 0 | 78.1667 | 20.8333 | 0.911724 | 0.0750025 | 125.013 | -0.258239 |
| ppo | 1–2h post-breakfast | 1200 | 187.394 | 47.8333 | 0 | 52.1667 | 9.75 | 0.84953 | 9.3959e-05 | 32.7347 | -0.145904 |
| ppo | 2–4h post-breakfast | 2400 | 129.214 | 92.75 | 0 | 7.25 | 0.0833333 | 0.826654 | 0.018271 | 107.337 | -0.0247431 |
| ppo | pre-lunch | 131 | 110.811 | 100 | 0 | 0 | 0 | 0.853241 | 0.0642101 | 11.9883 | -0.0107766 |
| ppo | lunch window | 2417 | 117.182 | 90.4427 | 2.52379 | 7.03351 | 0.413736 | 0.878726 | 0.0834328 | 269.621 | -0.0557507 |
| ppo | 0–1h post-lunch | 1200 | 230.098 | 15.4167 | 0 | 84.5833 | 32.9167 | 0.908617 | 0.0854525 | 137.434 | -0.446072 |
| ppo | 1–2h post-lunch | 1200 | 201.315 | 38 | 0 | 62 | 15.3333 | 0.842813 | 0.000376087 | 32.8153 | -0.211942 |
| ppo | 2–4h post-lunch | 2400 | 133.904 | 93.7083 | 0 | 6.29167 | 0.0833333 | 0.809551 | 0.0122469 | 91.5661 | -0.0228803 |
| ppo | pre-dinner | 263 | 110.175 | 100 | 0 | 0 | 0 | 0.836217 | 0.04459 | 18.7648 | -0.0108749 |
| ppo | dinner window | 2697 | 119.53 | 90.6192 | 1.1865 | 8.19429 | 0.593252 | 0.873715 | 0.0695654 | 263.023 | -0.0360542 |
| ppo | 0–1h post-dinner | 1200 | 250.413 | 9.33333 | 0 | 90.6667 | 48.9167 | 0.926393 | 0.0773689 | 128.416 | -0.849099 |
| ppo | 1–2h post-dinner | 1200 | 230.998 | 17.8333 | 0 | 82.1667 | 32.6667 | 0.864734 | 0 | 33.2058 | -0.54836 |
| ppo | 2–4h post-dinner | 1451 | 167.753 | 68.8491 | 0 | 31.1509 | 3.72157 | 0.831354 | 0.00072678 | 39.656 | -0.0851684 |
| ppo | late evening / post-dinner | 22 | 123.842 | 100 | 0 | 0 | 0 | 0.867192 | 0.00110426 | 0.634797 | -0.00856784 |

### Patient / day subgroup analysis

| subgroup | n_episodes | ppo_mean_reward | ppo_TIR70_180 | ppo_TIR70_250 | ppo_TBR70 | ppo_TBR54 | ppo_TAR180 | ppo_TAR250 | ppo_mean_g | ppo_tdi | ppo_fail | baseline_mean_reward | baseline_TIR70_180 | baseline_TIR70_250 | baseline_TBR70 | baseline_TBR54 | baseline_TAR180 | baseline_TAR250 | baseline_mean_g | baseline_tdi | baseline_fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| insulin_sensitive_patients | 50 | -53.9657 | 70 | 88.3472 | 1.51389 | 0 | 28.4861 | 10.1389 | 156.514 | 16.1881 | 0 | -493.26 | 43.3647 | 61.295 | 0.565858 | 0 | 56.0695 | 38.1392 | 226.059 | 4.62694 | 0.96 |
| insulin_resistant_patients | 50 | -21.872 | 79.75 | 95.9861 | 0.180556 | 0 | 20.0694 | 3.83333 | 149.07 | 21.0684 | 0 | -487.908 | 33.6343 | 60.1085 | 0 | 0 | 66.3657 | 39.8915 | 240.249 | 4.01306 | 0.98 |
| fast_meal_absorption_patients | 100 | -37.9188 | 74.875 | 92.1667 | 0.847222 | 0 | 24.2778 | 6.98611 | 152.792 | 18.6283 | 0 | -490.584 | 38.4995 | 60.7017 | 0.282929 | 0 | 61.2176 | 39.0153 | 233.154 | 4.32 | 0.97 |
| slow_meal_absorption_patients | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| high_basal_requirement_patients | 100 | -37.9188 | 74.875 | 92.1667 | 0.847222 | 0 | 24.2778 | 6.98611 | 152.792 | 18.6283 | 0 | -490.584 | 38.4995 | 60.7017 | 0.282929 | 0 | 61.2176 | 39.0153 | 233.154 | 4.32 | 0.97 |
| low_basal_requirement_patients | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| high_carb_days | 53 | -53.4186 | 69.8048 | 88.6072 | 0.812369 | 0 | 29.3829 | 10.5805 | 158.546 | 17.6113 | 0 | -462.963 | 42.7883 | 63.7735 | 0.186606 | 0 | 57.0251 | 36.0399 | 223.439 | 4.20565 | 1 |
| low_carb_days | 47 | -20.4404 | 80.5925 | 96.1806 | 0.886525 | 0 | 18.521 | 2.93292 | 146.303 | 19.775 | 0 | -521.731 | 33.6632 | 57.2379 | 0.391548 | 0 | 65.9453 | 42.3706 | 244.109 | 4.44895 | 0.93617 |
| early_meal_days | 48 | -45.5832 | 72.7286 | 90.2705 | 1.18634 | 0 | 26.0851 | 8.54311 | 155.304 | 18.2414 | 0 | -492.268 | 37.3305 | 59.3772 | 0.589435 | 0 | 62.0801 | 40.0334 | 234.299 | 4.304 | 0.958333 |
| late_meal_days | 52 | -30.844 | 76.8563 | 93.9169 | 0.534188 | 0 | 22.6095 | 5.54888 | 150.473 | 18.9853 | 0 | -489.029 | 39.5786 | 61.9244 | 0 | 0 | 60.4214 | 38.0756 | 232.097 | 4.33477 | 0.980769 |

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

Generated at 2026-05-11T05:34:57.952549+00:00 (UTC).
