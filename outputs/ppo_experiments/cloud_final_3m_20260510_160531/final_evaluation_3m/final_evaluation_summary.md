# Final Test-Set Evaluation of Safety-Shielded Frame-Stacked PPO Insulin Controller

## Model evaluated

- model path: `outputs\ppo_experiments\cloud_final_3m_20260510_160531\checkpoints\best_validation_model.zip`
- checkpoint source: `best_validation`
- validation score (if available): 72.4583
- validation checkpoint timestep (if available): 2,750,000
- generated at (UTC): `2026-05-11T03:34:15.858086+00:00`
- git commit hash: `45c05f5736503a510d61d22669493af48cddcd92`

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
| Mean episode reward | -36.23 | -490.51 |
| TIR 70–180 (%) | 74.75% | 38.51% |
| TIR 70–250 (%) | 92.08% | 60.71% |
| TBR <70 (%) | 1.33% | 0.28% |
| TBR <54 (%) | 0.03% | 0.00% |
| TAR >180 (%) | 23.92% | 61.21% |
| TAR >250 (%) | 6.59% | 39.00% |
| Mean glucose (mg/dL) | 149.7 | 233.1 |
| Glucose CV (%) | 34.71% | 42.00% |
| Total daily insulin (U) | 18.87 | 4.32 |
| Shield intervention rate | 0.0000 | 0.0000 |
| Failure rate (%) | 1.00% | 97.00% |

## PPO minus baseline deltas

| Metric | PPO − Baseline |
| --- | --- |
| Δ TIR 70–180 (%) | 36.25 |
| Δ TIR 70–250 (%) | 31.37 |
| Δ TBR <70 (%) | 1.05 |
| Δ TBR <54 (%) | 0.03 |
| Δ TAR >180 (%) | -37.29 |
| Δ TAR >250 (%) | -32.41 |
| Δ mean glucose (mg/dL) | -83.5 |
| Δ failure rate (%) | -96.00 |
| Δ total daily insulin (U) | 14.55 |
| Δ shield intervention rate | 0.0000 |
| Δ mean episode reward | 454.28 |

## Safety summary

| Safety metric | PPO (ppo) | Baseline (conservative_baseline_0p8_0p0) |
| --- | --- | --- |
| Severe hypo episodes (TBR<54 step-count, sum) | 6 | 0 |
| Hypo episodes (TBR<70 step-count, sum) | 369 | 80 |
| Hyper >250 episodes (step-count, sum) | 1890 | 6937 |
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

## Extended diagnostic statistics

The following tables mirror the diagnostic evaluation CSVs (`diagnostic_aggregate_metrics.csv`, `diagnostic_reward_components.csv`, etc.). Reward decomposition uses per-step logged components summed per episode (penalty costs: larger is worse).

### Executive summary (diagnostic)

| Metric | ppo | conservative_baseline_0p8_0p0 |
| --- | --- | --- |
| TIR 70–180 | 74.75% | 38.51% |
| TIR 70–250 | 92.08% | 60.71% |
| TBR <70 | 1.33% | 0.28% |
| TBR <54 | 0.03% | 0.00% |
| TAR >180 | 23.92% | 61.21% |
| TAR >250 | 6.59% | 39.00% |
| Mean glucose (mg/dL) | 149.7 | 233.1 |
| Mean episode reward | -36.225163994900534 | -490.50705576935326 |
| Total daily insulin (U) | 18.87122886359417 | 4.322066366884226 |
| Failure rate | 1.00% | 97.00% |

*Automated interpretation.* PPO increased TIR 70–180 meaningfully versus baseline. Hyperglycemia exposure (TAR >180) was lower with PPO. Time below 70 mg/dL increased under PPO. Total daily insulin was higher with PPO  (mean Δ ≈ 14.55 U/day).

### Expanded aggregate metrics (per controller)

**ppo**

| Metric | Mean | SD | Median | IQR | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Mean episode reward | -36.2252 | 39.0243 | -24.0772 | 25.5467 | -318.742 | -8.03397 |
| TIR 70–180 (%) | 74.7547 | 10.8474 | 76.0417 | 11.9792 | 37.9747 | 93.0556 |
| TIR 70–250 (%) | 92.0808 | 8.19004 | 94.4444 | 12.1528 | 57.384 | 100 |
| TBR <70 (%) | 1.32832 | 4.18161 | 0 | 0 | 0 | 26.5823 |
| TBR <54 (%) | 0.0253165 | 0.251896 | 0 | 0 | 0 | 2.53165 |
| TAR >180 (%) | 23.9169 | 8.66997 | 23.9583 | 11.2847 | 6.94444 | 48.2639 |
| TAR >250 (%) | 6.59089 | 5.90947 | 5.55556 | 9.72222 | 0 | 21.875 |
| Mean glucose (mg/dL) | 149.657 | 12.7134 | 147.304 | 18.4103 | 126.701 | 182.985 |
| Median glucose (mg/dL) | 137.613 | 16.6167 | 139.859 | 20.6278 | 97.5754 | 178.359 |
| Min glucose (mg/dL) | 81.9715 | 13.5631 | 78.2495 | 22.2585 | 52.0677 | 125.232 |
| Max glucose (mg/dL) | 280.686 | 42.5137 | 279.209 | 59.2898 | 193.382 | 385.469 |
| Glucose CV (%) | 34.7114 | 8.39545 | 33.9841 | 12.4878 | 16.703 | 55.1868 |
| Failure rate (fraction) | 0.01 | 0.0994987 | 0 | 0 | 0 | 1 |
| Mean reward per step | -0.128163 | 0.153605 | -0.0836014 | 0.0887039 | -1.3449 | -0.0278957 |
| Total daily insulin (U) | 18.8712 | 4.40306 | 18.3266 | 5.46772 | 8.73417 | 30.3174 |

**conservative_baseline_0p8_0p0**

| Metric | Mean | SD | Median | IQR | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Mean episode reward | -490.507 | 177.024 | -465.211 | 287.842 | -1081.01 | -272.184 |
| TIR 70–180 (%) | 38.5096 | 14.4126 | 39.7113 | 25.3568 | 10.1266 | 70.7547 |
| TIR 70–250 (%) | 60.7135 | 14.7886 | 57.3214 | 16.6348 | 31.9444 | 92.6136 |
| TBR <70 (%) | 0.282929 | 2.06996 | 0 | 0 | 0 | 18.4028 |
| TBR <54 (%) | 0 | 0 | 0 | 0 | 0 | 0 |
| TAR >180 (%) | 61.2074 | 14.311 | 60.0289 | 24.8102 | 29.2453 | 89.8734 |
| TAR >250 (%) | 39.0035 | 14.644 | 42.227 | 16.342 | 7.38636 | 68.0556 |
| Mean glucose (mg/dL) | 233.141 | 30.877 | 233.451 | 42.0715 | 158.174 | 303.946 |
| Median glucose (mg/dL) | 208.337 | 52.7695 | 201.079 | 62.4152 | 88.9273 | 333.451 |
| Min glucose (mg/dL) | 111.657 | 18.7456 | 111.818 | 27.6959 | 65.0733 | 141.908 |
| Max glucose (mg/dL) | 454.376 | 10.4537 | 453.82 | 7.66742 | 384.75 | 468.154 |
| Glucose CV (%) | 42.0001 | 9.31912 | 41.3398 | 11.4418 | 26.8485 | 70.1563 |
| Failure rate (fraction) | 0.97 | 0.170587 | 1 | 0 | 0 | 1 |
| Mean reward per step | -2.9355 | 0.770938 | -2.85146 | 0.801034 | -5.18627 | -1.22136 |
| Total daily insulin (U) | 4.32207 | 1.18907 | 4.43039 | 1.42131 | 2.38166 | 7.37545 |

### Reward decomposition (mean ± SD over episodes)

| Component | ppo (mean ± SD) | conservative_baseline_0p8_0p0 (mean ± SD) | Difference |
| --- | --- | --- | --- |
| Total episode reward (RL return) | -36.225 ± 39.024 | -490.507 ± 177.024 | 454.28189177445273 |
| Glucose risk component | 17.721 ± 6.506 | 37.243 ± 16.725 | -19.52209901760601 |
| Hypo penalty (<70) | 1.467 ± 8.400 | 0.114 ± 0.924 | 1.3534415530641681 |
| Severe hypo penalty (<54) | 0.009 ± 0.089 | 0.000 ± 0.000 | 0.00896712948120042 |
| Hyperglycemia >180 penalty | 5.646 ± 5.228 | 44.251 ± 25.918 | -38.605296166878915 |
| Hyperglycemia >250 penalty | 8.676 ± 16.128 | 214.899 ± 142.883 | -206.22294032391846 |
| Insulin magnitude penalty | 0.626 ± 0.230 | 0.000 ± 0.000 | 0.6256909340053162 |
| Insulin smoothness / change penalty | 0.080 ± 0.018 | 0.000 ± 0.000 | 0.08034411739995993 |
| Terminal / failure penalty | 2.000 ± 19.900 | 194.000 ± 34.117 | -192.0 |

### Reward by episode category

| category | category_key | ppo_n | ppo_mean_reward | ppo_TIR70_180 | ppo_TIR70_250 | ppo_TBR70 | ppo_TBR54 | ppo_TAR180 | ppo_TAR250 | ppo_mean_g | ppo_tdi | ppo_failrate | baseline_n | baseline_mean_reward | baseline_TIR70_180 | baseline_TIR70_250 | baseline_TBR70 | baseline_TBR54 | baseline_TAR180 | baseline_TAR250 | baseline_mean_g | baseline_tdi | baseline_failrate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All episodes | all_episodes | 100 | -36.2252 | 74.7547 | 92.0808 | 1.32832 | 0.0253165 | 23.9169 | 6.59089 | 149.657 | 18.8712 | 0.01 | 100 | -490.507 | 38.5096 | 60.7135 | 0.282929 | 0 | 61.2074 | 39.0035 | 233.141 | 4.32207 | 0.97 |
| Successful episodes only | successful_episodes | 99 | -33.3715 | 75.1263 | 92.4313 | 1.07323 | 0 | 23.8005 | 6.49551 | 149.701 | 18.9736 | 0 | 99 | -488.956 | 38.6692 | 60.8569 | 0.185887 | 0 | 61.1449 | 38.9572 | 233.23 | 4.2951 | 0.969697 |
| Failed episodes only | failed_episodes | 1 | -318.742 | 37.9747 | 57.384 | 26.5823 | 2.53165 | 35.443 | 16.0338 | 145.289 | 8.73417 | 1 | 1 | -644.067 | 22.7106 | 46.5201 | 9.89011 | 0 | 67.3993 | 43.5897 | 224.353 | 6.99131 | 1 |
| Episodes with any glucose <70 | any_glucose_lt_70 | 15 | -69.5477 | 58.9437 | 79.5432 | 8.85549 | 0.168776 | 32.2008 | 11.6013 | 151.461 | 14.2974 | 0.0666667 | 15 | -495.053 | 43.752 | 60.8095 | 1.88619 | 0 | 54.3618 | 37.3043 | 218.678 | 5.03648 | 0.866667 |
| Episodes with any glucose <54 | any_glucose_lt_54 | 1 | -318.742 | 37.9747 | 57.384 | 26.5823 | 2.53165 | 35.443 | 16.0338 | 145.289 | 8.73417 | 1 | 1 | -644.067 | 22.7106 | 46.5201 | 9.89011 | 0 | 67.3993 | 43.5897 | 224.353 | 6.99131 | 1 |
| Episodes with TAR >250% > 10% | tar_gt250_gt_10pct | 24 | -83.2941 | 62.2304 | 81.1815 | 3.46581 | 0.105485 | 34.3038 | 15.3527 | 162.776 | 17.6788 | 0.0416667 | 24 | -454.195 | 46.1617 | 65.4479 | 0.412088 | 0 | 53.4262 | 34.14 | 216.459 | 4.21805 | 1 |
| Episodes with TIR 70–180 > 70% | tir_70_180_gt_70pct | 76 | -23.1784 | 79.491 | 95.3856 | 0.182749 | 0 | 20.3262 | 4.43165 | 145.365 | 19.2741 | 0 | 76 | -489.09 | 36.9113 | 60.2418 | 0 | 0 | 63.0887 | 39.7582 | 236.466 | 4.25989 | 0.986842 |
| Episodes with TIR 70–180 < 50% | tir_70_180_lt_50pct | 4 | -130.525 | 45.3444 | 69.7279 | 17.4963 | 0.632911 | 37.1594 | 12.7758 | 151.567 | 11.0397 | 0.25 | 4 | -428.205 | 41.3533 | 60.573 | 7.07322 | 0 | 51.5734 | 32.3538 | 193.057 | 5.96695 | 0.75 |

### Insulin / action summary

| controller | n_steps | basal_mean | basal_median | basal_std | basal_min | basal_max | pct_basal_eq0 | pct_basal_lt0p5 | pct_basal_gt1 | pct_basal_gt1p2 | pct_basal_near_max | micro_mean | micro_median | micro_std | micro_min | micro_max | micro_total_U_per_day_mean | pct_micro_eq0 | pct_micro_gt0 | pct_micro_gt0p05 | pct_micro_gt0p10 | pct_micro_near_max | total_basal_U_per_day_mean | total_micro_U_per_day_mean | total_insulin_U_per_day_mean | basal_fraction_of_total | micro_fraction_of_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo | 28749 | 1.0208 | 1.02457 | 0.0977371 | 0.739865 | 1.28366 | 0 | 0 | 59.3551 | 2.69575 | 0 | 0.032964 | 0 | 0.0628244 | 0 | 0.2 | 9.47682 | 66.7258 | 33.2742 | 20.6268 | 13.8614 | 9.28728 | 9.39441 | 9.47682 | 18.8712 | 0.497817 | 0.502183 |
| conservative_baseline_0p8_0p0 | 16877 | 0.8 | 0.8 | 0 | 0.8 | 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 0 | 4.32207 | 0 | 4.32207 | 1 | 0 |

### Glucose-band conditional behaviour

| controller | glucose_band | n_steps | mean_glucose | mean_basal | median_basal | mean_micro_bolus | median_micro_bolus | total_insulin_band_U | mean_step_reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| conservative_baseline_0p8_0p0 | 54–70 | 80 | 66.7887 | 0.8 | 0.8 | 0 | 0 | 2.04874 | -0.23601 |
| conservative_baseline_0p8_0p0 | 70–100 | 999 | 87.8837 | 0.8 | 0.8 | 0 | 0 | 25.5836 | -0.0252023 |
| conservative_baseline_0p8_0p0 | 100–140 | 3080 | 121.087 | 0.8 | 0.8 | 0 | 0 | 78.8764 | -0.00467984 |
| conservative_baseline_0p8_0p0 | 140–180 | 2462 | 158.889 | 0.8 | 0.8 | 0 | 0 | 63.0499 | -0.0428557 |
| conservative_baseline_0p8_0p0 | 180–250 | 3319 | 210.901 | 0.8 | 0.8 | 0 | 0 | 84.997 | -0.166886 |
| conservative_baseline_0p8_0p0 | >250 | 6937 | 346.974 | 0.8 | 0.8 | 0 | 0 | 177.651 | -6.9674 |
| ppo | <54 | 6 | 52.9301 | 1.04777 | 1.0465 | 0 | 0 | 0.201245 | -37.0967 |
| ppo | 54–70 | 363 | 65.8033 | 1.01216 | 0.949493 | 0 | 0 | 11.7615 | -0.448155 |
| ppo | 70–100 | 4876 | 86.5163 | 1.00867 | 1.00539 | 0.0112055 | 0 | 212.079 | -0.0289518 |
| ppo | 100–140 | 9389 | 120.535 | 1.01881 | 1.02564 | 0.0275978 | 0 | 565.324 | -0.00655311 |
| ppo | 140–180 | 7245 | 158.214 | 1.02892 | 1.03214 | 0.0382993 | 0 | 516.11 | -0.0444436 |
| ppo | 180–250 | 4980 | 209.847 | 1.00833 | 1.00689 | 0.0527042 | 0 | 423.213 | -0.168394 |
| ppo | >250 | 1890 | 282.362 | 1.06528 | 1.06757 | 0.0497263 | 0 | 158.434 | -0.991516 |

### Meal / time-phase behaviour

| controller | meal_phase | n_steps | mean_glucose | TIR_70_180_pct | TBR_below_70_pct | TAR_above_180_pct | TAR_above_250_pct | mean_basal | mean_micro_bolus | total_insulin_phase_U | mean_step_reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| conservative_baseline_0p8_0p0 | overnight | 6519 | 145.475 | 78.7851 | 0.460193 | 20.7547 | 1.1198 | 0.8 | 0 | 166.946 | -0.0495408 |
| conservative_baseline_0p8_0p0 | pre-breakfast | 2400 | 176.519 | 45.7083 | 2 | 52.2917 | 11.2083 | 0.8 | 0 | 61.4621 | -0.154124 |
| conservative_baseline_0p8_0p0 | breakfast window | 900 | 227.042 | 26.3333 | 0.222222 | 73.4444 | 37.4444 | 0.8 | 0 | 23.0483 | -0.667184 |
| conservative_baseline_0p8_0p0 | 0–1h post-breakfast | 1107 | 325.245 | 1.71635 | 0 | 98.2836 | 84.3722 | 0.8 | 0 | 28.3494 | -7.11734 |
| conservative_baseline_0p8_0p0 | 1–2h post-breakfast | 919 | 353.508 | 0 | 0 | 100 | 91.839 | 0.8 | 0 | 23.5349 | -6.09252 |
| conservative_baseline_0p8_0p0 | 2–4h post-breakfast | 1776 | 338.556 | 0.45045 | 0 | 99.5495 | 90.1464 | 0.8 | 0 | 45.482 | -3.83426 |
| conservative_baseline_0p8_0p0 | pre-lunch | 100 | 316.977 | 0 | 0 | 100 | 85 | 0.8 | 0 | 2.56092 | -2.5893 |
| conservative_baseline_0p8_0p0 | lunch window | 1809 | 312.66 | 2.43228 | 0 | 97.5677 | 82.2001 | 0.8 | 0 | 46.3271 | -4.72728 |
| conservative_baseline_0p8_0p0 | 0–1h post-lunch | 366 | 405.601 | 0 | 0 | 100 | 100 | 0.8 | 0 | 9.37297 | -30.0419 |
| conservative_baseline_0p8_0p0 | 1–2h post-lunch | 162 | 413.983 | 0 | 0 | 100 | 100 | 0.8 | 0 | 4.14869 | -12.3735 |
| conservative_baseline_0p8_0p0 | 2–4h post-lunch | 312 | 376.373 | 0 | 0 | 100 | 100 | 0.8 | 0 | 7.99007 | -5.59272 |
| conservative_baseline_0p8_0p0 | pre-dinner | 17 | 288.737 | 0 | 0 | 100 | 100 | 0.8 | 0 | 0.435357 | -1.07088 |
| conservative_baseline_0p8_0p0 | dinner window | 331 | 318.353 | 0 | 0 | 100 | 87.9154 | 0.8 | 0 | 8.47665 | -4.47832 |
| conservative_baseline_0p8_0p0 | 0–1h post-dinner | 72 | 398.948 | 0 | 0 | 100 | 100 | 0.8 | 0 | 1.84386 | -24.2776 |
| conservative_baseline_0p8_0p0 | 1–2h post-dinner | 37 | 392.955 | 0 | 0 | 100 | 100 | 0.8 | 0 | 0.947541 | -12.2221 |
| conservative_baseline_0p8_0p0 | 2–4h post-dinner | 50 | 357.81 | 0 | 0 | 100 | 100 | 0.8 | 0 | 1.28046 | -4.27434 |
| ppo | overnight | 6519 | 129.279 | 98.1285 | 1.1198 | 0.751649 | 0 | 1.04922 | 0.00917007 | 278.734 | -0.0251932 |
| ppo | pre-breakfast | 2400 | 123.068 | 93.8333 | 5.625 | 0.541667 | 0 | 1.02306 | 0.0211952 | 129.468 | -0.052576 |
| ppo | breakfast window | 900 | 150.413 | 77.1111 | 0.555556 | 22.3333 | 0.222222 | 0.994177 | 0.15992 | 172.57 | -0.0658363 |
| ppo | 0–1h post-breakfast | 1200 | 215.187 | 19.8333 | 0 | 80.1667 | 21 | 0.978416 | 0.0654162 | 116.084 | -0.240783 |
| ppo | 1–2h post-breakfast | 1200 | 184.576 | 50.4167 | 0 | 49.5833 | 8.66667 | 0.929756 | 0 | 35.7155 | -0.128023 |
| ppo | 2–4h post-breakfast | 2400 | 126.403 | 90.75 | 0.375 | 8.875 | 0.291667 | 0.939832 | 0.0149502 | 108.085 | -0.0288936 |
| ppo | pre-lunch | 131 | 109.364 | 99.2366 | 0 | 0.763359 | 0 | 0.98252 | 0.0428876 | 9.73847 | -0.0179713 |
| ppo | lunch window | 2417 | 117.255 | 91.3943 | 1.07571 | 7.53 | 0.45511 | 0.99749 | 0.0809007 | 272.715 | -0.0390678 |
| ppo | 0–1h post-lunch | 1200 | 232.502 | 12.5 | 0 | 87.5 | 34.5 | 0.972882 | 0.0881518 | 143.154 | -0.45536 |
| ppo | 1–2h post-lunch | 1200 | 198.409 | 39.8333 | 0 | 60.1667 | 15.3333 | 0.960503 | 0 | 36.8966 | -0.21077 |
| ppo | 2–4h post-lunch | 2400 | 125.468 | 93.7083 | 0 | 6.29167 | 0.0833333 | 1.01326 | 0.00550126 | 91.0495 | -0.0247796 |
| ppo | pre-dinner | 263 | 100.917 | 93.1559 | 6.84411 | 0 | 0 | 1.07437 | 0.0222256 | 14.8905 | -0.0762679 |
| ppo | dinner window | 2674 | 113.313 | 88.7809 | 3.85191 | 7.36724 | 0.336574 | 1.09322 | 0.0622703 | 260.089 | -0.135292 |
| ppo | 0–1h post-dinner | 1188 | 247.618 | 5.55556 | 0 | 94.4444 | 45.1178 | 1.07607 | 0.0718405 | 126.269 | -0.683614 |
| ppo | 1–2h post-dinner | 1188 | 225.837 | 17.7609 | 0 | 82.2391 | 28.7879 | 1.05715 | 0 | 40.2031 | -0.428999 |
| ppo | 2–4h post-dinner | 1447 | 162.777 | 69.9378 | 0 | 30.0622 | 1.86593 | 1.07478 | 0.00061028 | 50.6676 | -0.0701887 |
| ppo | late evening / post-dinner | 22 | 119.984 | 100 | 0 | 0 | 0 | 1.12551 | 0 | 0.792642 | -0.00673255 |

### Patient / day subgroup analysis

| subgroup | n_episodes | ppo_mean_reward | ppo_TIR70_180 | ppo_TIR70_250 | ppo_TBR70 | ppo_TBR54 | ppo_TAR180 | ppo_TAR250 | ppo_mean_g | ppo_tdi | ppo_fail | baseline_mean_reward | baseline_TIR70_180 | baseline_TIR70_250 | baseline_TBR70 | baseline_TBR54 | baseline_TAR180 | baseline_TAR250 | baseline_mean_g | baseline_tdi | baseline_fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| insulin_sensitive_patients | 50 | -51.324 | 69.5998 | 88.1755 | 2.65665 | 0.0506329 | 27.7436 | 9.1679 | 151.498 | 16.563 | 0.02 | -493.147 | 43.388 | 61.3019 | 0.565858 | 0 | 56.0461 | 38.1322 | 226.046 | 4.62912 | 0.96 |
| insulin_resistant_patients | 50 | -21.1263 | 79.9097 | 95.9861 | 0 | 0 | 20.0903 | 4.01389 | 147.817 | 21.1795 | 0 | -487.867 | 33.6313 | 60.1252 | 0 | 0 | 66.3687 | 39.8748 | 240.237 | 4.01501 | 0.98 |
| fast_meal_absorption_patients | 100 | -36.2252 | 74.7547 | 92.0808 | 1.32832 | 0.0253165 | 23.9169 | 6.59089 | 149.657 | 18.8712 | 0.01 | -490.507 | 38.5096 | 60.7135 | 0.282929 | 0 | 61.2074 | 39.0035 | 233.141 | 4.32207 | 0.97 |
| slow_meal_absorption_patients | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| high_basal_requirement_patients | 100 | -36.2252 | 74.7547 | 92.0808 | 1.32832 | 0.0253165 | 23.9169 | 6.59089 | 149.657 | 18.8712 | 0.01 | -490.507 | 38.5096 | 60.7135 | 0.282929 | 0 | 61.2074 | 39.0035 | 233.141 | 4.32207 | 0.97 |
| low_basal_requirement_patients | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| high_carb_days | 53 | -49.6214 | 69.9972 | 88.3796 | 2.05423 | 0.0477669 | 27.9486 | 9.56615 | 153.21 | 17.994 | 0.0188679 | -462.652 | 42.8181 | 63.8053 | 0.186606 | 0 | 56.9953 | 36.0081 | 223.388 | 4.20716 | 1 |
| low_carb_days | 47 | -21.1187 | 80.1197 | 96.2544 | 0.509752 | 0 | 19.3706 | 3.23582 | 145.651 | 19.8604 | 0 | -521.918 | 33.6512 | 57.2271 | 0.391548 | 0 | 65.9573 | 42.3814 | 244.14 | 4.45164 | 0.93617 |
| early_meal_days | 48 | -41.8268 | 73.3244 | 90.0265 | 2.21757 | 0.0527426 | 24.458 | 7.75591 | 149.846 | 18.6226 | 0.0208333 | -491.937 | 37.3634 | 59.4123 | 0.589435 | 0 | 62.0472 | 39.9983 | 234.249 | 4.30555 | 0.958333 |
| late_meal_days | 52 | -31.0544 | 76.0751 | 93.977 | 0.507479 | 0 | 23.4175 | 5.51549 | 149.484 | 19.1007 | 0 | -489.188 | 39.5677 | 61.9147 | 0 | 0 | 60.4323 | 38.0853 | 232.119 | 4.33731 | 0.980769 |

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

Diagnostic figures (`diag_*.png`):

- `diag_band_mean_basal.png`: ![diag_band_mean_basal](plots/diag_band_mean_basal.png)
- `diag_band_mean_micro.png`: ![diag_band_mean_micro](plots/diag_band_mean_micro.png)
- `diag_dist_basal_multiplier.png`: ![diag_dist_basal_multiplier](plots/diag_dist_basal_multiplier.png)
- `diag_dist_episode_reward.png`: ![diag_dist_episode_reward](plots/diag_dist_episode_reward.png)
- `diag_dist_mean_glucose.png`: ![diag_dist_mean_glucose](plots/diag_dist_mean_glucose.png)
- `diag_dist_micro_bolus.png`: ![diag_dist_micro_bolus](plots/diag_dist_micro_bolus.png)
- `diag_dist_tar_above_250.png`: ![diag_dist_tar_above_250](plots/diag_dist_tar_above_250.png)
- `diag_dist_tbr_below_70.png`: ![diag_dist_tbr_below_70](plots/diag_dist_tbr_below_70.png)
- `diag_dist_tir_70_180.png`: ![diag_dist_tir_70_180](plots/diag_dist_tir_70_180.png)
- `diag_dist_tir_70_250.png`: ![diag_dist_tir_70_250](plots/diag_dist_tir_70_250.png)
- `diag_dist_total_insulin.png`: ![diag_dist_total_insulin](plots/diag_dist_total_insulin.png)
- `diag_mean_glucose_curve.png`: ![diag_mean_glucose_curve](plots/diag_mean_glucose_curve.png)
- `diag_mean_insulin_curve.png`: ![diag_mean_insulin_curve](plots/diag_mean_insulin_curve.png)
- `diag_phase_mean_basal.png`: ![diag_phase_mean_basal](plots/diag_phase_mean_basal.png)
- `diag_phase_mean_micro.png`: ![diag_phase_mean_micro](plots/diag_phase_mean_micro.png)
- `diag_traj_ep34_median_tir.png`: ![diag_traj_ep34_median_tir](plots/diag_traj_ep34_median_tir.png)
- `diag_traj_ep46_high_tir.png`: ![diag_traj_ep46_high_tir](plots/diag_traj_ep46_high_tir.png)
- `diag_traj_ep81_failed.png`: ![diag_traj_ep81_failed](plots/diag_traj_ep81_failed.png)
- `diag_traj_ep81_hypo.png`: ![diag_traj_ep81_hypo](plots/diag_traj_ep81_hypo.png)
- `diag_traj_ep82_hyper.png`: ![diag_traj_ep82_hyper](plots/diag_traj_ep82_hyper.png)

Generated at 2026-05-11T03:34:24.150375+00:00 (UTC).
