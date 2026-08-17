# EAT Evaluation Metrics

**Cases (masks):** 342  **Matched to metadata:** 342

## Primary Endpoints (CIP acceptance)

| Endpoint | Point | 95% CI | Acceptance | Result |
| --- | --- | --- | --- | --- |
| EAT segmentation DICE | 0.8870 | [0.8816, 0.8924] | mean > 0.85 AND LB > 0.80 | **PASS** |
| EAT volume ICC | 0.9816 | [0.9800, 0.9900] | ICC > 0.95 AND LB > 0.90 | **PASS** |

## Sample Size Justification (CIP Section 6.3)

| Primary endpoint | Required n | Formula | Key assumptions |
| --- | --- | --- | --- |
| CAC segmentation DICE | 335 | n = (z_a + z_b)^2 * sigma^2 / (mu_1 - mu_0)^2 | known Dice 0.89; acceptance/design null 0.85; delta 0.04; SD 0.25; acceptance LB > 0.80; alpha 0.05; power 0.90 |
| CAC vessel-label Kappa | 280 | Donner & Eliasziw (1992) chi-square goodness-of-fit | expected kappa 0.90; minimum 0.80; LM/LAD/LCX/RCA 0.05/0.45/0.15/0.35; alpha 0.05; power 0.90; raters 2 |
| Total Agatston ICC | 83 | Walter-Eliasziw-Donner (1998) Fisher-z ICC test | expected ICC 0.95; null ICC 0.90; alpha 0.05; power 0.90; raters 2 |
| EAT segmentation DICE | 5 | n = (z_a + z_b)^2 * sigma^2 / (mu_1 - mu_0)^2 | known Dice 0.89; acceptance/design null 0.85; delta 0.04; SD 0.03; acceptance LB > 0.80; alpha 0.05; power 0.90 |
| EAT volume ICC | 83 | Walter-Eliasziw-Donner (1998) Fisher-z ICC test | expected ICC 0.95; null ICC 0.90; alpha 0.05; power 0.90; raters 2 |

Driving endpoint: CAC segmentation DICE (n = 335).
CIP total study sample-size requirement with buffer: 380.

## EAT Volume Agreement

| Metric | Value |
| --- | --- |
| ICC(2,1) absolute agreement | 0.9816  CI95 = [0.98, 0.99]  n = 322 (outliers removed: 20) |
| Pearson r | 0.9706 |
| Bland-Altman bias (Pred - GT) | -3.152 cm3 |
| Bland-Altman SD of bias | 10.696 cm3 |
| Bland-Altman 95% LoA | [-24.12, 17.81] cm3 |

## EAT Volume Regression

| n | Slope | Intercept | Residual SE | Pearson r | R^2 |
| --- | --- | --- | --- | --- | --- |
| 342 | 0.9517 | 2.0452 | 10.4936 | 0.9706 | 0.9421 |

## Volume Error

| Metric | Value |
| --- | --- |
| Mean GT volume | 107.52 cm3 |
| Mean Pred volume | 104.37 cm3 |
| Mean abs error | 7.631 cm3 |
| Mean relative error | 7.21 %  (n = 342 with GT > 0) |

## Dice / Kappa

| Metric | Value |
| --- | --- |
| Mean Dice | 0.8870 |
| Mean voxel kappa | 0.8841 |
| Mean over-seg volume | 9.707 cm3 |
| Mean under-seg volume | 12.859 cm3 |

## Pooled Voxel Confusion (%)

| TP | FP | FN | TN |
| --- | --- | --- | --- |
| 2.367 | 0.236 | 0.340 | 97.057 |

**Voxel Dice (pooled):** 0.8916

## Normalized Voxel Confusion Matrix (%)

| | Pred + | Pred - |

| --- | --- | --- |

| Actual + | 87.45 | 12.55 |

| Actual - | 0.24 | 99.76 |

## Outputs Written

- `data/eat_bland_altman.csv`
- `data/eat_per_case_metrics.csv`
- `data/eat_regression_summary.csv`
- `data/eat_stratified_metrics.csv`
- `dataset/dataset_eat_demographics.csv`
- `dataset/dataset_eat_stratified.csv`
- `dataset/dataset_eat_study_totals.csv`
- `plots/eat_bland_altman.png`
- `plots/eat_regression.png`
- `plots/eat_volume_dist.png`
