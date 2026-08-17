# CAC Evaluation Metrics

**Cases (segmentation):** 341  **Cases (Agatston):** 341

> Agatston scores computed from DICOM CT + masks via the vendored `medclarity_metrics/agaston.py` (authoritative), for both GT and predicted masks.

## Primary Endpoints (CIP acceptance)

| Endpoint | Point | 95% CI | Acceptance | Result |
| --- | --- | --- | --- | --- |
| CAC segmentation DICE | 0.9106 | [0.8888, 0.9324] | mean > 0.85 AND LB > 0.80 | **PASS** |
| Total Agatston ICC | 0.9986 | [1.0000, 1.0000] | ICC > 0.95 AND LB > 0.90 | **PASS** |
| CAC voxel-fg Kappa (secondary) | 0.8602 | [0.8201, 0.9003] | — | — |
| CAC vessel-label Kappa | 0.9434 | [0.9304, 0.9556] | kappa > 0.80 AND LB > 0.75 | **PASS** |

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

## Segmentation Dice

| Metric | Value |
| --- | --- |
| Multiclass macro (per-case) | 0.7706 |
| Multiclass macro (per-label) | 0.7218 |
| Multiclass micro | 0.8787 |
| Binary macro (per-case) | 0.9106 |
| Binary micro | 0.9253 |

**Per-label Dice (micro):** LAD = 0.9223, LCX = 0.7948, RCA = 0.8891, LM = 0.7108

## CAC Multi-class Classification Performance

| Class | Support | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| background | 7198530248 | 1.000 | 1.000 | 1.000 | 1.000 |
| LAD | 89635 | 1.000 | 0.919 | 0.926 | 0.922 |
| LCX | 29270 | 1.000 | 0.783 | 0.807 | 0.795 |
| RCA | 74095 | 1.000 | 0.889 | 0.889 | 0.889 |
| LM | 13136 | 1.000 | 0.716 | 0.706 | 0.711 |
| **MACRO_AVG** | 7198736384 | 1.000 | 0.861 | 0.865 | 0.863 |
| **OVERALL** | 7198736384 | 1.000 | 1.000 | 1.000 | 1.000 |

## Binary Overlap (micro)

| IoU | Sens | Prec | Spec |
| --- | --- | --- | --- |
| 0.8609 | 0.9283 | 0.9223 | 1.0000 |

## Voxel Kappa (mean per-case)

| binary | multiclass-all | multiclass-fg |
| --- | --- | --- |
| 0.8598 | 0.8298 | 0.8602 |

## Agatston ICC(2,1) Absolute Agreement

| Label | ICC | CI95 | n | Outliers removed |
| --- | --- | --- | --- | --- |
| LAD | 0.9955 | [0.99, 1.00] | 335 | 6 |
| LCX | 0.9920 | [0.99, 0.99] | 336 | 5 |
| RCA | 0.9875 | [0.98, 0.99] | 336 | 5 |
| LM | 0.9684 | [0.96, 0.97] | 321 | 20 |
| TOTAL | 0.9986 | [1.00, 1.00] | 338 | 3 |

**Pearson r (total):** 0.9492

## Total Agatston Bland-Altman

| n | Bias (Pred - GT) | SD of bias | 95% LoA lower | 95% LoA upper |
| --- | --- | --- | --- | --- |
| 341 | 2.3514 | 122.6497 | -238.0420 | 242.7448 |

## Per-lesion Vessel-label Kappa (Primary)

| Kappa | SE | 95% CI | p-value | Pairs | Method |
| --- | --- | --- | --- | --- | --- |
| 0.9434 | 0.0064 | [0.93, 0.96] | 0 | 2017 | one-sided Wald z, H0: kappa <= 0, SE from bootstrap |

## CAC-DRS Category Agreement (Cohen's kappa)

| Metric | Kappa | CI95 | Notes |
| --- | --- | --- | --- |
| Unweighted | 0.9292 | [0.89, 0.96] | |
| Quadratic-weighted | 0.9601 | [0.93, 0.98] | recommended for ordinal |

### Per-category Precision/Recall/F1

| Category | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| CAC-DRS-0 | 85 | 6 | 6 | 0.934 | 0.934 | 0.934 |
| CAC-DRS-1 | 136 | 9 | 5 | 0.938 | 0.965 | 0.951 |
| CAC-DRS-2 | 48 | 1 | 5 | 0.980 | 0.906 | 0.941 |
| CAC-DRS-3 | 55 | 1 | 1 | 0.982 | 0.982 | 0.982 |
| **MACRO_AVG** |  |  |  | **0.958** | **0.947** | **0.952** |

## Outputs Written

- `data/cac_agatston_bland_altman.csv`
- `data/cac_agatston_icc.csv`
- `data/cac_confusion_matrix.csv`
- `data/cac_confusion_matrix_percent.csv`
- `data/cac_lesion_confusion_matrix.csv`
- `data/cac_lesion_kappa_summary.csv`
- `data/cac_multiclass_prf.csv`
- `data/cac_per_case_agatston.csv`
- `data/cac_per_case_lesions.csv`
- `data/cac_per_case_segmentation.csv`
- `data/cac_severity_confusion_matrix.csv`
- `data/cac_severity_prf.csv`
- `data/cac_stratified_metrics.csv`
- `dataset/dataset_cac_demographics.csv`
- `dataset/dataset_cac_severity_confusion.csv`
- `dataset/dataset_cac_stratified.csv`
- `dataset/dataset_cac_study_totals.csv`
- `dataset/dataset_cac_voxel_confusion.csv`
- `dataset/dataset_cac_voxel_percent_confusion.csv`
- `plots/agatston_bland_altman.png`
- `plots/agatston_scatter.png`
- `primary_endpoints.json`
