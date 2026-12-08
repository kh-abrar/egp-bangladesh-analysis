# RQ2: predicting single-bid tenders at publication (preliminary)

Tenders advertised Aug 2022 - May 2025 with bid counts: 278,759. Features known at publication only (method, award type, agency, district, division, budget type, development partner, project flag, fiscal month, package name, and the office's and agency's track record from contracts signed before the advertisement date).

## Frozen models: a normal year vs across the regime change

| Frozen at | Test (advertised) | Model | Train n | Test n | Actual | Mean predicted | ROC-AUC | PR-AUC | Brier | ECE | Precision in top 10% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-08-05 | 2023-08 to 2024-05 | logistic (one-hot + TF-IDF) | 75,561 | 95,754 | 14.0% | 15.9% | 0.825 | 0.428 | 0.1013 | 0.030 | 51.4% |
| 2023-08-05 | 2023-08 to 2024-05 | LightGBM (tabular) | 75,561 | 95,754 | 14.0% | 13.5% | 0.813 | 0.416 | 0.1048 | 0.049 | 48.4% |
| 2023-08-05 | 2023-08 to 2024-05 | LightGBM + text score | 75,561 | 95,754 | 14.0% | 14.4% | 0.825 | 0.435 | 0.1021 | 0.042 | 50.2% |
| 2024-08-05 | 2024-08 to 2025-05 | logistic (one-hot + TF-IDF) | 182,771 | 86,527 | 6.8% | 12.5% | 0.785 | 0.234 | 0.0691 | 0.062 | 25.9% |
| 2024-08-05 | 2024-08 to 2025-05 | LightGBM (tabular) | 182,771 | 86,527 | 6.8% | 11.5% | 0.793 | 0.234 | 0.0705 | 0.055 | 23.3% |
| 2024-08-05 | 2024-08 to 2025-05 | LightGBM + text score | 182,771 | 86,527 | 6.8% | 12.8% | 0.794 | 0.238 | 0.0735 | 0.067 | 25.6% |

## Conformal prediction sets (90% target, Mondrian by procurement-method group; LightGBM + text)

| Frozen at | Set | Coverage | Coverage on single-bid tenders | {multi} only | {single} only | Both | Empty |
|---|---|---|---|---|---|---|---|
| 2023-08-05 | calibration hold-out | 90.0% | 63.4% | 78.8% | 9.2% | 8.3% | 3.6% |
| 2023-08-05 | test 2023-08 to 2024-05 | 88.2% | 42.7% | 84.6% | 5.1% | 7.9% | 2.4% |
| 2024-08-05 | calibration hold-out | 90.0% | 58.2% | 81.7% | 6.9% | 7.5% | 3.9% |
| 2024-08-05 | test 2024-08 to 2025-05 | 89.7% | 35.5% | 85.5% | 2.5% | 6.9% | 5.1% |

## Monthly: frozen vs retrained (LightGBM tabular for retraining)

| Month | Tenders | Actual | Frozen predicted | Retrained predicted | Frozen PR-AUC | Retrained PR-AUC |
|---|---|---|---|---|---|---|
| 2023-08 | 7,898 | 11.2% | 10.3% | 10.3% | 0.453 | 0.459 |
| 2023-09 | 8,616 | 11.4% | 11.0% | 9.0% | 0.518 | 0.507 |
| 2023-10 | 11,317 | 11.7% | 12.6% | 12.3% | 0.345 | 0.340 |
| 2023-11 | 11,170 | 13.6% | 14.3% | 13.3% | 0.444 | 0.449 |
| 2023-12 | 10,377 | 13.0% | 12.5% | 11.4% | 0.368 | 0.388 |
| 2024-01 | 10,283 | 15.9% | 15.6% | 14.2% | 0.456 | 0.497 |
| 2024-02 | 8,511 | 13.0% | 14.7% | 14.6% | 0.417 | 0.471 |
| 2024-03 | 9,004 | 12.7% | 13.0% | 12.8% | 0.455 | 0.480 |
| 2024-04 | 8,126 | 13.9% | 15.7% | 14.7% | 0.416 | 0.488 |
| 2024-05 | 11,334 | 21.5% | 21.8% | 20.5% | 0.479 | 0.534 |
| 2024-06 | 5,411 | 20.6% | nan% | 20.7% | nan | 0.634 |
| 2024-07 | 2,835 | 15.5% | nan% | 11.6% | nan | 0.625 |
| 2024-08 | 3,640 | 6.6% | 12.6% | 14.1% | 0.346 | 0.268 |
| 2024-09 | 6,571 | 6.5% | 10.2% | 12.8% | 0.174 | 0.201 |
| 2024-10 | 7,927 | 5.8% | 9.9% | 8.0% | 0.291 | 0.264 |
| 2024-11 | 8,339 | 7.9% | 12.1% | 8.9% | 0.255 | 0.278 |
| 2024-12 | 8,638 | 6.8% | 12.2% | 9.3% | 0.319 | 0.319 |
| 2025-01 | 9,832 | 6.4% | 13.0% | 8.5% | 0.253 | 0.308 |
| 2025-02 | 9,038 | 5.7% | 12.1% | 7.5% | 0.178 | 0.212 |
| 2025-03 | 11,166 | 6.7% | 11.3% | 8.2% | 0.255 | 0.310 |
| 2025-04 | 8,926 | 5.8% | 14.2% | 8.0% | 0.261 | 0.313 |
| 2025-05 | 12,784 | 9.1% | 17.6% | 11.4% | 0.238 | 0.307 |

![monthly](fig_rq2_monthly.png)
