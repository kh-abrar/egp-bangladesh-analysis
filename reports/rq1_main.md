# RQ1 main results: single bids

Sample: 271,020 awards from 4,873 procuring entities (see qc.md). Linear probability models with PE and fiscal-month fixed effects; 95% intervals from standard errors clustered by PE. Robustness checks, subgroups and the wild cluster bootstrap are in rq1_robustness.md.

## Single-bid share (primary outcome)

Pre-period mean: 15.9%.

| Model | Post1: 5 Aug 2024 - 11 Mar 2025 (pp) | Post2: 12 Mar - May 2025 (pp) |
|---|---|---|
| PE + fiscal-month FE | -8.4 [-9.9, -6.9] | -11.0 [-12.9, -9.1] |
| + controls (**main**) | -7.3 [-8.8, -5.9] | -8.9 [-10.5, -7.4] |
| + linear monthly trend (conservative) | -4.0 [-5.5, -2.5] | -5.3 [-7.3, -3.3] |

Main estimate: single-bid share fell by 7.3 points in Post1, 46% of the pre-period level.
Placebo break at 5 Aug 2023 (pre-period only): -2.2 pp [-3.3, -1.2].

## Event study (vs same quarter of FY2024)

| Advertisement quarter | pp | 95% CI |
|---|---|---|
| 2022Q3 | 1.4 | [-0.3, 3.1] |
| 2022Q4 | 2.3 | [0.6, 4.0] |
| 2023Q1 | 3.2 | [1.7, 4.7] |
| 2023Q2 | 2.8 | [1.1, 4.6] |
| 2024Q3 | -3.7 | [-5.8, -1.5] |
| 2024Q4 | -6.4 | [-8.0, -4.7] |
| 2025Q1 | -6.4 | [-7.8, -5.0] |
| 2025Q2 | -8.8 | [-10.7, -6.8] |

Joint test that FY2023 quarters equal FY2024 quarters: Wald = 23.7, p = 0.0001.

## Longer history (1-in-10 sample, by advertisement fiscal year)

| Fiscal year | Awards in sample | Single-bid share | Median bids |
|---|---|---|---|
| FY2020 | 8,236 | 16.6% | 5 |
| FY2021 | 7,824 | 15.4% | 5 |
| FY2022 | 8,192 | 15.8% | 4 |
| FY2023 | 8,447 | 17.8% | 4 |
| FY2024 | 10,775 | 14.0% | 5 |
| FY2025 | 8,946 | 7.7% | 7 |

## Secondary outcomes (main model)

| Outcome | Pre mean | Post1 | Post2 |
|---|---|---|---|
| log_bids | 1.898 | 0.491 (0.034) | 0.426 (0.033) |
| single_responsive | 0.234 | -0.076 (0.008) | -0.095 (0.008) |
| conversion | 0.923 | -0.009 (0.002) | -0.013 (0.002) |

![monthly](fig_monthly_single_bid.png)

![event](fig_event_study.png)
