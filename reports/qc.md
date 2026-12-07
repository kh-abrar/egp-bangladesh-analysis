# Data checks and analysis sample

- Award detail pages: 351,052
- Advertisement-to-signing lag (days), quantiles: {0.5: 54.0, 0.9: 109.0, 0.95: 132.0, 0.99: 186.0}
- L95 used for complete cohorts: 130 days
- Complete advertisement months: 2022-08 .. 2025-05
- Inconsistent bid counts (flagged, dropped): 1
- Awards with zero responsive bids (kept; single-bid uses received): 13,956
- Share of awards with bid counts, by signing month (2025 H2): {'2025-07': 1.0, '2025-08': 1.0, '2025-09': 1.0, '2025-10': 0.989, '2025-11': 0.852, '2025-12': 0.264}

## Sample construction

| Step | Awards |
|---|---|
| signed in window (1 Aug 2022 - 31 Oct 2025) | 304,505 |
| + advertisement month complete | 278,723 |
| + PE active before 5 Aug 2024 | 271,106 |
| + bid counts present and consistent | 271,106 |
| + not direct procurement, BDT contract | 271,020 |

Procuring entities in sample: 4,873

| Period (by advertisement date) | Awards |
|---|---|
| post1_regime | 52,361 |
| post2_guidelines | 26,531 |
| pre | 192,128 |

Pre-trend 1-in-10 sample rows: 58,808
