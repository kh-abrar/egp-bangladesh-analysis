# RQ1 robustness and heterogeneity (preliminary)

Single-bid share, change in percentage points [95% CI]. Each row changes one thing in the main model.

| Specification | Awards | Pre mean | Post1 | Post2 |
|---|---|---|---|---|
| **Main model** | 270,738 | 15.9% | -7.3 [-8.8, -5.9] | -8.9 [-10.5, -7.4] |
| Timing by contract-signing date | 294,589 | 15.9% | -5.7 [-7.3, -4.1] | -8.7 [-10.0, -7.4] |
| Including PEs first seen after 5 Aug 2024 | 278,192 | 15.9% | -7.4 [-8.8, -6.0] | -8.9 [-10.4, -7.3] |
| Excluding June tenders (fiscal-year-end rush) | 258,255 | 15.4% | -7.2 [-8.6, -5.8] | -8.9 [-10.4, -7.3] |
| Controlling for the PE's tenders that quarter (demand side) | 270,738 | 15.9% | -7.2 [-8.7, -5.8] | -8.8 [-10.4, -7.3] |
| Excluding the largest 10% of PEs | 101,584 | 14.2% | -6.0 [-7.0, -5.1] | -5.4 [-6.7, -4.2] |
| Two-way clustering (PE and advertisement month) | 270,738 | 15.9% | -7.3 [-8.9, -5.7] | -8.9 [-11.4, -6.5] |
| Without controls | 270,738 | 15.9% | -8.4 [-9.9, -6.9] | -11.0 [-12.9, -9.1] |

Logit with PE and fiscal-month fixed effects (log-odds; odds ratio; implied change at the pre-period mean):

- post1: -1.100 (SE 0.115); odds ratio 0.33; 15.9% -> 5.9% (-10.0 pp)
- post2: -1.106 (SE 0.090); odds ratio 0.33; 15.9% -> 5.9% (-10.0 pp)

Wild cluster bootstrap for Post1 (WCR, Rademacher weights, 9,999 draws, clusters = PEs): p < 0.0001 (no draw as extreme).

## Heterogeneity (main model within each group)

| Split | Group | Awards | Pre mean | Post1 | BH-adjusted p (Post1) | Post2 |
|---|---|---|---|---|---|---|
| Procurement method | limited | 129,319 | 7.5% | -3.8 [-4.8, -2.8] | 2.18e-12 | -5.3 [-6.9, -3.7] |
| Procurement method | open | 138,350 | 23.2% | -9.9 [-12.6, -7.2] | 6.62e-12 | -9.6 [-11.7, -7.6] |
| Procurement method | rfq | 2,745 | 14.9% | -4.4 [-12.0, 3.3] | 0.26 | -9.3 [-14.8, -3.7] |
| Award type | Goods | 49,026 | 18.0% | -6.7 [-11.4, -2.0] | 0.00566 | -3.7 [-6.3, -1.1] |
| Award type | Works | 221,135 | 15.4% | -7.1 [-8.3, -6.0] | 0 | -9.6 [-11.3, -7.9] |
| Development-partner funded (1 = yes) | 0 | 257,299 | 16.1% | -7.2 [-8.8, -5.7] | 0 | -9.0 [-10.6, -7.4] |
| Development-partner funded (1 = yes) | 1 | 13,266 | 11.5% | -8.1 [-10.2, -6.0] | 4.38e-13 | -6.7 [-9.6, -3.8] |
| Division | Barishal | 15,752 | 15.4% | -8.0 [-13.9, -2.1] | 0.00871 | -10.4 [-15.5, -5.3] |
| Division | Chattogram | 53,998 | 19.3% | -9.1 [-11.9, -6.3] | 6.66e-10 | -9.6 [-12.4, -6.8] |
| Division | Dhaka | 94,064 | 20.8% | -8.6 [-11.8, -5.3] | 7.07e-07 | -12.5 [-15.9, -9.2] |
| Division | Khulna | 28,610 | 12.7% | -7.7 [-11.0, -4.4] | 1.09e-05 | -6.6 [-10.0, -3.2] |
| Division | Mymensingh | 13,940 | 7.7% | -5.3 [-7.5, -3.2] | 3.26e-06 | -4.8 [-8.4, -1.2] |
| Division | Rajshahi | 31,174 | 7.9% | -2.9 [-4.4, -1.4] | 0.000179 | -2.1 [-4.2, 0.1] |
| Division | Rangpur | 20,608 | 7.5% | -3.3 [-5.0, -1.7] | 9.82e-05 | -4.9 [-7.5, -2.2] |
| Division | Sylhet | 12,592 | 15.5% | -6.8 [-9.6, -4.1] | 3.55e-06 | -7.1 [-10.5, -3.7] |
| Agency (5 largest) | Local Government Engineering Department (LGED) | 63,322 | 8.8% | -5.1 [-6.6, -3.7] | 1.59e-11 | -6.3 [-8.6, -4.1] |
| Agency (5 largest) | Public Works Department (PWD) | 41,223 | 32.7% | -7.7 [-10.9, -4.5] | 9.78e-06 | -15.4 [-19.7, -11.0] |
| Agency (5 largest) | Education Engineering Department | 22,153 | 9.4% | -5.0 [-7.7, -2.4] | 0.000418 | -1.9 [-4.5, 0.7] |
| Agency (5 largest) | Roads & Highways Department (RHD) | 15,276 | 28.0% | -20.8 [-30.6, -11.1] | 6.95e-05 | -11.9 [-18.4, -5.5] |
| Agency (5 largest) | Department of Public Health Engineering (DPHE) | 8,020 | 14.0% | -6.2 [-9.4, -3.0] | 0.000273 | -3.3 [-9.5, 3.0] |
