# Analysis plan

Written 6 December 2026, after data collection and before the full-data
analysis. **Disclosure:** a descriptive look at a 1-in-10 sample (single-bid
share by month of contract signing, 2 December 2026) was done first, so this
is not a blind pre-registration. Everything below is fixed now and any later
change will be listed in the change log at the end, with its reason.

## 1. Questions

**RQ1.** Did competition in Bangladesh's e-GP tenders change after the change
of government on 5 August 2024, and did the market open up to contractors who
were not winning before?

**RQ2.** Using only what is known when a tender is published, how well can we
predict whether it will receive a single bid, and does a model trained before
August 2024 still work afterwards?

## 2. Policy timeline (the confounders)

| Date | Event | Source |
|---|---|---|
| 5 Aug 2024 | Change of government | |
| 12 Mar 2025 | e-GP Guidelines (Revised) 2025 gazetted | BPPA news 1480 |
| 4 May 2025 | Public Procurement (Amendment) Ordinance 2025 promulgated (not yet in force) | BPPA news 1512; BPPA CEO slides, 10 Jun 2026 |
| 21 Aug 2025 | Tender document fees revised | BPPA notices |
| 28 Sep 2025 | Amended PPA and new **PPR 2025 take effect**: e-GP mandatory for all procurement, beneficial-ownership disclosure mandatory, ±10% bid price band around the official estimate removed | BPPA news 1517; Financial Express 1 Oct 2025; Daily Star |
| 11 Oct / 11 Nov 2025 | Standard tender documents updated to PPR 2025 in e-GP | BPPA notices |
| mid-Nov to Dec 2025 | Award pages stop showing bid counts (observed in our data) | this project |

Implication: the seven months from **5 Aug 2024 to 11 Mar 2025** changed the
government but not the procurement rules. That period carries the primary
estimate. Later periods are reported separately and labelled as mixing the
regime change with legal reforms.

## 3. Data and samples

- **Unit:** one award = one (tender ID, package/lot ID) on the e-GP
  Notification of Award pages. Lots of the same tender share a tender ID;
  standard errors account for this through clustering.
- **Collected:** award list 2012-2026 (~908,000 awards); award detail pages
  for every award signed 1 Aug 2022 - 31 Dec 2025 (321,098) and a 1-in-10
  sample (tender ID divisible by 10) for awards signed 1 Jan 2019 - 31 Jul 2022
  (29,954).
- **Timing:** event time is the tender's **advertisement date**, not the
  signing date, because bidders respond to conditions when the tender is
  advertised. Signing-date results are a robustness check.
- **Complete cohorts.** Awards were collected by signing date, so a cohort
  of tenders advertised in month m is complete only if (almost) all of them
  were signed inside the collected window. Let L95 be the 95th percentile of
  the advertisement-to-signing lag. Advertisement month m is in the main
  sample if m >= Aug 2022 and m + L95 <= 31 Oct 2025. Months outside are
  shown in figures but excluded from estimates.
- **End of window: 31 Oct 2025.** Bid counts start disappearing from award
  pages in mid-November 2025, unevenly, so later awards are excluded rather
  than modelled.
- **Stable population.** e-GP became mandatory for all agencies on
  28 Sep 2025, which can add new procuring entities (PEs). The main sample is
  restricted to PEs with at least one award signed before 5 Aug 2024.
- **Exclusions,** reported with counts: awards without bid counts inside the
  window; tenders received < 1 or responsive > received or received > sold
  (flagged, then dropped); direct procurement (DPM), which is single-source
  by design.
- **2019 - Jul 2022 sample:** used only for longer pre-trend figures and
  placebo tests, weighted by 10.

## 4. Outcomes

Primary (one):
- **Y1 single bid:** tenders received = 1.

Secondary:
- Y2 log(number of tenders received).
- Y3 single responsive bid: responsive = 1.
- Y4 conversion: received / sold (documents bought that turned into bids).

Market structure (from the full award list plus detail pages; contractor
identity = tenderer ID where present, otherwise normalised name):
- Y5 winner concentration per PE and half-year: HHI of contract value across
  winning contractors, and the top winner's share.
- Y6 **incumbent share:** share of a PE's awards won by a contractor that had
  won at that PE in the 24 months before 5 Aug 2024.
- Y7 new-winner rate: share of awards won by contractors with no previous
  e-GP award anywhere.

Not used as outcomes or controls: contract price and the official estimate
(price is set by the competition itself; the estimate is not on award pages).

## 5. Design for RQ1

### 5.1 Main estimate (national, within PE)

Linear probability model on awards i at PE p, advertised in month t:

    Y_ipt = a_p + s_fm(t) + b * Post1_t + c * Post2_t + d * Post3_t + X_i'g + e_ipt

- a_p: PE fixed effects (compare each office with itself).
- s_fm(t): fixed effects for the **month of the fiscal year** (July = 1 ...
  June = 12), to remove the strong June spike.
- Post1: advertised 5 Aug 2024 - 11 Mar 2025 (regime change only). **b is the
  primary estimand.**
- Post2: 12 Mar - 27 Sep 2025 (new guidelines; ordinance promulgated).
- Post3: 28 Sep - end of complete cohorts (PPR 2025 in force).
- X: procurement method, award type (goods/works/services), budget type
  (development/revenue), development-partner funding (yes/no).
- A linear pre-trend term is **not** included in the main model; see 5.3.

### 5.2 Event study

Replace the Post dummies with indicators for each advertisement quarter
relative to Q3 2024 (reference: Apr-Jun 2024), same fixed effects and
controls. Plot coefficients with 95% intervals, with the policy dates marked.

### 5.3 Pre-trends and placebos

- Joint test that all pre-August-2024 quarter coefficients are zero.
- **Placebo break dates** 5 Aug 2022 and 5 Aug 2023, each estimated on
  pre-period data only (2019 - Jul 2024), same specification.
- If pre-trends are clearly non-zero, report the main estimate with a linear
  PE-specific trend fitted on pre-period data as a sensitivity, and say so
  in the abstract.

### 5.4 Dose-response (difference-in-differences)

Did offices that were least competitive before change most?
- Exposure E_p: PE's single-bid share among awards advertised Aug 2022 -
  Jul 2024, shrunk towards the agency mean (empirical Bayes) to reduce noise
  from small PEs. Exposure terciles are fixed before looking at post data.
- Model: Y_ipt = a_p + m_t + b_k * (Post_t x Tercile_k) + X'g, with
  advertisement-month fixed effects m_t. The middle tercile is the comparison.
- Mean reversion is the obvious threat (offices with high pre-period rates
  tend to fall anyway). Check: run the same model with the 2023 placebo break,
  splitting the pre-period into two halves.

### 5.5 Heterogeneity (pre-specified only)

Procurement method (OTM / LTM / RFQ family); award type; development-partner
vs government funded; agency for the five largest agencies by award count;
district division (8 divisions).

### 5.6 Inference

- Standard errors clustered by PE.
- Wild cluster bootstrap (Rademacher, 999 draws) by PE for the primary
  estimand.
- Robustness: two-way clustering by PE and advertisement month.
- One primary outcome and one primary estimand; secondary results are
  labelled as such, with Benjamini-Hochberg adjusted p-values across the
  pre-specified heterogeneity splits.

### 5.7 Robustness

1. Signing date instead of advertisement date.
2. Including PEs that first appear after 5 Aug 2024.
3. Logit instead of linear probability model (average marginal effects).
4. Dropping June (fiscal-year-end) tenders.
5. Excluding lots of multi-lot tenders (one award per tender).
6. **Demand-side check:** award volume fell after August 2024. Add the PE's
   number of tenders advertised in the same quarter as a control; if fewer
   tenders mean more bidders per tender, b should shrink.
7. Dropping the 10% largest PEs.

## 6. Alternative explanations to address

| Explanation | How we check |
|---|---|
| Legal reforms of 2025 | Primary estimate uses Aug 2024 - Mar 2025 only; Post2 and Post3 reported separately |
| Fewer projects (budget cuts, ADP slowdown) leave more bidders per tender | Volume control (5.7.6); volume trends by agency |
| Change in which agencies use e-GP | Stable-PE sample (3); robustness 5.7.2 |
| Seasonality | Fiscal-month fixed effects; same-month comparisons |
| Pre-existing decline | Event study pre-period, placebo breaks (5.3) |
| Reporting change (what the portal records) | Check field definitions and missingness by period; bid counts consistent with sold/responsive |
| Mean reversion in dose-response | Placebo split (5.4) |

## 7. Design for RQ2

- **Target:** single bid (Y1).
- **Features, known at publication only:** procurement method; award type;
  agency; PE (target-encoded inside training folds only); district and
  division; budget type; development partner; project vs non-project;
  advertisement month and fiscal month; package name text (TF-IDF on words
  and 3-5 character n-grams); package number pattern; PE's and agency's
  historical single-bid rate up to the day before advertisement.
- **Excluded as leakage:** contract price, contractor, tenders sold /
  responsive, notification and signing dates, contract duration.
- **Models:** regularised logistic regression (baseline); gradient-boosted
  trees (LightGBM).
- **Validation:** rolling origin by advertisement month. Train on
  advertisements up to month T, test on T+1 ... T+3, for T from Jan 2022 to the
  last complete cohort. Key comparison: a model frozen at July 2024 vs one
  retrained monthly, on post-August-2024 tenders.
- **Metrics:** PR-AUC (the outcome is rare after 2024), ROC-AUC, Brier score,
  calibration plot and expected calibration error; top-decile precision.
- **Uncertainty:** split conformal prediction sets, Mondrian by procurement
  method; report empirical coverage at 90% before and after August 2024. A
  coverage drop after August 2024 quantifies the distribution shift.

## 8. Ethics and data handling

Public data only, collected one request at a time. Newer award pages name
individual beneficial owners and officers: results are reported for agencies,
PEs and anonymised contractor IDs only; no individual names are published,
and the raw data stays out of the public repository.

## 9. Outputs

- Figures: single-bid share by advertisement month with policy dates;
  event-study plot; dose-response; incumbent share over time.
- Tables: main estimates (b, c, d), robustness, heterogeneity, RQ2 metrics.
- LaTeX report with a maths appendix (LPM with high-dimensional fixed
  effects, cluster-robust variance, wild cluster bootstrap, conformal
  prediction guarantees).

## Change log

- 6 Dec 2026: first version.
- 6 Dec 2026 (after building the sample, before estimating): the
  advertisement-to-signing lag has L95 = 130 days, so the last complete
  advertisement month is May 2025. **Post3 (PPR 2025 in force) has no complete
  cohorts and is not estimated**; Post2 covers 12 Mar - 31 May 2025 only.
- 6 Dec 2026 (while estimating): the event study in 5.2 cannot use one
  reference quarter together with fiscal-month fixed effects (the two are
  collinear within each season). Changed to: quarter indicators with
  season (calendar quarter) fixed effects, **reference = all four quarters of
  FY2024** (Jul 2023 - Jun 2024), so each coefficient compares a quarter with
  the same quarter of FY2024. The pre-trend test becomes "FY2023 quarters
  equal FY2024 quarters".
- 6 Dec 2026 (result-driven, disclosed): that test rejects (FY2023 was 1.4-3.2
  pp higher than FY2024; placebo break at 5 Aug 2023 = -2.2 pp). As planned in
  5.3, a trend-adjusted estimate is reported alongside the main one. Because
  the 2019-2022 sample shows no sustained decline (FY2020-FY2024: 14-18%), a
  linear trend through 2022-2025 is treated as a conservative lower bound,
  not the preferred estimate.
- 6 Dec 2026 (before estimating): Y6 "incumbent share" with a fixed 24-month
  window before 5 Aug 2024 is mechanically lower for later periods and has no
  pre-period counterpart in a regression. Replaced in the award-level model by
  a **rolling repeat-winner** indicator (winner had won at the same PE in the
  24 months before the tender's advertisement date). The fixed-window share is
  kept as a descriptive comparison against the same calculation one year
  earlier (cut-off 5 Aug 2023). Added a descriptive national check: persistence
  of the top-100 contractors by fiscal year (from the full award list).
  Contractor identity uses normalised names (analysis/names.py) because the
  tenderer ID is present on only 2.4% of award pages.
- 7 Dec 2026 (before estimating): section 5.4 made stricter against mean
  reversion. Exposure is measured **out of sample** on tenders advertised
  Aug 2022 - Jul 2023 (PEs with >= 5 awards; beta-binomial shrinkage towards
  the agency mean), and the change is estimated only on later data
  (Aug 2023 - 4 Aug 2024 vs 5 Aug 2024 - May 2025) with PE and
  advertisement-month fixed effects. The mean-reversion placebo becomes a fake
  break at 5 Feb 2024 inside the later pre-period, using the same exposure.
- 8 Dec 2026 (before estimating RQ2): section 7 implemented with these
  choices. (a) The office and agency track records are computed **as of the
  advertisement date** from awards already signed before it (time-aware, no
  in-fold target encoding needed); the PE rate is shrunk towards the agency
  rate. (b) The frozen-model comparison is made symmetric: a model frozen on
  5 Aug 2023 tested on tenders advertised Aug 2023 - May 2024 (a normal year)
  vs a model frozen on 5 Aug 2024 tested on Aug 2024 - May 2025. Each training
  set is "everything signed before the freeze date"; a random 20% hold-out is
  used for early stopping and conformal calibration. (c) Monthly retraining
  (Aug 2023 - May 2025) uses LightGBM on tabular features only, to keep
  run time reasonable. (d) Because the single-bid base rate halves, PR-AUC is
  also reported relative to the base rate (lift).

