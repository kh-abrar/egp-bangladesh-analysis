# Bangladesh public procurement after August 2024

Did competition and contractor concentration in Bangladesh's electronic
government procurement (e-GP) change after the change of government on
5 August 2024? And can we tell, when a tender is published, whether it will
attract only one bid?

This repository holds the data pipeline, the analysis plan, the analysis and the
[report (PDF)](report/main.pdf).

Author: Khandaker Abrar Yasir

## Status (12 December 2026)

| Part | State |
|---|---|
| Data collection | Done: 907,405 award notices (2012-2026); award pages for every contract signed Aug 2022 - Dec 2025 (321,098) plus a 1-in-10 sample for 2019 - Jul 2022 (29,954) |
| [Analysis plan](docs/analysis_plan.md) | Written before the full-data analysis, with a change log |
| RQ1: did competition change? | Done ([single bids](reports/rq1_main.md), [contractors](reports/rq1_contractors.md), [dose-response](reports/rq1_dose_response.md), [robustness](reports/rq1_robustness.md)) |
| RQ2: predicting single-bid tenders | Done ([results](reports/rq2_results.md)) |
| [Report](report/main.pdf) | Full draft (15 pages with a mathematical appendix; LaTeX source in `report/`) |

### Main results

![Single-bid share by advertisement month](reports/fig_monthly_single_bid.png)

- Within the same procuring office and month of the fiscal year, the share of
  contracts that drew a **single bid fell by 7.3 percentage points** (95% CI
  5.9-8.8) for tenders advertised between 5 Aug 2024 and 11 Mar 2025, from a
  pre-period level of 15.9%. Procurement rules did not change in that window;
  the revised e-GP Guidelines came in March 2025 and the new Public
  Procurement Rules in September 2025.
- Allowing for a linear time trend gives a smaller drop of 4.0 points
  (2.5-5.5); single bids were somewhat lower in FY2024 than in FY2023, though
  FY2020-FY2024 show no sustained decline (14-18%).
- The drop survives every pre-specified check
  ([robustness](reports/rq1_robustness.md)): timing by signing date (-5.7),
  adding offices that joined later, dropping June tenders, controlling for
  each office's tender volume, dropping the largest offices (-6.0), two-way
  clustering, a logit model (odds ratio 0.33) and a wild cluster bootstrap
  (p < 0.0001). It appears in every division, procurement method, award type
  and large agency; the biggest fall is at the Roads & Highways Department
  (28.0% before, -20.8 points).
- The offices that relied most on single bids before changed most: in the
  third of offices with the highest single-bid share in Aug 2022 - Jul 2023,
  the share fell from 30.0% to 11.9%, 12.6 points more than in the middle
  third ([dose-response](reports/rq1_dose_response.md)); a placebo break in
  February 2024 shows no such gap.
- Tenders drew more bids (median 5 to 7), and each office's contracts spread
  across more winning firms (concentration down about 13%), but **the same
  established contractors kept winning at their usual rates**: no sign of a
  reshuffle of winners after August 2024.

- **Prediction (RQ2).** Using only what is known when a tender is published,
  a model frozen in August 2023 predicted the next year well (ROC-AUC 0.83;
  predicted 14.4% single bids vs 14.0% actual). The same model frozen in
  August 2024 still ranked tenders by risk (ROC-AUC 0.79) but expected 12.8%
  single bids when only 6.8% happened: the pattern it had learned stopped
  holding after August 2024 ([results](reports/rq2_results.md)).

![Frozen vs retrained predictions](reports/fig_rq2_monthly.png)

See the [report](report/main.pdf) and the files in `reports/` for intervals, tests and caveats.

## Reproducing the analysis

```powershell
pip install -e ".[analysis]"
python -m egp export                       # raw pages -> data/processed/*.parquet
python analysis/sample.py                  # analysis sample + reports/qc.md
python analysis/rq1_main.py                # single-bid estimates and figures
python analysis/rq1_contractors.py         # contractor and concentration outcomes
python analysis/rq1_dose.py                # which offices changed most
python analysis/rq1_robustness.py          # robustness and subgroups
python analysis/rq2_model.py               # RQ2 prediction models (~10 min)
```

## Data source

The public, login-free contract-award pages of the national e-GP portal,
[eprocure.gov.bd](https://www.eprocure.gov.bd/resources/common/SearchNOA.jsp),
run by the Bangladesh Public Procurement Authority (BPPA).

| Page | What it gives |
|---|---|
| `POST /SearchNoaServlet` (`keyword`, `pageNo`, `size`) | The award list, newest contract signing first: ministry, tender ID, title, procuring entity, method, district, signing date, contractor, value (crore BDT). ~906,800 awards, Jan 2012 to today (checked 29 Nov 2026). |
| `GET /resources/common/ViewAwardedContracts.jsp?pkgLotId=..&tenderid=..` | One award: agency, funding, project, package, all dates, contract price (BDT), contractor and tenderer ID, beneficial owners, addresses, authorised officer, and **number of tenders sold / received / responsive**. |

**Known break in the data.** The bid counts appear on award pages from 2012
until late 2025: they are on every award signed through September 2025, then
thin out (98.9% of awards signed in October, 85.2% in November, 26.4% in
December) and are missing after that. The
parser records this per award in `has_bid_counts`.

The portal does not answer from outside Bangladesh-facing networks in all
cases (it refused cloud servers in testing), so the scraper is meant to run
from an ordinary connection in Bangladesh.

## Setup (Windows)

```powershell
cd E:\Ce\procurement
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest                      # 18 tests, run on saved real pages
```

## Collecting the data

Everything goes into one SQLite file, `data/raw/egp.sqlite`: every page as
downloaded (gzip + SHA-256), plus an index of awards. Every command can be
stopped with Ctrl+C and resumed by running it again.

```powershell
# 1. Smoke test: two list pages (200 awards), then look at the database
python -m egp list --end-page 2
python -m egp status

# 2. The full award list: ~9,070 requests, roughly 3-5 hours at 1 request/s
python -m egp list

# 3. Award detail pages (one request per award), newest first.
#    Start with a window or a deterministic 1-in-N sample; the log prints an ETA.
python -m egp details --since 2022-08-01 --until 2025-12-31 --sample 10
python -m egp details --since 2022-08-01 --until 2025-12-31 --delay 0.5 --max-hours 12   # rest, in daily sessions

# 4. Parse the raw pages into tables in data/processed/
python -m egp export                  # Parquet; add --format csv for CSV
```

To pick up awards signed since the last run: `python -m egp list --refetch --stop-when-known`.

Keep the computer awake during long runs (Settings > System > Power).

### Politeness

One request at a time, at least `--delay` seconds apart (default 1.0),
exponential backoff on errors, and a User-Agent naming the project. The
portal answers award pages in about 0.05 s, so `--delay 0.5` (about two
requests a second, one at a time) is still light; don't go below 0.5 or run
several copies at once.

Long runs can be split into daily sessions: `--max-hours 12` stops cleanly
after 12 hours, and the same command resumes where it stopped.

### Notes on the list crawl

The list is ordered newest first and grows while the crawl runs. New awards
push older rows onto later pages, so a crawl from page 1 onward sees some rows
twice (stored once) rather than missing them. `status` compares the number of
awards stored with the number the portal reports.

## Outputs of `egp export`

| File | One row per | Key columns |
|---|---|---|
| `awards_list` | award (tender, lot) in the list | `tender_id`, `pkg_lot_id`, `procuring_entity`, `procurement_method`, `district`, `contract_signed`, `awardee`, `value_crore` |
| `award_details` | award with a fetched detail page | the above plus `agency`, `award_type`, `budget_source`, `development_partner`, `advertised`, `noa_date`, `tenders_sold`, `tenders_received`, `tenders_responsive`, `has_bid_counts`, `contract_price`, `contractor_name`, `tenderer_id`, `contractor_address`, `sha256` |
| `beneficial_owners` | owner listed on an award (newer pages only) | `tender_id`, `pkg_lot_id`, `name`, `designation`, `share_pct`, `country` |

## Prior work

- Transparency International Bangladesh (2023). *e-Government Procurement in
  Bangladesh: A Trend Analysis of Competitiveness (2012-2023)*. 455,633 awards
  scraped from the same portal; descriptive.
- Transparency International Bangladesh (2025). *e-Procurement in Bangladesh:
  Market Concentration, Collusion, and Political Influence*. 2012-2024.
- Abdallah, W. (2015). Effect of electronic public procurement: evidence from
  Bangladesh. IGC working paper.

## Coverage caveat

e-GP covers only part of public procurement: TIB estimates 20-35% by value,
with direct procurement, international competitive bidding and most very
large contracts handled outside it. Results describe e-GP tenders, not all
public spending.
