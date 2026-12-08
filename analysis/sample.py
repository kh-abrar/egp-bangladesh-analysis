"""Build the RQ1 analysis sample from the exported tables (docs/analysis_plan.md, section 3).

    python analysis/sample.py [--processed data/processed] [--out data/analysis]

Writes:
    data/analysis/rq1_sample.parquet   one row per award in the main sample
    data/analysis/pretrend_sample.parquet  1-in-10 sample used for pre-trends (weight 10)
    reports/qc.md                       data checks and sample counts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGIME = pd.Timestamp("2024-08-05")
GUIDELINES = pd.Timestamp("2025-03-12")
PPR2025 = pd.Timestamp("2025-09-28")
WINDOW_START = pd.Timestamp("2022-08-01")  # full collection starts (signing date)
WINDOW_END = pd.Timestamp("2025-10-31")    # bid counts reliable until here
SAMPLE_START_10 = pd.Timestamp("2019-01-01")


def budget_type(s: str) -> str:
    s = (s or "").lower()
    if s.startswith("development"):
        return "development"
    if s.startswith("revenue"):
        return "revenue"
    if s.startswith("own"):
        return "own_fund"
    return "other"


def method_group(m: str) -> str:
    if m in ("OTM", "OSTETM"):
        return "open"
    if m == "LTM":
        return "limited"
    if m in ("RFQ", "RFQU", "RFQL"):
        return "rfq"
    return "other"


def period(adv: pd.Series) -> pd.Series:
    out = pd.Series("pre", index=adv.index)
    out[adv >= REGIME] = "post1_regime"
    out[adv >= GUIDELINES] = "post2_guidelines"
    out[adv >= PPR2025] = "post3_ppr2025"
    return out


def fiscal_month(ts: pd.Series) -> pd.Series:
    """July = 1 ... June = 12 (Bangladesh fiscal year)."""
    return ((ts.dt.month - 7) % 12) + 1


def build(processed: Path, stable_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """stable_only=False keeps PEs first seen after 5 Aug 2024 (robustness check)."""
    d = pd.read_parquet(processed / "award_details.parquet")
    qc: dict = {"detail_pages": len(d)}

    d["lag_days"] = (d.contract_signed - d.advertised).dt.days
    qc["lag_quantiles"] = d.lag_days.quantile([0.5, 0.9, 0.95, 0.99]).round(0).to_dict()
    l95 = int(d.loc[d.contract_signed >= WINDOW_START, "lag_days"].quantile(0.95))
    qc["L95"] = l95

    # ---- derived columns ------------------------------------------------
    d["pe"] = d.pe_name.str.strip() + " | " + d.pe_district.str.strip()
    d["single_bid"] = (d.tenders_received == 1).astype(float)
    d.loc[~d.has_bid_counts, "single_bid"] = np.nan
    d["log_bids"] = np.log(d.tenders_received)
    d["single_responsive"] = (d.tenders_responsive == 1).astype(float)
    d.loc[~d.has_bid_counts, "single_responsive"] = np.nan
    d["conversion"] = d.tenders_received / d.tenders_sold
    d["adv_month"] = d.advertised.dt.to_period("M")
    d["sign_month"] = d.contract_signed.dt.to_period("M")
    d["fiscal_month"] = fiscal_month(d.advertised)
    d["period"] = period(d.advertised)
    d["budget_type"] = d.budget_source.map(budget_type)
    d["dev_partner"] = (~d.development_partner.fillna("NA").str.upper().isin(["NA", "N/A", ""])).astype(int)
    d["method_group"] = d.procurement_method.map(method_group)

    # ---- consistency flags -----------------------------------------------
    b = d[d.has_bid_counts]
    flags = (
        (b.tenders_received > b.tenders_sold)
        | (b.tenders_responsive > b.tenders_received)
        | (b.tenders_received < 1)
    )
    qc["inconsistent_bid_counts"] = int(flags.sum())
    d["bad_counts"] = False
    d.loc[flags[flags].index, "bad_counts"] = True
    qc["zero_responsive"] = int((b.tenders_responsive == 0).sum())
    qc["bid_count_share_by_sign_month_2025H2"] = (
        d[d.contract_signed >= "2025-07-01"].groupby("sign_month").has_bid_counts.mean().round(3)
        .rename(index=str).to_dict()
    )

    # ---- complete advertisement cohorts ----------------------------------
    # cohort m complete if every day of m plus L95 is still inside the window
    last_complete = (WINDOW_END - pd.Timedelta(days=l95)).to_period("M") - 1
    first_complete = WINDOW_START.to_period("M")
    qc["complete_adv_months"] = f"{first_complete} .. {last_complete}"

    in_window = d.contract_signed.between(WINDOW_START, WINDOW_END)
    complete = d.adv_month.between(first_complete, last_complete)

    stable_pes = set(d.loc[d.contract_signed < REGIME, "pe"])
    stable = d.pe.isin(stable_pes) if stable_only else pd.Series(True, index=d.index)

    base = (
        in_window & complete & stable & d.has_bid_counts & ~d.bad_counts
        & (d.procurement_method != "DPM") & (d.contract_currency == "BDT")
    )
    steps = {
        "signed in window (1 Aug 2022 - 31 Oct 2025)": in_window,
        "+ advertisement month complete": in_window & complete,
        "+ PE active before 5 Aug 2024": in_window & complete & stable,
        "+ bid counts present and consistent": in_window & complete & stable & d.has_bid_counts & ~d.bad_counts,
        "+ not direct procurement, BDT contract": base,
    }
    qc["sample_steps"] = {k: int(v.sum()) for k, v in steps.items()}
    s = d[base].copy()
    qc["sample_by_period"] = s.period.value_counts().to_dict()
    qc["sample_pes"] = int(s.pe.nunique())

    # ---- pre-trend sample: 1-in-10 by tender ID, all cohorts -------------
    pt = d[(d.tender_id % 10 == 0) & d.contract_signed.between(SAMPLE_START_10, WINDOW_END)
           & d.has_bid_counts & ~d.bad_counts & (d.procurement_method != "DPM")
           & d.adv_month.le(last_complete)].copy()
    pt["weight"] = 10.0
    qc["pretrend_rows"] = len(pt)
    return s, pt, qc


def write_qc(qc: dict, path: Path) -> None:
    lines = ["# Data checks and analysis sample", ""]
    lines.append(f"- Award detail pages: {qc['detail_pages']:,}")
    lines.append(f"- Advertisement-to-signing lag (days), quantiles: {qc['lag_quantiles']}")
    lines.append(f"- L95 used for complete cohorts: {qc['L95']} days")
    lines.append(f"- Complete advertisement months: {qc['complete_adv_months']}")
    lines.append(f"- Inconsistent bid counts (flagged, dropped): {qc['inconsistent_bid_counts']}")
    lines.append(f"- Awards with zero responsive bids (kept; single-bid uses received): {qc['zero_responsive']:,}")
    lines.append("- Share of awards with bid counts, by signing month (2025 H2): "
                 f"{qc['bid_count_share_by_sign_month_2025H2']}")
    lines += ["", "## Sample construction", "", "| Step | Awards |", "|---|---|"]
    for k, v in qc["sample_steps"].items():
        lines.append(f"| {k} | {v:,} |")
    lines += ["", f"Procuring entities in sample: {qc['sample_pes']:,}", "",
              "| Period (by advertisement date) | Awards |", "|---|---|"]
    for k, v in sorted(qc["sample_by_period"].items()):
        lines.append(f"| {k} | {v:,} |")
    lines += ["", f"Pre-trend 1-in-10 sample rows: {qc['pretrend_rows']:,}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/analysis")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    s, pt, qc = build(Path(a.processed))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s.to_parquet(out / "rq1_sample.parquet", index=False)
    pt.to_parquet(out / "pretrend_sample.parquet", index=False)
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    write_qc(qc, Path(a.reports) / "qc.md")
    print((Path(a.reports) / "qc.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
