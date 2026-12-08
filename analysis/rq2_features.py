"""RQ2 features: only what is known when a tender is published (plan section 7).

Every history feature is computed "as of" the advertisement date from awards
already *signed* before that date, so no feature looks into the future.
Excluded as leakage: contract price, contractor, tenders sold / responsive,
notification and signing dates, contract duration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rq1_robustness import DISTRICT_TO_DIVISION
from sample import budget_type, fiscal_month, method_group

HISTORY_DAYS = 730
ML_START = pd.Timestamp("2022-08-01")       # full award pages from here
LAST_COMPLETE_ADV = pd.Timestamp("2025-05-31")  # complete advertisement cohorts (qc.md)

CATEGORICAL = ["procurement_method", "award_type", "agency", "pe_district", "division",
               "budget_type", "method_group"]
NUMERIC = ["dev_partner", "has_project", "fiscal_month", "pe_hist_n", "pe_hist_rate",
           "agency_hist_n", "agency_hist_rate", "pe_hist_log_bids"]
TEXT = "package_name"


def load_labelled(processed: Path) -> pd.DataFrame:
    """All awards with usable bid counts (1-in-10 before Aug 2022, every award after)."""
    d = pd.read_parquet(processed / "award_details.parquet")
    d = d[d.has_bid_counts & (d.tenders_received >= 1) & (d.procurement_method != "DPM")
          & (d.contract_currency == "BDT") & d.advertised.notna()
          & d.contract_signed.notna()].copy()
    d = d[~(d.tenders_received > d.tenders_sold)]
    d["pe"] = d.pe_name.str.strip() + " | " + d.pe_district.str.strip()
    d["single_bid"] = (d.tenders_received == 1).astype(int)
    d["log_bids"] = np.log(d.tenders_received)
    d["division"] = d.pe_district.map(DISTRICT_TO_DIVISION).fillna("unknown")
    d["budget_type"] = d.budget_source.map(budget_type)
    d["method_group"] = d.procurement_method.map(method_group)
    d["dev_partner"] = (~d.development_partner.fillna("NA").str.upper()
                        .isin(["NA", "N/A", ""])).astype(int)
    d["has_project"] = (~d.project_code.fillna("NA").str.upper()
                        .isin(["NA", "N/A", ""])).astype(int)
    d["fiscal_month"] = fiscal_month(d.advertised)
    d["package_name"] = d.package_name.fillna("").str.lower()
    return d


def _asof_history(d: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    """Count, single-bid rate and mean log bids of awards at the same `key` signed in
    [advertised - HISTORY_DAYS, advertised)."""
    ev = d[[key, "contract_signed", "single_bid", "log_bids"]].sort_values("contract_signed")
    ev["cn"] = ev.groupby(key).cumcount() + 1
    ev["cs"] = ev.groupby(key).single_bid.cumsum()
    ev["cl"] = ev.groupby(key).log_bids.cumsum()
    ev = ev.rename(columns={"contract_signed": "t"})
    ev["t"] = ev.t.astype("datetime64[ns]")

    q = d[[key, "advertised"]].reset_index()
    out = {}
    for name, when in (("now", q.advertised - pd.Timedelta(days=1)),
                       ("then", q.advertised - pd.Timedelta(days=HISTORY_DAYS + 1))):
        qq = q.assign(when=when.astype("datetime64[ns]")).sort_values("when")
        m = pd.merge_asof(qq, ev[[key, "t", "cn", "cs", "cl"]], left_on="when", right_on="t",
                          by=key, direction="backward").set_index("index")
        out[name] = m[["cn", "cs", "cl"]].fillna(0)
    diff = out["now"] - out["then"]
    res = pd.DataFrame(index=d.index)
    res[f"{prefix}_hist_n"] = diff.cn
    res[f"{prefix}_hist_sb"] = diff.cs
    res[f"{prefix}_hist_lb"] = diff.cl
    return res


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    pe = _asof_history(d, "pe", "pe")
    ag = _asof_history(d, "agency", "agency")
    d = d.join(pe).join(ag)
    # shrink PE rate towards its agency's rate (pseudo-count 5), agency towards overall
    overall = d.single_bid.mean()
    d["agency_hist_rate"] = (d.agency_hist_sb + 20 * overall) / (d.agency_hist_n + 20)
    d["pe_hist_rate"] = (d.pe_hist_sb + 5 * d.agency_hist_rate) / (d.pe_hist_n + 5)
    d["pe_hist_log_bids"] = np.where(d.pe_hist_n > 0, d.pe_hist_lb / d.pe_hist_n.clip(lower=1),
                                     np.nan)
    return d


def ml_frame(processed: Path) -> pd.DataFrame:
    d = build_features(load_labelled(processed))
    d = d[d.advertised.between(ML_START, LAST_COMPLETE_ADV)].copy()
    d["adv_month"] = d.advertised.dt.to_period("M")
    return d
