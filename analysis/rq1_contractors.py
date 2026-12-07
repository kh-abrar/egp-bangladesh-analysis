"""RQ1 market-structure outcomes (docs/analysis_plan.md, section 4, Y5-Y7).

    python analysis/rq1_contractors.py [--processed data/processed] [--data data/analysis] [--reports reports]

Award-level outcomes for the RQ1 sample (timing = advertisement date):
  repeat_winner  the winner had already won at the same PE in the 24 months
                 before this tender was advertised (rolling, so the measure means
                 the same thing before and after August 2024)
  new_winner     the winner had never won any e-GP contract before this tender
                 was advertised (history from the full award list, 2012 onwards)
  old_guard      the winner had won at this PE in the 24 months before 5 Aug 2024
                 (fixed set of pre-August incumbents; post-period awards only)
PE x half-year outcomes: HHI of contract value across winners, top winner's share,
distinct winners per award.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

sys.path.insert(0, str(Path(__file__).parent))
from names import contractor_key

CTRL = "C(procurement_method) + C(award_type) + C(budget_type) + dev_partner"
REGIME = pd.Timestamp("2024-08-05")
WINDOW = pd.Timedelta(days=730)


def history(processed: Path) -> pd.DataFrame:
    lst = pd.read_parquet(processed / "awards_list.parquet",
                          columns=["tender_id", "pkg_lot_id", "procuring_entity", "district",
                                   "awardee", "contract_signed"])
    lst["pe"] = lst.procuring_entity.str.strip() + " | " + lst.district.str.strip()
    lst["ckey"] = lst.awardee.map(contractor_key)
    lst = lst.dropna(subset=["ckey", "contract_signed"])
    return lst


def add_award_outcomes(s: pd.DataFrame, lst: pd.DataFrame) -> pd.DataFrame:
    s = s.merge(lst[["tender_id", "pkg_lot_id", "ckey"]], on=["tender_id", "pkg_lot_id"], how="left")
    s = s.dropna(subset=["ckey"]).copy()

    # last win by the same contractor at the same PE, signed before the advertisement date
    wins = lst[["pe", "ckey", "contract_signed"]].rename(columns={"contract_signed": "prev_win"})
    wins = wins.sort_values("prev_win")
    q = s[["pe", "ckey", "advertised"]].reset_index().sort_values("advertised")
    q["adv_m1"] = q.advertised - pd.Timedelta(days=1)
    m = pd.merge_asof(q, wins, left_on="adv_m1", right_on="prev_win", by=["pe", "ckey"],
                      direction="backward")
    m = m.set_index("index")
    s["repeat_winner"] = ((s.advertised - m.prev_win) <= WINDOW).astype(float)

    # first ever win anywhere
    first = lst.groupby("ckey").contract_signed.min().rename("first_win")
    s = s.join(first, on="ckey")
    s["new_winner"] = (s.first_win >= s.advertised).astype(float)

    # fixed pre-August incumbents at each PE
    base = lst[(lst.contract_signed >= REGIME - WINDOW) & (lst.contract_signed < REGIME)]
    inc = set(zip(base.pe, base.ckey))
    s["old_guard"] = [float((p, c) in inc) for p, c in zip(s.pe, s.ckey)]
    return s


def old_guard_share(s: pd.DataFrame, lst: pd.DataFrame, cut: str, a1: str, a2: str) -> float:
    """Share of awards advertised in [a1, a2] won by a PE's winners of the 24 months before cut."""
    c = pd.Timestamp(cut)
    base = lst[(lst.contract_signed >= c - WINDOW) & (lst.contract_signed < c)]
    inc = set(zip(base.pe, base.ckey))
    x = s[s.advertised.between(pd.Timestamp(a1), pd.Timestamp(a2))]
    return 100 * float(np.mean([(p, k) in inc for p, k in zip(x.pe, x.ckey)]))


def national_top(lst_values: pd.DataFrame) -> pd.DataFrame:
    """Persistence of the national top-100 contractors by fiscal year of signing."""
    v = lst_values.groupby(["fy", "ckey"]).value_crore.sum().reset_index()
    tot = v.groupby("fy").value_crore.sum()
    rows = []
    for fy in range(2019, int(v.fy.max())):  # last fiscal year is partial
        prev = set(v[v.fy == fy - 1].nlargest(100, "value_crore").ckey)
        cur = v[v.fy == fy]
        rows.append({"fy": fy,
                     "share_of_last_years_top100": 100 * cur[cur.ckey.isin(prev)].value_crore.sum() / tot[fy],
                     "overlap_top100": 100 * len(prev & set(cur.nlargest(100, "value_crore").ckey)) / 100})
    return pd.DataFrame(rows)


def pe_halfyear_panel(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["half"] = s.advertised.dt.year.astype(str) + np.where(s.advertised.dt.month <= 6, "H1", "H2")
    g = s.groupby(["pe", "half", "ckey"]).contract_price.sum().rename("v").reset_index()
    tot = g.groupby(["pe", "half"]).v.transform("sum")
    g["sh"] = g.v / tot
    agg = g.groupby(["pe", "half"]).agg(hhi=("sh", lambda x: float((x ** 2).sum())),
                                       top_share=("sh", "max"), winners=("ckey", "nunique"))
    n = s.groupby(["pe", "half"]).size().rename("n_awards")
    per = s.groupby(["pe", "half"]).period.first()
    p = agg.join(n).join(per).reset_index()
    p["winners_per_award"] = p.winners / p.n_awards
    p["season"] = p.half.str[-2:]
    p["log_n"] = np.log(p.n_awards)
    return p


def run(processed: Path, data: Path, reports: Path) -> str:
    s = pd.read_parquet(data / "rq1_sample.parquet")
    lst = history(processed)
    s = add_award_outcomes(s, lst)
    s["post1"] = (s.period == "post1_regime").astype(int)
    s["post2"] = (s.period == "post2_guidelines").astype(int)

    L = ["# RQ1: contractors and market structure (preliminary)", "",
         (f"Awards with a contractor key: {len(s):,}; distinct contractors in sample: "
         f"{s.ckey.nunique():,}."), "",
         "## Award level (LPM, PE + fiscal-month FE + controls, SE clustered by PE)", "",
         "| Outcome | Pre mean | Post1 (pp) [95% CI] | Post2 (pp) [95% CI] |", "|---|---|---|---|"]
    rows = {}
    for y in ("repeat_winner", "new_winner"):
        mod = pf.feols(f"{y} ~ post1 + post2 + {CTRL} | pe + fiscal_month", data=s,
                       vcov={"CRV1": "pe"})
        t = mod.tidy()
        pre = s.loc[s.period == "pre", y].mean()
        rows[y] = (pre, t.loc["post1"], t.loc["post2"])
        L.append(f"| {y} | {pre * 100:.1f}% | {t.loc['post1', 'Estimate'] * 100:.1f} "
                 f"[{t.loc['post1', '2.5%'] * 100:.1f}, {t.loc['post1', '97.5%'] * 100:.1f}] | "
                 f"{t.loc['post2', 'Estimate'] * 100:.1f} [{t.loc['post2', '2.5%'] * 100:.1f}, "
                 f"{t.loc['post2', '97.5%'] * 100:.1f}] |")

    # raw shares by advertisement half-year
    s["half"] = s.advertised.dt.year.astype(str) + np.where(s.advertised.dt.month <= 6, "H1", "H2")
    raw = s.groupby("half")[["repeat_winner", "new_winner", "single_bid"]].mean() * 100
    raw["awards"] = s.groupby("half").size()
    L += ["", "## Raw shares by advertisement half-year (%)", "",
          "| Half-year | Awards | Repeat winner at PE | New to e-GP | Single bid |", "|---|---|---|---|---|"]
    for h, r in raw.iterrows():
        L.append(f"| {h} | {int(r.awards):,} | {r.repeat_winner:.1f} | {r.new_winner:.1f} | "
                 f"{r.single_bid:.1f} |")

    L += ["", "## Do the old winners keep winning?", "",
          ("Share of awards won by contractors that had won at the same PE in the 24 months "
          "before the cut-off date, compared with the same calculation one year earlier."), "",
          "| Cut-off | Awards advertised | Share won by previous winners |", "|---|---|---|"]
    for cut, a1, a2, lab in (
        ("2023-08-05", "2023-08-05", "2024-03-11", "5 Aug 2023 (placebo)"),
        ("2024-08-05", "2024-08-05", "2025-03-11", "**5 Aug 2024**"),
        ("2023-08-05", "2024-03-12", "2024-05-31", "5 Aug 2023 (placebo)"),
        ("2024-08-05", "2025-03-12", "2025-05-31", "**5 Aug 2024**"),
    ):
        L.append(f"| {lab} | {a1} to {a2} | {old_guard_share(s, lst, cut, a1, a2):.1f}% |")

    vals = pd.read_parquet(processed / "awards_list.parquet",
                           columns=["awardee", "contract_signed", "value_crore"]).dropna(
        subset=["contract_signed"])
    vals["ckey"] = vals.awardee.map(contractor_key)
    vals["fy"] = vals.contract_signed.dt.year + (vals.contract_signed.dt.month >= 7).astype(int)
    nt = national_top(vals)
    L += ["", "## National top-100 contractors (full award list, fiscal year of signing)", "",
          "| Fiscal year | Value share of last year's top 100 | Overlap with last year's top 100 |",
          "|---|---|---|"]
    for _, r in nt.iterrows():
        L.append(f"| FY{int(r.fy)} | {r.share_of_last_years_top100:.1f}% | {r.overlap_top100:.0f}% |")

    # PE x half-year concentration
    p = pe_halfyear_panel(s)
    p = p[p.n_awards >= 5].copy()
    p["post1"] = (p.period == "post1_regime").astype(int)
    p["post2"] = (p.period == "post2_guidelines").astype(int)
    L += ["", ("## Concentration, PE x half-year panel (PE-half-years with >= 5 awards; "
          "PE + season FE; controls for log number of awards; weighted by awards)"), "",
          "| Outcome | Pre mean | Post1 | Post2 |", "|---|---|---|---|"]
    for y in ("hhi", "top_share", "winners_per_award"):
        mod = pf.feols(f"{y} ~ post1 + post2 + log_n | pe + season", data=p,
                       vcov={"CRV1": "pe"}, weights="n_awards")
        t = mod.tidy()
        pre = np.average(p.loc[p.period == "pre", y], weights=p.loc[p.period == "pre", "n_awards"])
        L.append(f"| {y} | {pre:.3f} | {t.loc['post1', 'Estimate']:.3f} "
                 f"({t.loc['post1', 'Std. Error']:.3f}) | {t.loc['post2', 'Estimate']:.3f} "
                 f"({t.loc['post2', 'Std. Error']:.3f}) |")
    L += ["", f"PE-half-years: {len(p):,} from {p.pe.nunique():,} PEs.", ""]

    reports.mkdir(parents=True, exist_ok=True)
    out = "\n".join(L)
    (reports / "rq1_contractors.md").write_text(out, encoding="utf-8")
    s[["tender_id", "pkg_lot_id", "ckey", "repeat_winner", "new_winner", "old_guard"]].to_parquet(
        data / "contractor_outcomes.parquet", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--data", default="data/analysis")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    print(run(Path(a.processed), Path(a.data), Path(a.reports)))


if __name__ == "__main__":
    main()
