"""RQ1 first estimates (docs/analysis_plan.md, sections 5.1-5.3).

    python analysis/rq1_main.py [--data data/analysis] [--reports reports]

Needs: pyfixest, matplotlib. Reads the samples written by analysis/sample.py.
Writes reports/rq1_main.md and reports/fig_*.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CTRL = "C(procurement_method) + C(award_type) + C(budget_type) + dev_partner"
REF_FY = {"2023Q3", "2023Q4", "2024Q1", "2024Q2"}  # FY2024: comparison year
DATES = {"Regime change\n5 Aug 2024": "2024-08-05", "e-GP guidelines\n12 Mar 2025": "2025-03-12"}


def fiscal_year(ts: pd.Series) -> pd.Series:
    return ts.dt.year + (ts.dt.month >= 7).astype(int)


def coef_row(m, name: str) -> dict:
    t = m.tidy().loc[name]
    return {"est": t["Estimate"], "se": t["Std. Error"], "lo": t["2.5%"], "hi": t["97.5%"]}


def main_models(s: pd.DataFrame) -> dict:
    s = s.copy()
    s["post1"] = (s.period == "post1_regime").astype(int)
    s["post2"] = (s.period == "post2_guidelines").astype(int)
    s["t"] = (s.advertised.dt.year - 2024) * 12 + s.advertised.dt.month - 8
    out = {}
    m = pf.feols("single_bid ~ post1 + post2 | pe + fiscal_month", data=s, vcov={"CRV1": "pe"})
    out["no_controls"] = {k: coef_row(m, k) for k in ("post1", "post2")}
    m = pf.feols(f"single_bid ~ post1 + post2 + {CTRL} | pe + fiscal_month", data=s,
                 vcov={"CRV1": "pe"})
    out["main"] = {k: coef_row(m, k) for k in ("post1", "post2")}
    m = pf.feols(f"single_bid ~ post1 + post2 + t + {CTRL} | pe + fiscal_month", data=s,
                 vcov={"CRV1": "pe"})
    out["linear_trend"] = {k: coef_row(m, k) for k in ("post1", "post2", "t")}
    for y in ("log_bids", "single_responsive", "conversion"):
        m = pf.feols(f"{y} ~ post1 + post2 + {CTRL} | pe + fiscal_month", data=s,
                     vcov={"CRV1": "pe"})
        out[y] = {k: coef_row(m, k) for k in ("post1", "post2")}
    pre = s[s.period == "pre"].copy()
    pre["fake"] = (pre.advertised >= "2023-08-05").astype(int)
    m = pf.feols(f"single_bid ~ fake + {CTRL} | pe + fiscal_month", data=pre, vcov={"CRV1": "pe"})
    out["placebo_2023"] = coef_row(m, "fake")
    out["pre_means"] = pre[["single_bid", "log_bids", "single_responsive", "conversion"]].mean().to_dict()
    out["n"] = len(s)
    out["n_pe"] = s.pe.nunique()
    return out


def event_study(s: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    s = s.copy()
    s["q"] = s.advertised.dt.to_period("Q").astype(str)
    s["season"] = s.advertised.dt.quarter
    qs = sorted(s.q.unique())
    for q in qs:
        if q not in REF_FY:
            s["q_" + q] = (s.q == q).astype(int)
    terms = " + ".join("q_" + q for q in qs if q not in REF_FY)
    m = pf.feols(f"single_bid ~ {terms} + {CTRL} | pe + season", data=s, vcov={"CRV1": "pe"})
    t = m.tidy()
    es = t.loc[[c for c in t.index if c.startswith("q_")], ["Estimate", "2.5%", "97.5%"]]
    es.index = [i[2:] for i in es.index]
    pre = ["q_" + q for q in qs if q < "2023Q3"]
    names = list(m.coef().index)
    idx = [names.index(c) for c in pre]
    b = m.coef()[pre].values
    w = float(b @ np.linalg.solve(m._vcov[np.ix_(idx, idx)], b))
    return es, w, 1 - stats.chi2.cdf(w, len(pre))


def long_series(pt: pd.DataFrame) -> pd.DataFrame:
    pt = pt[pt.advertised >= "2019-07-01"].copy()
    pt["fy"] = fiscal_year(pt.advertised)
    return pt.groupby("fy").agg(n=("single_bid", "size"), single_bid=("single_bid", "mean"),
                                median_bids=("tenders_received", "median"))


def monthly(s: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    early = pt[(pt.advertised >= "2019-01-01") & (pt.advertised < "2022-08-01")].copy()
    ga = early.groupby(early.advertised.dt.to_period("M")).single_bid.agg(["mean", "size"])
    a = ga.loc[ga["size"] >= 100, "mean"].rename("sample_1in10")  # drop thin months
    b = s.groupby(s.advertised.dt.to_period("M")).single_bid.mean().rename("all_awards")
    return pd.concat([a, b], axis=1)


def plot_monthly(mo: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = mo.index.to_timestamp()
    ax.plot(x, mo.sample_1in10 * 100, color="#9aa5b1", lw=1.4, label="1-in-10 sample")
    ax.plot(x, mo.all_awards * 100, color="#1f4e79", lw=1.8, label="All awards")
    ax.set_ylim(0, max(30, float(np.nanmax(mo.values)) * 100 * 1.15))
    for i, (lab, d) in enumerate(DATES.items()):
        ax.axvline(pd.Timestamp(d), color="#b03a2e", ls="--", lw=1)
        ax.text(pd.Timestamp(d), ax.get_ylim()[1] * (0.98 - 0.16 * i), lab, va="top",
                ha="right", fontsize=8, color="#b03a2e")
    ax.set_ylabel("Contracts with a single bid (%)")
    ax.set_xlabel("Month the tender was advertised (1-in-10 sample shown where >= 100 tenders)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Single-bid tenders in Bangladesh e-GP, by advertisement month", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_event(es: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    qs = list(es.index)
    full = sorted(set(qs) | REF_FY)
    y = [es.loc[q, "Estimate"] * 100 if q in es.index else 0 for q in full]
    lo = [es.loc[q, "2.5%"] * 100 if q in es.index else 0 for q in full]
    hi = [es.loc[q, "97.5%"] * 100 if q in es.index else 0 for q in full]
    xs = np.arange(len(full))
    colors = ["#9aa5b1" if q in REF_FY else ("#1f4e79" if q < "2024Q3" else "#b03a2e") for q in full]
    ax.errorbar(xs, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="none", ecolor="#555",
                capsize=3, lw=1)
    ax.scatter(xs, y, c=colors, zorder=3)
    ax.axhline(0, color="#333", lw=0.8)
    ax.axvline(full.index("2024Q3") - 0.5, color="#b03a2e", ls="--", lw=1)
    ax.set_xticks(xs, full, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Percentage points vs same quarter of FY2024")
    ax.set_title("Single-bid share relative to the same quarter of FY2024 (grey = reference)",
                 loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pct(x: float) -> str:
    return f"{x * 100:.1f}"


def write_report(res: dict, es: pd.DataFrame, w: float, p: float, ls: pd.DataFrame,
                 path: Path) -> None:
    mn = res["main"]
    base = res["pre_means"]["single_bid"]
    L = [
        "# RQ1 main results: single bids",
        "",
        (f"Sample: {res['n']:,} awards from {res['n_pe']:,} procuring entities (see qc.md). "
         "Linear probability models with PE and fiscal-month fixed effects; "
         "95% intervals from standard errors clustered by PE. Robustness checks, "
         "subgroups and the wild cluster bootstrap are in rq1_robustness.md."),
        "",
        "## Single-bid share (primary outcome)",
        "",
        f"Pre-period mean: {pct(base)}%.",
        "",
        "| Model | Post1: 5 Aug 2024 - 11 Mar 2025 (pp) | Post2: 12 Mar - May 2025 (pp) |",
        "|---|---|---|",
    ]
    for key, lab in (("no_controls", "PE + fiscal-month FE"), ("main", "+ controls (**main**)"),
                     ("linear_trend", "+ linear monthly trend (conservative)")):
        r = res[key]
        L.append(f"| {lab} | {pct(r['post1']['est'])} [{pct(r['post1']['lo'])}, "
                 f"{pct(r['post1']['hi'])}] | {pct(r['post2']['est'])} "
                 f"[{pct(r['post2']['lo'])}, {pct(r['post2']['hi'])}] |")
    pl = res["placebo_2023"]
    L += [
        "",
        (f"Main estimate: single-bid share fell by {pct(-mn['post1']['est'])} points in Post1, "
         f"{-mn['post1']['est'] / base * 100:.0f}% of the pre-period level."),
        (f"Placebo break at 5 Aug 2023 (pre-period only): {pct(pl['est'])} pp "
         f"[{pct(pl['lo'])}, {pct(pl['hi'])}]."),
        "",
        "## Event study (vs same quarter of FY2024)",
        "",
        "| Advertisement quarter | pp | 95% CI |",
        "|---|---|---|",
    ]
    for q, r in es.iterrows():
        L.append(f"| {q} | {pct(r['Estimate'])} | [{pct(r['2.5%'])}, {pct(r['97.5%'])}] |")
    L += [
        "",
        f"Joint test that FY2023 quarters equal FY2024 quarters: Wald = {w:.1f}, p = {p:.4f}.",
        "",
        "## Longer history (1-in-10 sample, by advertisement fiscal year)",
        "",
        "| Fiscal year | Awards in sample | Single-bid share | Median bids |",
        "|---|---|---|---|",
    ]
    for fy, r in ls.iterrows():
        L.append(f"| FY{fy} | {int(r['n']):,} | {pct(r['single_bid'])}% | {r['median_bids']:.0f} |")
    L += ["", "## Secondary outcomes (main model)", "", "| Outcome | Pre mean | Post1 | Post2 |",
          "|---|---|---|---|"]
    for y in ("log_bids", "single_responsive", "conversion"):
        r = res[y]
        L.append(f"| {y} | {res['pre_means'][y]:.3f} | {r['post1']['est']:.3f} "
                 f"({r['post1']['se']:.3f}) | {r['post2']['est']:.3f} ({r['post2']['se']:.3f}) |")
    L += ["", "![monthly](fig_monthly_single_bid.png)", "", "![event](fig_event_study.png)", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/analysis")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    s = pd.read_parquet(Path(a.data) / "rq1_sample.parquet")
    pt = pd.read_parquet(Path(a.data) / "pretrend_sample.parquet")
    rep = Path(a.reports)
    rep.mkdir(parents=True, exist_ok=True)
    res = main_models(s)
    es, w, p = event_study(s)
    ls = long_series(pt)
    plot_monthly(monthly(s, pt), rep / "fig_monthly_single_bid.png")
    plot_event(es, rep / "fig_event_study.png")
    write_report(res, es, w, p, ls, rep / "rq1_main.md")
    print((rep / "rq1_main.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
