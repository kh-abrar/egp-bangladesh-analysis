"""RQ1 heterogeneity and robustness (docs/analysis_plan.md, sections 5.5-5.7).

    python analysis/rq1_robustness.py [--processed data/processed] [--data data/analysis] [--reports reports]

Every row re-estimates the main single-bid model (PE + fiscal-month FE, controls,
SE clustered by PE) with one change, and reports Post1 (5 Aug 2024 - 11 Mar 2025)
and Post2 (12 Mar - May 2025) in percentage points.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).parent))
from sample import REGIME, WINDOW_END, WINDOW_START, budget_type, build, fiscal_month

CTRL = "C(procurement_method) + C(award_type) + C(budget_type) + dev_partner"
MAIN = f"single_bid ~ post1 + post2 + {CTRL} | pe + fiscal_month"

DIVISION = {
    "Dhaka": ["Dhaka", "Gazipur", "Narayanganj", "Norshingdi", "Manikganj", "Munshiganj",
              "Tangail", "Kishoreganj", "Faridpur", "Gopalganj", "Madaripur", "Rajbari",
              "Shariatpur"],
    "Mymensingh": ["Mymensingh", "Jamalpur", "Netrokona", "Sherpur"],
    "Chattogram": ["Chattogram", "Cox's Bazar", "Bandarban", "Rangamati", "Khagrachari",
                   "Cumilla", "Brahmanbaria", "Chandpur", "Feni", "Noakhali", "Laksmipur"],
    "Rajshahi": ["Rajshahi", "Bogura", "Chapai Nawabganj", "Joypurhat", "Naogaon", "Natore",
                 "Pabna", "Sirajganj"],
    "Rangpur": ["Rangpur", "Dinajpur", "Gaibandha", "Kurigram", "Lalmonirhat", "Nilphamari",
                "Panchagarh", "Thakurgaon"],
    "Khulna": ["Khulna", "Bagerhat", "Chuadanga", "Jashore", "Jhenaidah", "Kushtia", "Magura",
               "Meherpur", "Narail", "Satkhira"],
    "Barishal": ["Barishal", "Barguna", "Bhola", "Jhalokathi", "Patuakhali", "Perojpur"],
    "Sylhet": ["Sylhet", "Habiganj", "Moulvibazar", "Sunamganj"],
}
DISTRICT_TO_DIVISION = {d: div for div, ds in DIVISION.items() for d in ds}


def add_posts(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["post1"] = (s.period == "post1_regime").astype(int)
    s["post2"] = (s.period == "post2_guidelines").astype(int)
    return s


def est(s: pd.DataFrame, fml: str = MAIN, vcov=None, weights=None) -> dict:
    m = pf.feols(fml, data=s, vcov=vcov or {"CRV1": "pe"}, weights=weights)
    t = m.tidy()
    out = {"n": int(m._N)}
    for k in ("post1", "post2"):
        if k in t.index:
            out[k] = (t.loc[k, "Estimate"], t.loc[k, "2.5%"], t.loc[k, "97.5%"],
                      t.loc[k, "Pr(>|t|)"])
    out["base"] = float(s.loc[s.post1 + s.post2 == 0, "single_bid"].mean())
    return out


def fmt(r: dict, k: str) -> str:
    if k not in r:
        return "n/a"
    e, lo, hi, _ = r[k]
    return f"{e * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"


def signing_date_sample(processed: Path) -> pd.DataFrame:
    """Same filters, but periods and fiscal month by contract-signing date."""
    d = pd.read_parquet(processed / "award_details.parquet")
    d["pe"] = d.pe_name.str.strip() + " | " + d.pe_district.str.strip()
    stable = set(d.loc[d.contract_signed < REGIME, "pe"])
    d = d[d.contract_signed.between(WINDOW_START, WINDOW_END) & d.has_bid_counts
          & d.pe.isin(stable) & (d.procurement_method != "DPM") & (d.contract_currency == "BDT")
          & (d.tenders_received >= 1)].copy()
    d["single_bid"] = (d.tenders_received == 1).astype(float)
    d["fiscal_month"] = fiscal_month(d.contract_signed)
    d["budget_type"] = d.budget_source.map(budget_type)
    d["dev_partner"] = (~d.development_partner.fillna("NA").str.upper()
                        .isin(["NA", "N/A", ""])).astype(int)
    d["post1"] = d.contract_signed.between(REGIME, pd.Timestamp("2025-03-11")).astype(int)
    d["post2"] = (d.contract_signed >= pd.Timestamp("2025-03-12")).astype(int)
    return d


def wild_cluster_p(s: pd.DataFrame, reps: int, seed: int) -> float:
    """Restricted wild cluster bootstrap p-value for H0: post1 = 0 in the main model.

    Frisch-Waugh-Lovell: residualise the outcome and post1 on everything else
    (fixed effects, controls, post2). Under H0 the restricted residuals are the
    residualised outcome, so each draw only needs per-cluster sums.
    """
    rest = f"post2 + {CTRL} | pe + fiscal_month"
    s = s[s.groupby("pe").pe.transform("size") > 1].reset_index(drop=True)  # no singletons
    y = pf.feols(f"single_bid ~ {rest}", data=s).resid()
    x = pf.feols(f"post1 ~ {rest}", data=s).resid()
    if not (len(y) == len(x) == len(s)):
        raise ValueError(f"row mismatch after residualising: {len(y)}, {len(x)}, {len(s)}")
    g = pd.factorize(s.pe)[0]
    G = g.max() + 1
    sxy = np.bincount(g, x * y, G)
    sxx_g = np.bincount(g, x * x, G)
    sxx = sxx_g.sum()

    def tstat(num_g: np.ndarray) -> np.ndarray:
        # num_g: (draws, G) cluster sums of x*y*
        b = num_g.sum(axis=1) / sxx
        score = num_g - b[:, None] * sxx_g[None, :]
        var = (score ** 2).sum(axis=1) / sxx ** 2 * G / (G - 1)
        return b / np.sqrt(var)

    t_obs = tstat(sxy[None, :])[0]
    rng = np.random.default_rng(seed)
    t_star = np.concatenate([
        tstat(rng.choice([-1.0, 1.0], size=(min(1000, reps - i), G)) * sxy[None, :])
        for i in range(0, reps, 1000)
    ])
    return float((np.abs(t_star) >= abs(t_obs)).mean())


def run(processed: Path, data: Path, reports: Path) -> str:
    s = add_posts(pd.read_parquet(data / "rq1_sample.parquet"))
    s["division"] = s.pe_district.map(DISTRICT_TO_DIVISION).fillna("unknown")
    s["adv_q"] = s.advertised.dt.to_period("Q").astype(str)

    rows: list[tuple[str, dict]] = [("**Main model**", est(s))]

    # --- robustness -----------------------------------------------------------
    rows.append(("Timing by contract-signing date", est(signing_date_sample(processed))))
    s_all, _, _ = build(processed, stable_only=False)
    rows.append(("Including PEs first seen after 5 Aug 2024", est(add_posts(s_all))))
    rows.append(("Excluding June tenders (fiscal-year-end rush)", est(s[s.fiscal_month != 12])))
    vol = s.groupby(["pe", "adv_q"]).size().rename("pe_q_tenders")
    sv = s.join(vol, on=["pe", "adv_q"])
    sv["log_volume"] = np.log(sv.pe_q_tenders)
    rows.append(("Controlling for the PE's tenders that quarter (demand side)",
                 est(sv, MAIN.replace(" | ", " + log_volume | "))))
    size = s.groupby("pe").size()
    big = set(size[size >= size.quantile(0.9)].index)
    rows.append(("Excluding the largest 10% of PEs", est(s[~s.pe.isin(big)])))
    rows.append(("Two-way clustering (PE and advertisement month)",
                 est(s.assign(adv_m=s.advertised.dt.to_period("M").astype(str)),
                     vcov={"CRV1": "pe+adv_m"})))
    rows.append(("Without controls", est(s, "single_bid ~ post1 + post2 | pe + fiscal_month")))

    L = ["# RQ1 robustness and heterogeneity (preliminary)", "",
         ("Single-bid share, change in percentage points [95% CI]. Each row changes one thing "
         "in the main model."), "",
         "| Specification | Awards | Pre mean | Post1 | Post2 |", "|---|---|---|---|---|"]
    for lab, r in rows:
        L.append(f"| {lab} | {r['n']:,} | {r['base'] * 100:.1f}% | {fmt(r, 'post1')} | "
                 f"{fmt(r, 'post2')} |")

    # logit with PE FE (log-odds -> average marginal effect approximation)
    lg = pf.feglm(f"single_bid ~ post1 + post2 + {CTRL} | pe + fiscal_month", data=s,
                  family="logit", vcov={"CRV1": "pe"})
    t = lg.tidy()
    p0 = s.loc[s.post1 + s.post2 == 0, "single_bid"].mean()
    L += ["", ("Logit with PE and fiscal-month fixed effects (log-odds; odds ratio; implied change "
          "at the pre-period mean):"), ""]
    for k in ("post1", "post2"):
        b = t.loc[k, "Estimate"]
        odds0 = p0 / (1 - p0)
        p1 = odds0 * np.exp(b) / (1 + odds0 * np.exp(b))
        L.append(f"- {k}: {b:.3f} (SE {t.loc[k, 'Std. Error']:.3f}); odds ratio "
                 f"{np.exp(b):.2f}; {p0 * 100:.1f}% -> {p1 * 100:.1f}% "
                 f"({(p1 - p0) * 100:+.1f} pp)")

    # wild cluster bootstrap for the primary estimand (restricted, Rademacher)
    reps = 9999
    p_wb = wild_cluster_p(s, reps=reps, seed=20261207)
    p_txt = f"p < {1 / reps:.4f} (no draw as extreme)" if p_wb == 0 else f"p = {p_wb:.4f}"
    L += ["", (f"Wild cluster bootstrap for Post1 (WCR, Rademacher weights, {reps:,} draws, "
               f"clusters = PEs): {p_txt}.")]

    # --- heterogeneity ----------------------------------------------------------
    het: list[tuple[str, str, dict]] = []
    for col, label in (("method_group", "Procurement method"), ("award_type", "Award type"),
                       ("dev_partner", "Development-partner funded (1 = yes)"),
                       ("division", "Division")):
        for g, sub in s.groupby(col):
            if len(sub) < 2000 or sub.post1.sum() < 200:
                continue
            het.append((label, str(g), est(sub)))
    for ag in s.agency.value_counts().head(5).index:
        het.append(("Agency (5 largest)", ag, est(s[s.agency == ag])))
    pvals = np.array([r["post1"][3] for _, _, r in het])
    q = false_discovery_control(pvals, method="bh")
    L += ["", "## Heterogeneity (main model within each group)", "",
          "| Split | Group | Awards | Pre mean | Post1 | BH-adjusted p (Post1) | Post2 |",
          "|---|---|---|---|---|---|---|"]
    for (lab, g, r), qq in zip(het, q):
        L.append(f"| {lab} | {g} | {r['n']:,} | {r['base'] * 100:.1f}% | {fmt(r, 'post1')} | "
                 f"{qq:.3g} | {fmt(r, 'post2')} |")
    L.append("")
    out = "\n".join(L)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "rq1_robustness.md").write_text(out, encoding="utf-8")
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
