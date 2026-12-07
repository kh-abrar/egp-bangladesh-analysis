"""RQ1 dose-response: did the least competitive offices change most? (plan section 5.4)

    python analysis/rq1_dose.py [--data data/analysis] [--reports reports]

Exposure is measured out of sample to avoid regression to the mean: each PE's
single-bid share on tenders advertised Aug 2022 - Jul 2023, shrunk towards its
agency's mean (beta-binomial, method of moments). Terciles of shrunk exposure.
The change is then estimated on later data only: Aug 2023 - 4 Aug 2024 (pre)
vs 5 Aug 2024 - May 2025 (post), with PE and advertisement-month fixed effects.
Placebo: same exposure, fake break at 5 Feb 2024 within the pre period.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyfixest as pf

CTRL = "C(procurement_method) + C(award_type) + C(budget_type) + dev_partner"
EXPO = ("2022-08-01", "2023-07-31")
PRE = ("2023-08-01", "2024-08-04")
BREAK = pd.Timestamp("2024-08-05")
FAKE = pd.Timestamp("2024-02-05")
MIN_EXPO_AWARDS = 5


def shrunk_exposure(s: pd.DataFrame) -> pd.DataFrame:
    e = s[s.advertised.between(*EXPO)]
    g = e.groupby("pe").agg(k=("single_bid", "sum"), n=("single_bid", "size"),
                            agency=("agency", lambda x: x.mode().iat[0]))
    g = g[g.n >= MIN_EXPO_AWARDS].copy()
    ag = g.groupby("agency").agg(K=("k", "sum"), N=("n", "sum"))
    g["prior"] = g.agency.map(ag.K / ag.N)
    # method-of-moments pseudo-count m: between-PE variance of raw rates beyond binomial noise
    raw = g.k / g.n
    p = g.prior
    excess = ((raw - p) ** 2 - p * (1 - p) / g.n).mean()
    tau2 = max(excess, 1e-6)
    m = float((p * (1 - p)).mean() / tau2 - 1)
    m = max(m, 1.0)
    g["exposure"] = (g.k + m * g.prior) / (g.n + m)
    g["tercile"] = pd.qcut(g.exposure, 3, labels=["low", "mid", "high"])
    g.attrs["m"] = m
    return g


def did(df: pd.DataFrame, post_col: str) -> pd.DataFrame:
    df = df.copy()
    for t in ("low", "high"):
        df[f"{post_col}_x_{t}"] = df[post_col] * (df.tercile == t).astype(int)
    m = pf.feols(f"single_bid ~ {post_col}_x_low + {post_col}_x_high + {CTRL} | pe + adv_month",
                 data=df, vcov={"CRV1": "pe"})
    t = m.tidy()
    return t.loc[[f"{post_col}_x_low", f"{post_col}_x_high"], ["Estimate", "2.5%", "97.5%"]]


def run(data: Path, reports: Path) -> str:
    s = pd.read_parquet(data / "rq1_sample.parquet")
    s["adv_month"] = s.advertised.dt.to_period("M").astype(str)
    ex = shrunk_exposure(s)
    d = s[s.advertised >= PRE[0]].merge(ex[["exposure", "tercile"]], left_on="pe",
                                         right_index=True, how="inner")
    d["tercile"] = d.tercile.astype(str)
    d["post"] = (d.advertised >= BREAK).astype(int)

    cuts = ex.groupby("tercile", observed=True).exposure.agg(["min", "max", "size"])
    means = d.groupby(["tercile", "post"]).single_bid.mean().unstack() * 100
    real = did(d, "post")
    pre = d[d.post == 0].copy()
    pre["fake"] = (pre.advertised >= FAKE).astype(int)
    plac = did(pre, "fake")

    L = ["# RQ1 dose-response: which offices changed most? (preliminary)", "",
         (f"PEs with >= {MIN_EXPO_AWARDS} awards in the exposure window "
          f"({EXPO[0]} to {EXPO[1]}): {len(ex):,}. "
          f"Shrinkage pseudo-count m = {ex.attrs['m']:.1f}. Awards in the comparison sample: "
          f"{len(d):,}."), "",
         ("| Exposure tercile | PEs | Shrunk exposure range | Single bid, Aug 2023 - Jul 2024 | "
          "Single bid, Aug 2024 - May 2025 | Change |"), "|---|---|---|---|---|---|"]
    for t in ("low", "mid", "high"):
        a, b = means.loc[t, 0], means.loc[t, 1]
        L.append(f"| {t} | {int(cuts.loc[t, 'size']):,} | {cuts.loc[t, 'min'] * 100:.1f}-"
                 f"{cuts.loc[t, 'max'] * 100:.1f}% | {a:.1f}% | {b:.1f}% | {b - a:+.1f} pp |")
    L += ["", ("Difference-in-differences relative to the middle tercile (PE + advertisement-month "
               "FE, controls, SE clustered by PE), in percentage points:"), "",
          "| | Low tercile | High tercile |", "|---|---|---|"]
    for lab, tab, col in (("**After 5 Aug 2024**", real, "post"),
                          ("Placebo: fake break 5 Feb 2024", plac, "fake")):
        lo, hi = tab.loc[f"{col}_x_low"], tab.loc[f"{col}_x_high"]
        L.append(f"| {lab} | {lo['Estimate'] * 100:.1f} [{lo['2.5%'] * 100:.1f}, "
                 f"{lo['97.5%'] * 100:.1f}] | {hi['Estimate'] * 100:.1f} [{hi['2.5%'] * 100:.1f}, "
                 f"{hi['97.5%'] * 100:.1f}] |")
    L.append("")
    out = "\n".join(L)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "rq1_dose_response.md").write_text(out, encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/analysis")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    print(run(Path(a.data), Path(a.reports)))


if __name__ == "__main__":
    main()
