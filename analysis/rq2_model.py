"""RQ2: predict single-bid tenders at publication; does a pre-August model still work?

    python analysis/rq2_model.py [--processed data/processed] [--reports reports]

Design (plan section 7, with the frozen-model comparison made symmetric):
  * Frozen at 5 Aug 2023: train on awards signed before that date, test on tenders
    advertised Aug 2023 - May 2024 (a normal year).
  * Frozen at 5 Aug 2024: same, test on Aug 2024 - May 2025 (across the regime change).
  * Monthly retraining: for each month from Aug 2023, retrain on everything signed
    before the month starts and predict that month's tenders.
A random 20% of each training set is held out for early stopping and conformal
calibration. Models: logistic regression (one-hot + TF-IDF on package names) and
LightGBM (tabular, plus an out-of-fold text score).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from rq2_features import CATEGORICAL, NUMERIC, TEXT, ml_frame

SEED = 20261208
ALPHA = 0.10
FREEZES = {"2023-08-05": ("2023-08-05", "2024-05-31"),   # normal year
           "2024-08-05": ("2024-08-05", "2025-05-31")}   # across the regime change


# ----------------------------------------------------------------------------- models
class TextLogit:
    """Logistic regression on one-hot categoricals, scaled numerics and TF-IDF."""

    def __init__(self, text_only: bool = False):
        self.text_only = text_only

    def _x(self, d: pd.DataFrame, fit: bool) -> sparse.csr_matrix:
        if fit:
            self.tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000,
                                      sublinear_tf=True)
            t = self.tf.fit_transform(d[TEXT])
        else:
            t = self.tf.transform(d[TEXT])
        if self.text_only:
            return t.tocsr()
        num = d[NUMERIC].fillna(d[NUMERIC].median() if fit else self.med).to_numpy()
        if fit:
            self.med = d[NUMERIC].median()
            self.oh = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
            self.sc = StandardScaler()
            c = self.oh.fit_transform(d[CATEGORICAL].astype(str))
            n = self.sc.fit_transform(num)
        else:
            c = self.oh.transform(d[CATEGORICAL].astype(str))
            n = self.sc.transform(num)
        return sparse.hstack([c, sparse.csr_matrix(n), t]).tocsr()

    def fit(self, d: pd.DataFrame) -> TextLogit:
        self.m = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear")
        self.m.fit(self._x(d, True), d.single_bid)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._x(d, False))[:, 1]


class Boosted:
    """LightGBM on tabular features plus an out-of-fold text score."""

    def __init__(self, with_text: bool = True):
        self.with_text = with_text

    def _x(self, d: pd.DataFrame, text_score: np.ndarray | None) -> pd.DataFrame:
        x = d[CATEGORICAL + NUMERIC].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c].astype(str), categories=self.cats[c])
        if self.with_text:
            x["text_score"] = text_score
        return x

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame) -> Boosted:
        self.cats = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
        oof = None
        if self.with_text:
            oof = np.zeros(len(train))
            for tr, te in KFold(5, shuffle=True, random_state=SEED).split(train):
                oof[te] = TextLogit(text_only=True).fit(train.iloc[tr]).predict(train.iloc[te])
            self.text = TextLogit(text_only=True).fit(train)
        self.m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63,
                                    min_child_samples=50, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, cat_smooth=20, verbose=-1,
                                    random_state=SEED)
        vt = self.text.predict(valid) if self.with_text else None
        self.m.fit(self._x(train, oof), train.single_bid,
                   eval_set=[(self._x(valid, vt), valid.single_bid)],
                   callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        ts = self.text.predict(d) if self.with_text else None
        return self.m.predict_proba(self._x(d, ts))[:, 1]


# ----------------------------------------------------------------------------- metrics
def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    top = p >= np.quantile(p, 0.9)
    return {"n": len(y), "base_rate": y.mean(), "mean_pred": p.mean(),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "ece": ece(y, p), "top10_precision": y[top].mean()}


# ----------------------------------------------------------------------------- conformal
def mondrian_qhat(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict:
    """LAC score 1 - p(true class); per-group finite-sample quantile at level 1 - ALPHA."""
    score = np.where(y == 1, 1 - p, p)
    out = {}
    for g in np.unique(groups):
        s = np.sort(score[groups == g])
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - ALPHA))) - 1
        out[g] = s[min(k, n - 1)]
    return out


def conformal_eval(y: np.ndarray, p: np.ndarray, groups: np.ndarray, qhat: dict) -> dict:
    q = np.array([qhat.get(g, max(qhat.values())) for g in groups])
    in1 = (1 - p) <= q          # class 1 in the set
    in0 = p <= q                # class 0 in the set
    covered = np.where(y == 1, in1, in0)
    return {"coverage": covered.mean(), "coverage_single_bid": covered[y == 1].mean(),
            "set_both": (in0 & in1).mean(), "set_only_single": (in1 & ~in0).mean(),
            "set_only_multi": (in0 & ~in1).mean(), "set_empty": (~in0 & ~in1).mean()}


# ----------------------------------------------------------------------------- runs
def split_train(d: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    pool = d[d.contract_signed < cutoff]
    rng = np.random.default_rng(SEED)
    is_val = rng.random(len(pool)) < 0.2
    return pool[~is_val], pool[is_val]


def frozen_runs(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, conf, preds = [], [], {}
    for freeze, (a, b) in FREEZES.items():
        cut = pd.Timestamp(freeze)
        train, valid = split_train(d, cut)
        test = d[d.advertised.between(pd.Timestamp(a), pd.Timestamp(b))]
        models = {"logistic (one-hot + TF-IDF)": TextLogit().fit(pd.concat([train, valid])),
                  "LightGBM (tabular)": Boosted(with_text=False).fit(train, valid),
                  "LightGBM + text score": Boosted(with_text=True).fit(train, valid)}
        for name, m in models.items():
            p = m.predict(test)
            r = metrics(test.single_bid.to_numpy(), p)
            rows.append({"frozen_at": freeze, "test": f"{a[:7]} to {b[:7]}", "model": name,
                         "n_train": len(train) + len(valid), **r})
            if name == "LightGBM + text score":
                preds[freeze] = (test, p)
                pv = m.predict(valid)
                qh = mondrian_qhat(valid.single_bid.to_numpy(), pv, valid.method_group.to_numpy())
                conf.append({"frozen_at": freeze, "set": "calibration hold-out",
                             **conformal_eval(valid.single_bid.to_numpy(), pv,
                                              valid.method_group.to_numpy(), qh)})
                conf.append({"frozen_at": freeze, "set": f"test {a[:7]} to {b[:7]}",
                             **conformal_eval(test.single_bid.to_numpy(), p,
                                              test.method_group.to_numpy(), qh)})
    return pd.DataFrame(rows), pd.DataFrame(conf), preds


def monthly_runs(d: pd.DataFrame, frozen_pred: dict) -> pd.DataFrame:
    rows = []
    months = pd.period_range("2023-08", "2025-05", freq="M")
    for mth in months:
        start = mth.to_timestamp()
        test = d[d.adv_month == mth]
        if len(test) < 500:
            continue
        train, valid = split_train(d, start)
        m = Boosted(with_text=False).fit(train, valid)
        p = m.predict(test)
        r = metrics(test.single_bid.to_numpy(), p)
        row = {"month": str(mth), "n": len(test), "actual": r["base_rate"],
               "retrained_pred": r["mean_pred"], "retrained_pr_auc": r["pr_auc"],
               "retrained_roc_auc": r["roc_auc"]}
        freeze = "2023-08-05" if start < pd.Timestamp("2024-08-01") else "2024-08-05"
        ft, fp = frozen_pred[freeze]
        sel = (ft.adv_month == mth).to_numpy()
        if sel.sum():
            fr = metrics(ft.single_bid.to_numpy()[sel], fp[sel])
            row.update(frozen_pred=fr["mean_pred"], frozen_pr_auc=fr["pr_auc"],
                       frozen_roc_auc=fr["roc_auc"])
        rows.append(row)
        print(f"  monthly {mth}: n={len(test)} actual={r['base_rate']:.3f} "
              f"retrained_pred={r['mean_pred']:.3f}", flush=True)
    return pd.DataFrame(rows)


def plot_monthly(mo: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = pd.PeriodIndex(mo.month, freq="M").to_timestamp()
    ax = axes[0]
    ax.plot(x, mo.actual * 100, color="#222", lw=2, label="Actual")
    ax.plot(x, mo.frozen_pred * 100, color="#b03a2e", lw=1.6, ls="--",
            label="Model frozen each August")
    ax.plot(x, mo.retrained_pred * 100, color="#1f4e79", lw=1.6, label="Retrained monthly")
    ax.set_ylabel("Single-bid share (%)")
    ax.set_title("Predicted vs actual single-bid share", loc="left", fontsize=10)
    ax2 = axes[1]
    ax2.plot(x, mo.frozen_pr_auc, color="#b03a2e", lw=1.6, ls="--", label="Frozen each August")
    ax2.plot(x, mo.retrained_pr_auc, color="#1f4e79", lw=1.6, label="Retrained monthly")
    ax2.set_ylabel("PR-AUC")
    ax2.set_title("Ranking quality (PR-AUC)", loc="left", fontsize=10)
    for a in axes:
        a.axvline(pd.Timestamp("2024-08-05"), color="#999", ls=":", lw=1)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
        a.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(fr: pd.DataFrame, cf: pd.DataFrame, mo: pd.DataFrame, d: pd.DataFrame,
                 path: Path) -> None:
    L = ["# RQ2: predicting single-bid tenders at publication (preliminary)", "",
         (f"Tenders advertised Aug 2022 - May 2025 with bid counts: {len(d):,}. Features known at "
         "publication only (method, award type, agency, district, division, budget type, "
         "development partner, project flag, fiscal month, package name, and the office's and "
         "agency's track record from contracts signed before the advertisement date)."), "",
         "## Frozen models: a normal year vs across the regime change", "",
         ("| Frozen at | Test (advertised) | Model | Train n | Test n | Actual | Mean predicted | "
         "ROC-AUC | PR-AUC | Brier | ECE | Precision in top 10% |"),
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in fr.iterrows():
        L.append(f"| {r.frozen_at} | {r.test} | {r.model} | {r.n_train:,} | {r.n:,} | "
                 f"{r.base_rate * 100:.1f}% | {r.mean_pred * 100:.1f}% | {r.roc_auc:.3f} | "
                 f"{r.pr_auc:.3f} | {r.brier:.4f} | {r.ece:.3f} | {r.top10_precision * 100:.1f}% |")
    L += ["", (f"## Conformal prediction sets ({int((1 - ALPHA) * 100)}% target, Mondrian by "
          "procurement-method group; LightGBM + text)"), "",
          ("| Frozen at | Set | Coverage | Coverage on single-bid tenders | {multi} only | "
          "{single} only | Both | Empty |"), "|---|---|---|---|---|---|---|---|"]
    for _, r in cf.iterrows():
        L.append(f"| {r.frozen_at} | {r.set} | {r.coverage * 100:.1f}% | "
                 f"{r.coverage_single_bid * 100:.1f}% | {r.set_only_multi * 100:.1f}% | "
                 f"{r.set_only_single * 100:.1f}% | {r.set_both * 100:.1f}% | "
                 f"{r.set_empty * 100:.1f}% |")
    L += ["", "## Monthly: frozen vs retrained (LightGBM tabular for retraining)", "",
          ("| Month | Tenders | Actual | Frozen predicted | Retrained predicted | Frozen PR-AUC | "
          "Retrained PR-AUC |"), "|---|---|---|---|---|---|---|"]
    for _, r in mo.iterrows():
        L.append(f"| {r.month} | {r.n:,} | {r.actual * 100:.1f}% | {r.frozen_pred * 100:.1f}% | "
                 f"{r.retrained_pred * 100:.1f}% | {r.frozen_pr_auc:.3f} | "
                 f"{r.retrained_pr_auc:.3f} |")
    L += ["", "![monthly](fig_rq2_monthly.png)", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--skip-monthly", action="store_true")
    a = ap.parse_args()
    rep = Path(a.reports)
    rep.mkdir(parents=True, exist_ok=True)
    d = ml_frame(Path(a.processed))
    print(f"ML frame: {len(d):,} tenders", flush=True)
    fr, cf, preds = frozen_runs(d)
    print(fr.round(3).to_string(), flush=True)
    print(cf.round(3).to_string(), flush=True)
    fr.to_csv(rep / "rq2_frozen.csv", index=False)
    cf.to_csv(rep / "rq2_conformal.csv", index=False)
    if a.skip_monthly:
        return
    mo = monthly_runs(d, preds)
    mo.to_csv(rep / "rq2_monthly.csv", index=False)
    plot_monthly(mo, rep / "fig_rq2_monthly.png")
    write_report(fr, cf, mo, d, rep / "rq2_results.md")
    print((rep / "rq2_results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
