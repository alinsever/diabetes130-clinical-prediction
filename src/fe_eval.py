"""Evaluation helpers for the feature-engineering notebooks: models, grouped cross-validation, paired comparison of
feature sets, permutation importance (single features and feature families), stability, subgroup performance.

Everything here works on the TRAINING split only and uses the patient-level folds saved in `data/processed/splits.csv`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from IPython.display import display
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt

from eda_helpers import BLUE, GREY, RED, show, wilson_ci
from features import SEED, make_preprocessor

SCORERS = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}


def display4(table, digits: int = 4) -> None:
    """Display a table with `digits` decimals (the notebooks' global format is 2, too coarse for AUC differences)."""
    with pd.option_context("display.float_format", f"{{:.{digits}f}}".format):
        display(table)


def indicator_dumbbell(X: pd.DataFrame, cohort: pd.DataFrame, cols, title: str, fig_name: str, target: str = "readmit_30") -> pd.DataFrame:
    """For binary indicators: readmission rate when absent (grey) vs present (blue, 95% CI). Returns the table (with lift)."""
    base, rows = cohort[target].mean() * 100, []
    for c in cols:
        pres = (X[c] == 1).to_numpy()
        n_p = int(pres.sum())
        lo, hi = wilson_ci(cohort.loc[pres, target].sum(), n_p)
        rows.append({"indicator": c, "prevalence_pct": pres.mean() * 100, "n_present": n_p, "rate_present": cohort.loc[pres, target].mean() * 100,
                     "ci_lo": lo * 100, "ci_hi": hi * 100, "rate_absent": cohort.loc[~pres, target].mean() * 100})
    t = pd.DataFrame(rows).set_index("indicator").sort_values("rate_present")
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(t) + 1.6))
    yy = np.arange(len(t))
    ax.hlines(yy, t["rate_absent"], t["rate_present"], color=GREY, lw=2)
    ax.scatter(t["rate_absent"], yy, color=GREY, edgecolor="#555", s=70, label="indicator absent", zorder=3)
    ax.errorbar(t["rate_present"], yy, xerr=[t["rate_present"] - t["ci_lo"], t["ci_hi"] - t["rate_present"]], fmt="o", color=BLUE, ecolor="#333",
                capsize=2.5, ms=7, label="indicator present (95% CI)", zorder=4)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{i}  ({p:.1f}% of rows)" for i, p in zip(t.index, t["prevalence_pct"])])
    ax.axvline(base, color=RED, ls="--", lw=1.2)
    ax.set_xlabel("% readmitted <30d")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    show(fig_name)
    t["lift"] = t["rate_present"] / t["rate_absent"]
    return t


def make_model(name: str, seed: int = SEED):
    if name == "logreg":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
    if name == "lgbm":
        return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, class_weight="balanced",
                              random_state=seed, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)
    raise ValueError(name)


def make_pipeline(kinds: dict[str, str], model: str, seed: int = SEED, **prep_kwargs) -> Pipeline:
    """Preprocessing (fitted on whatever data `fit` receives) + model. Only the linear model gets scaled inputs by default;
    `prep_kwargs` (scale=, min_frequency=, cap_q=) override the preprocessor settings."""
    prep_kwargs.setdefault("scale", model == "logreg")
    return Pipeline([("prep", make_preprocessor(kinds, **prep_kwargs)), ("model", make_model(model, seed))])


def lift_at(y, p, frac: float = 0.10) -> float:
    """Positive rate among the top `frac` highest scores divided by the overall positive rate."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(int(len(y) * frac), 1)
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean() / y.mean())


def cv_evaluate(X: pd.DataFrame, y, fold, kinds: dict[str, str], model: str, seed: int = SEED, **prep_kwargs):
    """Grouped K-fold evaluation using the given fold labels. Returns (per-fold metrics, out-of-fold predictions)."""
    y, fold, cols = np.asarray(y), np.asarray(fold), list(kinds)
    oof, rows = np.full(len(X), np.nan), []
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        pipe = make_pipeline(kinds, model, seed, **prep_kwargs).fit(X.loc[tr, cols], y[tr])
        p = pipe.predict_proba(X.loc[va, cols])[:, 1]
        oof[va] = p
        rows.append({"fold": k, "roc_auc": roc_auc_score(y[va], p), "pr_auc": average_precision_score(y[va], p),
                     "lift_top10": lift_at(y[va], p)})
    return pd.DataFrame(rows).set_index("fold"), oof


def summarize(scores: dict[str, pd.DataFrame], reference: str | None = None, metrics=("roc_auc", "pr_auc", "lift_top10")) -> pd.DataFrame:
    """Mean +/- sd over folds per named run, plus paired fold-by-fold difference to the reference run."""
    ref = reference or next(iter(scores))
    rows = []
    for name, s in scores.items():
        row = {"run": name}
        for m in metrics:
            row[m] = f"{s[m].mean():.4f} +/- {s[m].std():.4f}"
            d = s[m] - scores[ref][m]
            row[f"d_{m}"] = "-" if name == ref else f"{d.mean():+.4f}"
            row[f"{m}_folds_better"] = "-" if name == ref else f"{int((d > 0).sum())}/{len(d)}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("run")


# --------------------------------------------------------------------------------------------------------------------
# Permutation importance (on the transformed validation matrix; a raw feature owns all its output columns)
# --------------------------------------------------------------------------------------------------------------------
def output_columns(prep, kinds: dict[str, str]) -> dict[str, list[int]]:
    """raw feature -> indices of its columns in the fitted preprocessor's output."""
    names = list(prep.get_feature_names_out())
    owner: dict[str, list[int]] = {c: [] for c in kinds}
    prefix = {"numeric": "num__", "ordinal": "ord__", "binary": "ord__", "categorical": "cat__"}
    for j, nm in enumerate(names):
        hits = [c for c, k in kinds.items() if nm == prefix[k] + c or (k == "categorical" and nm.startswith(f"cat__{c}_"))]
        assert hits, f"output column {nm} belongs to no input feature"
        owner[max(hits, key=len)].append(j)                  # several prefixes can match ('race' / 'race_x'): the longest name owns the column
    assert sum(len(v) for v in owner.values()) == len(names), "some output columns have no owner"
    return owner


def permutation_importance_cv(X: pd.DataFrame, y, fold, kinds: dict[str, str], model: str, scoring: str = "roc_auc",
                              n_repeats: int = 3, units: dict[str, list[str]] | None = None, seed: int = SEED) -> pd.DataFrame:
    """Drop in validation score when a feature (or a whole family of features, via `units`) is shuffled, per fold."""
    y, fold, cols = np.asarray(y), np.asarray(fold), list(kinds)
    score = SCORERS[scoring]
    units = units or {c: [c] for c in cols}
    rng, rows = np.random.default_rng(seed), []
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        pipe = make_pipeline(kinds, model, seed).fit(X.loc[tr, cols], y[tr])
        owner = output_columns(pipe.named_steps["prep"], kinds)
        Z, yv = pipe.named_steps["prep"].transform(X.loc[va, cols]), y[va]
        clf, base = pipe.named_steps["model"], score(yv, pipe.named_steps["model"].predict_proba(Z)[:, 1])
        for unit, members in units.items():
            idx = [j for m in members for j in owner[m]]
            drops = []
            for _ in range(n_repeats):
                Zp = Z.copy()
                Zp[:, idx] = Z[rng.permutation(len(Z))][:, idx]
                drops.append(base - score(yv, clf.predict_proba(Zp)[:, 1]))
            rows.append({"fold": k, "unit": unit, "drop": float(np.mean(drops))})
    return pd.DataFrame(rows)


def stability_table(imp: pd.DataFrame, top_k: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean/sd importance per unit across folds, and fold-to-fold rank agreement (Spearman) and top-k overlap (Jaccard)."""
    wide = imp.pivot(index="unit", columns="fold", values="drop")
    summary = pd.DataFrame({"mean_drop": wide.mean(axis=1), "sd_drop": wide.std(axis=1),
                            "times_in_top_k": (wide.rank(ascending=False) <= top_k).sum(axis=1)}).sort_values("mean_drop", ascending=False)
    folds = list(wide.columns)
    rho, jac = [], []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            rho.append(wide[folds[i]].corr(wide[folds[j]], method="spearman"))
            a, b = set(wide[folds[i]].nlargest(top_k).index), set(wide[folds[j]].nlargest(top_k).index)
            jac.append(len(a & b) / len(a | b))
    agreement = pd.DataFrame({"pairs_of_folds": [len(rho)], "spearman_mean": [np.mean(rho)], "spearman_min": [np.min(rho)],
                              f"top{top_k}_jaccard_mean": [np.mean(jac)], f"top{top_k}_jaccard_min": [np.min(jac)]})
    return summary, agreement


# --------------------------------------------------------------------------------------------------------------------
# Subgroup performance with patient-level bootstrap
# --------------------------------------------------------------------------------------------------------------------
def subgroup_performance(y, p, labels: pd.Series, patients, n_boot: int = 200, min_n: int = 300, seed: int = SEED) -> pd.DataFrame:
    """ROC-AUC and PR-AUC per subgroup with 95% intervals from a patient-level (cluster) bootstrap implemented with sample weights."""
    y, p, labels, patients = np.asarray(y), np.asarray(p), pd.Series(np.asarray(labels)), np.asarray(patients)
    rng, rows = np.random.default_rng(seed), []
    for level in labels.unique():
        idx = np.flatnonzero((labels == level).to_numpy())
        if len(idx) < min_n or y[idx].sum() < 20:
            continue
        yy, pp = y[idx], p[idx]
        pid, inv = np.unique(patients[idx], return_inverse=True)
        aucs, aps = [], []
        for _ in range(n_boot):
            w = rng.multinomial(len(pid), np.full(len(pid), 1 / len(pid)))[inv]
            aucs.append(roc_auc_score(yy, pp, sample_weight=w))
            aps.append(average_precision_score(yy, pp, sample_weight=w))
        rows.append({"group": level, "n": len(idx), "positives": int(yy.sum()), "roc_auc": roc_auc_score(yy, pp),
                     "auc_lo": np.percentile(aucs, 2.5), "auc_hi": np.percentile(aucs, 97.5),
                     "pr_auc": average_precision_score(yy, pp), "ap_lo": np.percentile(aps, 2.5), "ap_hi": np.percentile(aps, 97.5)})
    return pd.DataFrame(rows).set_index("group")
