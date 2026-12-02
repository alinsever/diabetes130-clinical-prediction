"""Modelling helpers for Phases 9-14: cross-validation of any estimator, the metric set, the selection rule fixed in
advance, calibration, operating thresholds, patient-level bootstrap and the lock that precedes the test evaluation.

Rules this module keeps (they continue those of `src/features.py`):

1. Everything fitted (caps, imputers, scalers, rare-level pooling, the model, the calibrator) is fitted on the training
   part of a fold only; `cv_fit` builds the preprocessor of `features.make_preprocessor` inside every fold.
2. The patient-level folds of `data/processed/splits.csv` are the primary folds, so results stay comparable with the
   feature-engineering stage. `extra_folds` adds partitions of the SAME training patients for confirmation only.
3. The test split stays sealed until `load_locked_spec()` succeeds: the model, feature set, calibrator and threshold are
   written to `models/locked_spec.json` together with a SHA-256 hash before the split is opened.

`src/features.py` and `src/fe_eval.py` are imported, never changed. Run `python src/modeling.py` for the self-test.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from eda_helpers import BLUE, GREY, RED, ROOT, wilson_ci
from features import SEED, group_stratified_folds, make_preprocessor

MODEL_DIR = ROOT / "models"
LOCK_FILE = MODEL_DIR / "locked_spec.json"
TOP_FRAC = 0.10                                   # default operating point: the 10% highest scores are flagged
EXTRA_SEEDS = (44, 45)                            # 42 and 43 made the saved test split and the saved folds
METRICS = ["ap", "roc_auc", "brier", "log_loss", "lift_top10", "recall_top10"]
LOWER_IS_BETTER = {"brier", "log_loss"}
METRIC_LABELS = {"ap": "Average precision", "roc_auc": "ROC-AUC", "brier": "Brier score", "log_loss": "Log loss",
                 "lift_top10": "Lift, top 10%", "recall_top10": "Recall, top 10%"}


# --------------------------------------------------------------------------------------------------------------------
# 1. Metrics
# --------------------------------------------------------------------------------------------------------------------
def _weights(n: int, w=None) -> np.ndarray:
    return np.ones(n) if w is None else np.asarray(w, dtype=float)


def n_places(n: float, frac: float) -> int:
    """Number of encounters in 'the top `frac`' of n: a whole number, rounded down (at least 1), as in `fe_eval.lift_at`."""
    return max(int(np.floor(frac * n + 1e-9)), 1)


def top_fraction(y, p, frac: float = TOP_FRAC, w=None) -> dict[str, float]:
    """Recall, precision and lift among the `frac` highest scores (a whole number of encounters, see `n_places`).
    Rows with a tied score at the cut share the remaining places equally, so a constant score gives a lift of
    exactly 1 (no dependence on the row order). Without ties at the cut the lift equals `fe_eval.lift_at`."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = _weights(len(y), w)
    order = np.argsort(-p, kind="stable")
    ps, ws, ys = p[order], w[order], (y * w)[order]
    group = np.cumsum(np.r_[True, ps[1:] != ps[:-1]]) - 1          # one group per distinct score
    gw, gy = np.bincount(group, ws), np.bincount(group, ys)
    places = float(n_places(w.sum(), frac))
    before = np.cumsum(gw) - gw                                    # places used before each group
    share = np.clip((places - before) / np.where(gw > 0, gw, 1.0), 0.0, 1.0)
    tp, pos = float((gy * share).sum()), float(ys.sum())
    precision = tp / places
    return {"recall": tp / pos, "precision": precision, "lift": precision / (pos / w.sum())}


def brier(y, p, w=None) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.average((p - y) ** 2, weights=_weights(len(y), w)))


def logloss(y, p, w=None, eps: float = 1e-12) -> float:
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=_weights(len(y), w)))


def score_all(y, p, w=None) -> dict[str, float]:
    """The metric set of the modelling stage. AP is the primary metric; Brier score and log loss react to calibration,
    which AP and ROC-AUC (functions of the ranking only) cannot see."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    top = top_fraction(y, p, TOP_FRAC, w)
    return {"ap": float(average_precision_score(y, p, sample_weight=w)), "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
            "brier": brier(y, p, w), "log_loss": logloss(y, p, w), "lift_top10": top["lift"], "recall_top10": top["recall"]}


# --------------------------------------------------------------------------------------------------------------------
# 2. Grouped cross-validation of any estimator
# --------------------------------------------------------------------------------------------------------------------
def cv_fit_many(X: pd.DataFrame, y, fold, kinds: dict[str, str], estimators: dict, scale: bool = False,
                progress: bool = False, inspect=None, **prep_kwargs) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    """Grouped K-fold evaluation of several estimators that share one preprocessing.

    For every fold the preprocessor is fitted ONCE on the training part and each estimator is then fitted on the same
    transformed matrix. This equals fitting one pipeline per estimator (the preprocessor does not depend on the
    model) and saves the repeated preprocessing during tuning. `inspect(model)` may return a dict of further per-fold
    columns read from the fitted model (for example its number of iterations). Returns ({name: per-fold metrics},
    {name: out-of-fold predictions})."""
    y, fold, cols = np.asarray(y), np.asarray(fold), list(kinds)
    assert len(X) == len(y) == len(fold), "X, y and fold must be aligned"
    rows = {name: [] for name in estimators}
    oof = {name: np.full(len(X), np.nan) for name in estimators}
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        prep = make_preprocessor(kinds, scale=scale, **prep_kwargs).fit(X.loc[tr, cols])
        Ztr, Zva = prep.transform(X.loc[tr, cols]), prep.transform(X.loc[va, cols])
        for name, est in estimators.items():
            model = clone(est).fit(Ztr, y[tr])
            p = model.predict_proba(Zva)[:, 1]
            oof[name][va] = p
            rows[name].append({"fold": k, **score_all(y[va], p), **(inspect(model) if inspect else {})})
            if progress:
                print(f"  fold {k}  {name:40s} AP {rows[name][-1]['ap']:.4f}", flush=True)
    for name in estimators:
        assert not np.isnan(oof[name]).any(), f"rows without an out-of-fold prediction: {name}"
    return {name: pd.DataFrame(r).set_index("fold") for name, r in rows.items()}, oof


def cv_fit(X: pd.DataFrame, y, fold, kinds: dict[str, str], estimator, scale: bool = False, **prep_kwargs):
    """Grouped K-fold evaluation of one estimator. Returns (per-fold metrics, out-of-fold predictions)."""
    scores, oof = cv_fit_many(X, y, fold, kinds, {"m": estimator}, scale=scale, **prep_kwargs)
    return scores["m"], oof["m"]


def cv_lgbm_staged(X: pd.DataFrame, y, fold, kinds: dict[str, str], configs: dict[str, dict], checkpoints, base_params: dict,
                   progress: bool = False, keep_oof: bool = False) -> tuple[pd.DataFrame, dict[tuple[str, int], np.ndarray]]:
    """Grouped K-fold evaluation of LightGBM configurations, each read at several numbers of trees.

    One model with max(checkpoints) trees is fitted per configuration and fold. Boosting is sequential and seeded, so
    its prediction truncated at k trees equals that of a model trained with k trees (asserted in the self-test of the
    Phase 11 notebook); every checkpoint is therefore a candidate of its own at no extra training cost. This is NOT
    early stopping: no number of trees is chosen inside a fold, all checkpoints are scored on all folds like the
    points of a grid. Returns (long table: config, trees, fold, metrics; {(config, trees): out-of-fold predictions},
    empty unless `keep_oof` - with many candidates the predictions are large, and the chosen one is fitted again)."""
    from lightgbm import LGBMClassifier

    y, fold, cols, checkpoints = np.asarray(y), np.asarray(fold), list(kinds), sorted(checkpoints)
    rows, oof = [], ({(c, k): np.full(len(X), np.nan) for c in configs for k in checkpoints} if keep_oof else {})
    for f in sorted(set(fold)):
        tr, va = fold != f, fold == f
        prep = make_preprocessor(kinds, scale=False).fit(X.loc[tr, cols])
        Ztr, Zva = prep.transform(X.loc[tr, cols]), prep.transform(X.loc[va, cols])
        for name, params in configs.items():
            model = LGBMClassifier(**{**base_params, **params, "n_estimators": checkpoints[-1]}).fit(Ztr, y[tr])
            for k in checkpoints:
                p = model.predict_proba(Zva, num_iteration=k)[:, 1]
                if keep_oof:
                    oof[(name, k)][va] = p
                rows.append({"config": name, "trees": k, "fold": f, **score_all(y[va], p)})
            if progress:
                print(f"  fold {f}  {name}  best AP {max(r['ap'] for r in rows[-len(checkpoints):]):.4f}", flush=True)
    assert not any(np.isnan(v).any() for v in oof.values()), "rows without an out-of-fold prediction"
    return pd.DataFrame(rows), oof


def extra_folds(groups, y, seeds=EXTRA_SEEDS, n_folds: int = 5) -> dict[int, np.ndarray]:
    """Further patient-disjoint, outcome-stratified partitions of the same rows (step 2b). They are used only to
    confirm a decision taken on the saved folds, never to tune."""
    return {s: group_stratified_folds(groups, y, n_folds, s) for s in seeds}


def summary_table(scores: dict[str, pd.DataFrame], metrics=("ap", "roc_auc", "brier", "lift_top10")) -> pd.DataFrame:
    """Mean and standard deviation over the folds, one row per run."""
    rows = []
    for name, s in scores.items():
        row = {"run": name}
        for m in metrics:
            row[m], row[f"{m}_sd"] = s[m].mean(), s[m].std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("run")


# --------------------------------------------------------------------------------------------------------------------
# 3. The selection rule fixed in step 5b
# --------------------------------------------------------------------------------------------------------------------
def paired_gain(simple: pd.DataFrame, challenger: pd.DataFrame, metric: str = "ap") -> dict[str, float]:
    """Fold-by-fold gain of `challenger` over `simple` (positive = challenger better, for every metric)."""
    d = (challenger[metric] - simple[metric]).to_numpy(dtype=float)
    d = -d if metric in LOWER_IS_BETTER else d
    return {"gain": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "folds_better": int((d > 0).sum()), "folds": int(len(d))}


def rule_5b(simple: pd.DataFrame, challenger: pd.DataFrame, extra: list[tuple[pd.DataFrame, pd.DataFrame]] | None = None,
            metric: str = "ap") -> dict:
    """Selection rule of step 5b, written before any tuning result existed.

    The more complex `challenger` replaces `simple` only if, on the five saved folds, its paired gain in average
    precision (a) is positive in at least 4 of 5 folds and (b) exceeds one standard error of the paired difference;
    and, when `extra` = [(simple scores, challenger scores) per extra partition] is given, (c) its mean paired gain is
    positive on every extra partition. `extra=None` leaves (c) undecided (`holds_extra` is None)."""
    g = paired_gain(simple, challenger, metric)
    passes_saved = bool(g["folds_better"] >= 4 and g["gain"] > g["se"])
    extra_gains = [paired_gain(s, c, metric)["gain"] for s, c in (extra or [])]
    holds_extra = None if extra is None else bool(all(v > 0 for v in extra_gains))
    return {**g, "passes_saved_folds": passes_saved, "extra_gains": extra_gains, "holds_extra": holds_extra,
            "replace": bool(passes_saved and (holds_extra is None or holds_extra)), "confirmed": holds_extra is not None}


def challenge_chain(order: list[str], saved: dict[str, pd.DataFrame], extra: dict[str, list[pd.DataFrame]] | None = None,
                    metric: str = "ap") -> tuple[pd.DataFrame, str]:
    """Apply the rule along the order of simplicity (the 'procedure' of step 5b): the first candidate holds the place;
    each following candidate is compared with the current holder and takes the place only if `rule_5b` says so.
    `saved[name]` = fold scores on the saved folds; `extra[name]` = list of fold scores, one per extra partition.
    Returns (one row per challenge, name of the final holder)."""
    holder, rows = order[0], []
    for cand in order[1:]:
        pairs = None if extra is None else list(zip(extra[holder], extra[cand]))
        r = rule_5b(saved[holder], saved[cand], pairs, metric)
        rows.append({"holder": holder, "challenger": cand, "gain": r["gain"], "se": r["se"], "folds_better": r["folds_better"],
                     "a": r["folds_better"] >= 4, "b": r["gain"] > r["se"], "extra_gains": r["extra_gains"], "c": r["holds_extra"], "replaces": r["replace"]})
        if r["replace"]:
            holder = cand
    return pd.DataFrame(rows), holder


# --------------------------------------------------------------------------------------------------------------------
# 4. Calibration
# --------------------------------------------------------------------------------------------------------------------
def _logit(p, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_logit_line(p, y, w=None, slope_free: bool = True, n_iter: int = 100, tol: float = 1e-10) -> tuple[float, float]:
    """Unpenalised logistic regression of the outcome on logit(p) by Newton's method: P(y = 1) = sigmoid(a + b * logit(p)).
    `slope_free=False` fixes b = 1 and returns the calibration-in-the-large intercept. Returns (a, b)."""
    x, y = _logit(p), np.asarray(y, dtype=float)
    w = _weights(len(y), w)
    a, b = 0.0, 1.0
    for _ in range(n_iter):
        mu = _sigmoid(a + b * x)
        v = w * mu * (1 - mu)
        ga = float((w * (y - mu)).sum())
        if not slope_free:
            step_a, step_b = ga / float(v.sum()), 0.0
        else:
            gb = float((w * (y - mu) * x).sum())
            haa, hab, hbb = float(v.sum()), float((v * x).sum()), float((v * x * x).sum())
            det = haa * hbb - hab * hab
            step_a, step_b = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + step_a, b + step_b
        if abs(step_a) + abs(step_b) < tol:
            break
    return float(a), float(b)


def calibration_stats(y, p, w=None) -> dict[str, float]:
    """Mean prediction against the observed rate, calibration intercept (slope fixed at 1) and slope, Brier score.
    A calibrated model has observed/expected = 1, intercept = 0 and slope = 1; a slope below 1 means that the
    predictions are too extreme."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = _weights(len(y), w)
    obs, exp = float(np.average(y, weights=w)), float(np.average(p, weights=w))
    return {"mean_predicted": exp, "observed_rate": obs, "observed_over_expected": obs / exp,
            "intercept": fit_logit_line(p, y, w, slope_free=False)[0], "slope": fit_logit_line(p, y, w)[1], "brier": brier(y, p, w)}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Observed rate against mean prediction in `bins` groups of equal size (by predicted probability), with a 95%
    Wilson interval for the observed rate."""
    t = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    t["bin"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False)
    g = t.groupby("bin").agg(n=("y", "size"), positives=("y", "sum"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
    g["lo"], g["hi"] = wilson_ci(g["positives"], g["n"])
    return g.reset_index()


def reliability_plot(tables: dict[str, pd.DataFrame], ax, colors=None, limit: float | None = None) -> None:
    """Observed rate (with 95% interval) against mean predicted probability; the diagonal is perfect calibration."""
    colors = colors or [BLUE, RED, "#E08A1E", "#2A9D8F", GREY]
    top = limit or max(max(t["mean_predicted"].max(), t["hi"].max()) for t in tables.values()) * 1.05
    ax.plot([0, top], [0, top], color="#333", lw=1, ls="--", label="perfect calibration")
    for (label, t), c in zip(tables.items(), colors):
        ax.errorbar(t["mean_predicted"], t["observed_rate"], yerr=[t["observed_rate"] - t["lo"], t["hi"] - t["observed_rate"]],
                    fmt="o-", color=c, ms=4, lw=1.2, capsize=2, label=label)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed readmission rate")
    ax.legend(frameon=False, loc="upper left")


def apply_logit_line(p, a: float, b: float) -> np.ndarray:
    """Logistic recalibration: sigmoid(a + b * logit(p)). Monotone for b > 0, so the ranking (and AP) is unchanged."""
    return _sigmoid(a + b * _logit(p))


# --------------------------------------------------------------------------------------------------------------------
# 5. Operating threshold
# --------------------------------------------------------------------------------------------------------------------
def confusion_at(y, p, threshold: float, w=None) -> dict[str, float]:
    """Confusion matrix and the rates derived from it when every encounter with p >= threshold is flagged."""
    y, flag = np.asarray(y, dtype=float), np.asarray(p, dtype=float) >= threshold
    w = _weights(len(y), w)
    tp, fp = float((w * flag * y).sum()), float((w * flag * (1 - y)).sum())
    fn, tn = float((w * ~flag * y).sum()), float((w * ~flag * (1 - y)).sum())
    div = lambda a, b: a / b if b > 0 else float("nan")
    precision = div(tp, tp + fp)
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged": tp + fp, "flag_rate": div(tp + fp, w.sum()),
            "recall": div(tp, tp + fn), "precision": precision, "specificity": div(tn, tn + fp), "npv": div(tn, tn + fn),
            "number_needed_to_evaluate": div(1.0, precision)}


def threshold_for(p, frac: float) -> float:
    """Smallest score among the `frac` highest scores (`n_places` encounters): flagging p >= threshold flags exactly
    that number, or more when scores are tied at the threshold."""
    p = np.sort(np.asarray(p, dtype=float))[::-1]
    return float(p[n_places(len(p), frac) - 1])


def threshold_table(y, p, fracs=(0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """Recall, precision and number flagged when the top 5 / 10 / ... % of the scores are flagged."""
    rows = [{"target_flag_rate": f, **confusion_at(y, p, threshold_for(p, f))} for f in fracs]
    t = pd.DataFrame(rows)
    t["lift"] = t["precision"] / float(np.mean(y))
    return t


# --------------------------------------------------------------------------------------------------------------------
# 6. Patient-level (cluster) bootstrap
# --------------------------------------------------------------------------------------------------------------------
def patient_weights(patients, n_boot: int = 1000, seed: int = SEED):
    """Yield `n_boot` vectors of row weights; each resamples PATIENTS with replacement (a patient drawn twice gives a
    weight of 2 to all of their encounters), so repeated encounters stay together."""
    pid, inv = np.unique(np.asarray(patients), return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.multinomial(len(pid), np.full(len(pid), 1.0 / len(pid)))[inv].astype(float)


def bootstrap_ci(stat, patients, n_boot: int = 1000, seed: int = SEED, level: float = 0.95) -> pd.DataFrame:
    """Percentile interval for every number returned by `stat(w)` (a dict; `stat(None)` is the point estimate)."""
    point = stat(None)
    draws = pd.DataFrame([stat(w) for w in patient_weights(patients, n_boot, seed)])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return pd.DataFrame({"estimate": pd.Series(point), "lo": draws.apply(lambda c: np.nanpercentile(c, lo)),
                         "hi": draws.apply(lambda c: np.nanpercentile(c, hi)), "boot_sd": draws.std()})


# --------------------------------------------------------------------------------------------------------------------
# 7. The lock that precedes the test evaluation
# --------------------------------------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_spec(spec: dict) -> str:
    """Write the locked specification and its SHA-256. Refuses to overwrite: a lock is written once."""
    if LOCK_FILE.exists():
        raise FileExistsError(f"{LOCK_FILE} exists. A lock is written once; delete it deliberately to lock again.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.write_text(json.dumps(spec, indent=1, sort_keys=True), encoding="utf-8")
    digest = file_sha256(LOCK_FILE)
    (MODEL_DIR / "locked_spec.sha256").write_text(digest, encoding="utf-8")
    return digest


def load_locked_spec() -> dict:
    """Return the locked specification; raise if it is missing or was changed after it was written."""
    sha = MODEL_DIR / "locked_spec.sha256"
    if not (LOCK_FILE.exists() and sha.exists()):
        raise FileNotFoundError("No lock: the model, calibrator and threshold must be locked (Phase 12) before the test split is opened.")
    if file_sha256(LOCK_FILE) != sha.read_text(encoding="utf-8").strip():
        raise ValueError("The locked specification was changed after it was locked.")
    return json.loads(LOCK_FILE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------------
# 8. Locked candidates: build, fit on a development part, evaluate on a held-out part
#    The same functions serve the rehearsal on a validation fold (step 18b) and the one evaluation on the test split
#    (Phase 13), so that the code that opens the test split has already run end to end.
# --------------------------------------------------------------------------------------------------------------------
def candidate_spec(name: str, family: str, feature_set: str, kinds: dict[str, str], params: dict, scale: bool) -> dict:
    """A candidate as it is stored in the lock: everything needed to rebuild its pipeline, as plain JSON types.
    The ORDER of the inputs is stored as a list (`features`): a JSON file written with sorted keys does not keep the
    order of a mapping, and the order of the columns matters (LightGBM samples columns by position)."""
    clean = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items() if v is not None}
    return {"name": name, "family": family, "feature_set": feature_set, "features": list(kinds), "kinds": dict(kinds), "params": clean, "scale": bool(scale)}


def spec_kinds(spec: dict) -> dict[str, str]:
    """The inputs of a candidate and their kinds, in the fixed order of `spec["features"]` (see `candidate_spec`)."""
    assert set(spec["features"]) == set(spec["kinds"]) and len(spec["features"]) == len(spec["kinds"]), "features and kinds of a candidate disagree"
    return {f: spec["kinds"][f] for f in spec["features"]}


def build_estimator(spec: dict):
    family = spec["family"]
    if family == "dummy":
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="prior")
    if family == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**spec["params"])
    if family == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**spec["params"])
    raise ValueError(f"unknown model family: {family}")


def subset_rows(data, mask):
    """The rows of a ModelData selected by a boolean mask, re-indexed (used to carve folds out of the training split
    for the rehearsal). The mask must keep patients together; `holdout_predictions` checks that."""
    from features import ModelData
    mask = np.asarray(mask, dtype=bool)
    take = lambda df: df.loc[mask].reset_index(drop=True)
    return ModelData(take(data.cohort), take(data.X), take(data.X_base), take(data.splits), data.unsealed)


def candidate_matrix(data, spec: dict) -> pd.DataFrame:
    """The input columns of a candidate: the raw baseline frame for set A, the engineered frame otherwise."""
    frame = data.X_base if spec["feature_set"] == "A" else data.X
    return frame[spec["features"]]


def fit_candidate(spec: dict, dev):
    """Preprocessing + model of a candidate, fitted on the development part `dev` (a ModelData) only."""
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([("prep", make_preprocessor(spec_kinds(spec), scale=spec["scale"])), ("model", build_estimator(spec))])
    return pipe.fit(candidate_matrix(dev, spec), np.asarray(dev.y))


def apply_calibration(p, calibration: dict) -> np.ndarray:
    """Apply the locked calibration to raw probabilities: 'none', 'logistic' (a, b on the logit scale) or 'isotonic'
    (a monotone step function stored as its knots x, y)."""
    p = np.asarray(p, dtype=float)
    method = calibration["method"]
    if method == "none":
        return p
    if method == "logistic":
        return apply_logit_line(p, calibration["a"], calibration["b"])
    if method == "isotonic":
        return np.interp(p, calibration["x"], calibration["y"])
    raise ValueError(f"unknown calibration method: {method}")


def holdout_predictions(lock: dict, dev, hold) -> pd.DataFrame:
    """Fit every locked candidate on `dev` and predict `hold`. One column per candidate (raw probabilities) and
    'final' = the selected candidate after the locked calibration. Nothing is fitted on `hold`."""
    assert not set(dev.groups) & set(hold.groups), "a patient is in both the development part and the held-out part"
    out = pd.DataFrame({"encounter_id": hold.cohort["encounter_id"].to_numpy(), "patient_nbr": hold.groups, "y": np.asarray(hold.y)})
    for name, spec in lock["candidates"].items():
        out[name] = fit_candidate(spec, dev).predict_proba(candidate_matrix(hold, spec))[:, 1]
    out["final"] = apply_calibration(out[lock["final"]].to_numpy(), lock["calibration"])
    return out


def holdout_report(pred: pd.DataFrame, lock: dict, n_boot: int = 1000, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Every number of the held-out evaluation, with percentile intervals from a bootstrap over patients.

    'headline'   : the metric set for the final model and for every comparator;
    'threshold'  : confusion matrix and rates of the final model at the locked threshold;
    'calibration': mean prediction, observed rate, intercept and slope of the final model;
    'paired'     : final model minus each comparator (average precision, ROC-AUC, recall in the top 10%), same resamples;
    'curve'      : observed rate against mean prediction in ten groups (no interval from the bootstrap; Wilson interval)."""
    y, patients = pred["y"].to_numpy(), pred["patient_nbr"].to_numpy()
    names = list(lock["candidates"])
    comparators = [n for n in names if n != lock["final"]]
    thr = lock["threshold"]["value"]
    P = {n: pred[n].to_numpy() for n in names + ["final"]}

    def stat(w):
        out = {}
        scores = {n: score_all(y, P[n], w) for n in names}
        scores["final"] = score_all(y, P["final"], w)
        for n, s in scores.items():
            out.update({f"headline|{n}|{m}": v for m, v in s.items()})
        out.update({f"threshold|final|{k}": v for k, v in confusion_at(y, P["final"], thr, w).items() if k != "threshold"})
        out.update({f"calibration|final|{k}": v for k, v in calibration_stats(y, P["final"], w).items()})
        for n in comparators:
            for m in ("ap", "roc_auc", "recall_top10"):
                out[f"paired|{lock['final']} minus {n}|{m}"] = scores[lock["final"]][m] - scores[n][m]
        return out

    ci = bootstrap_ci(stat, patients, n_boot=n_boot, seed=seed)
    parts = ci.index.to_series().str.split("|", expand=True)
    ci = ci.assign(block=parts[0].to_numpy(), item=parts[1].to_numpy(), metric=parts[2].to_numpy())
    report = {b: ci[ci["block"] == b].drop(columns="block").reset_index(drop=True)[["item", "metric", "estimate", "lo", "hi", "boot_sd"]] for b in ("headline", "threshold", "calibration", "paired")}
    report["curve"] = calibration_table(y, P["final"])
    return report


# --------------------------------------------------------------------------------------------------------------------
# 9. Self-test (python src/modeling.py)
# --------------------------------------------------------------------------------------------------------------------
def selftest() -> None:
    from fe_eval import lift_at

    rng = np.random.default_rng(0)
    n = 20003                                                             # not a multiple of 10: the top 10% is 2,000 encounters, not 2,000.3
    x = rng.normal(size=n)
    p_true = _sigmoid(-2.2 + 0.9 * x)
    y = (rng.uniform(size=n) < p_true).astype(int)

    # metrics: a constant score has no skill by definition
    k = n_places(n, TOP_FRAC)
    assert k == 2000 and n_places(15895, 0.10) == 1589 and n_places(20000, 0.10) == 2000 and n_places(5, 0.10) == 1
    const = score_all(y, np.full(n, y.mean()))
    assert abs(const["lift_top10"] - 1) < 1e-12 and abs(const["recall_top10"] - k / n) < 1e-12, const
    assert abs(const["ap"] - y.mean()) < 1e-12 and abs(const["roc_auc"] - 0.5) < 1e-12
    good = score_all(y, p_true)
    assert good["ap"] > const["ap"] and good["brier"] < const["brier"] and good["log_loss"] < const["log_loss"]
    # top_fraction without ties equals the plain definition and the function of the feature-engineering stage
    plain = y[np.argsort(-p_true, kind="stable")[:k]].mean() / y.mean()
    assert abs(top_fraction(y, p_true)["lift"] - plain) < 1e-9 and abs(top_fraction(y, p_true)["lift"] - lift_at(y, p_true)) < 1e-9
    # integer weights equal repeated rows
    w = rng.integers(0, 3, size=n).astype(float)
    rep = np.repeat(np.arange(n), w.astype(int))
    a, b = score_all(y, p_true, w), score_all(y[rep], p_true[rep])
    assert all(abs(a[m] - b[m]) < 1e-9 for m in METRICS), (a, b)

    # calibration: the true probabilities are calibrated; distorted ones are detected and repaired
    c = calibration_stats(y, p_true)
    assert abs(c["slope"] - 1) < 0.08 and abs(c["intercept"]) < 0.08 and abs(c["observed_over_expected"] - 1) < 0.05, c
    distorted = _sigmoid(2.5 + 1.8 * _logit(p_true))                       # too high on average and too extreme
    d = calibration_stats(y, distorted)
    assert abs(d["slope"] - 1 / 1.8) < 0.05 and d["intercept"] < -0.3 and d["observed_over_expected"] < 0.9, d
    line = fit_logit_line(distorted, y)
    fixed = calibration_stats(y, apply_logit_line(distorted, *line))
    assert abs(fixed["slope"] - 1) < 1e-6 and abs(fixed["intercept"]) < 1e-6, fixed
    assert abs(average_precision_score(y, distorted) - average_precision_score(y, apply_logit_line(distorted, *line))) < 1e-12
    tab = calibration_table(y, p_true)
    assert len(tab) == 10 and tab["n"].sum() == n and tab["mean_predicted"].is_monotonic_increasing

    # thresholds: counts add up; the flag rate is the requested one (no ties here)
    t = threshold_table(y, p_true)
    assert np.allclose(t["tp"] + t["fp"] + t["fn"] + t["tn"], n) and np.allclose(t["flag_rate"], t["target_flag_rate"], atol=1e-4)
    assert t["recall"].is_monotonic_increasing and t["precision"].is_monotonic_decreasing
    one = confusion_at(y, p_true, t.loc[1, "threshold"])
    assert abs(one["recall"] - top_fraction(y, p_true)["recall"]) < 1e-9

    # patient bootstrap: weights are whole patients and add up to the number of patients drawn
    patients = rng.integers(0, 6000, size=n)
    ws = list(patient_weights(patients, n_boot=20, seed=1))
    for wv in ws:
        per = pd.Series(wv).groupby(patients).nunique()
        assert (per == 1).all() and abs(pd.Series(wv).groupby(patients).first().sum() - len(np.unique(patients))) < 1e-9
    ci = bootstrap_ci(lambda wv: score_all(y, p_true, wv), patients, n_boot=100, seed=1)
    assert ((ci["lo"] <= ci["estimate"]) & (ci["estimate"] <= ci["hi"])).all(), ci

    # selection rule
    mk = lambda v: pd.DataFrame({"ap": v}, index=pd.RangeIndex(5, name="fold"))
    base = mk([0.20, 0.21, 0.22, 0.20, 0.21])
    assert rule_5b(base, mk([0.21, 0.22, 0.23, 0.21, 0.22]))["replace"]                       # clear gain in 5/5 folds
    assert not rule_5b(base, mk([0.23, 0.20, 0.21, 0.19, 0.22]))["replace"]                   # better in 2/5 folds only
    assert not rule_5b(base, mk([0.2001, 0.2101, 0.2201, 0.2001, 0.2050]))["replace"]         # 4/5 folds but below 1 SE
    win = mk([0.21, 0.22, 0.23, 0.21, 0.22])
    assert not rule_5b(base, win, extra=[(base, win), (win, base)])["replace"]                # not confirmed on an extra partition
    assert rule_5b(mk([0.10] * 5).rename(columns={"ap": "brier"}), mk([0.09, 0.09, 0.09, 0.09, 0.091]).rename(columns={"ap": "brier"}),
                   metric="brier")["folds_better"] == 5                                      # lower Brier counts as a gain

    # the chain: a clear winner takes the place, a noisy one does not, and later candidates meet the current holder
    weak, noisy, strong = mk([0.10, 0.11, 0.10, 0.11, 0.10]), mk([0.23, 0.20, 0.21, 0.19, 0.22]), mk([0.23, 0.24, 0.25, 0.23, 0.24])
    saved = {"weak": weak, "base": base, "noisy": noisy, "strong": strong}
    chain, holder = challenge_chain(["weak", "base", "noisy", "strong"], saved)
    assert holder == "strong" and list(chain["holder"]) == ["weak", "base", "base"] and list(chain["replaces"]) == [True, False, True], chain
    chain, holder = challenge_chain(["weak", "base", "strong"], saved, extra={"weak": [weak, weak], "base": [base, base], "strong": [strong, weak]})
    assert holder == "base" and list(chain["c"]) == [True, False], chain             # 'strong' fails the confirmation on the second extra partition

    # extra partitions: patient-disjoint and different from each other
    folds = extra_folds(patients, y)
    for s, f in folds.items():
        assert pd.Series(f).groupby(patients).nunique().max() == 1, f"partition {s} splits a patient"
    assert (folds[EXTRA_SEEDS[0]] != folds[EXTRA_SEEDS[1]]).mean() > 0.5

    # locked candidates on a synthetic development / held-out pair: nothing is fitted on the held-out part
    from types import SimpleNamespace

    m = 6000
    frame = pd.DataFrame({"x": rng.normal(size=m), "flag": rng.integers(0, 2, size=m), "grp": rng.choice(["a", "b", "c"], size=m).astype(object)})
    yy = pd.Series((rng.uniform(size=m) < _sigmoid(-2 + 0.8 * frame["x"] + 0.5 * frame["flag"])).astype(int))
    pat = np.arange(m) // 2                                              # two encounters per patient
    part = lambda mask: SimpleNamespace(X=frame[mask].reset_index(drop=True), X_base=frame[mask].reset_index(drop=True), y=yy[mask].reset_index(drop=True),
                                        groups=pat[mask], cohort=pd.DataFrame({"encounter_id": np.flatnonzero(mask)}))
    dev, hold = part(pat % 5 != 0), part(pat % 5 == 0)
    kinds = {"x": "numeric", "flag": "binary", "grp": "categorical"}
    lock = {"candidates": {"dummy": candidate_spec("dummy", "dummy", "E", kinds, {}, False),
                           "logreg": candidate_spec("logreg", "logreg", "E", kinds, {"C": np.float64(1.0), "max_iter": 500, "class_weight": None}, True)},
            "final": "logreg", "calibration": {"method": "logistic", "a": 0.1, "b": 1.2}, "threshold": {"value": 0.2}}
    assert lock["candidates"]["logreg"]["params"] == {"C": 1.0, "max_iter": 500} and isinstance(lock["candidates"]["logreg"]["params"]["C"], float)
    # a lock is written with sorted keys: the order of the inputs must survive the round trip through the file
    stored = json.loads(json.dumps(lock, sort_keys=True))
    assert list(stored["candidates"]["logreg"]["kinds"]) == ["flag", "grp", "x"] != list(kinds), "the test needs a mapping whose sorted order differs from its own"
    assert list(spec_kinds(stored["candidates"]["logreg"])) == list(kinds) and list(candidate_matrix(SimpleNamespace(X=frame, X_base=frame), stored["candidates"]["logreg"]).columns) == list(kinds)
    lock = stored
    pred = holdout_predictions(lock, dev, hold)
    assert len(pred) == len(hold.y) and np.allclose(pred["dummy"], dev.y.mean()), "the dummy score must be the positive rate of the development part"
    assert abs(average_precision_score(pred["y"], pred["logreg"]) - average_precision_score(pred["y"], pred["final"])) < 1e-12, "a logistic calibration must not change the ranking"
    assert np.allclose(apply_calibration(pred["logreg"], {"method": "none"}), pred["logreg"])
    iso = apply_calibration(np.array([0.0, 0.1, 0.5, 0.9]), {"method": "isotonic", "x": [0.0, 0.2, 1.0], "y": [0.05, 0.1, 0.6]})
    assert np.allclose(iso, [0.05, 0.075, 0.2875, 0.5375])
    rep = holdout_report(pred, lock, n_boot=40, seed=1)
    head = rep["headline"].set_index(["item", "metric"])["estimate"]
    paired = rep["paired"].set_index(["item", "metric"])["estimate"]
    assert abs(paired[("logreg minus dummy", "ap")] - (head[("logreg", "ap")] - head[("dummy", "ap")])) < 1e-12
    assert ((rep["headline"]["lo"] <= rep["headline"]["estimate"] + 1e-12) & (rep["headline"]["estimate"] <= rep["headline"]["hi"] + 1e-12)).all()
    thr_row = rep["threshold"].set_index("metric")["estimate"]
    assert abs(thr_row["tp"] + thr_row["fp"] + thr_row["fn"] + thr_row["tn"] - len(pred)) < 1e-9 and len(rep["curve"]) == 10
    try:
        holdout_predictions(lock, dev, dev)
        raise AssertionError("shared patients must be refused")
    except AssertionError as err:
        assert "both" in str(err)
    print(f"selftest OK | metrics, calibration, thresholds, patient bootstrap, rule 5b and chain, extra folds, locked candidates ({n:,} synthetic rows)")


if __name__ == "__main__":
    selftest()
