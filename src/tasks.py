"""Task profiles and the machinery shared by the three Diabetes-130 tasks.

A task is described by one YAML profile in `tasks/` (objective, population, target, prediction time, permitted inputs,
metric, hazards). This module turns a profile into data and keeps three rules:

1. **Permitted inputs.** `assert_permitted` refuses every column that the profile does not list. A hazard run that adds
   a forbidden column on purpose must name it (`hazard=`), so that a leak cannot enter a model unseen.
2. **One patient, one split.** `data/processed/splits_all.csv` assigns each of the 71,518 patients to the training or
   the test part and to a fold. The patients of task 1 keep the assignment of `splits.csv`.
3. **Sealed test part.** `TaskData.subset("test")` raises until the model of the task is locked
   (`models/<task>/locked_spec.json` with a matching SHA-256).

`src/features.py`, `src/fe_eval.py` and `src/eda_helpers.py` are imported, never changed (the lock of task 1 stores
their fingerprints). Run `python src/tasks.py` for the self-test; `python src/tasks.py --make-splits` writes
`splits_all.csv`.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin, clone

from eda_helpers import CANNOT_RETURN, FIG_DIR, MED_COLS, ROOT, TABLE_DIR, TIMING, load_raw
from features import BASELINE_KINDS, PROCESSED_DIR, SEED, build_baseline, group_stratified_folds, make_preprocessor
from modeling import LOCK_FILE, MODEL_DIR, bootstrap_ci, file_sha256, load_locked_spec, score_all

TASK_DIR = ROOT / "tasks"
TASKS = ("task1_readmission", "task2_los", "task3_medchange")
SPLITS_ALL = PROCESSED_DIR / "splits_all.csv"
NEW_PATIENT_SEED = 46                 # 42 to 45 made the split, the folds and the extra partitions of task 1
INDICATOR = "__missing"               # suffix of a missing-value indicator derived from a permitted column
REQUIRED = ["id", "title", "objective", "unit_of_analysis", "prediction_time", "type", "target", "population",
            "partition", "permitted_inputs", "forbidden_inputs", "metrics", "trivial_baseline", "hazards"]


# --------------------------------------------------------------------------------------------------------------------
# 1. Profiles and the guard on the inputs
# --------------------------------------------------------------------------------------------------------------------
def load_profile(task: str) -> dict:
    profile = yaml.safe_load((TASK_DIR / f"{task}.yaml").read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in profile]
    assert not missing, f"profile {task} has no field {missing}"
    assert profile["id"] == task and profile["type"] in ("binary", "regression"), "id or type of the profile is wrong"
    return profile


def expand(columns) -> list[str]:
    """A list of columns; the word 'drug_columns' stands for the 23 drug columns."""
    columns = [columns] if isinstance(columns, str) else list(columns)
    return sum(([*MED_COLS] if c == "drug_columns" else [c] for c in columns), [])


def forbidden_columns(profile: dict) -> dict[str, str]:
    """Each forbidden column of a profile with the reason, 'drug_columns' written out."""
    return {c: why for key, why in profile["forbidden_inputs"].items() for c in expand(key)}


class PermittedInputError(ValueError):
    """Raised when a column that the task profile does not permit reaches a model matrix."""


def assert_permitted(columns, profile: dict, hazard=()) -> None:
    """Every column must be a permitted input of the profile, or a missing-value indicator of one. `hazard` names the
    columns that a hazard run adds on purpose."""
    allowed, why = set(profile["permitted_inputs"]) | set(hazard), forbidden_columns(profile)
    bad = []
    for col in map(str, columns):
        base = col[: -len(INDICATOR)] if col.endswith(INDICATOR) else col
        if base not in allowed:
            bad.append(f"{col} ({why.get(base, 'not in the profile')})")
    if bad:
        raise PermittedInputError(f"{profile['id']}: columns that are not permitted inputs: {bad}")


# --------------------------------------------------------------------------------------------------------------------
# 2. Cohort, target, input frame
# --------------------------------------------------------------------------------------------------------------------
def task_cohort(profile: dict) -> pd.DataFrame:
    """The raw encounters ('?' -> NaN) without the exclusions of the profile, in the order of the raw file."""
    df = load_raw().replace("?", np.nan)
    for col, values in (profile["population"].get("exclude") or {}).items():
        df = df.loc[~df[col].isin(values)]
    return df.reset_index(drop=True)


def task_target(profile: dict, cohort: pd.DataFrame) -> pd.Series:
    target = profile["target"]
    if profile["type"] == "binary":
        return (cohort[target["column"]] == target["positive_value"]).astype(int)
    return cohort[target["column"]].astype(float)


def task_frame(cohort: pd.DataFrame, profile: dict, hazard=()) -> pd.DataFrame:
    """The permitted inputs as a model frame (numbers as floats, categories as text with the level 'Missing'), built
    by `features.build_baseline`. `hazard` appends forbidden columns for a hazard run."""
    cols = list(profile["permitted_inputs"]) + [c for c in expand(hazard) if c not in profile["permitted_inputs"]]
    assert_permitted(cols, profile, hazard=expand(hazard))
    return build_baseline(cohort)[cols]


def frame_kinds(columns) -> dict[str, str]:
    """'numeric' or 'categorical' for each column of a model frame; an indicator is 'binary'."""
    return {c: ("binary" if c.endswith(INDICATOR) else BASELINE_KINDS[c]) for c in columns}


# --------------------------------------------------------------------------------------------------------------------
# 3. One patient split for all tasks
# --------------------------------------------------------------------------------------------------------------------
def make_splits_all() -> pd.DataFrame:
    """Train / test part and fold for every encounter of the raw file. A patient of `splits.csv` keeps the assignment
    of task 1. The other patients (all their encounters end in death or hospice) are assigned 80 / 20 and to five
    folds by `group_stratified_folds`, stratified by medication change."""
    raw = load_raw()[["encounter_id", "patient_nbr", "change"]]
    old = pd.read_csv(PROCESSED_DIR / "splits.csv")
    assert (old.groupby("patient_nbr")[["split", "fold"]].nunique() == 1).all().all(), "a patient of splits.csv has two assignments"
    known = old.drop_duplicates("patient_nbr").set_index("patient_nbr")[["split", "fold"]]
    new = raw.loc[~raw["patient_nbr"].isin(known.index)].reset_index(drop=True)
    groups, y = new["patient_nbr"].to_numpy(), (new["change"] == "Ch").astype(int).to_numpy()
    test = group_stratified_folds(groups, y, 5, NEW_PATIENT_SEED) == 0
    fold = np.full(len(new), -1, dtype=int)
    fold[~test] = group_stratified_folds(groups[~test], y[~test], 5, NEW_PATIENT_SEED + 1)
    added = pd.DataFrame({"patient_nbr": groups, "split": np.where(test, "test", "train"), "fold": fold}).drop_duplicates("patient_nbr").set_index("patient_nbr")
    patient = pd.concat([known, added])
    assert patient.index.is_unique and set(patient.index) == set(raw["patient_nbr"])
    out = raw[["encounter_id", "patient_nbr"]].copy()
    out["split"] = out["patient_nbr"].map(patient["split"]).to_numpy()
    out["fold"] = out["patient_nbr"].map(patient["fold"]).astype(int).to_numpy()
    out["in_task1"] = out["encounter_id"].isin(old["encounter_id"]).to_numpy()
    return out


def check_splits_all(splits: pd.DataFrame) -> dict[str, int]:
    """The properties that every use of `splits_all.csv` relies on. Returns counts for the record."""
    raw, old = load_raw()[["encounter_id", "patient_nbr"]], pd.read_csv(PROCESSED_DIR / "splits.csv")
    assert (splits["encounter_id"].to_numpy() == raw["encounter_id"].to_numpy()).all(), "splits_all must list the raw encounters in order"
    assert (splits.groupby("patient_nbr")[["split", "fold"]].nunique() == 1).all().all(), "a patient is in two splits or folds"
    assert ((splits["split"] == "test") == (splits["fold"] == -1)).all(), "test rows carry fold -1, training rows 0 to 4"
    sub = splits.loc[splits["in_task1"], ["encounter_id", "patient_nbr", "split", "fold"]].reset_index(drop=True)
    assert sub.equals(old[["encounter_id", "patient_nbr", "split", "fold"]]), "splits_all does not reproduce splits.csv"
    return {"encounters": len(splits), "patients": splits["patient_nbr"].nunique(), "train": int((splits["split"] == "train").sum()),
            "test": int((splits["split"] == "test").sum()), "new_encounters": int((~splits["in_task1"]).sum()),
            "new_patients": int(splits["patient_nbr"].nunique() - old["patient_nbr"].nunique())}


def load_splits(profile: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    """The split of the profile, one row per cohort encounter, in the order of the cohort."""
    splits = pd.read_csv(ROOT / profile["partition"]["file"])
    splits = splits.set_index("encounter_id").loc[cohort["encounter_id"]].reset_index()
    assert (splits["patient_nbr"].to_numpy() == cohort["patient_nbr"].to_numpy()).all(), "split and cohort disagree"
    return splits[["encounter_id", "patient_nbr", "split", "fold"]]


# --------------------------------------------------------------------------------------------------------------------
# 4. Folders, tables, figures, locks (one set per task)
# --------------------------------------------------------------------------------------------------------------------
def task_dirs(task: str) -> dict[str, Path]:
    if task in ("task1_readmission", "shared"):   # task 1 and the shared data stage keep the folders of the earlier stages
        return {"tables": TABLE_DIR, "figures": FIG_DIR, "models": MODEL_DIR, "lock": LOCK_FILE}
    assert task in TASKS, task
    return {"tables": ROOT / "reports" / task / "tables", "figures": ROOT / "reports" / task / "figures",
            "models": MODEL_DIR / task, "lock": MODEL_DIR / task / "locked_spec.json"}


def save_table(task: str, table: pd.DataFrame, name: str, index: bool = False) -> pd.DataFrame:
    folder = task_dirs(task)["tables"]
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=index)
    return table


def read_table(task: str, name: str, **kwargs) -> pd.DataFrame:
    path = task_dirs(task)["tables"] / f"{name}.csv"
    assert path.exists(), f"missing result table {path.relative_to(ROOT)}: run the notebook that writes it first"
    return pd.read_csv(path, **kwargs)


def show(task: str, name: str | None = None) -> None:
    """Save the current figure to the figure folder of the task and display it."""
    if name:
        folder = task_dirs(task)["figures"]
        folder.mkdir(parents=True, exist_ok=True)
        plt.savefig(folder / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


def write_lock(task: str, spec: dict) -> str:
    """Write the locked specification of a task and its SHA-256. A lock is written once."""
    path = task_dirs(task)["lock"]
    if path.exists():
        raise FileExistsError(f"{path} exists. A lock is written once; delete it deliberately to lock again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1), encoding="utf-8")       # key order kept: the order of the inputs matters
    digest = file_sha256(path)
    path.with_suffix(".sha256").write_text(digest, encoding="utf-8")
    return digest


def load_lock(task: str) -> dict:
    """The locked specification of a task; raises if it is missing or was changed after it was written."""
    if task == "task1_readmission":
        return load_locked_spec()
    path = task_dirs(task)["lock"]
    sha = path.with_suffix(".sha256")
    if not (path.exists() and sha.exists()):
        raise FileNotFoundError(f"No lock for {task}: the model must be locked before the test part is opened.")
    if file_sha256(path) != sha.read_text(encoding="utf-8").strip():
        raise ValueError(f"The locked specification of {task} was changed after it was locked.")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------------------
# 5. Data container with a sealed test part
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class TaskData:
    profile: dict
    cohort: pd.DataFrame
    X: pd.DataFrame            # the permitted inputs as a model frame
    y: pd.Series
    splits: pd.DataFrame
    unsealed: bool = False

    def subset(self, split: str = "train") -> "TaskData":
        if split == "test" and not self.unsealed:
            raise PermissionError(f"The test part of {self.profile['id']} is sealed until its model is locked.")
        keep = (self.splits["split"] == split).to_numpy()
        take = lambda obj: obj.loc[keep].reset_index(drop=True)
        return TaskData(self.profile, take(self.cohort), take(self.X), take(self.y), take(self.splits), self.unsealed)

    @property
    def groups(self) -> np.ndarray:
        return self.cohort["patient_nbr"].to_numpy()

    @property
    def fold(self) -> np.ndarray:
        return self.splits["fold"].to_numpy()

    @property
    def kinds(self) -> dict[str, str]:
        return frame_kinds(self.X.columns)


def get_task(task: str, unsealed: bool = False) -> TaskData:
    """Cohort, permitted inputs, target and split of a task. `unsealed=True` needs a valid lock."""
    profile = load_profile(task)
    if unsealed:
        load_lock(task)
    cohort = task_cohort(profile)
    return TaskData(profile, cohort, task_frame(cohort, profile), task_target(profile, cohort), load_splits(profile, cohort), unsealed)


# --------------------------------------------------------------------------------------------------------------------
# 6. Metrics and cross-validation for both kinds of task
# --------------------------------------------------------------------------------------------------------------------
REGRESSION_METRICS = ["mae", "rmse", "r2", "bias", "within_1_day"]
LOWER_IS_BETTER = {"mae", "rmse", "brier", "log_loss"}
METRIC_LABELS = {"mae": "Mean absolute error (days)", "rmse": "Root mean squared error (days)", "r2": "R²",
                 "bias": "Mean error (days)", "within_1_day": "Share within one day", "roc_auc": "ROC-AUC",
                 "ap": "Average precision", "brier": "Brier score", "log_loss": "Log loss"}


def score_regression(y, p, w=None) -> dict[str, float]:
    """Mean absolute error (primary), root mean squared error, R², mean error (prediction minus observed) and the
    share of encounters predicted within one day. `w` = row weights of a bootstrap replicate."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    err = p - y
    mean_y = np.average(y, weights=w)
    return {"mae": float(np.average(np.abs(err), weights=w)), "rmse": float(np.sqrt(np.average(err ** 2, weights=w))),
            "r2": float(1 - np.average(err ** 2, weights=w) / np.average((y - mean_y) ** 2, weights=w)),
            "bias": float(np.average(err, weights=w)), "within_1_day": float(np.average(np.abs(err) <= 1.0, weights=w))}


def score(kind: str, y, p, w=None) -> dict[str, float]:
    return score_all(y, p, w) if kind == "binary" else score_regression(y, p, w)


def predict(model, Z, kind: str) -> np.ndarray:
    return model.predict_proba(Z)[:, 1] if kind == "binary" else np.asarray(model.predict(Z), dtype=float)


def cv_many(X: pd.DataFrame, y, fold, kinds: dict[str, str], estimators: dict, kind: str, scale=False,
            handler=None, progress: bool = False, **prep_kwargs) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    """Grouped K-fold evaluation of several estimators that share one preprocessing, for a binary or a regression
    target. In every fold the missing-data `handler` (optional, see `MissingHandler`) and the preprocessor are fitted
    on the training part only. `scale` = True / False for all estimators, or {name: bool} (linear models get scaled
    inputs). Returns ({name: metrics per fold}, {name: out-of-fold predictions})."""
    y, fold = np.asarray(y), np.asarray(fold)
    assert len(X) == len(y) == len(fold), "X, y and fold must be aligned"
    scales = scale if isinstance(scale, dict) else {name: bool(scale) for name in estimators}
    rows = {name: [] for name in estimators}
    oof = {name: np.full(len(X), np.nan) for name in estimators}
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        Xtr, Xva, kk = X.loc[tr, list(kinds)], X.loc[va, list(kinds)], dict(kinds)
        if handler is not None:
            h = clone(handler).fit(Xtr)
            Xtr, Xva, kk = h.transform(Xtr), h.transform(Xva), h.kinds_out_
        Z = {}
        for s in sorted(set(scales.values())):
            prep = make_preprocessor(kk, scale=s, **prep_kwargs).fit(Xtr[list(kk)])
            Z[s] = (prep.transform(Xtr[list(kk)]), prep.transform(Xva[list(kk)]))
        for name, est in estimators.items():
            Ztr, Zva = Z[scales[name]]
            p = predict(clone(est).fit(Ztr, y[tr]), Zva, kind)
            oof[name][va] = p
            rows[name].append({"fold": k, **score(kind, y[va], p)})
            if progress:
                print(f"  fold {k}  {name}", flush=True)
    for name in estimators:
        assert not np.isnan(oof[name]).any(), f"rows without an out-of-fold prediction: {name}"
    return {name: pd.DataFrame(r).set_index("fold") for name, r in rows.items()}, oof


def cv_pipeline(X: pd.DataFrame, y, fold, make_pipe, kind: str, check_fold=None) -> tuple[pd.DataFrame, np.ndarray]:
    """Grouped K-fold evaluation of any pipeline that takes the model frame (`make_pipe()` returns a new, unfitted
    pipeline). Used when a step other than the preprocessor must stay inside the fold, for example a resampler.
    `check_fold(y_train, y_valid)` may assert a property of every fold."""
    y, fold = np.asarray(y), np.asarray(fold)
    oof, rows = np.full(len(X), np.nan), []
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        if check_fold:
            check_fold(y[tr], y[va])
        pipe = make_pipe().fit(X.loc[tr], y[tr])
        oof[va] = predict(pipe, X.loc[va], kind)
        rows.append({"fold": k, **score(kind, y[va], oof[va])})
    return pd.DataFrame(rows).set_index("fold"), oof


def encounter_folds(n: int, n_folds: int = 5, seed: int = SEED) -> np.ndarray:
    """Folds by encounter, which ignore the patient. They exist only to measure the cost of this error."""
    return np.random.default_rng(seed).permutation(n) % n_folds


def paired(simple: pd.DataFrame, challenger: pd.DataFrame, metric: str) -> dict:
    """Fold-by-fold gain of `challenger` over `simple` (positive = challenger better). `passes` applies the two
    conditions of the selection rule of task 1 on the saved folds: better in at least 4 of 5 folds, and a mean gain
    above one standard error of the paired difference."""
    d = (challenger[metric] - simple[metric]).to_numpy(dtype=float)
    d = -d if metric in LOWER_IS_BETTER else d
    gain, se, better = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int((d > 0).sum())
    return {"gain": gain, "se": se, "folds_better": better, "folds": len(d), "passes": bool(better >= 4 and gain > se)}


def compare_runs(scores: dict, reference: str, labels: dict[str, str], metrics, primary: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`scores` = {(method, model): metrics per fold}. Returns (long table of the fold scores, one row per method and
    model with the paired difference to the method `reference` of the same model). `better_by_rule` /
    `worse_by_rule`: the two conditions of `paired` in the primary metric, in either direction."""
    metrics = list(metrics)
    long = pd.concat([t.reset_index().assign(method=m, model=n) for (m, n), t in scores.items()], ignore_index=True)
    rows = []
    for (m, n), t in scores.items():
        row = {"method": m, "description": labels[m], "model": n, **{k: t[k].mean() for k in metrics}, f"{primary}_sd": t[primary].std()}
        if m != reference:
            better, worse = paired(scores[(reference, n)], t, primary), paired(t, scores[(reference, n)], primary)
            row.update({"gain": better["gain"], "se": better["se"], "folds_better": better["folds_better"],
                        "better_by_rule": better["passes"], "worse_by_rule": worse["passes"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in ("better_by_rule", "worse_by_rule"):
        out[col] = out[col].fillna(False).astype(bool) if col in out else False
    return long[["method", "model", "fold"] + metrics], out


def summary(scores: dict[str, pd.DataFrame], metrics) -> pd.DataFrame:
    """Mean and standard deviation over the folds, one row per run."""
    return pd.DataFrame([{"run": name, **{m: s[m].mean() for m in metrics}, **{f"{m}_sd": s[m].std() for m in metrics}}
                         for name, s in scores.items()])


# --------------------------------------------------------------------------------------------------------------------
# 7. Methods for missing values (compared in each task, fitted inside the fold)
# --------------------------------------------------------------------------------------------------------------------
# the values that mean 'missing' in the model frame: the level 'Missing' (the '?' of the raw file) and the codes that
# IDS_mapping.csv documents as NULL / Not Available / Not Mapped
MISSING_LEVELS = {
    "weight": ["Missing"], "payer_code": ["Missing"], "medical_specialty": ["Missing"], "race": ["Missing"],
    "diag_1": ["Missing"], "diag_2": ["Missing"], "diag_3": ["Missing"],
    "admission_type_id": ["5", "6", "8"], "discharge_disposition_id": ["18", "25", "26"],
    "admission_source_id": ["9", "15", "17", "20", "21"],
}
MISSING_METHODS = {
    "own_level": "Missing as a level of its own (the method of task 1)",
    "mode": "Most frequent level",
    "mode_indicator": "Most frequent level and a missing indicator",
    "model": "Level predicted from the other inputs",
    "drop": "Column removed (columns with 30% or more missing)",
}


def missing_mask(X: pd.DataFrame, col: str) -> np.ndarray:
    return X[col].isin(MISSING_LEVELS[col]).to_numpy()


class MissingHandler(BaseEstimator, TransformerMixin):
    """One method for the missing values of the categorical inputs, applied to the model frame before the
    preprocessor. Everything it learns (most frequent level, imputation model) comes from the data given to `fit`.

    method: 'own_level' (no change), 'mode', 'mode_indicator' (adds `<column>__missing`), 'model' (a LightGBM
    classifier per column predicts the level from the other inputs; one pass, the most probable level is taken;
    columns with less than `model_min_share` missing get the most frequent level), 'drop' (removes the columns with
    at least `drop_min_share` missing). `columns` = the columns the method is applied to (default: every column of
    `MISSING_LEVELS` in the frame). `kinds` = kinds of the input frame."""

    def __init__(self, method: str = "own_level", kinds: dict | None = None, columns=None, model_min_share: float = 0.02,
                 drop_min_share: float = 0.30, rare: float = 0.01, seed: int = SEED, n_jobs: int = 8):
        self.method, self.kinds, self.columns = method, kinds, columns
        self.model_min_share, self.drop_min_share, self.rare, self.seed, self.n_jobs = model_min_share, drop_min_share, rare, seed, n_jobs

    def fit(self, X: pd.DataFrame, y=None):
        assert self.method in MISSING_METHODS, self.method
        kinds = dict(self.kinds) if self.kinds is not None else frame_kinds(X.columns)
        self.columns_ = [c for c in (self.columns or MISSING_LEVELS) if c in X.columns and c in MISSING_LEVELS]
        self.share_ = {c: float(missing_mask(X, c).mean()) for c in self.columns_}
        self.fill_, self.models_, self.dropped_ = {}, {}, []
        if self.method in ("mode", "mode_indicator", "model"):
            for c in self.columns_:
                seen = X.loc[~missing_mask(X, c), c]
                self.fill_[c] = seen.mode().iloc[0] if len(seen) else MISSING_LEVELS[c][0]
        if self.method == "model":
            from lightgbm import LGBMClassifier
            for c in self.columns_:
                miss = missing_mask(X, c)
                if self.share_[c] < self.model_min_share or miss.all():
                    continue
                seen = X.loc[~miss, c]
                freq = seen.value_counts(normalize=True)
                label = seen.where(seen.isin(freq.index[freq >= self.rare]), "(rare)")
                if label.nunique() < 2:
                    continue
                others = {k: v for k, v in kinds.items() if k != c}
                prep = make_preprocessor(others).fit(X.loc[~miss, list(others)])
                clf = LGBMClassifier(n_estimators=60, learning_rate=0.1, num_leaves=15, min_child_samples=50, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8, random_state=self.seed, n_jobs=self.n_jobs,
                                     deterministic=True, force_row_wise=True, verbose=-1)
                self.models_[c] = (list(others), prep, clf.fit(prep.transform(X.loc[~miss, list(others)]), label.to_numpy()))
        if self.method == "drop":
            self.dropped_ = [c for c in self.columns_ if self.share_[c] >= self.drop_min_share]
        out = {k: v for k, v in kinds.items() if k not in self.dropped_}
        if self.method == "mode_indicator":
            out.update({f"{c}{INDICATOR}": "binary" for c in self.columns_})
        self.kinds_out_ = out
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.method == "own_level":
            return X
        if self.method == "drop":
            return X.drop(columns=self.dropped_)
        masks = {c: missing_mask(X, c) for c in self.columns_}
        if self.method == "mode_indicator":
            for c in self.columns_:
                X[f"{c}{INDICATOR}"] = masks[c].astype(int)
        filled = {}
        for c in self.columns_:
            values = X[c].to_numpy(dtype=object).copy()
            if masks[c].any():
                if c in self.models_:                      # predicted from the frame as it came in (one pass)
                    others, prep, clf = self.models_[c]
                    values[masks[c]] = clf.predict(prep.transform(X.loc[masks[c], others]))
                else:
                    values[masks[c]] = self.fill_[c]
            filled[c] = values
        for c, values in filled.items():
            X[c] = pd.Series(values, index=X.index, dtype=object)
        return X


# --------------------------------------------------------------------------------------------------------------------
# 8. Subgroups (age band, gender, race, payer) with a bootstrap over patients
# --------------------------------------------------------------------------------------------------------------------
AGE_BANDS = ["<40", "40-59", "60-79", "80+"]
_AGE = {f"[{a}-{a + 10})": ("<40" if a < 40 else "40-59" if a < 60 else "60-79" if a < 80 else "80+") for a in range(0, 100, 10)}


def subgroup_labels(cohort: pd.DataFrame) -> dict[str, np.ndarray]:
    """The four fairness variables of the preliminary study (D.1.4, D.1.10), from the raw columns of the cohort."""
    race = cohort["race"].map({"AfricanAmerican": "African American"}).fillna(cohort["race"]).fillna("not recorded")
    return {"age band": cohort["age"].map(_AGE).to_numpy(), "gender": cohort["gender"].to_numpy(),
            "race": race.to_numpy(), "payer": cohort["payer_code"].fillna("not recorded").to_numpy()}


def subgroup_ci(y, p, labels: dict[str, np.ndarray], patients, stat, min_n: int = 300, min_pos: int | None = None,
                n_boot: int = 1000, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`stat(y, p, w) -> dict` for every group that is large enough, with percentile intervals from ONE bootstrap over
    patients (the same resamples for all groups). A group needs `min_n` encounters and, for a binary target,
    `min_pos` positives and `min_pos` negatives. Returns (sizes of all groups, long table of the estimates)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    sizes = []
    for var, lab in labels.items():
        for g in (AGE_BANDS if var == "age band" else sorted(pd.unique(lab), key=str)):
            m = lab == g
            enough = m.sum() >= min_n and (min_pos is None or (y[m].sum() >= min_pos and (1 - y[m]).sum() >= min_pos))
            sizes.append({"variable": var, "group": g, "n": int(m.sum()), "mean_outcome": float(y[m].mean()) if m.any() else np.nan, "evaluated": bool(enough)})
    sizes = pd.DataFrame(sizes)
    masks = {(r.variable, r.group): labels[r.variable] == r.group for r in sizes.itertuples() if r.evaluated}

    def all_stats(w):
        w = np.ones(len(y)) if w is None else w
        out = {}
        for (var, g), m in masks.items():
            ww = w[m]
            if ww.sum() == 0 or (min_pos is not None and ((y[m] * ww).sum() == 0 or ((1 - y[m]) * ww).sum() == 0)):
                continue
            out.update({f"{var}|{g}|{k}": v for k, v in stat(y[m], p[m], ww).items()})
        return out

    ci = bootstrap_ci(all_stats, patients, n_boot=n_boot, seed=seed)
    parts = ci.index.to_series().str.split("|", expand=True)
    ci = ci.assign(variable=parts[0].to_numpy(), group=parts[1].to_numpy(), metric=parts[2].to_numpy()).reset_index(drop=True)
    return sizes, ci[["variable", "group", "metric", "estimate", "lo", "hi", "boot_sd"]]


# --------------------------------------------------------------------------------------------------------------------
# 9. Interpretation: claims that rest on saved results
# --------------------------------------------------------------------------------------------------------------------
CLAIM_KINDS = ("prediction", "association", "limitation")


class Claims:
    """The claims of an interpretation notebook. A claim is a sentence, its kind and the result tables or figures it
    rests on. Numbers enter a claim only through `table()`, so every number of the interpretation is in a result."""

    def __init__(self, task: str):
        self.task, self.rows, self.read = task, [], set()

    def table(self, name: str, **kwargs) -> pd.DataFrame:
        self.read.add(name)
        return read_table(self.task, name, **kwargs)

    def add(self, text: str, basis, kind: str = "prediction") -> None:
        basis = [basis] if isinstance(basis, str) else list(basis)
        assert kind in CLAIM_KINDS, kind
        for b in basis:
            if b.startswith("fig:"):
                assert (task_dirs(self.task)["figures"] / f"{b[4:]}.png").exists(), f"claim rests on a figure that does not exist: {b}"
            else:
                assert b in self.read, f"claim rests on a table that was not read: {b}"
        self.rows.append({"no": len(self.rows) + 1, "kind": kind, "claim": text, "basis": "; ".join(basis)})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save(self, name: str = "interpretation_claims") -> pd.DataFrame:
        return save_table(self.task, self.frame(), name)


# --------------------------------------------------------------------------------------------------------------------
# 10. Candidates of the admission tasks: search, fit, held-out evaluation
#     The same functions serve the rehearsal on a validation fold and the one evaluation on the test part.
# --------------------------------------------------------------------------------------------------------------------
LGBM_BASE = {"learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "random_state": SEED, "n_jobs": 8,
             "deterministic": True, "force_row_wise": True, "verbose": -1}
SEARCH_GRID = {"num_leaves": [3, 7, 15, 31, 63, 127, 255], "min_child_samples": [5, 10, 20, 50, 100, 200, 400, 800],
               "colsample_bytree": [0.35, 0.5, 0.7, 1.0], "reg_lambda": [0.0, 1.0, 5.0, 20.0, 100.0]}
CHECKPOINTS = (50, 100, 200, 400, 800)


def draw_configs(n: int, seed: int = SEED, grid: dict | None = None, fixed: dict | None = None) -> dict[str, dict]:
    """`n` different random points of the grid, drawn before any result exists."""
    grid, rng, out = grid or SEARCH_GRID, np.random.default_rng(seed), {}
    while len(out) < n:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in grid.items()}
        if cfg not in out.values():
            out[f"c{len(out) + 1:02d}"] = cfg
    return {name: {**cfg, **(fixed or {})} for name, cfg in out.items()}


def lgbm_search(X: pd.DataFrame, y, fold, kinds: dict[str, str], kind: str, configs: dict[str, dict],
                checkpoints=CHECKPOINTS, base_params: dict | None = None, progress: bool = False) -> pd.DataFrame:
    """Grouped K-fold evaluation of LightGBM configurations, each read at several numbers of trees. One model with
    max(checkpoints) trees is fitted per configuration and fold; boosting is sequential and seeded, so its prediction
    after k trees equals that of a model trained with k trees. No number of trees is chosen inside a fold.
    Returns a long table: config, trees, fold, metrics."""
    from lightgbm import LGBMClassifier, LGBMRegressor

    Model = LGBMClassifier if kind == "binary" else LGBMRegressor
    y, fold, cols, checkpoints = np.asarray(y), np.asarray(fold), list(kinds), sorted(checkpoints)
    rows = []
    for f in sorted(set(fold)):
        tr, va = fold != f, fold == f
        prep = make_preprocessor(kinds, scale=False).fit(X.loc[tr, cols])
        Ztr, Zva = prep.transform(X.loc[tr, cols]), prep.transform(X.loc[va, cols])
        for name, params in configs.items():
            model = Model(**{**(base_params or LGBM_BASE), **params, "n_estimators": checkpoints[-1]}).fit(Ztr, y[tr])
            for k in checkpoints:
                p = model.predict_proba(Zva, num_iteration=k)[:, 1] if kind == "binary" else model.predict(Zva, num_iteration=k)
                rows.append({"config": name, "trees": k, "fold": f, **score(kind, y[va], p)})
        if progress:
            print(f"  fold {f} done", flush=True)
    return pd.DataFrame(rows)


def candidate(name: str, family: str, kind: str, kinds: dict[str, str], params: dict | None = None, scale: bool = False,
              missing_method: str = "own_level") -> dict:
    """A candidate as it is stored in a lock: everything needed to build its pipeline again, as plain JSON types.
    The order of the inputs is a list, because the order of the columns matters for LightGBM."""
    clean = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in (params or {}).items() if v is not None}
    return {"name": name, "family": family, "kind": kind, "features": list(kinds), "kinds": dict(kinds), "params": clean,
            "scale": bool(scale), "missing_method": missing_method}


def build_estimator(spec: dict):
    family, params, kind = spec["family"], spec.get("params", {}), spec["kind"]
    if family == "dummy":
        from sklearn.dummy import DummyClassifier, DummyRegressor
        return DummyClassifier(strategy="prior") if kind == "binary" else DummyRegressor(strategy="median")
    if family == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(**params)
    if family == "ridge_log":                 # ridge on log(1 + days); the back-transformed value estimates the median
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.linear_model import Ridge
        return TransformedTargetRegressor(regressor=Ridge(**params), func=np.log1p, inverse_func=np.expm1)
    if family == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params)
    if family == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMClassifier if kind == "binary" else LGBMRegressor)(**params)
    raise ValueError(f"unknown model family: {family}")


@dataclass
class FittedCandidate:
    spec: dict
    handler: object
    prep: object
    model: object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.spec["features"]]
        if self.handler is not None:
            X = self.handler.transform(X)
        return predict(self.model, self.prep.transform(X[list(self.kinds_)]), self.spec["kind"])

    @property
    def kinds_(self) -> dict[str, str]:
        return self.handler.kinds_out_ if self.handler is not None else {f: self.spec["kinds"][f] for f in self.spec["features"]}


def fit_candidate(spec: dict, X: pd.DataFrame, y, profile: dict | None = None) -> FittedCandidate:
    """Missing-value method, preprocessing and model of a candidate, fitted on the given rows only."""
    if profile is not None:
        assert_permitted(spec["features"], profile)
    kinds = {f: spec["kinds"][f] for f in spec["features"]}
    X = X[spec["features"]]
    handler = None
    if spec.get("missing_method", "own_level") != "own_level":
        handler = MissingHandler(spec["missing_method"], kinds=kinds, columns=spec.get("missing_columns")).fit(X)
        X, kinds = handler.transform(X), handler.kinds_out_
    prep = make_preprocessor(kinds, scale=spec["scale"]).fit(X[list(kinds)])
    model = build_estimator(spec).fit(prep.transform(X[list(kinds)]), np.asarray(y))
    return FittedCandidate(spec, handler, prep, model)


def holdout_predictions(lock: dict, dev: TaskData, hold: TaskData) -> pd.DataFrame:
    """Fit every locked candidate on `dev` and predict `hold`. Nothing is fitted on `hold`."""
    assert not set(dev.groups) & set(hold.groups), "a patient is in both the development part and the held-out part"
    out = pd.DataFrame({"encounter_id": hold.cohort["encounter_id"].to_numpy(), "patient_nbr": hold.groups, "y": hold.y.to_numpy()})
    for name, spec in lock["candidates"].items():
        out[name] = fit_candidate(spec, dev.X, dev.y, dev.profile).predict(hold.X)
    return out


def holdout_report(pred: pd.DataFrame, lock: dict, n_boot: int = 1000, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Every number of a held-out evaluation with percentile intervals from one bootstrap over patients.
    'headline': the metric set for each candidate; 'paired': final minus each comparator, in the primary metric and
    such that a positive value means that the final model is better; 'calibration' (binary tasks): mean prediction,
    observed rate, intercept and slope of the final model."""
    from modeling import calibration_stats

    kind, final, primary = lock["kind"], lock["final"], lock["primary_metric"]
    y, patients, names = pred["y"].to_numpy(), pred["patient_nbr"].to_numpy(), list(lock["candidates"])
    flip = -1.0 if primary in LOWER_IS_BETTER else 1.0

    def stat(w):
        s = {n: score(kind, y, pred[n].to_numpy(), w) for n in names}
        out = {f"headline|{n}|{m}": v for n, d in s.items() for m, v in d.items()}
        out.update({f"paired|{final} minus {n}|{primary}": flip * (s[final][primary] - s[n][primary]) for n in names if n != final})
        if kind == "binary":
            out.update({f"calibration|{final}|{k}": v for k, v in calibration_stats(y, pred[final].to_numpy(), w).items()})
        return out

    ci = bootstrap_ci(stat, patients, n_boot=n_boot, seed=seed)
    parts = ci.index.to_series().str.split("|", expand=True)
    ci = ci.assign(block=parts[0].to_numpy(), item=parts[1].to_numpy(), metric=parts[2].to_numpy())
    return {b: g.drop(columns="block").reset_index(drop=True)[["item", "metric", "estimate", "lo", "hi", "boot_sd"]] for b, g in ci.groupby("block")}


def permutation_importance(fitted: FittedCandidate, X: pd.DataFrame, y, units: dict[str, list[str]], metric: str,
                           n_rep: int = 10, seed: int = SEED) -> pd.DataFrame:
    """How much the metric gets worse when the rows of each unit (a list of inputs) are shuffled together.
    A positive value means that the model uses the unit."""
    kind, rng, y = fitted.spec["kind"], np.random.default_rng(seed), np.asarray(y)
    base = score(kind, y, fitted.predict(X))[metric]
    flip = 1.0 if metric in LOWER_IS_BETTER else -1.0
    rows = []
    for unit, cols in units.items():
        worse = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            worse.append(flip * (score(kind, y, fitted.predict(Xp))[metric] - base))
        rows.append({"group": unit, "columns": ", ".join(cols), "worsening": float(np.mean(worse)), "sd_over_repeats": float(np.std(worse, ddof=1))})
    return pd.DataFrame(rows).sort_values("worsening", ascending=False).reset_index(drop=True)


def fingerprints(task: str) -> dict[str, str]:
    """SHA-256 of the files that fix a task: raw data, split, profile and the code that builds the inputs."""
    profile = load_profile(task)
    files = {"raw": ROOT / "Data_raw" / "diabetic_data.csv", "splits": ROOT / profile["partition"]["file"],
             "profile": TASK_DIR / f"{task}.yaml", "tasks_py": Path(__file__), "features_py": ROOT / "src" / "features.py",
             "eda_helpers_py": ROOT / "src" / "eda_helpers.py"}
    return {k: file_sha256(v) for k, v in files.items()}


def subset_rows(data: TaskData, mask) -> TaskData:
    """The rows of a TaskData selected by a mask that keeps patients together (used for the rehearsal on a fold)."""
    mask = np.asarray(mask, dtype=bool)
    take = lambda obj: obj.loc[mask].reset_index(drop=True)
    return TaskData(data.profile, take(data.cohort), take(data.X), take(data.y), take(data.splits), data.unsealed)


# --------------------------------------------------------------------------------------------------------------------
# 11. Self-test (python src/tasks.py)
# --------------------------------------------------------------------------------------------------------------------
def selftest() -> None:
    from sklearn.metrics import mean_absolute_error, r2_score

    from features import load_cohort

    profiles = {t: load_profile(t) for t in TASKS}
    # --- the guard fires for every forbidden column and accepts every permitted one ---------------------------------
    for task, prof in profiles.items():
        assert_permitted(prof["permitted_inputs"], prof)
        assert_permitted([f"{prof['permitted_inputs'][0]}{INDICATOR}"], prof)
        assert not set(prof["permitted_inputs"]) & set(forbidden_columns(prof)), f"{task}: a column is permitted and forbidden"
        for col in forbidden_columns(prof):
            try:
                assert_permitted([prof["permitted_inputs"][0], col], prof)
            except PermittedInputError:
                continue
            raise AssertionError(f"{task}: the guard did not fire for {col}")
        assert_permitted([prof["permitted_inputs"][0], "encounter_id"], prof, hazard=["encounter_id"])    # named hazard run
        for hz in prof["hazards"] + prof.get("sensitivity", []):
            for col in expand(hz.get("add_columns", [])):
                assert col in forbidden_columns(prof), f"{task}: hazard column {col} is not listed as forbidden"
    # --- the profile of task 1 describes what the code of task 1 does -----------------------------------------------
    p1 = profiles["task1_readmission"]
    assert p1["population"]["exclude"]["discharge_disposition_id"] == sorted(CANNOT_RETURN)
    c1, ref = task_cohort(p1), load_cohort()
    assert (c1["encounter_id"].to_numpy() == ref["encounter_id"].to_numpy()).all() and (task_target(p1, c1) == ref["readmit_30"]).all()
    assert p1["permitted_inputs"] == list(BASELINE_KINDS), "the inputs of the task 1 profile are not the 47 original columns in order"
    if LOCK_FILE.exists():
        lock = load_locked_spec()
        assert p1["permitted_inputs"] == lock["candidates"][lock["final"]]["features"], "profile and lock of task 1 disagree"
    # --- the admission tasks use the columns that TIMING lists as known at admission ---------------------------------
    for task in ("task2_los", "task3_medchange"):
        assert profiles[task]["permitted_inputs"] == TIMING["At admission"], task
        assert not (profiles[task]["population"].get("exclude") or {}), f"{task} must keep every encounter"
    # --- metrics -----------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    y, p = rng.integers(1, 15, 500).astype(float), rng.normal(4, 2, 500)
    s = score_regression(y, p)
    assert abs(s["mae"] - mean_absolute_error(y, p)) < 1e-12 and abs(s["r2"] - r2_score(y, p)) < 1e-12
    w = rng.integers(0, 4, 500).astype(float)
    rep = np.repeat(np.arange(500), w.astype(int))
    s_w, s_rep = score_regression(y, p, w), score_regression(y[rep], p[rep])
    assert all(abs(s_w[k] - s_rep[k]) < 1e-10 for k in s_w), "weights must equal repeated rows"
    a = pd.DataFrame({"mae": [2.0, 2.1, 2.0, 2.2, 2.1]})
    assert paired(a, a - 0.05, "mae")["folds_better"] == 5 and paired(a, a - 0.05, "mae")["gain"] > 0, "a lower error is a gain"
    # --- missing-value methods on a hand-made frame ------------------------------------------------------------------
    demo = pd.DataFrame({"race": ["Caucasian", "Missing", "Caucasian", "Asian", "Missing", "Caucasian"],
                         "payer_code": ["MC", "Missing", "Missing", "Missing", "HM", "MC"],
                         "number_inpatient": [0.0, 1.0, 0.0, 2.0, 0.0, 1.0]})
    kinds = frame_kinds(demo.columns)
    out = MissingHandler("mode", kinds).fit(demo).transform(demo)
    assert out["race"].tolist() == ["Caucasian", "Caucasian", "Caucasian", "Asian", "Caucasian", "Caucasian"] and "Missing" not in set(out["payer_code"])
    h = MissingHandler("mode_indicator", kinds).fit(demo)
    assert h.transform(demo)[f"payer_code{INDICATOR}"].tolist() == [0, 1, 1, 1, 0, 0] and h.kinds_out_[f"race{INDICATOR}"] == "binary"
    h = MissingHandler("drop", kinds).fit(demo)
    assert sorted(h.dropped_) == ["payer_code", "race"] and list(h.transform(demo).columns) == ["number_inpatient"] and list(h.kinds_out_) == ["number_inpatient"]
    assert MissingHandler("own_level", kinds).fit(demo).transform(demo).equals(demo)
    # --- the split of all patients and the sealed test part ----------------------------------------------------------
    msg = "splits_all.csv not written yet (python src/tasks.py --make-splits)"
    if SPLITS_ALL.exists():
        counts = check_splits_all(pd.read_csv(SPLITS_ALL))
        for task in ("task2_los", "task3_medchange"):
            data = get_task(task)
            assert len(data.X) == len(data.y) == len(data.splits) == counts["encounters"] and list(data.X.columns) == TIMING["At admission"]
            assert not data.X.isna().any().any()
            tr = data.subset("train")
            assert set(tr.fold) == {0, 1, 2, 3, 4}
            try:
                data.subset("test")
            except PermissionError:
                pass
            else:
                raise AssertionError(f"the test part of {task} must be sealed")
            # candidates: a fitted candidate equals the pipeline written out by hand; a model without inputs has no importance
            kind, part = data.profile["type"], subset_rows(tr, np.arange(len(tr.X)) < 3000)
            linear = candidate("linear", "ridge" if kind == "regression" else "logreg", kind, part.kinds, {"alpha": 10.0} if kind == "regression" else {"C": 0.1, "max_iter": 500}, scale=True)
            fitted = fit_candidate(linear, part.X, part.y, data.profile)
            prep = make_preprocessor(part.kinds, scale=True).fit(part.X)
            by_hand = predict(build_estimator(linear).fit(prep.transform(part.X), part.y.to_numpy()), prep.transform(part.X), kind)
            assert np.allclose(fitted.predict(part.X), by_hand), f"{task}: fit_candidate differs from the pipeline written by hand"
            dummy = fit_candidate(candidate("trivial", "dummy", kind, part.kinds), part.X, part.y, data.profile)
            metric = data.profile["metrics"]["primary"]
            assert (permutation_importance(dummy, part.X, part.y, {"all": list(part.kinds)}, metric, n_rep=2)["worsening"] == 0).all()
            with_mode = fit_candidate({**linear, "missing_method": "mode", "missing_columns": ["race", "payer_code"]}, part.X, part.y, data.profile)
            assert np.isfinite(with_mode.predict(part.X)).all() and not np.allclose(with_mode.predict(part.X), by_hand)
        assert draw_configs(5) == draw_configs(5) and len({json.dumps(c, sort_keys=True) for c in draw_configs(30).values()}) == 30, "the search configurations must be fixed by the seed"
        msg = f"splits_all: {counts['encounters']:,} encounters of {counts['patients']:,} patients ({counts['new_patients']:,} patients added to those of task 1)"
    print(f"selftest OK | {len(TASKS)} profiles, guard checked for {sum(len(forbidden_columns(p)) for p in profiles.values())} forbidden columns | {msg}")


if __name__ == "__main__":
    if "--make-splits" in sys.argv:
        if SPLITS_ALL.exists():
            raise SystemExit(f"{SPLITS_ALL} exists. The split is made once; delete the file deliberately to make it again.")
        made = make_splits_all()
        print(check_splits_all(made))
        made.to_csv(SPLITS_ALL, index=False)
        print(f"written: {SPLITS_ALL.relative_to(ROOT)}")
    selftest()
