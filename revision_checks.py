"""Independent recomputation of key numbers, used in the revision of each block.

Every check computes a saved number again by another route (plain pandas / scipy / scikit-learn on the raw file and the
saved predictions) and compares it with the table that a notebook wrote. `src/tasks.py` is used only to read files.

Usage (from the project folder, with the .venv active):
    python revision_checks.py                     # all blocks
    python revision_checks.py shared task2        # the given blocks: shared, task1, task2, task3
The script reads results only. It fits a few models again to compare them with the saved ones; it writes nothing.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
RAW = pd.read_csv(ROOT / "Data_raw" / "diabetic_data.csv", keep_default_na=False, low_memory=False)
SPLITS = pd.read_csv(ROOT / "data" / "processed" / "splits_all.csv")
TABLES = ROOT / "reports" / "tables"
ADMISSION = ["age", "gender", "race", "weight", "admission_type_id", "admission_source_id", "payer_code", "medical_specialty",
             "number_outpatient", "number_emergency", "number_inpatient"]
DEATH, HOSPICE = [11, 19, 20, 21], [13, 14]
PASSED = []


def ok(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise SystemExit(f"FAILED  {name}  {detail}")
    PASSED.append(name)
    print(f"passed  {name}  {detail}")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
def shared() -> None:
    old = pd.read_csv(ROOT / "data" / "processed" / "splits.csv")
    ok("split: one row per raw encounter, in the order of the raw file", (SPLITS["encounter_id"].to_numpy() == RAW["encounter_id"].to_numpy()).all(), f"{len(SPLITS):,} rows")
    per_patient = SPLITS.groupby("patient_nbr")[["split", "fold"]].nunique()
    ok("split: each patient in one part and one fold", bool((per_patient == 1).all().all()), f"{len(per_patient):,} patients")
    merged = old.merge(SPLITS, on="encounter_id", suffixes=("_old", "_new"))
    ok("split: the encounters of task 1 keep their part and fold", len(merged) == len(old) and (merged["split_old"] == merged["split_new"]).all() and (merged["fold_old"] == merged["fold_new"]).all())
    new = SPLITS[~SPLITS["in_task1"]]
    excluded = RAW["discharge_disposition_id"].isin(DEATH + HOSPICE)
    ok("split: the added encounters are those that end in death or hospice", set(new["encounter_id"]) == set(RAW.loc[excluded, "encounter_id"]), f"{len(new):,} encounters")

    # data-quality statistics: one chi-square test, one Mann-Whitney test, the correction and one outlier rule, by hand
    train = RAW[(SPLITS["split"] == "train").to_numpy()]
    first = train[train["encounter_id"] == train.groupby("patient_nbr")["encounter_id"].transform("min")]
    tests = pd.read_csv(TABLES / "02b_missing_tests.csv")
    ind = (first["payer_code"] == "?").to_numpy()
    level = first["admission_type_id"].astype(str)
    share = level.value_counts(normalize=True)
    level = level.where(level.isin(share.index[share >= 0.005]), "Other")
    ct = pd.crosstab(ind, level)
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    n, (r, k) = ct.to_numpy().sum(), ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    v = np.sqrt(phi2 / min(k - (k - 1) ** 2 / (n - 1) - 1, r - (r - 1) ** 2 / (n - 1) - 1))
    row = tests[(tests["column"] == "payer_code") & (tests["against"] == "admission_type_id")].iloc[0]
    ok("data quality: chi-square test and Cramér's V of 'payer missing' against the admission type", abs(row["statistic"] - chi2) < 1e-6 and abs(row["effect"] - v) < 1e-9, f"V = {v:.4f}")
    ind = (first["weight"] == "?").to_numpy()
    a, b = first.loc[ind, "num_lab_procedures"], first.loc[~ind, "num_lab_procedures"]
    u = stats.mannwhitneyu(a, b, alternative="two-sided")[0]
    row = tests[(tests["column"] == "weight") & (tests["against"] == "num_lab_procedures")].iloc[0]
    ok("data quality: Mann-Whitney test of 'weight missing' against the lab procedures", abs(row["effect"] - abs(2 * u / (len(a) * len(b)) - 1)) < 1e-9, f"|r| = {row['effect']:.4f}")
    order = np.argsort(tests["p"].to_numpy())
    q = np.minimum.accumulate((tests["p"].to_numpy()[order] * len(tests) / np.arange(1, len(tests) + 1))[::-1])[::-1]
    ok("data quality: Benjamini-Hochberg correction written out by hand", np.allclose(np.minimum(q, 1), tests["q"].to_numpy()[order]), f"{len(tests)} tests")
    extent = pd.read_csv(TABLES / "02b_missing_extent.csv").set_index("column")
    ok("data quality: share of missing specialty in the whole file", abs(extent.loc["medical_specialty", "share_whole_file"] - (RAW["medical_specialty"] == "?").mean()) < 1e-12, f"{(RAW['medical_specialty'] == '?').mean():.4f}")
    outl = pd.read_csv(TABLES / "02b_outlier_rules.csv").set_index("column")
    s = train["number_inpatient"].astype(float)
    fence = s.quantile(0.75) + 1.5 * (s.quantile(0.75) - s.quantile(0.25))
    ok("data quality: 1.5 x IQR rule for number_inpatient", abs(outl.loc["number_inpatient", "share_iqr_rule"] - (s > fence).mean()) < 1e-12, f"{(s > fence).mean():.4f}")
    struct = pd.read_csv(TABLES / "02b_structural_diagnoses.csv").set_index("column")
    m = train["diag_3"] == "?"
    ok("data quality: missing third diagnosis with fewer than three diagnoses entered", abs(struct.loc["diag_3", "share_with_fewer_diagnoses_entered"] - (train.loc[m, "number_diagnoses"] < 3).mean()) < 1e-12)


# --------------------------------------------------------------------------------------------------------------------
def task1() -> None:
    from sklearn.linear_model import LogisticRegression

    from features import BASELINE_KINDS, get_data, make_preprocessor

    lock = json.loads((ROOT / "models" / "locked_spec.json").read_text(encoding="utf-8"))
    ok("task 1: the lock is unchanged", sha(ROOT / "models" / "locked_spec.json") == (ROOT / "models" / "locked_spec.sha256").read_text().strip())
    rec = json.loads((ROOT / "models" / "test_unsealed.json").read_text(encoding="utf-8"))
    ok("task 1: the saved test predictions are those of the one opening", sha(ROOT / "data" / "processed" / "model_test_predictions.csv.gz") == rec["predictions_sha256"])
    dev = get_data().subset("train")
    X, y, fold = dev.X_base, dev.y.to_numpy(), dev.fold
    tr, va = fold != 0, fold == 0
    lr = lambda: LogisticRegression(C=0.01, max_iter=1000)

    # 15 — 'most frequent level' written out in pandas for fold 0
    cols = {"payer_code": ["Missing"], "medical_specialty": ["Missing"], "race": ["Missing"], "diag_1": ["Missing"], "diag_2": ["Missing"], "diag_3": ["Missing"],
            "admission_type_id": ["5", "6", "8"], "discharge_disposition_id": ["18", "25", "26"], "admission_source_id": ["9", "15", "17", "20", "21"]}
    Xm = X.copy()
    for c, missing in cols.items():
        mode = X.loc[tr & ~X[c].isin(missing).to_numpy(), c].mode().iloc[0]
        Xm[c] = X[c].where(~X[c].isin(missing), mode)
    prep = make_preprocessor(BASELINE_KINDS, scale=True).fit(Xm.loc[tr])
    p = lr().fit(prep.transform(Xm.loc[tr]), y[tr]).predict_proba(prep.transform(Xm.loc[va]))[:, 1]
    saved = pd.read_csv(TABLES / "mod15_methods_fold_scores.csv").query("method == 'mode' and model == 'Logistic regression' and fold == 0")["ap"].iloc[0]
    ok("task 1, missing values: 'most frequent level' written out by hand, fold 0, logistic regression", abs(average_precision_score(y[va], p) - saved) < 1e-9, f"AP {saved:.4f}")
    summ = pd.read_csv(TABLES / "mod15_methods_summary.csv")
    folds = pd.read_csv(TABLES / "mod15_methods_fold_scores.csv")
    d = folds.query("method == 'drop' and model == 'LightGBM'").sort_values("fold")["ap"].to_numpy() - folds.query("method == 'own_level' and model == 'LightGBM'").sort_values("fold")["ap"].to_numpy()
    row = summ.query("method == 'drop' and model == 'LightGBM'").iloc[0]
    ok("task 1, missing values: gain, standard error and rule of one run from the fold scores", abs(row["gain_ap"] - d.mean()) < 1e-12 and abs(row["se_ap"] - d.std(ddof=1) / np.sqrt(5)) < 1e-12
       and bool(row["worse_by_rule"]) == bool((d < 0).sum() >= 4 and -d.mean() > d.std(ddof=1) / np.sqrt(5)), f"gain {d.mean():+.4f}")

    # 16 — undersampling to 1 : 1 for fold 0 outside the notebook; the uncorrected model at two thresholds from the saved out-of-fold predictions of Phase 11
    from imblearn.under_sampling import RandomUnderSampler
    prep = make_preprocessor(BASELINE_KINDS, scale=True).fit(X.loc[tr])
    Zs, ys = RandomUnderSampler(sampling_strategy=1.0, random_state=42).fit_resample(prep.transform(X.loc[tr]), y[tr])
    p = lr().fit(Zs, ys).predict_proba(prep.transform(X.loc[va]))[:, 1]
    fs = pd.read_csv(TABLES / "mod16_fold_scores.csv")
    saved = fs.query("method == 'rus_1to1' and model == 'Logistic regression' and fold == 0").iloc[0]
    ok("task 1, imbalance: undersampling to 1 : 1 again, fold 0, logistic regression", abs(average_precision_score(y[va], p) - saved["ap"]) < 1e-9 and abs(ys.mean() - 0.5) < 1e-12, f"AP {saved['ap']:.4f}")
    ok("task 1, imbalance: observed / expected of that run", abs(y[va].mean() / p.mean() - saved["oe"]) < 1e-9, f"{saved['oe']:.3f}")
    oof = pd.read_csv(ROOT / "data" / "processed" / "model_oof.csv.gz")
    assert (oof["encounter_id"].to_numpy() == dev.cohort["encounter_id"].to_numpy()).all()
    for k in range(5):
        v, t = (oof["fold"] == k).to_numpy(), (oof["fold"] != k).to_numpy()
        flag = oof.loc[v, "lgbm_A"].to_numpy() >= y[t].mean()
        row = fs.query("method == 'threshold' and model == 'LightGBM' and fold == @k").iloc[0]
        rec_, prec = (flag & (y[v] == 1)).sum() / y[v].sum(), (flag & (y[v] == 1)).sum() / flag.sum()
        assert abs(rec_ - row["recall"]) < 1e-9 and abs(prec - row["precision"]) < 1e-9 and abs(2 * rec_ * prec / (rec_ + prec) - row["f1"]) < 1e-9, k
    ok("task 1, imbalance: recall, precision and F1 at the moved threshold from the out-of-fold predictions of Phase 11", True, "five folds")
    parts = pd.read_csv(TABLES / "mod16_training_parts.csv")
    ok("task 1, imbalance: the validation parts keep the real readmission rate", np.allclose(parts["validation_positive_rate"], y.mean(), atol=1e-3), f"{y.mean():.4f}")

    # 17 — one payer group from the saved test predictions
    pred = pd.read_csv(ROOT / "data" / "processed" / "model_test_predictions.csv.gz").merge(RAW[["encounter_id", "payer_code"]], on="encounter_id")
    g = pred[pred["payer_code"] == "MC"]
    sub = pd.read_csv(TABLES / "mod17_payer_subgroups.csv").query("group == 'MC (Medicare)'").set_index("metric")["estimate"]
    ok("task 1, payer: ROC-AUC and observed / expected of the Medicare group", abs(roc_auc_score(g["y"], g["final"]) - sub["roc_auc"]) < 1e-12 and abs(g["y"].mean() / g["final"].mean() - sub["observed_over_expected"]) < 1e-12,
       f"ROC-AUC {sub['roc_auc']:.4f}, n = {len(g):,}")

    # 18 — the cohort and the two patient-history columns of the hazard runs
    hz = pd.read_csv(TABLES / "mod18_hazard_cost.csv").set_index("id")
    train_all = RAW[(SPLITS["split"] == "train").to_numpy()]
    ok("task 1, hazards: cohort with death and hospice kept", hz.loc["impossible_outcome", "encounters"] == len(train_all) and abs(hz.loc["impossible_outcome", "positive_rate"] - (train_all["readmitted"] == "<30").mean()) < 1e-12,
       f"{len(train_all):,} encounters")
    n_enc = RAW.groupby("patient_nbr")["encounter_id"].transform("size")
    last = RAW["encounter_id"] == RAW.groupby("patient_nbr")["encounter_id"].transform("max")
    cohort = RAW[~RAW["discharge_disposition_id"].isin(DEATH + HOSPICE)]
    auc = roc_auc_score((cohort["readmitted"] == "<30").astype(int), (~last[cohort.index]).astype(int))
    ok("task 1, hazards: 'not the last encounter of the patient' alone separates the readmissions", auc > 0.70 and n_enc.max() == 40, f"ROC-AUC of this one column {auc:.3f}")
    ok("task 1: the profile lists the inputs of the locked model", lock["candidates"][lock["final"]]["features"] == list(BASELINE_KINDS))


# --------------------------------------------------------------------------------------------------------------------
def admission_task(task: str) -> None:
    import tasks as T
    from features import BASELINE_KINDS, build_baseline, make_preprocessor

    folder, tab = ROOT / "models" / task, lambda n: pd.read_csv(ROOT / "reports" / task / "tables" / f"{n}.csv")
    lock = json.loads((folder / "locked_spec.json").read_text(encoding="utf-8"))
    rec = json.loads((folder / "test_unsealed.json").read_text(encoding="utf-8"))
    kind, final = lock["kind"], lock["final"]
    ok(f"{task}: lock unchanged, test part opened under it", sha(folder / "locked_spec.json") == (folder / "locked_spec.sha256").read_text().strip() == rec["lock_sha256"])
    pred_file = ROOT / rec["predictions"]
    ok(f"{task}: the saved predictions are those of the opening", sha(pred_file) == rec["predictions_sha256"])
    pred = pd.read_csv(pred_file)
    test_rows, train_rows = SPLITS[SPLITS["split"] == "test"], SPLITS[SPLITS["split"] == "train"]
    ok(f"{task}: predictions for every test encounter and for no other", (pred["encounter_id"].to_numpy() == test_rows["encounter_id"].to_numpy()).all()
       and not set(pred["patient_nbr"]) & set(train_rows["patient_nbr"]), f"{len(pred):,} encounters, {pred['patient_nbr'].nunique():,} patients")
    spec = lock["candidates"][final]
    ok(f"{task}: the final model uses the 11 admission columns only", spec["features"] == ADMISSION)
    raw_tr, raw_te = RAW[(SPLITS["split"] == "train").to_numpy()], RAW[(SPLITS["split"] == "test").to_numpy()]
    head = tab("test_headline").set_index(["item", "metric"])["estimate"]

    if kind == "regression":
        y_te = raw_te["time_in_hospital"].to_numpy().astype(float)
        ok(f"{task}: outcome of the predictions equals the raw column", (pred["y"].to_numpy() == y_te).all())
        trivial = np.median(raw_tr["time_in_hospital"])
        ok(f"{task}: trivial model = median of the training encounters, from the raw file", abs(mean_absolute_error(y_te, np.full(len(y_te), trivial)) - head[("trivial", "mae")]) < 1e-12,
           f"median {trivial:.0f} days, MAE {head[('trivial', 'mae')]:.4f}")
        ok(f"{task}: mean absolute error of the final model from the saved predictions", abs(mean_absolute_error(y_te, pred[final]) - head[(final, "mae")]) < 1e-12, f"{head[(final, 'mae')]:.4f} days")
        paired = tab("test_paired")
        d = paired[paired["item"].str.endswith("minus trivial")]["estimate"].iloc[0]
        ok(f"{task}: gain over the trivial model = difference of the two errors", abs(d - (head[("trivial", "mae")] - head[(final, "mae")])) < 1e-12, f"{d:.4f} days")
        g = raw_te["gender"].to_numpy() == "Female"
        sub = tab("test_subgroups").query("variable == 'gender' and group == 'Female' and metric == 'mae'")["estimate"].iloc[0]
        ok(f"{task}: error of one subgroup (women) by hand", abs(mean_absolute_error(y_te[g], pred[final].to_numpy()[g]) - sub) < 1e-12, f"{sub:.4f} days")
        y_tr = raw_tr["time_in_hospital"].to_numpy().astype(float)
    else:
        y_te = (raw_te["change"] == "Ch").to_numpy().astype(int)
        ok(f"{task}: outcome of the predictions equals the raw column", (pred["y"].to_numpy() == y_te).all())
        ok(f"{task}: trivial model has a ROC-AUC of 0.5 and predicts the training rate", head[("trivial", "roc_auc")] == 0.5 and np.allclose(pred["trivial"], (raw_tr["change"] == "Ch").mean()),
           f"training rate {(raw_tr['change'] == 'Ch').mean():.4f}")
        ok(f"{task}: ROC-AUC of the final model from the saved predictions", abs(roc_auc_score(y_te, pred[final]) - head[(final, "roc_auc")]) < 1e-12, f"{head[(final, 'roc_auc')]:.4f}")
        cal = tab("test_calibration").set_index("metric")["estimate"]
        ok(f"{task}: observed / expected by hand", abs(y_te.mean() / pred[final].mean() - cal["observed_over_expected"]) < 1e-12, f"{cal['observed_over_expected']:.4f}")
        g = raw_te["gender"].to_numpy() == "Female"
        sub = tab("test_subgroups").query("variable == 'gender' and group == 'Female' and metric == 'roc_auc'")["estimate"].iloc[0]
        ok(f"{task}: ROC-AUC of one subgroup (women) by hand", abs(roc_auc_score(y_te[g], pred[final].to_numpy()[g]) - sub) < 1e-12, f"{sub:.4f}")
        no_med = RAW["diabetesMed"] == "No"
        active = (RAW[[c for c in RAW.columns[24:47]]] != "No").sum(axis=1)
        ok(f"{task}: the label is fixed by the treatment columns (raw file)", (RAW.loc[no_med, "change"] == "No").all() and (RAW.loc[active >= 2, "change"] == "Ch").all(),
           f"no diabetes medication: 0% changed; two or more active drugs: 100% changed")
        y_tr = (raw_tr["change"] == "Ch").to_numpy().astype(int)

    # the final model fitted again with a pipeline written out here
    if spec["family"] == "lightgbm" and spec.get("missing_method", "own_level") == "own_level":
        from lightgbm import LGBMClassifier, LGBMRegressor
        Xtr, Xte = build_baseline(raw_tr.replace("?", np.nan).reset_index(drop=True))[ADMISSION], build_baseline(raw_te.replace("?", np.nan).reset_index(drop=True))[ADMISSION]
        kinds = {c: BASELINE_KINDS[c] for c in ADMISSION}
        prep = make_preprocessor(kinds, scale=False).fit(Xtr)
        model = (LGBMRegressor if kind == "regression" else LGBMClassifier)(**spec["params"]).fit(prep.transform(Xtr), y_tr)
        again = model.predict(prep.transform(Xte)) if kind == "regression" else model.predict_proba(prep.transform(Xte))[:, 1]
        ok(f"{task}: the final model fitted again outside the notebooks gives the saved predictions", np.abs(again - pred[final].to_numpy()).max() < 1e-9, f"largest difference {np.abs(again - pred[final].to_numpy()).max():.1e}")
    hz = tab("dev_hazard_cost").set_index("id")
    metric = "mae" if kind == "regression" else "roc_auc"
    cv = tab("dev_cv_summary").set_index("run")
    ok(f"{task}: the correct run of the hazard table is the selected candidate", abs(hz.loc["correct", metric] - cv.loc[cv["selected"], metric].iloc[0]) < 1e-9, f"{hz.loc['correct', metric]:.4f}")
    claims = tab("interpretation_claims")
    known = {p.stem for p in (ROOT / "reports" / task / "tables").glob("*.csv")}
    ok(f"{task}: every claim rests on a saved result table", all(b in known for basis in claims["basis"] for b in basis.split("; ")), f"{len(claims)} claims")


BLOCKS = {"shared": shared, "task1": task1, "task2": lambda: admission_task("task2_los"), "task3": lambda: admission_task("task3_medchange")}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(BLOCKS)
    for name in wanted:
        print(f"\n--- {name} ---")
        BLOCKS[name]()
    print(f"\n{len(PASSED)} checks passed")
