"""Feature-engineering pipeline for the Diabetes-130 30-day-readmission task.

Design rules (they are what keeps the pipeline leak-free):

1. **Stateless builders** (`build_features`, `build_baseline`) only look at the row itself - never at other encounters
   of the same patient - so they can safely run on the whole cohort before splitting.
2. **Stateful steps** (capping at a training quantile, imputers, scalers, rare-level pooling) live in a scikit-learn
   `ColumnTransformer` (`make_preprocessor`) that is fitted on the training folds only.
3. `assert_no_leakage` refuses identifiers, the original label and patient-history columns (`pt_*`) in any feature matrix.
4. The 20% test split is **sealed**: `ModelData.subset("test")` raises unless it is unsealed explicitly.

Every engineered feature is registered with its definition, source columns, clinical rationale and the step of the
feature-engineering plan it belongs to; `feature_dictionary()` returns that registry as a table.

Run `python src/features.py` for the self-test.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eda_helpers import (AGE_ORDER, CANNOT_RETURN, CODE_COLS, DIAG_COLS, ID_COLS, MED_COLS, NUM_COLS, ROOT, TARGET,
                         TIMING, icd9_3digit, icd9_group, load_raw)

PROCESSED_DIR = ROOT / "data" / "processed"
SEED = 42

# --------------------------------------------------------------------------------------------------------------------
# 1. Cohort, leakage guard, splits
# --------------------------------------------------------------------------------------------------------------------
FORBIDDEN_EXACT = set(ID_COLS) | {TARGET, "readmit_30", "readmit_any"}
FORBIDDEN_TOKENS = ("pt_", "readmit", "encounter_id", "patient_nbr")


class LeakageError(ValueError):
    """Raised when a forbidden column (identifier, label, patient-history aggregate) reaches a feature matrix."""


def assert_no_leakage(columns) -> None:
    bad = [c for c in map(str, columns) if c in FORBIDDEN_EXACT or any(t in c for t in FORBIDDEN_TOKENS)]
    if bad:
        raise LeakageError(f"forbidden columns in the feature matrix: {bad}")


def load_cohort() -> pd.DataFrame:
    """Modelling cohort: raw encounters, '?' -> NaN, died/hospice discharges removed, binary target `readmit_30`.
    (No patient-history columns are created here - that is deliberate.)"""
    df = load_raw().replace("?", np.nan)
    df = df.loc[~df["discharge_disposition_id"].isin(CANNOT_RETURN)].reset_index(drop=True)
    df["readmit_30"] = (df[TARGET] == "<30").astype(int)
    return df


def first_encounter_mask(cohort: pd.DataFrame) -> pd.Series:
    """Rows that are the first encounter of their patient (lowest encounter_id; the data has no dates).
    Used ONLY to build the sensitivity cohort, never as a feature."""
    return cohort["encounter_id"] == cohort.groupby("patient_nbr")["encounter_id"].transform("min")


def group_stratified_folds(groups, y, n_folds: int, seed: int) -> np.ndarray:
    """Assign every group (patient) to one of `n_folds` folds so that (a) no patient is split across folds and
    (b) rows and positives are balanced across folds. Greedy: largest patients first, each goes to the emptiest fold.
    Same guarantees as scikit-learn's StratifiedGroupKFold, which needs ~110 s for 71,000 patients (this takes ~1 s)."""
    g = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y)}).groupby("g")["y"].agg(["size", "sum"])
    order = g.sample(frac=1, random_state=seed).sort_values("size", ascending=False, kind="stable")   # random among ties
    rows_t, pos_t = g["size"].sum() / n_folds, max(g["sum"].sum() / n_folds, 1.0)
    fill_r, fill_p = np.zeros(n_folds), np.zeros(n_folds)
    tie = np.random.default_rng(seed).uniform(0, 1e-9, (len(order), n_folds))
    sizes, pos = order["size"].to_numpy(), order["sum"].to_numpy()
    fold_of = np.empty(len(order), dtype=int)
    for i in range(len(order)):
        a, b = fill_r / rows_t, fill_p / pos_t                       # how full each fold is (1.0 = on target)
        dr, dp = sizes[i] / rows_t, pos[i] / pos_t
        k = int(np.argmin(dr * (2 * a + dr - 2) + dp * (2 * b + dp - 2) + tie[i]))   # change in squared imbalance if added to fold k
        fold_of[i] = k
        fill_r[k] += sizes[i]
        fill_p[k] += pos[i]
    return pd.Series(np.asarray(groups)).map(pd.Series(fold_of, index=order.index)).to_numpy()


def make_splits(cohort: pd.DataFrame, seed: int = SEED, n_folds: int = 5) -> pd.DataFrame:
    """Patient-level, outcome-stratified split: 80% train / 20% test (sealed), and `n_folds` grouped CV folds inside train.
    Returns encounter_id, patient_nbr, split ('train'/'test'), fold (0..n_folds-1 for train, -1 for test)."""
    y, groups = cohort["readmit_30"].to_numpy(), cohort["patient_nbr"].to_numpy()
    outer = group_stratified_folds(groups, y, 5, seed)
    test = outer == 0                                                   # one of five equal parts = 20%
    split = np.where(test, "test", "train").astype(object)
    fold = np.full(len(cohort), -1, dtype=int)
    tr_idx = np.flatnonzero(~test)
    fold[tr_idx] = group_stratified_folds(groups[tr_idx], y[tr_idx], n_folds, seed + 1)
    return pd.DataFrame({"encounter_id": cohort["encounter_id"].to_numpy(), "patient_nbr": groups,
                         "split": split, "fold": fold})


# --------------------------------------------------------------------------------------------------------------------
# 2. Feature registry + stateless builders
# --------------------------------------------------------------------------------------------------------------------
REGISTRY: dict[str, dict] = {}
_RANK = {"At admission": 0, "During the stay": 1, "At discharge": 2}
_COL_TIMING = {c: t for t, cols in TIMING.items() for c in cols if t in _RANK}


def _available_at(sources) -> str:
    ranks = [_RANK[_COL_TIMING[c]] for c in sources if c in _COL_TIMING]
    return [k for k, v in _RANK.items() if v == max(ranks, default=2)][0]


class _Builder:
    """Collects features and registers their metadata."""

    def __init__(self, index):
        self.index, self.cols = index, {}

    def add(self, name, values, kind, block, step, sources, definition, rationale):
        assert name not in self.cols, f"duplicate feature {name}"
        s = values if isinstance(values, pd.Series) else pd.Series(values, index=self.index)
        s = s.astype(object) if kind == "categorical" else (s.astype(int) if kind == "binary" else s.astype(float))
        self.cols[name] = s
        REGISTRY[name] = {"feature": name, "kind": kind, "block": block, "plan_steps": step,
                          "source_columns": ", ".join(sources), "definition": definition,
                          "clinical_rationale": rationale, "available_at": _available_at(sources)}

    def __getitem__(self, name):
        return self.cols[name]


# ---- documented groupings --------------------------------------------------------------------------------------------
ADMISSION_TYPE_GRP = {1: "Emergency", 7: "Emergency", 2: "Urgent", 3: "Elective"}               # else Other/Unknown
SOURCE_GRP = {**{k: "Referral" for k in (1, 2, 3)}, 7: "Emergency room",
              **{k: "Transfer" for k in (4, 5, 6, 10, 18, 19, 22, 25, 26)},
              **{k: "Unknown" for k in (9, 15, 17, 20, 21)}}                                     # else Other (birth, police)
DISCHARGE_GRP = {1: "Home", 6: "Home health", 8: "Home health", 3: "SNF/ICF", 4: "SNF/ICF", 24: "SNF/ICF",
                 7: "Left AMA", 18: "Unknown", 25: "Unknown", 26: "Unknown"}                    # else Other facility
COMMON_DRUGS = ["insulin", "metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "glimepiride", "repaglinide"]
DRUG_CLASSES = {
    "biguanide": ["metformin", "glyburide-metformin", "glipizide-metformin", "metformin-rosiglitazone", "metformin-pioglitazone"],
    "sulfonylurea": ["glimepiride", "glipizide", "glyburide", "tolbutamide", "tolazamide", "chlorpropamide", "acetohexamide",
                     "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone"],
    "tzd": ["pioglitazone", "rosiglitazone", "troglitazone", "glimepiride-pioglitazone", "metformin-rosiglitazone",
            "metformin-pioglitazone"],
    "meglitinide": ["repaglinide", "nateglinide"],
    "agi": ["acarbose", "miglitol"],                                                           # alpha-glucosidase inhibitors
}
# ICD-9-CM ranges [lo, hi) on the numeric part of the code; V.. / E.. codes never match.
DX_RULES = {
    "diabetes": (250, 251), "diabetes_complicated": (250.1, 251), "cardiovascular": (390, 460), "heart_failure": (428, 429),
    "ischemic_heart": (410, 415), "hypertension": (401, 406), "cerebrovascular": (430, 439), "renal": (580, 590),
    "chronic_respiratory": (490, 497), "neoplasm": (140, 240), "obesity": (278.0, 278.1),
}
# unsupervised cut-offs (no outcome information): 20 medications and 57 lab procedures are the 75th percentiles of the cohort;
# 7 days and 9 diagnoses are fixed round numbers (they flag about 21% and 48% of the encounters)
P75_MEDS, P75_LABS, LONG_STAY_DAYS, DX_CAP = 20, 57, 7, 9
INP_CAP, EM_CAP, OUT_CAP = 5, 4, 5                                                               # caps used inside interactions
RARE = "(rare)"


def clean_dx(s: pd.Series) -> pd.Series:
    """Step 34: standardise a diagnosis column - strip blanks, upper-case V/E codes, keep missing as NaN."""
    out = s.astype("string").str.strip().str.upper()
    return out.mask(out.isin(["", "?"]))


def _family(clean: pd.Series) -> pd.Series:
    """ICD-9 disease family per code; looks each distinct code up once (fast), missing -> 'Missing'."""
    lookup = {code: icd9_group(code) for code in clean.dropna().unique()}
    return clean.astype(object).map(lookup).fillna("Missing")


def _in_range(num: pd.Series, lo: float, hi: float) -> pd.Series:
    return (num >= lo) & (num < hi)


def _block_base(b: _Builder, c: pd.DataFrame) -> None:
    blk = "base"
    for col in NUM_COLS:
        b.add(col, c[col], "numeric", blk, "15", [col], f"{col} as recorded (count / days).",
              "Basic stay and utilisation counts; capped at the training 99.5th percentile inside the pipeline.")
    age_ord = c["age"].map({a: i for i, a in enumerate(AGE_ORDER)})
    b.add("age_ord", age_ord, "ordinal", blk, "26", ["age"], "Age band as an ordered integer 0 ([0-10)) ... 9 ([90-100)).",
          "Age is ordinal; the ordered code keeps the gradient and works for linear and tree models.")
    b.add("age_mid", 5 + 10 * age_ord, "numeric", blk, "26", ["age"], "Mid-point of the age band in years (5, 15, ..., 95).",
          "Approximate age in years for interactions and for models that need a metric scale.")
    gender = c["gender"].where(c["gender"].isin(["Female", "Male"]), "Unknown")
    b.add("gender", gender, "categorical", blk, "24", ["gender"], "Female / Male / Unknown (the 3 'Unknown/Invalid' rows are kept).",
          "Unknown is an explicit level, not a dropped row; rare-level pooling handles its tiny size.")
    b.add("race", c["race"].fillna("Missing"), "categorical", blk, "25", ["race"], "Race with '?' kept as its own level 'Missing'.",
          "Missingness of race is informative (lower readmission rate in the EDA) and imputing race is not appropriate.")
    b.add("payer_code", c["payer_code"].fillna("Missing"), "categorical", blk, "12", ["payer_code"],
          "Payer code with '?' as 'Missing'; rare payers are pooled by the encoder.", "Insurance type proxies access to follow-up care.")
    b.add("medical_specialty", c["medical_specialty"].fillna("Missing"), "categorical", blk, "12", ["medical_specialty"],
          "Admitting specialty with '?' as 'Missing'; rare specialties are pooled by the encoder.",
          "Specialty reflects the clinical pathway; 49% missing, so 'Missing' is a level in its own right.")
    b.add("admission_type_grp", c["admission_type_id"].map(ADMISSION_TYPE_GRP).fillna("Other/Unknown"), "categorical", blk, "27",
          ["admission_type_id"], "Emergency (incl. trauma) / Urgent / Elective / Other-Unknown.",
          "Merges codes with the same meaning (NULL / Not Available / Not Mapped) and separates acuity of admission.")
    b.add("admission_source_grp", c["admission_source_id"].map(SOURCE_GRP).fillna("Other"), "categorical", blk, "29",
          ["admission_source_id"], "Referral / Emergency room / Transfer from another facility / Unknown / Other.",
          "Where the patient came from; transfers and ER arrivals differ in baseline risk.")
    b.add("discharge_grp", c["discharge_disposition_id"].map(DISCHARGE_GRP).fillna("Other facility"), "categorical", blk, "28",
          ["discharge_disposition_id"], "Home / Home health / SNF-ICF / Other facility / Left AMA / Unknown.",
          "Destination after discharge is the strongest hospitalisation signal in the EDA (rehab/transfers ~2x the home rate).")
    a1c = c["A1Cresult"].map({"None": "Not measured", "Norm": "Normal", ">7": ">7", ">8": ">8"})
    b.add("a1c_status", a1c, "categorical", blk, "31", ["A1Cresult"], "HbA1c: Not measured / Normal / >7 / >8.",
          "'None' means the test was not ordered - a meaningful category, not missing information.")
    glu = c["max_glu_serum"].map({"None": "Not measured", "Norm": "Normal", ">200": ">200", ">300": ">300"})
    b.add("glucose_status", glu, "categorical", blk, "31", ["max_glu_serum"], "Serum glucose: Not measured / Normal / >200 / >300.",
          "Same logic as HbA1c.")
    for name, mask, src, text in [
        ("a1c_measured", c["A1Cresult"] != "None", "A1Cresult", "HbA1c was measured (1) or not (0)."),
        ("a1c_gt7", c["A1Cresult"].isin([">7", ">8"]), "A1Cresult", "HbA1c above 7% (includes >8)."),
        ("a1c_gt8", c["A1Cresult"] == ">8", "A1Cresult", "HbA1c above 8%."),
        ("glu_measured", c["max_glu_serum"] != "None", "max_glu_serum", "Serum glucose was measured."),
        ("glu_gt200", c["max_glu_serum"].isin([">200", ">300"]), "max_glu_serum", "Serum glucose above 200 mg/dL."),
        ("glu_gt300", c["max_glu_serum"] == ">300", "max_glu_serum", "Serum glucose above 300 mg/dL."),
    ]:
        b.add(name, mask, "binary", blk, "31", [src], text, "Separates 'not tested' from poor control; nested thresholds avoid mixing the two.")
    b.add("change_bin", c["change"] == "Ch", "binary", blk, "30", ["change"], "1 if any diabetes medication was changed (dose or drug).",
          "Treatment instability around discharge.")
    b.add("diabetes_med_bin", c["diabetesMed"] == "Yes", "binary", blk, "30", ["diabetesMed"], "1 if any diabetes medication was prescribed.",
          "Marks patients on pharmacological treatment (fully derivable from the drug columns).")
    for name, mask, src, text in [
        ("payer_missing", c["payer_code"].isna(), "payer_code", "payer_code was '?'."),
        ("specialty_missing", c["medical_specialty"].isna(), "medical_specialty", "medical_specialty was '?'."),
        ("race_missing", c["race"].isna(), "race", "race was '?'."),
        ("diag2_missing", c["diag_2"].isna(), "diag_2", "No secondary diagnosis recorded."),
        ("diag3_missing", c["diag_3"].isna(), "diag_3", "No additional diagnosis recorded."),
        ("weight_recorded", c["weight"].notna(), "weight", "A weight band was recorded (only ~3% of rows)."),
    ]:
        b.add(name, mask, "binary", blk, "13", [src], text, "Missingness indicator: missing is informative and differs between patient groups.")
    for k in (1, 2, 3):
        fam = _family(clean_dx(c[f"diag_{k}"]))
        b.add(f"dx{k}_family", fam, "categorical", blk, "35-37", [f"diag_{k}"],
              f"ICD-9 disease family of diag_{k} (circulatory, respiratory, diabetes, ...).",
              "Hundreds of raw codes collapse into 10 clinically meaningful families.")
    for d in COMMON_DRUGS:
        b.add(f"med_{d}", c[d], "categorical", blk, "45", [d], f"{d}: No / Steady / Up / Down during the stay.",
              "The commonly used drugs keep their own dose-status; rare drugs enter only through counts.")


def _block_utilization(b: _Builder, c: pd.DataFrame) -> None:
    blk, src = "utilization", ["number_outpatient", "number_emergency", "number_inpatient"]
    inp, em, out = c["number_inpatient"], c["number_emergency"], c["number_outpatient"]
    total = inp + em + out
    b.add("prior_visits_total", total, "numeric", blk, "18", src, "Inpatient + emergency + outpatient visits in the previous year.",
          "Overall healthcare use; 55% of encounters had none.")
    b.add("any_prior_inpatient", inp >= 1, "binary", blk, "20", ["number_inpatient"], "At least one inpatient stay in the previous year.",
          "Strongest single signal in the EDA (8.4% vs 12.9%+ readmission).")
    b.add("prior_inpatient_3plus", inp >= 3, "binary", blk, "20", ["number_inpatient"], "Three or more inpatient stays in the previous year.",
          "Heavy hospital use: ~26% readmission in the EDA.")
    b.add("any_prior_emergency", em >= 1, "binary", blk, "19", ["number_emergency"], "At least one emergency visit in the previous year.",
          "Acute-care reliance.")
    b.add("prior_emergency_2plus", em >= 2, "binary", blk, "19", ["number_emergency"], "Two or more emergency visits in the previous year.",
          "Frequent emergency use.")
    b.add("any_prior_outpatient", out >= 1, "binary", blk, "18", ["number_outpatient"], "At least one outpatient visit in the previous year.",
          "Engagement with ambulatory care.")
    for name, s, col in [("log_number_inpatient", inp, "number_inpatient"), ("log_number_emergency", em, "number_emergency"),
                         ("log_number_outpatient", out, "number_outpatient"), ("log_prior_visits_total", total, "prior_visits_total")]:
        b.add(name, np.log1p(s), "numeric", blk, "17", src, f"log(1 + {col}).",
              "Counts are extremely right-skewed (skew up to 23); the log tames the tail for linear models.")
    share = (em / total.where(total > 0)).fillna(0)
    b.add("prior_emergency_share", share, "numeric", blk, "19", src, "Emergency visits as a share of all prior visits (0 if none).",
          "Distinguishes planned from acute-care utilisation patterns.")


def _block_complexity(b: _Builder, c: pd.DataFrame) -> None:
    blk = "complexity"
    los = c["time_in_hospital"]
    b.add("labs_per_day", c["num_lab_procedures"] / los, "numeric", blk, "22", ["num_lab_procedures", "time_in_hospital"],
          "Lab procedures divided by length of stay.", "Diagnostic intensity independent of how long the patient stayed.")
    b.add("procedures_per_day", c["num_procedures"] / los, "numeric", blk, "22", ["num_procedures", "time_in_hospital"],
          "Non-lab procedures divided by length of stay.", "Procedural intensity.")
    b.add("meds_per_day", c["num_medications"] / los, "numeric", blk, "21", ["num_medications", "time_in_hospital"],
          "Distinct medications divided by length of stay.", "Medication intensity.")
    flags = {
        "any_procedure": (c["num_procedures"] >= 1, ["num_procedures"], "At least one non-lab procedure.", "Surgical / interventional stay."),
        "many_meds": (c["num_medications"] >= P75_MEDS, ["num_medications"], f"{P75_MEDS}+ distinct medications (75th percentile).", "Polypharmacy."),
        "many_labs": (c["num_lab_procedures"] >= P75_LABS, ["num_lab_procedures"], f"{P75_LABS}+ lab procedures (75th percentile).", "Heavy work-up."),
        "long_stay": (los >= LONG_STAY_DAYS, ["time_in_hospital"], f"Stay of {LONG_STAY_DAYS}+ days.", "Prolonged stay marks severity."),
        "diagnoses_at_cap": (c["number_diagnoses"] >= DX_CAP, ["number_diagnoses"], f"{DX_CAP}+ diagnoses entered.",
                             "The EDA showed a spike at 9 that looks like a recording limit; the flag captures 'at the cap' explicitly."),
    }
    for name, (mask, src, text, why) in flags.items():
        b.add(name, mask, "binary", blk, "22", src, text, why)
    score = sum(b[k] for k in flags)
    b.add("complexity_score", score, "ordinal", blk, "22", ["num_procedures", "num_medications", "num_lab_procedures", "time_in_hospital",
          "number_diagnoses"], "Number of complexity flags present (0-5): any procedure, many meds, many labs, long stay, diagnoses at cap.",
          "Simple, rule-based clinical-complexity score (no outcome information used).")


def _dx_matrix(c: pd.DataFrame) -> pd.DataFrame:
    # plain float64 (NaN for V/E codes and missing), not the nullable Float64 - comparisons then give False, never <NA>
    return pd.DataFrame({k: pd.to_numeric(clean_dx(c[f"diag_{k}"]), errors="coerce").astype("float64") for k in (1, 2, 3)},
                        index=c.index)


def _block_diagnosis(b: _Builder, c: pd.DataFrame) -> None:
    blk, src = "diagnosis", DIAG_COLS
    num = _dx_matrix(c)
    ind = {}
    texts = {"diabetes": "Any ICD-9 250.xx code among diag_1-3.", "diabetes_complicated": "Any 250.1x-250.9x code (diabetes with complications).",
             "cardiovascular": "Any circulatory-system code 390-459.", "heart_failure": "Any code 428 (heart failure).",
             "ischemic_heart": "Any code 410-414 (ischaemic heart disease, MI).", "hypertension": "Any code 401-405.",
             "cerebrovascular": "Any code 430-438 (stroke and related).", "renal": "Any code 580-589 (kidney disease, incl. acute and chronic failure).",
             "chronic_respiratory": "Any code 490-496 (chronic bronchitis, emphysema, asthma, COPD).", "neoplasm": "Any neoplasm code 140-239.",
             "obesity": "Any code 278.0x (obesity)."}
    why = {"diabetes": "Diabetes is coded in a minority of diagnoses despite the cohort; marks diabetes-centred stays.",
           "diabetes_complicated": "Complications signal longer disease duration and worse control.",
           "cardiovascular": "Most common comorbidity family (30% of primary diagnoses).", "heart_failure": "A classic high-readmission condition.",
           "ischemic_heart": "Frequent comorbidity with high acute-care use.", "hypertension": "Very common; marks cardiovascular risk.",
           "cerebrovascular": "Stroke had the highest primary-diagnosis readmission rate in the EDA.",
           "renal": "Kidney disease complicates medication and glycaemic control.",
           "chronic_respiratory": "Chronic lung disease drives readmissions.", "neoplasm": "Cancer care leads to repeated admissions.",
           "obesity": "Metabolic comorbidity."}
    for name, (lo, hi) in DX_RULES.items():
        ind[name] = np.logical_or.reduce([_in_range(num[k], lo, hi).to_numpy() for k in (1, 2, 3)])
        b.add(f"dx_{name}", pd.Series(ind[name], index=c.index), "binary", blk,
              "38-41" if name in ("diabetes", "diabetes_complicated") else "39-41", src, texts[name], why[name])
    major = ["heart_failure", "ischemic_heart", "cerebrovascular", "renal", "chronic_respiratory", "neoplasm", "diabetes_complicated"]
    count = sum(b[f"dx_{m}"] for m in major)
    b.add("comorbidity_count", count, "ordinal", blk, "42", src,
          "Number of major comorbidities among: heart failure, ischaemic heart, cerebrovascular, renal, chronic respiratory, neoplasm, complicated diabetes (0-7).",
          "Charlson-style burden count from the three recorded diagnoses.")
    f1, f2, f3 = (b[f"dx{k}_family"] for k in (1, 2, 3))
    n_fam = ((f1 != "Missing").astype(int) + ((f2 != "Missing") & (f2 != f1)).astype(int)
             + ((f3 != "Missing") & (f3 != f1) & (f3 != f2)).astype(int))          # distinct non-missing families (vectorised)
    b.add("n_dx_families", n_fam, "ordinal", blk, "37", src,
          "Number of distinct disease families among diag_1-3 (0-3).", "Breadth of illness across body systems.")
    b.add("dx1_is_diabetes", b["dx1_family"] == "Diabetes", "binary", blk, "36", ["diag_1"], "Primary diagnosis is a diabetes code.",
          "Diabetes-focused admissions are managed differently (and get more HbA1c testing).")
    b.add("dx_diabetes_cvd", b["dx_diabetes"] & b["dx_cardiovascular"].astype(bool), "binary", blk, "43", src, "Diabetes together with cardiovascular disease.",
          "Common high-risk combination.")
    b.add("dx_diabetes_renal", b["dx_diabetes"] & b["dx_renal"].astype(bool), "binary", blk, "43", src, "Diabetes together with kidney disease.",
          "Diabetic nephropathy pathway.")
    b.add("dx_cardiorenal", b["dx_cardiovascular"] & b["dx_renal"].astype(bool), "binary", blk, "43", src, "Cardiovascular and kidney disease together.",
          "Cardio-renal syndrome carries a high readmission risk.")
    b.add("dx_multimorbid", count >= 3, "binary", blk, "43", src, "Three or more major comorbidities.", "Multimorbidity flag.")


def _block_medication(b: _Builder, c: pd.DataFrame) -> None:
    blk = "medication"
    status = c[MED_COLS]
    active = status != "No"
    b.add("n_active_meds", active.sum(axis=1), "ordinal", blk, "46-47", MED_COLS, "Number of diabetes drug columns that are active (Steady, Up or Down).",
          "Treatment breadth (0-7 in practice).")
    b.add("n_meds_up", (status == "Up").sum(axis=1), "ordinal", blk, "48", MED_COLS, "Number of drugs whose dose was increased.", "Escalation of therapy.")
    b.add("n_meds_down", (status == "Down").sum(axis=1), "ordinal", blk, "49", MED_COLS, "Number of drugs whose dose was decreased.", "De-escalation of therapy.")
    b.add("n_meds_steady", (status == "Steady").sum(axis=1), "ordinal", blk, "46", MED_COLS, "Number of drugs continued at a steady dose.", "Stable regimen.")
    b.add("n_dose_changes", b["n_meds_up"] + b["n_meds_down"], "ordinal", blk, "48-49", MED_COLS, "Drugs with an increased or decreased dose.",
          "Overall treatment instability.")
    classes = {k: active[v].any(axis=1) for k, v in DRUG_CLASSES.items()}
    ins = active["insulin"]
    for k, v in classes.items():
        b.add(f"cls_{k}", v, "binary", blk, "47", DRUG_CLASSES[k],
              f"Any {k.replace('agi', 'alpha-glucosidase inhibitor')} drug active (includes combination pills).", "Drug-class exposure.")
    b.add("on_insulin", ins, "binary", blk, "50", ["insulin"], "Insulin active (Steady, Up or Down).", "Insulin therapy marks more advanced disease.")
    b.add("insulin_up", c["insulin"] == "Up", "binary", blk, "51", ["insulin"], "Insulin dose increased.", "Glycaemia worsened during the stay.")
    b.add("insulin_down", c["insulin"] == "Down", "binary", blk, "51", ["insulin"], "Insulin dose decreased.", "Often hypoglycaemia risk or improved intake.")
    b.add("insulin_changed", c["insulin"].isin(["Up", "Down"]), "binary", blk, "51", ["insulin"], "Insulin dose changed (up or down).",
          "Insulin adjustment was linked to higher readmission in the EDA.")
    oral_cols = [d for d in MED_COLS if d != "insulin"]
    oral = active[oral_cols].any(axis=1)
    b.add("on_oral_agent", oral, "binary", blk, "52", oral_cols, "Any non-insulin diabetes drug active.", "Oral / non-insulin therapy.")
    b.add("insulin_plus_oral", ins & oral, "binary", blk, "53", MED_COLS, "Insulin together with an oral agent.", "Combination therapy = more complex regimen.")
    n_classes = ins.astype(int) + sum(v.astype(int) for v in classes.values())
    b.add("n_drug_classes", n_classes, "ordinal", blk, "47", MED_COLS, "Number of distinct diabetes drug classes active (insulin counted as a class).",
          "Regimen breadth independent of brand.")
    b.add("polytherapy", n_classes >= 3, "binary", blk, "53", MED_COLS, "Three or more drug classes active.", "Complex regimen.")
    b.add("regimen_complexity", n_classes + (b["n_dose_changes"] > 0), "ordinal", blk, "53", MED_COLS,
          "Number of drug classes plus 1 if any dose changed.", "Combines breadth and instability of therapy.")


def _block_interactions(b: _Builder, c: pd.DataFrame) -> None:
    blk = "interaction"
    inp, em = np.minimum(c["number_inpatient"], INP_CAP), np.minimum(c["number_emergency"], EM_CAP)
    b.add("ix_age_x_inpatient", b["age_ord"] * inp, "numeric", blk, "55", ["age", "number_inpatient"],
          f"age_ord x min(number_inpatient, {INP_CAP}).", "The EDA found a steeper prior-stay gradient in younger patients.")
    b.add("ix_age_x_any_inpatient", b["age_ord"] * b["any_prior_inpatient"], "numeric", blk, "55", ["age", "number_inpatient"],
          "age_ord x any prior inpatient stay.", "Same interaction in its simplest form.")
    b.add("ix_los_x_complexity", c["time_in_hospital"] * b["complexity_score"], "numeric", blk, "56", ["time_in_hospital", "num_procedures",
          "num_medications", "num_lab_procedures", "number_diagnoses"], "Length of stay x complexity score.", "Long stays are only worrying when care was complex.")
    b.add("ix_emergency_x_inpatient", em * inp, "numeric", blk, "57", ["number_emergency", "number_inpatient"],
          f"min(number_emergency, {EM_CAP}) x min(number_inpatient, {INP_CAP}).", "Combined acute-care intensity.")
    b.add("ix_em_and_inp", (c["number_emergency"] >= 1) & (c["number_inpatient"] >= 1), "binary", blk, "57", ["number_emergency", "number_inpatient"],
          "Both an emergency visit and an inpatient stay in the previous year.", "The top-risk subgroup scan in the EDA was defined by this overlap.")
    b.add("ix_insulin_x_a1c_gt7", b["on_insulin"] * b["a1c_gt7"], "binary", blk, "58", ["insulin", "A1Cresult"], "On insulin and HbA1c above 7%.",
          "Insulin-treated patients with poor control.")
    b.add("ix_insulinchg_x_a1c_measured", b["insulin_changed"] * b["a1c_measured"], "binary", blk, "58", ["insulin", "A1Cresult"],
          "Insulin dose changed and HbA1c measured.", "Dose changes guided by a measurement vs. made without one.")
    b.add("ix_diabetesdx_x_insulin", b["dx_diabetes"] * b["on_insulin"], "binary", blk, "59", DIAG_COLS + ["insulin"],
          "Diabetes diagnosis coded and insulin active.", "Diagnosis x treatment: diabetes-centred insulin-treated stays.")
    b.add("ix_cvd_x_meds", b["dx_cardiovascular"] * b["n_active_meds"], "numeric", blk, "59", DIAG_COLS + MED_COLS,
          "Cardiovascular disease x number of active diabetes drugs.", "Cardiac patients on intensive diabetes regimens.")
    b.add("ix_nonhome_x_inpatient", (b["discharge_grp"] != "Home") * b["any_prior_inpatient"], "binary", blk, "55", ["discharge_disposition_id", "number_inpatient"],
          "Discharged somewhere other than home and had a prior inpatient stay.", "Prior admissions x discharge destination.")
    level = pd.Series(0, index=c.index)
    level = level.mask(c["number_inpatient"] + c["number_emergency"] + c["number_outpatient"] >= 1, 1)
    level = level.mask((c["number_inpatient"] >= 1) | (c["number_emergency"] >= 2), 2)
    level = level.mask((c["number_inpatient"] >= 3) | ((c["number_inpatient"] >= 1) & (c["number_emergency"] >= 1)), 3)
    b.add("util_risk_level", level, "ordinal", blk, "60", ["number_inpatient", "number_emergency", "number_outpatient"],
          "0 no prior visit; 1 any visit; 2 inpatient >=1 or emergency >=2; 3 inpatient >=3 or both inpatient and emergency.",
          "Rule-based healthcare-utilisation risk level (thresholds are conventional counts, not fitted to the outcome).")
    b.add("patient_complexity_score", b["comorbidity_count"] + b["complexity_score"] + b["n_drug_classes"] + level, "ordinal", blk, "61",
          ["number_inpatient", "number_emergency", "number_outpatient", "num_procedures", "num_medications", "num_lab_procedures",
           "time_in_hospital", "number_diagnoses"] + DIAG_COLS + MED_COLS,
          "comorbidity_count + complexity_score + n_drug_classes + util_risk_level (unweighted integer sum).",
          "One clinically readable patient-complexity score; whether it adds information is tested in step 62.")


def build_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """All engineered features, row by row (stateless, deterministic). Index = cohort index."""
    b = _Builder(cohort.index)
    _block_base(b, cohort)
    _block_utilization(b, cohort)
    _block_complexity(b, cohort)
    _block_diagnosis(b, cohort)
    _block_medication(b, cohort)
    _block_interactions(b, cohort)
    X = pd.DataFrame(b.cols, index=cohort.index)
    assert_no_leakage(X.columns)
    return X


# raw baseline (set A): every original predictor column with minimal cleaning, no engineering --------------------------
BASELINE_CAT = (["race", "gender", "age", "weight", "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult", "change", "diabetesMed"]
                + MED_COLS + CODE_COLS + DIAG_COLS)
BASELINE_KINDS = {**{c: "numeric" for c in NUM_COLS}, **{c: "categorical" for c in BASELINE_CAT}}


def build_baseline(cohort: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=cohort.index)
    for col in NUM_COLS:
        X[col] = cohort[col].astype(float)
    for col in BASELINE_CAT:
        s = cohort[col].map(icd9_3digit) if col in DIAG_COLS else cohort[col]
        X[col] = s.astype(object).where(s.notna(), "Missing").astype(str).astype(object)
    assert_no_leakage(X.columns)
    return X


# --------------------------------------------------------------------------------------------------------------------
# 3. Feature sets and the registry as a table
# --------------------------------------------------------------------------------------------------------------------
def _ensure_registry() -> None:
    if not REGISTRY:
        build_features(load_cohort().head(300))


def feature_blocks() -> dict[str, list[str]]:
    _ensure_registry()
    blocks: dict[str, list[str]] = {}
    for name, meta in REGISTRY.items():
        blocks.setdefault(meta["block"], []).append(name)
    return blocks


def feature_set(name: str) -> list[str]:
    """B_cleaned = base | C_engineered = base+utilization+complexity+diagnosis+medication | D_interactions = C + interactions."""
    blocks = feature_blocks()
    c = sum((blocks[k] for k in ("base", "utilization", "complexity", "diagnosis", "medication")), [])
    sets = {"B_cleaned": blocks["base"], "C_engineered": c, "D_interactions": c + blocks["interaction"]}
    if name == "E_selected":                      # frozen by notebook fe_08 (training data only) into feature_sets.json
        import json
        return list(json.loads((PROCESSED_DIR / "feature_sets.json").read_text())["E_selected"])
    return list(sets[name])


def feature_kinds(columns) -> dict[str, str]:
    _ensure_registry()
    return {c: REGISTRY[c]["kind"] for c in columns}


def feature_dictionary() -> pd.DataFrame:
    _ensure_registry()
    cols = ["feature", "kind", "block", "plan_steps", "source_columns", "definition", "clinical_rationale", "available_at"]
    return pd.DataFrame(list(REGISTRY.values()))[cols].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------------
# 4. Stateful preprocessing (fit on training folds only)
# --------------------------------------------------------------------------------------------------------------------
class QuantileCapper(BaseEstimator, TransformerMixin):
    """Caps each column at its `q` quantile learned on the TRAINING data (winsorising the upper tail)."""

    def __init__(self, q: float = 0.995):
        self.q = q

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.caps_ = X.quantile(self.q).to_numpy(dtype=float)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.minimum(np.asarray(pd.DataFrame(X), dtype=float), self.caps_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_preprocessor(kinds: dict[str, str], scale: bool = False, min_frequency: float = 0.01,
                      cap_q: float = 0.995) -> ColumnTransformer:
    """numeric -> cap (training quantile) -> median impute (-> scale); binary/ordinal -> impute (-> scale);
    categorical -> impute 'Missing' -> one-hot with rare levels (< min_frequency) pooled into one 'infrequent' level."""
    num = [c for c, k in kinds.items() if k == "numeric"]
    ordb = [c for c, k in kinds.items() if k in ("ordinal", "binary")]
    cat = [c for c, k in kinds.items() if k == "categorical"]
    scaler = [("scale", StandardScaler())] if scale else []
    parts = []
    if num:
        parts.append(("num", Pipeline([("cap", QuantileCapper(cap_q)), ("impute", SimpleImputer(strategy="median"))] + scaler), num))
    if ordb:
        parts.append(("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent"))] + scaler), ordb))
    if cat:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                                       ("onehot", OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist",
                                                                sparse_output=False))]), cat))
    return ColumnTransformer(parts, remainder="drop")


# --------------------------------------------------------------------------------------------------------------------
# 5. Data container with a sealed test set
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class ModelData:
    cohort: pd.DataFrame
    X: pd.DataFrame            # engineered features (stateless)
    X_base: pd.DataFrame       # raw baseline features
    splits: pd.DataFrame
    unsealed: bool = False

    @property
    def y(self) -> pd.Series:
        return self.cohort["readmit_30"]

    def subset(self, split: str = "train") -> "ModelData":
        if split == "test" and not self.unsealed:
            raise PermissionError("The test split is sealed: it is reserved for the final model evaluation.")
        keep = (self.splits["split"] == split).to_numpy()
        take = lambda df: df.loc[keep].reset_index(drop=True)
        return ModelData(take(self.cohort), take(self.X), take(self.X_base), take(self.splits), self.unsealed)

    @property
    def groups(self) -> np.ndarray:
        return self.cohort["patient_nbr"].to_numpy()

    @property
    def fold(self) -> np.ndarray:
        return self.splits["fold"].to_numpy()


def get_data(save: bool = False) -> ModelData:
    """Cohort + engineered features + baseline + fixed patient-level splits (deterministic)."""
    cohort = load_cohort()
    cached = PROCESSED_DIR / "splits.csv"
    splits = None
    if cached.exists():                                    # reuse the saved split if it matches this cohort exactly
        old = pd.read_csv(cached)
        if len(old) == len(cohort) and (old["encounter_id"].to_numpy() == cohort["encounter_id"].to_numpy()).all():
            splits = old
    if splits is None:
        splits = make_splits(cohort)
    X, X_base = build_features(cohort), build_baseline(cohort)
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        splits.to_csv(PROCESSED_DIR / "splits.csv", index=False)
        out = pd.concat([cohort[["encounter_id", "patient_nbr"]], X, cohort[["readmit_30"]]], axis=1)
        out.to_csv(PROCESSED_DIR / "features_engineered.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return ModelData(cohort, X, X_base, splits)


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()).hexdigest()[:12]


# --------------------------------------------------------------------------------------------------------------------
# 6. Self-test (python src/features.py)
# --------------------------------------------------------------------------------------------------------------------
def selftest() -> None:
    # ICD-9 rules on hand-made rows
    demo = pd.DataFrame({
        "diag_1": ["250.83", "250.00", "428", "V57", "585.9", "410.01", "E909", np.nan],
        "diag_2": [np.nan, "401.9", "250.01", np.nan, "250.40", np.nan, np.nan, np.nan],
        "diag_3": [np.nan] * 8})
    num = _dx_matrix(demo)
    comp = np.logical_or.reduce([_in_range(num[k], *DX_RULES["diabetes_complicated"]).to_numpy() for k in (1, 2, 3)])
    diab = np.logical_or.reduce([_in_range(num[k], *DX_RULES["diabetes"]).to_numpy() for k in (1, 2, 3)])
    hf = _in_range(num[1], *DX_RULES["heart_failure"]).to_numpy()
    renal = _in_range(num[1], *DX_RULES["renal"]).to_numpy()
    assert comp.tolist() == [True, False, False, False, True, False, False, False], comp
    assert diab.tolist() == [True, True, True, False, True, False, False, False], diab
    assert hf.tolist() == [False, False, True, False, False, False, False, False]
    assert renal[4] and not renal[3]
    assert icd9_group("V57") == "Other" and icd9_group("250.83") == "Diabetes" and icd9_group("428") == "Circulatory"
    # leakage guard
    for bad in ("pt_is_last", "readmitted", "readmit_30", "patient_nbr", "encounter_id", "num__pt_n_encounters"):
        try:
            assert_no_leakage(["age_ord", bad])
        except LeakageError:
            continue
        raise AssertionError(f"guard did not fire for {bad}")
    # cohort / features / splits on the real data
    data = get_data()
    X = data.X
    assert len(X) == len(data.cohort) == 99343, len(X)
    assert X.columns.is_unique and not X.isna().any().any() and np.isfinite(X.select_dtypes("number")).all().all()
    assert set(X.columns) == set(REGISTRY), "every feature must be registered"
    assert_no_leakage(X.columns)
    assert not set(feature_set("D_interactions")) - set(X.columns)
    # determinism + row independence (shuffling rows must not change any feature)
    h1, h2 = frame_hash(X), frame_hash(build_features(data.cohort))
    assert h1 == h2, "build_features is not deterministic"
    shuf = data.cohort.sample(frac=1, random_state=0)
    assert build_features(shuf).sort_index().equals(X), "features depend on row order / other rows"
    # splits
    s = data.splits
    tr, te = s[s["split"] == "train"], s[s["split"] == "test"]
    assert not set(tr["patient_nbr"]) & set(te["patient_nbr"]), "patients shared by train and test"
    for k in range(5):
        a, b = tr[tr["fold"] == k], tr[tr["fold"] != k]
        assert len(a) and not set(a["patient_nbr"]) & set(b["patient_nbr"]), f"patients shared across fold {k}"
    rate = data.y.mean()
    for name, sub in [("train", tr), ("test", te)] + [(f"fold{k}", tr[tr["fold"] == k]) for k in range(5)]:
        r = data.y.loc[sub.index].mean()
        assert abs(r - rate) < 0.003, f"{name} positive rate {r:.4f} vs {rate:.4f}"
    try:
        data.subset("test")
    except PermissionError:
        pass
    else:
        raise AssertionError("test split must be sealed")
    # preprocessor: fits on train only, output finite, no forbidden names
    tr_data = data.subset("train")
    pre = make_preprocessor(feature_kinds(feature_set("D_interactions")), scale=True)
    Z = pre.fit_transform(tr_data.X[feature_set("D_interactions")])
    assert np.isfinite(Z).all()
    assert_no_leakage(pre.get_feature_names_out())
    print(f"selftest OK | {len(X):,} rows, {X.shape[1]} features ({len(set(feature_blocks()))} blocks), "
          f"{Z.shape[1]} columns after preprocessing | feature hash {h1}")


if __name__ == "__main__":
    selftest()
