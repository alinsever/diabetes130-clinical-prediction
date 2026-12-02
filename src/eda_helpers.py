"""Shared helpers for the EDA notebooks: loading, column groups, plotting and small stats utilities.

Every notebook starts with::

    from eda_helpers import *
    df = load_clean()
"""
from __future__ import annotations

import warnings
from pathlib import Path
from textwrap import shorten

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data_raw"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

# --------------------------------------------------------------------------- look & feel
BLUE, RED, GREY, ORANGE, TEAL = "#3B6FB6", "#D1495B", "#B8C1CC", "#E08A1E", "#2A9D8F"


def set_style() -> None:
    """One simple, consistent look for every plot."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 120)
    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.float_format", "{:,.2f}".format)


set_style()

# --------------------------------------------------------------------------- column groups
ID_COLS = ["encounter_id", "patient_nbr"]
TARGET = "readmitted"
NUM_COLS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
            "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
            "metformin-pioglitazone"]
CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]  # numbers that are really categories
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
AGE_ORDER = [f"[{i}-{i + 10})" for i in range(0, 100, 10)]

# ID codes that IDS_mapping.csv documents as NULL / Not Available / Not Mapped / Unknown
UNKNOWN_CODES = {
    "admission_type_id": [5, 6, 8],
    "discharge_disposition_id": [18, 25, 26],
    "admission_source_id": [9, 15, 17, 20, 21],
}
# Discharges that are not "at risk" of readmission:
EXPIRED_CODES = [11, 19, 20, 21]   # patient died -> cannot be readmitted
HOSPICE_CODES = [13, 14]           # end-of-life care -> normally excluded from readmission measures (a return is rare, not impossible)
CANNOT_RETURN = EXPIRED_CODES + HOSPICE_CODES

EXPECTED_VALUES = {
    "race": ["Caucasian", "AfricanAmerican", "Asian", "Hispanic", "Other", "?"],
    "gender": ["Female", "Male", "Unknown/Invalid"],
    "age": AGE_ORDER,
    "weight": ["?", "[0-25)", "[25-50)", "[50-75)", "[75-100)", "[100-125)", "[125-150)", "[150-175)",
               "[175-200)", ">200"],
    "max_glu_serum": ["None", "Norm", ">200", ">300"],
    "A1Cresult": ["None", "Norm", ">7", ">8"],
    "change": ["No", "Ch"],
    "diabetesMed": ["No", "Yes"],
    "readmitted": ["NO", ">30", "<30"],
    **{m: ["No", "Steady", "Up", "Down"] for m in MED_COLS},
}

# Timing of each column relative to a prediction made AT DISCHARGE (used in notebook 07)
_DESC = {  # column: (group, type, meaning, valid values / unit)
    "encounter_id": ("Identifier", "identifier", "Unique ID of the hospital encounter (1 row = 1 stay)", "integer, unique"),
    "patient_nbr": ("Identifier", "identifier", "Unique ID of the patient (a patient can have several encounters)", "integer"),
    "race": ("Demographic", "nominal", "Patient race", "Caucasian, AfricanAmerican, Hispanic, Asian, Other; ? = unknown"),
    "gender": ("Demographic", "nominal", "Patient gender", "Female, Male, Unknown/Invalid"),
    "age": ("Demographic", "ordinal", "Age group in 10-year bands", "[0-10) ... [90-100), years"),
    "weight": ("Demographic", "ordinal", "Weight band", "[0-25) ... >200, pounds; ? = not recorded"),
    "admission_type_id": ("Hospitalisation", "nominal (coded)", "How the patient was admitted", "numeric code, see IDS_mapping.csv"),
    "discharge_disposition_id": ("Hospitalisation", "nominal (coded)", "Where the patient went after discharge", "numeric code, see IDS_mapping.csv"),
    "admission_source_id": ("Hospitalisation", "nominal (coded)", "Where the patient came from", "numeric code, see IDS_mapping.csv"),
    "time_in_hospital": ("Hospitalisation", "numeric (count)", "Length of stay", "days (1-14)"),
    "payer_code": ("Hospitalisation", "nominal", "Insurance / payer of the stay", "short codes (e.g. MC = Medicare, SP = self-pay); ? = missing"),
    "medical_specialty": ("Hospitalisation", "nominal", "Specialty of the admitting physician", "text label; ? = missing"),
    "num_lab_procedures": ("Clinical", "numeric (count)", "Lab tests performed during the stay", "count"),
    "num_procedures": ("Clinical", "numeric (count)", "Procedures (other than lab tests) during the stay", "count"),
    "num_medications": ("Clinical", "numeric (count)", "Distinct generic medications given during the stay", "count"),
    "number_outpatient": ("Prior utilisation", "numeric (count)", "Outpatient visits in the year before the stay", "count"),
    "number_emergency": ("Prior utilisation", "numeric (count)", "Emergency visits in the year before the stay", "count"),
    "number_inpatient": ("Prior utilisation", "numeric (count)", "Inpatient visits in the year before the stay", "count"),
    "diag_1": ("Diagnosis", "nominal (ICD-9)", "Primary diagnosis", "ICD-9 code (numeric, or V.. / E.. codes); ? = missing"),
    "diag_2": ("Diagnosis", "nominal (ICD-9)", "Secondary diagnosis", "ICD-9 code; ? = missing"),
    "diag_3": ("Diagnosis", "nominal (ICD-9)", "Additional secondary diagnosis", "ICD-9 code; ? = missing"),
    "number_diagnoses": ("Clinical", "numeric (count)", "Number of diagnoses entered in the system", "count"),
    "max_glu_serum": ("Lab result", "ordinal", "Glucose serum test result", "None = not tested, Norm, >200, >300 (mg/dL)"),
    "A1Cresult": ("Lab result", "ordinal", "HbA1c test result", "None = not tested, Norm (<7%), >7, >8 (%)"),
    "change": ("Treatment", "binary", "Was any diabetes medication changed (dose or drug)?", "No / Ch (changed)"),
    "diabetesMed": ("Treatment", "binary", "Was any diabetes medication prescribed?", "No / Yes"),
    "readmitted": ("Target", "ordinal", "Days until readmission to hospital", "NO, >30, <30"),
}
DICTIONARY_ROWS = []
for _col in ["encounter_id", "patient_nbr", "race", "gender", "age", "weight", "admission_type_id",
             "discharge_disposition_id", "admission_source_id", "time_in_hospital", "payer_code", "medical_specialty",
             "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency",
             "number_inpatient", "diag_1", "diag_2", "diag_3", "number_diagnoses", "max_glu_serum", "A1Cresult"]:
    DICTIONARY_ROWS.append((_col, *_DESC[_col]))
for _m in MED_COLS:
    DICTIONARY_ROWS.append((_m, "Medication", "ordinal (dose status)", f"What happened to the dose of {_m} during the stay",
                            "No = not prescribed, Steady, Up, Down"))
for _col in ["change", "diabetesMed", "readmitted"]:
    DICTIONARY_ROWS.append((_col, *_DESC[_col]))

# What is known WHEN, assuming the prediction is made at discharge (notebook 07, step 50)
TIMING = {
    "At admission": ["age", "gender", "race", "weight", "admission_type_id", "admission_source_id", "payer_code",
                     "medical_specialty", "number_outpatient", "number_emergency", "number_inpatient"],
    "During the stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                        "number_diagnoses", "max_glu_serum", "A1Cresult"] + MED_COLS,
    "At discharge": ["discharge_disposition_id", "diag_1", "diag_2", "diag_3", "change", "diabetesMed"],
    "Outcome": ["readmitted"],
    "Identifier": ID_COLS,
}


# --------------------------------------------------------------------------- loading
def read_id_mappings(path: Path) -> dict[str, dict[int, str]]:
    """IDS_mapping.csv holds 3 lookup tables stacked in one file - split them into dicts."""
    maps: dict[str, dict[int, str]] = {}
    name = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line == ",":  # blank separator between the tables
            continue
        key, _, desc = line.partition(",")
        if key.endswith("_id"):  # header row, e.g. "admission_type_id,description"
            name = key
            maps[name] = {}
        else:
            maps[name][int(key)] = desc.strip().strip('"')
    return maps


ID_MAPS = read_id_mappings(DATA_DIR / "IDS_mapping.csv")


def icd9_group(code) -> str:
    """Group an ICD-9 code into broad disease families (as in Strack et al. 2014)."""
    if pd.isna(code):
        return "Missing"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Other"
    x = float(c)
    if 250 <= x < 251:
        return "Diabetes"
    if 390 <= x <= 459 or x == 785:
        return "Circulatory"
    if 460 <= x <= 519 or x == 786:
        return "Respiratory"
    if 520 <= x <= 579 or x == 787:
        return "Digestive"
    if 580 <= x <= 629 or x == 788:
        return "Genitourinary"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 800 <= x <= 999:
        return "Injury"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def icd9_3digit(code):
    """'250.83' -> '250'; V/E codes are kept as they are; NaN stays NaN."""
    return code if pd.isna(code) else str(code).split(".")[0]


ICD9_NAMES = {  # plain-language names for the most common 3-digit ICD-9 codes in this dataset
    "250": "Diabetes mellitus", "428": "Heart failure", "414": "Chronic ischemic heart disease",
    "786": "Chest / respiratory symptoms", "410": "Acute myocardial infarction", "486": "Pneumonia",
    "427": "Cardiac dysrhythmias", "491": "Chronic bronchitis", "715": "Osteoarthritis",
    "682": "Cellulitis / abscess", "434": "Cerebral artery occlusion (stroke)", "780": "General symptoms (e.g. syncope)",
    "996": "Complication of device / implant", "276": "Fluid & electrolyte disorder", "38": "Septicemia",
    "584": "Acute kidney failure", "599": "Urinary tract disorder", "401": "Essential hypertension",
    "403": "Hypertensive kidney disease", "493": "Asthma", "518": "Other lung disease",
    "585": "Chronic kidney disease", "411": "Other acute ischemic heart disease", "496": "COPD",
    "V57": "Rehabilitation care", "V58": "Aftercare / follow-up",
}


def short_label(text, width: int = 44) -> str:
    """Shorten long documentation labels at a word boundary ('Discharged/transferred to SNF' -> 'To SNF')."""
    t = str(text)
    for long, short in [("Discharged/transferred/referred to", "To"), ("Discharged/transferred to", "To"),
                        ("Discharged to", "To"), ("Discharged/transferred within", "Within")]:
        t = t.replace(long, short)
    return shorten(t, width=width, placeholder="…")


def icd9_label(code) -> str:
    """'428' -> '428 Heart failure' (unknown codes keep just the code)."""
    if pd.isna(code):
        return "Missing"
    c = str(code)
    return f"{c} {ICD9_NAMES[c]}" if c in ICD9_NAMES else c


def discharge_group(code: int) -> str:
    if code in (1, 6, 8):
        return "Home"
    if code in CANNOT_RETURN:
        return "Died / hospice"
    if code in UNKNOWN_CODES["discharge_disposition_id"]:
        return "Unknown"
    if code == 7:
        return "Left AMA"
    return "Other facility / transfer"


def load_raw() -> pd.DataFrame:
    """The CSV exactly as delivered. keep_default_na=False because pandas would otherwise turn the TEXT value
    "None" (= test not performed, in A1Cresult / max_glu_serum) into NaN."""
    return pd.read_csv(DATA_DIR / "diabetic_data.csv", keep_default_na=False, low_memory=False)


def load_clean() -> pd.DataFrame:
    """Working copy for EDA: '?' -> NaN plus a few derived columns (nothing is dropped)."""
    df = load_raw().replace("?", np.nan)
    # outcomes
    df["readmit_30"] = (df[TARGET] == "<30").astype(int)
    df["readmit_any"] = (df[TARGET] != "NO").astype(int)
    # grouped / derived features
    for c in DIAG_COLS:
        df[f"{c}_group"] = df[c].map(icd9_group)
    df["discharge_group"] = df["discharge_disposition_id"].map(discharge_group)
    df["n_active_meds"] = (df[MED_COLS] != "No").sum(axis=1)
    df["prior_visits"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)
    df["inpatient_band"] = df["number_inpatient"].clip(upper=3).astype(str).replace("3", "3+")
    df["stay_band"] = pd.cut(df["time_in_hospital"], [0, 2, 5, 9, 14], labels=["1-2", "3-5", "6-9", "10-14"]).astype(str)
    # patient-level descriptors (EDA only - these LEAK the future, see notebook 07). Encounter order is
    # approximated by encounter_id, which is an assumption (the data has no dates).
    df["pt_n_encounters"] = df.groupby("patient_nbr")["encounter_id"].transform("size")
    df["pt_encounter_rank"] = df.groupby("patient_nbr")["encounter_id"].rank(method="first").astype(int)
    df["pt_is_last"] = (df["pt_encounter_rank"] == df["pt_n_encounters"]).astype(int)
    return df


# --------------------------------------------------------------------------- output helpers
def show(name: str | None = None) -> None:
    """Save the current figure to reports/figures/<name>.png (for the report) and display it."""
    if name:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


def save_table(table: pd.DataFrame, name: str, index: bool = True) -> pd.DataFrame:
    """Save a table to reports/tables/<name>.csv and return it (so it also displays in the notebook)."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_DIR / f"{name}.csv", index=index)
    return table


def takeaway(text: str) -> None:
    display(Markdown(f"> **Takeaway:** {text}"))


def note(text: str) -> None:
    display(Markdown(text))


# --------------------------------------------------------------------------- stats helpers
def wilson_ci(k, n, z: float = 1.96):
    """95% Wilson confidence interval for a proportion k/n (works on arrays)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def cramers_v(x, y) -> float:
    """Bias-corrected Cramer's V (0 = no association, 1 = perfect)."""
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-9)))


def chi2_test(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    return chi2, p, dof


def iqr_summary(s: pd.Series) -> pd.Series:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    lo3, hi3 = q1 - 3 * iqr, q3 + 3 * iqr
    out = (s < lo) | (s > hi)
    extreme = (s < lo3) | (s > hi3)
    z = (s - s.mean()) / s.std()
    return pd.Series({
        "min": s.min(), "median": s.median(), "p99": s.quantile(0.99), "p99.9": s.quantile(0.999), "max": s.max(),
        "upper_fence": hi, "n_outliers_1.5IQR": int(out.sum()), "pct_outliers": out.mean() * 100,
        "n_extreme_3IQR": int(extreme.sum()), "n_|z|>3": int((z.abs() > 3).sum()), "skew": s.skew(),
    })


def mantel_haenszel_or(y, exposed, strata):
    """Crude and Mantel-Haenszel (stratum-adjusted) odds ratio of `exposed` (0/1) for outcome `y` (0/1)."""
    d = pd.DataFrame({"y": np.asarray(y, int), "e": np.asarray(exposed, int)})
    d["s"] = pd.DataFrame(strata).astype(str).agg("|".join, axis=1).values
    tab = d.groupby(["s", "e", "y"]).size().unstack(["e", "y"], fill_value=0)
    tab = tab.reindex(columns=pd.MultiIndex.from_product([[0, 1], [0, 1]]), fill_value=0)
    a, b, c, dd = tab[(1, 1)], tab[(1, 0)], tab[(0, 1)], tab[(0, 0)]
    n = (a + b + c + dd).replace(0, np.nan)
    crude = (a.sum() * dd.sum()) / (b.sum() * c.sum())
    adjusted = (a * dd / n).sum() / (b * c / n).sum()
    return crude, adjusted


def vif_table(frame: pd.DataFrame) -> pd.Series:
    """Variance inflation factor per column (1 = no collinearity, >5 worth a look, >10 problem)."""
    from sklearn.linear_model import LinearRegression
    X = (frame - frame.mean()) / frame.std()
    out = {}
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


# --------------------------------------------------------------------------- tables & plots
TARGET_LABELS = {"readmit_30": "% readmitted within 30 days", "readmit_any": "% readmitted (any time)"}


def fill_missing(key: pd.Series) -> pd.Series:
    """Replace NaN by the label 'Missing' so that missing values form their own group."""
    if key.isna().any():
        key = key.astype(object).where(key.notna(), "Missing")
    return key


_fill_missing = fill_missing


def capped(series: pd.Series, k: int) -> pd.Series:
    """Cap at k so rare large values fall into one 'k+' group (returned as text, e.g. '0', '1', '2', '3+').
    Integral floats (e.g. a count stored as float64) are converted to int first, otherwise they would print as '3.0'."""
    s = series.clip(upper=k)
    if s.notna().all() and (s == s.round()).all():
        s = s.astype(int)
    return s.astype(str).replace(str(k), f"{k}+")


def capped_order(k: int, start: int = 0) -> list[str]:
    return [str(i) for i in range(start, k)] + [f"{k}+"]


def rate_table(df: pd.DataFrame, key: pd.Series, target: str = "readmit_30", min_n: int = 1) -> pd.DataFrame:
    """n, positives, rate (%), 95% CI and lift for each value of `key`."""
    key = _fill_missing(key)
    g = df[target].groupby(key).agg(n="size", positives="sum")
    g["rate"] = g["positives"] / g["n"] * 100
    lo, hi = wilson_ci(g["positives"], g["n"])
    g["ci_low"], g["ci_high"] = lo * 100, hi * 100
    g["lift"] = g["rate"] / (df[target].mean() * 100)
    return g[g["n"] >= min_n]


def rate_by(df, key, ax, title, target="readmit_30", order=None, min_n=100, rotate=0, color=BLUE, ci=True):
    """Bar chart: % of encounters with the outcome for each value of `key`. Whiskers = 95% CI, red line = overall."""
    g = rate_table(df, key, target, min_n)
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    if len(g) == 0:
        raise ValueError(f"rate_by('{title}'): nothing to draw - no group matches `order` / `min_n` "
                         f"(group labels are {list(rate_table(df, key, target).index)[:8]})")
    overall = df[target].mean() * 100
    x = np.arange(len(g))
    ax.bar(x, g["rate"], color=color)
    if ci:
        ax.errorbar(x, g["rate"], yerr=[g["rate"] - g["ci_low"], g["ci_high"] - g["rate"]],
                    fmt="none", ecolor="#333333", capsize=2.5, lw=1)
    for xi, (r, hi) in enumerate(zip(g["rate"], g["ci_high"])):
        ax.text(xi, hi, f"{r:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(overall, color=RED, ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in g.index], rotation=rotate, ha="right" if rotate else "center")
    ax.set_title(title)
    ax.set_ylabel(TARGET_LABELS.get(target, f"% with {target}"))
    ax.grid(axis="x", visible=False)
    # only ever grow the limit, so charts that share a y-axis never clip each other's labels
    ax.set_ylim(0, max(ax.get_ylim()[1], g["ci_high"].max() * 1.12, overall * 1.3))
    return g


def rate_barh(df, key, ax, title, target="readmit_30", top=None, min_n=100, max_label=45, highlight=None):
    """Horizontal version, sorted by rate, with n in the label (good for long category names)."""
    g = rate_table(df, key, target, min_n)
    if top:
        g = g.sort_values("n", ascending=False).head(top)
    g = g.sort_values("rate")
    overall = df[target].mean() * 100
    colors = [RED if (highlight and highlight(i)) else BLUE for i in g.index]
    y = np.arange(len(g))
    ax.barh(y, g["rate"], color=colors)
    ax.errorbar(g["rate"], y, xerr=[g["rate"] - g["ci_low"], g["ci_high"] - g["rate"]],
                fmt="none", ecolor="#333333", capsize=2.5, lw=1)
    for yi, (r, hi, n) in enumerate(zip(g["rate"], g["ci_high"], g["n"])):
        ax.text(hi + 0.2, yi, f"{r:.1f}%  (n={n:,})", va="center", fontsize=8)
    ax.axvline(overall, color=RED, ls="--", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([short_label(i, max_label) for i in g.index])
    ax.set_xlim(0, g["ci_high"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(TARGET_LABELS.get(target, f"% with {target}"))
    ax.set_title(title)
    return g


def rate_heatmap(df, rows, cols, ax, title, target="readmit_30", row_order=None, col_order=None, min_n=100):
    """Readmission rate for every (row, col) combination. Red = above the overall rate, blue = below,
    blank = fewer than `min_n` encounters."""
    r, c = _fill_missing(rows), _fill_missing(cols)
    n = pd.crosstab(r, c)
    pos = pd.crosstab(r, c, values=df[target], aggfunc="sum").fillna(0)
    rate = (pos / n * 100).where(n >= min_n)
    if row_order is not None:
        rate = rate.reindex([i for i in row_order if i in rate.index])
    if col_order is not None:
        rate = rate.reindex(columns=[i for i in col_order if i in rate.columns])
    if rate.shape[0] == 0 or rate.shape[1] == 0:
        raise ValueError(f"rate_heatmap('{title}'): nothing to draw - row/column order matches no group "
                         f"(rows {list(n.index)[:6]}, columns {list(n.columns)[:6]})")
    sns.heatmap(rate, annot=True, fmt=".1f", cmap="RdBu_r", center=df[target].mean() * 100, ax=ax, cbar=False,
                linewidths=0.5, linecolor="white", annot_kws={"fontsize": 9})
    ax.grid(False)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    return rate


def share_barh(s, ax, title, top=10, color=BLUE, max_label=40, order=None):
    """Horizontal bar chart of the most common categories (as % of rows). Missing is shown in red."""
    s = s.astype(object).where(s.notna(), "Missing").astype(str)
    share = s.value_counts(normalize=True).mul(100)
    share = share.reindex(order) if order is not None else share.head(top)
    share = share.iloc[::-1]
    colors = [RED if lab == "Missing" else color for lab in share.index]
    ax.barh([short_label(lab, max_label) for lab in share.index], share.values, color=colors)
    for y, v in enumerate(share.values):
        ax.text(v + share.max() * 0.01, y, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("% of encounters")
    ax.set_xlim(0, share.max() * 1.2)
    ax.grid(axis="y", visible=False)


def hist_grid(df, cols, ncols=4, name=None):
    """Histogram per column; dashed red line = median. Long right tails get a log-scale y axis."""
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        s = df[col]
        discrete = s.max() <= 20
        sns.histplot(s, discrete=discrete, bins=None if discrete else 30, color=BLUE, ax=ax, edgecolor="white")
        if s.max() > 20 and s.quantile(0.75) <= 5:
            ax.set_yscale("log")
        ax.axvline(s.median(), color=RED, ls="--", lw=1.3)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("count" + (" (log)" if ax.get_yscale() == "log" else ""))
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    plt.tight_layout()
    show(name)


def box_grid(df, cols, ncols=4, name=None, title=None):
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        sns.boxplot(y=df[col], ax=ax, color=BLUE, width=0.4, fliersize=2.5, flierprops={"alpha": 0.35})
        ax.set_title(col)
        ax.set_ylabel("")
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    if title:
        plt.suptitle(title, y=1.01, fontweight="bold")
    plt.tight_layout()
    show(name)


def build_quality_log(raw: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """The data-quality issue log (numbers are computed, so they stay correct if the data changes)."""
    n = len(df)
    miss = df.isna().mean() * 100
    const = [c for c in df.columns if df[c].nunique(dropna=False) == 1 and c in raw.columns]
    near = [m for m in MED_COLS if (df[m] == "No").mean() >= 0.99 and m not in const]
    dead = df["discharge_disposition_id"].isin(CANNOT_RETURN)
    expired = df["discharge_disposition_id"].isin(EXPIRED_CODES)
    hospice = df["discharge_disposition_id"].isin(HOSPICE_CODES)
    hidden = {c: int(df[c].isin(codes).sum()) for c, codes in UNKNOWN_CODES.items()}
    vis = df["patient_nbr"].value_counts()
    rows = []

    def add(issue, cols, affected, severity, action):
        rows.append({"issue": issue, "columns": cols, "affected": affected, "severity": severity,
                     "recommended_action": action})

    add("Almost entirely missing", "weight", f"{miss['weight']:.1f}% missing", "High",
        "Drop; optionally keep a 'weight recorded' flag")
    add("Large share missing ('?')", "medical_specialty, payer_code",
        f"{miss['medical_specialty']:.1f}% / {miss['payer_code']:.1f}% missing", "High",
        "Keep as an explicit 'Missing' category (+ missing indicator); do not drop rows")
    add("Small share missing ('?')", "race, diag_1, diag_2, diag_3",
        f"race {miss['race']:.1f}%, diag_1 {miss['diag_1']:.2f}%, diag_2 {miss['diag_2']:.2f}%, diag_3 {miss['diag_3']:.2f}%",
        "Low", "Impute as 'Missing / Unknown' category")
    add("Hidden 'unknown' codes", ", ".join(UNKNOWN_CODES), ", ".join(f"{c}: {v:,}" for c, v in hidden.items()),
        "Medium", "Merge 'Not Available / NULL / Not Mapped' codes into one 'Unknown' level")
    add("Invalid gender", "gender", f"{int((df['gender'] == 'Unknown/Invalid').sum())} rows", "Low", "Drop these rows or set to unknown")
    add("Constant columns", ", ".join(const), f"{len(const)} columns with a single value", "Medium", "Drop")
    add("Near-constant medication columns", ", ".join(near), f"{len(near)} columns >=99% 'No'", "Medium",
        "Drop, or pool all rare drugs into one 'other drug' feature")
    add("Repeated patients", "patient_nbr",
        f"{(vis > 1).sum():,} of {len(vis):,} patients have >1 encounter ({(df['patient_nbr'].map(vis) > 1).mean() * 100:.0f}% of rows)",
        "High", "Split train/test by patient (GroupKFold) - never by row")
    add("Duplicate encounters", "encounter_id", f"{int(raw['encounter_id'].duplicated().sum())} duplicate IDs, {int(raw.duplicated().sum())} duplicate rows",
        "None", "Nothing to do")
    add("Discharges that are not at risk of readmission: died / hospice", "discharge_disposition_id, readmitted",
        f"{int(dead.sum()):,} rows: {int(expired.sum()):,} expired ({int((expired & (df[TARGET] != 'NO')).sum())} labelled readmitted), "
        f"{int(hospice.sum()):,} hospice ({int((hospice & (df[TARGET] != 'NO')).sum())} labelled readmitted)", "Medium",
        "Remove expired rows (cannot be readmitted) and hospice rows (normally excluded from readmission measures) from the modelling set")
    n_newborn = int(((df["admission_type_id"] == 4) & (df["age"] != "[0-10)")).sum())
    add("Logical contradiction: 'Newborn' admission aged 10+", "admission_type_id, age", f"{n_newborn} rows", "Low",
        "Treat admission_type as unknown for these rows, or drop them")
    add("Skewed counts with extreme values", ", ".join(c for c in NUM_COLS if abs(df[c].skew()) > 2),
        "skew > 2", "Medium", "Cap at a high percentile and/or log1p; trees do not need it")
    add("High-cardinality categories", "diag_1, diag_2, diag_3, medical_specialty",
        f"{df['diag_1'].nunique()} / {df['diag_2'].nunique()} / {df['diag_3'].nunique()} / {df['medical_specialty'].nunique()} levels",
        "Medium", "Group ICD-9 into disease families; keep top specialties + 'Other'")
    add("Coded numbers that are categories", ", ".join(CODE_COLS), "stored as integers", "Low", "Treat as categorical (one-hot / target-encode)")
    add("Mixed-type diagnosis codes", "diag_1-3", "numeric codes mixed with V.. / E.. codes", "Low", "Keep as text; group with icd9_group()")
    return pd.DataFrame(rows)
