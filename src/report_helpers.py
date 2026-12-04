"""Helpers shared by the Quarto reports (reports_qd/00_summary.qmd, 01_eda_report.qmd, 02_fe_report.qmd, 03_task1_*_report.qmd ... 05_task3_medchange_report.qmd).

All reports import the table helper and the figure style from here, so that each exists once.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from eda_helpers import ROOT, TABLE_DIR

SEVERITY = ["Error", "Inaccuracy", "Omission", "Clarity", "Deviation", "Check passed"]      # the classes of a revision finding


def report_style() -> None:
    """Compact, print-friendly figure style (the phase reports use smaller figures than the notebooks)."""
    plt.rcParams.update({"axes.titlesize": 10.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})


def md_table(frame: pd.DataFrame, widths=None, align=None) -> None:
    """Show a DataFrame as a Markdown pipe table: text wraps, Quarto numbers and captions it, and it also works when
    the document is rendered to PDF or Word. `widths` = relative column widths."""
    cols = [str(c) for c in frame.columns]
    widths = widths or [1] * len(cols)
    align = align or ["l"] * len(cols)
    rule = []
    for w, a in zip(widths, align):
        dashes = "-" * max(3, round(w * 10))
        rule.append({"l": ":" + dashes, "r": dashes + ":", "c": ":" + dashes + ":"}[a])
    clean = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(clean(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    display(Markdown("\n".join(lines)))


def sign(v: float, digits: int = 4) -> str:
    """A signed number with a typographic minus, for differences in the running text."""
    return f"{v:+.{digits}f}".replace("-", "−")


def num(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}".replace("-", "−")


def pm(mean: float, sd: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def table(name: str, **kwargs) -> pd.DataFrame:
    """Read a result table that a notebook saved in reports/tables/."""
    path = TABLE_DIR / f"{name}.csv"
    assert path.exists(), f"missing result table {path.name}: run the notebook of this phase first"
    return pd.read_csv(path, **kwargs)


def revision_table(phase: str) -> pd.DataFrame:
    """The revision log of a phase (reports/tables/modNN_revision_log.csv), checked for its fixed columns and classes."""
    log = table(f"mod{phase}_revision_log")
    assert list(log.columns) == ["no", "area", "finding", "severity", "action", "status"], list(log.columns)
    assert set(log["severity"]) <= set(SEVERITY), set(log["severity"]) - set(SEVERITY)
    assert set(log["status"]) <= {"Fixed", "No change needed", "Documented"}, set(log["status"])
    return log


def env_table(files: list[Path], packages=("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "matplotlib", "seaborn")) -> pd.DataFrame:
    """Python and package versions, and a SHA-256 fingerprint (first 20 characters) of the files a report relied on."""
    return pd.DataFrame({
        "Component": ["python"] + list(packages) + [str(Path(f).relative_to(ROOT)).replace("\\", "/") for f in files],
        "Version / SHA-256": [f"{sys.version.split()[0]} ({platform.system()})"] + [md.version(p) for p in packages]
                             + [hashlib.sha256(Path(f).read_bytes()).hexdigest()[:20] + "…" for f in files]})


# --------------------------------------------------------------------------- reports of the three tasks (Method / Results / Interpretation)
def ci(est: float, lo: float, hi: float, digits: int = 4) -> str:
    """An estimate with its 95% interval, as text."""
    return f"{est:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})".replace("-", "−")


def task_card(profile: dict) -> pd.DataFrame:
    """The profile of a task (tasks/<task>.yaml) as a two-column table."""
    target = profile["target"]
    outcome = f"`{target['column']}`" + (f" = `{target['positive_value']}`" if "positive_value" in target else f", {target.get('unit', '')}")
    metrics = profile["metrics"]
    return pd.DataFrame({"Item": ["Objective", "Unit of analysis", "Population", "Outcome", "Prediction time", "Permitted inputs", "Forbidden inputs",
                                  "Partition", "Primary metric", "Other metrics", "Trivial baseline"],
                         "Definition": [profile["objective"], profile["unit_of_analysis"], profile["population"]["description"], outcome, profile["prediction_time"],
                                        f"{len(profile['permitted_inputs'])} columns: " + ", ".join(f"`{c}`" for c in profile["permitted_inputs"]),
                                        "; ".join(f"`{c}` ({why})" for c, why in profile["forbidden_inputs"].items()),
                                        f"by `{profile['partition']['unit']}`; {profile['partition']['design']}", metrics["primary"], ", ".join(metrics["others"]),
                                        profile["trivial_baseline"]]})


# The words of the interpretation parts, each with its meaning in plain words. A report shows the ones it uses with terms().
TERMS = {
    "stay": ("Stay", "One hospital stay. The result tables call it an encounter. One patient can have several stays."),
    "trivial": ("Trivial model", "A model without skill. It gives every patient the same answer: the typical value of the training patients. A useful model must be better."),
    "folds": ("Training folds", "The training patients in five parts. A model learns from four parts and is checked on the fifth, five times. All choices are made on the folds."),
    "test": ("Test patients", "Patients that no model saw during the development. The final model was checked on them one time."),
    "interval": ("95% interval", "The two numbers in brackets after a result: the range in which the true value probably lies. If the interval of a difference does not include zero, the difference is not chance."),
    "clearly": ("Clearly better, clearly worse", "The rule that was fixed before the results existed: better (or worse) in at least 4 of the 5 folds, and by more than the noise between the folds."),
    "mae": ("Mean absolute error", "The average distance between the predicted and the real number of days. Lower is better."),
    "roc_auc": ("ROC-AUC", "How well a model puts the stays with the outcome above the stays without it. 0.5 is a coin toss and 1 is perfect."),
    "ap": ("Average precision", "How well a model puts the readmitted patients at the top of its list of risks. A model without skill gets the readmission rate. Higher is better."),
    "oe": ("Observed / expected", "The real rate divided by the mean predicted probability. 1 means that the probabilities are right on average. Below 1 they are too high, above 1 too low."),
    "slope": ("Calibration slope", "Shows if low and high probabilities are equally reliable. 1 is correct. Below 1 the probabilities are too extreme, above 1 too cautious."),
    "brier": ("Brier score", "The mean squared distance between the predicted probability and what happened (0 or 1). Lower is better."),
    "threshold": ("Threshold", "The probability from which a stay is flagged as 'at risk'."),
    "recall": ("Recall, precision, F1", "Recall: the share of the readmissions that the model flags. Precision: the share of the flagged stays that are readmissions. F1 combines the two in one number."),
    "imbalance": ("Class imbalance", "One outcome is much rarer than the other: few stays are followed by a readmission."),
    "own_level": ("A level of its own", "A missing value is not filled in. 'Missing' becomes one more category of the column."),
    "shuffle": ("Shuffled inputs", "The values of a group of inputs are mixed between the patients. The more the result gets worse, the more the model uses that group."),
    "leak": ("Leak", "An input that contains the answer, or that does not exist yet at the time of the prediction. A model with a leak looks better than it is."),
    "significant": ("Significant, effect size", "Significant: a difference that is probably not chance. Effect size: how large the difference is. In a large data set, a very small difference can be significant."),
    "outlier": ("Outlier", "A value far from the other values of its column."),
}


def terms(*keys: str) -> None:
    """Show the words that the interpretation part of a report uses, as a two-column table."""
    md_table(pd.DataFrame([TERMS[k] for k in keys], columns=["Word", "Meaning"]), widths=[3, 11])


class Shown:
    """The results that part B of a report shows: result table or figure -> its cross-reference. Part C may cite
    only what is registered here, so every claim of the interpretation points to a result of the same report."""

    def __init__(self):
        self.refs: dict[str, str] = {}

    def add(self, ref: str, *names: str) -> None:
        for name in names:
            self.refs[name] = ref

    def claims(self, claims: pd.DataFrame, kinds=("prediction", "association", "limitation")) -> None:
        """Display the claims of an interpretation notebook as a numbered list; each ends with its basis in part B."""
        lines = []
        for r in claims.itertuples():
            assert r.kind in kinds, r.kind
            basis = [b.strip() for b in str(r.basis).split(";")]
            missing = [b for b in basis if b not in self.refs]
            assert not missing, f"claim {r.no} rests on a result that part B does not show: {missing}"
            refs = ", ".join(dict.fromkeys(self.refs[b] for b in basis))
            lines.append(f"{r.no}. {r.claim} *[{r.kind}; basis: {refs}]*")
        display(Markdown("\n".join(lines)))
