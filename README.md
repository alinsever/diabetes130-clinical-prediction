# Diabetes 130-US Hospitals: three prediction tasks with a leak-proof workflow

This project builds and evaluates models for three prediction tasks on the Diabetes 130-US Hospitals data (101,766 hospital encounters of patients with diabetes, 130 US hospitals, 1999–2008). For each task it gives the reference result of a correct workflow. It also measures what a common mistake, such as a leak or a wrong split, would report instead.

The emphasis is on the method, not on a high score: a split by patient, inputs restricted to what is known at the moment of prediction, preprocessing fitted inside each fold, and a test set that stays sealed until the model is locked.

**Start here:** [`quarto_book/00_summary.html`](quarto_book/00_summary.html). It gives the whole project in one document: the stages before the models, then one chapter per task with its profile, its results and its interpretation.

> The reports are self-contained HTML files (figures and styles are embedded). GitHub shows HTML files as source code, so download a report and open it in a browser.

## The three tasks

| | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| Outcome | readmission within 30 days | length of stay (days) | change of diabetes medication |
| Predicted | at discharge | at admission | at admission |
| Encounters (all / test) | 99,343 / 19,869 | 101,766 / 20,370 | 101,766 / 20,370 |
| Inputs | the 47 original columns | 11 columns known at admission | 11 columns known at admission |
| Final model | LightGBM | LightGBM | LightGBM |
| Trivial model (test) | ROC-AUC 0.500 | error 2.255 days | ROC-AUC 0.500 |
| **Reference (test, 95% interval)** | **ROC-AUC 0.681 (0.669 to 0.695)**; average precision 0.239 | **error 2.185 days (2.156 to 2.214)** | **ROC-AUC 0.633 (0.624 to 0.642)** |
| Profile | [`tasks/task1_readmission.yaml`](tasks/task1_readmission.yaml) | [`tasks/task2_los.yaml`](tasks/task2_los.yaml) | [`tasks/task3_medchange.yaml`](tasks/task3_medchange.yaml) |
| Report | `03_task1_13…`, `03_task1_14…`, `03_task1_15-19_additions_report` | `04_task2_los_report` | `05_task3_medchange_report` |

"Error" is the mean absolute error. The split is by patient in every task. The patients of task 1 keep their split in tasks 2 and 3 (`data/processed/splits_all.csv`).

## Key findings

**The honest results are modest.** With the inputs that are really available at the moment of prediction, the three models are clearly better than a trivial model, but far from perfect (table above).

**Leaks make a model look much better than it is.** Each task was also run with one mistake added, on the same training folds (cross-validation, not the test set):

| Task | Mistake | Correct workflow | With the mistake |
|---|---|---|---|
| 1 readmission | inputs computed from the other encounters of the same patient | ROC-AUC 0.673 | ROC-AUC 0.811 |
| 2 length of stay | counts that grow during the stay (laboratory tests, procedures, medications, diagnoses) | error 2.18 days | error 1.73 days |
| 3 medication change | the 23 drug columns, which record the change itself | ROC-AUC 0.627 | ROC-AUC 0.9997 |

**Null results are stated as null results.**

* A split by encounter instead of by patient changed the scores by almost nothing in all three tasks.
* No method for missing values did better than keeping "missing" as a level of its own (0 of 24 runs better; 22 of 24 worse). The values are not missing by chance, so the fact that a value is missing carries information.
* In task 1, class weights, undersampling, oversampling and SMOTE-NC all lowered the average precision (10 of 10 runs worse) and made the predicted risks too high. Moving the decision threshold gives about the same F1 without these costs.
* In task 1, the 113 engineered features did not improve the model over the 47 original columns, so the selection rule kept the original columns (see [below](#what-the-final-model-of-task-1-uses)).

The data are from 1999–2008 and use ICD-9 codes. The results describe these historical data only.

## Repository layout

```text
Data_raw/              the raw data (diabetic_data.csv, IDS_mapping.csv)
data/processed/        splits by patient, engineered features, cross-validation and test predictions
tasks/                 one profile per task: outcome, cohort, permitted inputs, metric
src/                   project code (see "Rules built into the code")
notebooks/             the analysis, one folder per chapter (01_eda … 05_task3_medchange)
models/                locked model specifications, their SHA-256 fingerprints, the final pipeline of task 1
reports/               tables (.csv), figures (.png) and an HTML copy of each notebook, all written by the notebooks
reports_qd/            the Quarto sources (.qmd) of the reports
quarto_book/           the rendered reports (.html): read these
run_eda.py, run_fe.py, run_model.py, run_tasks.py      run the notebooks of a chapter
render_report.py       renders a report of reports_qd/ into quarto_book/
revision_checks.py     recomputes key numbers by another route (47 checks)
```

## Chapters

The work has five chapters. The folders of the notebooks and the files of the reports have the number of their chapter, so they sort in reading order. `00_summary` gives the results of all chapters in one document.

| Chapter | Notebooks | Reports (`quarto_book/*.html`, sources in `reports_qd/*.qmd`) | Code | Models | Tables and figures |
|---|---|---|---|---|---|
| **00 Summary** | — | `00_summary` | — | — | — |
| **01 Exploratory analysis** (all tasks) | `notebooks/01_eda/01 … 08`, `02b` (statistics of missing values and outliers) | `01_eda_report`, `01b_data_quality_statistics_report` | `src/eda_helpers.py` | — | `reports/tables/0*.csv`, `reports/figures/0*.png` |
| **02 Feature engineering** (task 1) | `notebooks/02_fe/fe_01 … fe_08` | `02_fe_report` | `src/features.py`, `src/fe_eval.py` | — | `reports/tables/fe*.csv`, `reports/figures/fe*.png` |
| **03 Task 1: readmission** | `notebooks/03_task1_readmission/mod_09 … mod_14` (modelling), `mod_15 … mod_19` (additions) | `03_task1_09_…` to `03_task1_14_…` (one for each phase), `03_task1_15-19_additions_report` | `src/modeling.py` | `models/locked_spec.json`, `models/final_pipeline.joblib` | `reports/tables/mod*.csv`, `reports/figures/mod*.png` |
| **04 Task 2: length of stay** | `notebooks/04_task2_los/01_development`, `02_results`, `03_interpretation` | `04_task2_los_report` | `src/tasks.py` | `models/task2_los/` | `reports/task2_los/tables/`, `figures/` |
| **05 Task 3: medication change** | `notebooks/05_task3_medchange/01_development`, `02_results`, `03_interpretation` | `05_task3_medchange_report` | `src/tasks.py` | `models/task3_medchange/` | `reports/task3_medchange/tables/`, `figures/` |

`reports/html/` has an HTML copy of each notebook, in folders with the same names as in `notebooks/`.

Chapter 01 is shared by the three tasks. Chapter 02 was made for task 1. Tasks 2 and 3 use none of its engineered features; they take from it the split of the patients (`data/processed/splits.csv`) and the cleaning and preprocessing code of `src/features.py`. `src/tasks.py` holds what the three tasks share: the profiles, the guard on the inputs and the split of all patients.

The notebook numbers of chapters 02 and 03 are the phase numbers of task 1 (feature engineering 01 to 08, modelling 09 to 14, additions 15 to 19). The tables and figures of a notebook start with the same number (`fe05_…`, `mod13_…`).

The additions of task 1: `mod_15` methods for missing values, `mod_16` methods for class imbalance, `mod_17` the payer as a subgroup, `mod_18` the cost of each mistake (leaks and wrong splits), `mod_19` interpretation.

## How a report is built

The numbers in a report come from code that runs when the report is rendered: it reads the data, the locks and the tables that the notebooks saved. No result is typed by hand.

The reports of tasks 2 and 3, of the task 1 additions and of the data quality have three parts:

* **A. Method**: what was fixed before the results existed.
* **B. Results**: tables and figures, and one sentence per result that states the number.
* **C. Interpretation**: numbered claims. Each claim has a kind (prediction, association or limitation) and names the result of part B that it rests on. The report does not render if a claim rests on a result that part B does not show.

The notebooks follow the same split: a results notebook computes, an interpretation notebook reads saved tables only.

## Rules built into the code

* **Split by patient.** No patient is in two parts or two folds (`src/features.py`, `src/tasks.py`).
* **Permitted inputs.** Each task profile lists its inputs. `tasks.assert_permitted` refuses every other column; a run that adds a forbidden column on purpose must name it.
* **Fitted inside the fold.** Caps, imputation, rare-level pooling, scaling, a method for missing values and a resampler are fitted on the training part of a fold only.
* **Sealed test part.** The test patients of a task cannot be read until its model is locked (`locked_spec.json` with a SHA-256). The first evaluation writes `test_unsealed.json`; a later run must reproduce the same predictions.
* **Files that must not be edited.** `src/features.py`, `src/eda_helpers.py` and `src/tasks.py` have their fingerprints in the locks; `reports_qd/02_fe_report.qmd` also asserts against `src/features.py` and `src/fe_eval.py`.

## Reproduce

Requirements: Python 3.13 and, to render the reports, the [Quarto CLI](https://quarto.org/docs/get-started/) (tested with 1.8).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt           # exact versions: requirements.lock.txt

python run_eda.py                         # 01: notebooks/01_eda (01 … 08 and 02b)
python run_fe.py                          # 02: notebooks/02_fe (about 50 minutes)
python run_model.py 09                    # 03: one notebook of notebooks/03_task1_readmission by number (09 … 19)
python run_tasks.py task2_los             # 04: development, results, interpretation
python run_tasks.py task3_medchange       # 05: development, results, interpretation

python render_report.py 00_summary        # reports_qd/00_summary.qmd -> quarto_book/00_summary.html
python render_report.py 04_task2_los_report

python revision_checks.py                 # recomputes key numbers by another route (47 checks)
python src/features.py ; python src/modeling.py ; python src/tasks.py     # self-tests
```

In VS Code or Jupyter, choose the kernel **Python (diabetes130)** (or the `.venv` interpreter).

## What the final model of task 1 uses

The final model of task 1 is LightGBM on **all 47 original columns**, with minimal cleaning (`features.build_baseline`). This includes `weight` (97% missing), the two constant drug columns and the diagnosis codes at three digits. The exploratory analysis proposed to drop or group these columns, and the feature-engineering stage built 113 features that do so. On the training folds and on the test split the engineered features did not improve the model, so the selection rule kept the original columns. The engineered features and their dictionary (`data/processed/feature_dictionary.csv`) stay as documentation.

## Data

Diabetes 130-US Hospitals for Years 1999–2008, UCI Machine Learning Repository, [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J) (CC BY 4.0). The data set was described by Strack et al. (2014), "Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records", *BioMed Research International*, 781670.
