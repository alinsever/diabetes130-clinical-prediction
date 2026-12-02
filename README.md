# Diabetes 130-US Hospitals — reference results for three prediction tasks

This project has three prediction tasks on the Diabetes 130-US Hospitals data set. It is the reference solution of each one: what a correct workflow obtains, and what an incorrect one would report.

**Start here:** `reports/00_summary.html` — the chapters of the project in one document: the stages before the models, then one chapter per task with its profile, its results and its interpretation.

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
| Profile | `tasks/task1_readmission.yaml` | `tasks/task2_los.yaml` | `tasks/task3_medchange.yaml` |
| Report | `reports/03_task1_13…`, `03_task1_14…`, `03_task1_15-19_additions_report` | `reports/04_task2_los_report` | `reports/05_task3_medchange_report` |

The split is by patient in every task. The patients of task 1 keep their split in tasks 2 and 3 (`data/processed/splits_all.csv`).

## Where things are

The work has five chapters. The folders of the notebooks and the files of the reports have the number of their chapter, so they sort in reading order. `00_summary` gives the results of all chapters in one document.

| Chapter | Notebooks | Reports (`reports/`) | Code | Models | Tables and figures |
|---|---|---|---|---|---|
| **00 Summary** | — | `00_summary` | — | — | — |
| **01 Exploratory analysis** (all tasks) | `notebooks/01_eda/01 … 08`, `02b` (statistics of missing values and outliers) | `01_eda_report`, `01b_data_quality_statistics_report` | `src/eda_helpers.py` | — | `reports/tables/0*.csv`, `reports/figures/0*.png` |
| **02 Feature engineering** (task 1) | `notebooks/02_fe/fe_01 … fe_08` | `02_fe_report` | `src/features.py`, `src/fe_eval.py` | — | `reports/tables/fe*.csv`, `reports/figures/fe*.png` |
| **03 Task 1: readmission** | `notebooks/03_task1_readmission/mod_09 … mod_14` (modelling), `mod_15 … mod_19` (additions) | `03_task1_09_…` to `03_task1_14_…` (one for each phase), `03_task1_15-19_additions_report` | `src/modeling.py` | `models/locked_spec.json`, `models/final_pipeline.joblib` | `reports/tables/mod*.csv`, `reports/figures/mod*.png` |
| **04 Task 2: length of stay** | `notebooks/04_task2_los/01_development`, `02_results`, `03_interpretation` | `04_task2_los_report` | `src/tasks.py` | `models/task2_los/` | `reports/task2_los/tables/`, `figures/` |
| **05 Task 3: medication change** | `notebooks/05_task3_medchange/01_development`, `02_results`, `03_interpretation` | `05_task3_medchange_report` | `src/tasks.py` | `models/task3_medchange/` | `reports/task3_medchange/tables/`, `figures/` |

Each report is a `.qmd` source with its rendered `.html` beside it. `reports/html/` has an HTML copy of each notebook, in folders with the same names as in `notebooks/`.

Chapter 01 is shared by the three tasks. Chapter 02 was made for task 1. Tasks 2 and 3 use none of its engineered features; they take from it the split of the patients (`data/processed/splits.csv`) and the cleaning and preprocessing code of `src/features.py`. `src/tasks.py` holds what the three tasks share: the profiles, the guard on the inputs and the split of all patients.

The notebook numbers of chapters 02 and 03 are the phase numbers of task 1 (feature engineering 01 to 08, modelling 09 to 14, additions 15 to 19). The tables and figures of a notebook start with the same number (`fe05_…`, `mod13_…`).

The additions of task 1: `mod_15` methods for missing values, `mod_16` methods for class imbalance, `mod_17` the payer as a subgroup, `mod_18` the cost of each hazard, `mod_19` interpretation.

## How a report is built

The reports of tasks 2 and 3, of the task 1 additions and of the data quality have three parts:

* **A. Method** — what was fixed before the results existed.
* **B. Results** — tables and figures, and one sentence per result that states the number.
* **C. Interpretation** — numbered claims. Each claim has a kind (prediction, association or limitation) and names the result of part B that it rests on. The report does not render if a claim rests on a result that part B does not show.

The notebooks follow the same split: a results notebook computes, an interpretation notebook reads saved tables only.

## Run

```powershell
.\.venv\Scripts\Activate.ps1              # Python 3.13; recreate with: py -3.13 -m venv .venv ; pip install -r requirements.txt
python run_eda.py                         # 01: notebooks/01_eda (01 … 08 and 02b)
python run_fe.py                          # 02: notebooks/02_fe (about 50 minutes)
python run_model.py 09                    # 03: one notebook of notebooks/03_task1_readmission by number (09 … 19)
python run_tasks.py task2_los             # 04: development, results, interpretation
python run_tasks.py task3_medchange       # 05: development, results, interpretation
python render_report.py 00_summary        # any report of reports/ by its name (needs the Quarto CLI)
python render_report.py 04_task2_los_report
python revision_checks.py                 # recomputes key numbers by another route (47 checks)
python src/features.py ; python src/modeling.py ; python src/tasks.py     # self-tests
```

In VS Code or Jupyter, choose the kernel **Python (diabetes130)** (or the `.venv` interpreter).

## Rules built into the code

* **Split by patient.** No patient is in two parts or two folds (`src/features.py`, `src/tasks.py`).
* **Permitted inputs.** Each task profile lists its inputs. `tasks.assert_permitted` refuses every other column; a run that adds a forbidden column on purpose must name it.
* **Fitted inside the fold.** Caps, imputation, rare-level pooling, scaling, a method for missing values and a resampler are fitted on the training part of a fold only.
* **Sealed test part.** The test patients of a task cannot be read until its model is locked (`locked_spec.json` with a SHA-256). The first evaluation writes `test_unsealed.json`; a later run must reproduce the same predictions.
* **Files that must not be edited.** `src/features.py`, `src/eda_helpers.py` and `src/tasks.py` have their fingerprints in the locks; `reports/02_fe_report.qmd` also asserts against `src/features.py` and `src/fe_eval.py`.

## What the final model of task 1 uses

The final model of task 1 is LightGBM on **all 47 original columns**, with minimal cleaning (`features.build_baseline`). This includes `weight` (97% missing), the two constant drug columns and the diagnosis codes at three digits. The exploratory analysis proposed to drop or group these columns, and the feature-engineering stage built 113 features that do so. On the training folds and on the test split the engineered features did not improve the model, so the selection rule kept the original columns. The engineered features and their dictionary (`data/processed/feature_dictionary.csv`) stay as documentation.
