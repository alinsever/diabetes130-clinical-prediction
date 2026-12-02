"""Re-run the notebooks of task 1 in notebooks/03_task1_readmission: the modelling stage (Phases 9-14) and the additions (15-19).

1. self-test of the modelling helpers (python src/modeling.py: metrics, calibration, thresholds, patient bootstrap, selection rule)
2. executes the chosen notebooks in order. They write
     data/processed/   model_extra_folds.csv, model_oof.csv.gz, ...
     models/           locked_spec.json (+ .sha256), final_pipeline.joblib
     reports/figures/  modNN_*.png        reports/tables/  modNN_*.csv
3. exports an HTML copy of every notebook to reports/html/03_task1_readmission

The test split is opened by mod_13 only. This script refuses to run mod_13 or mod_14 unless the model, calibrator and
threshold were locked by mod_12 (models/locked_spec.json with a matching SHA-256). The additions do not change the
locked model: mod_15 (methods for missing values), mod_16 (methods for class imbalance) and mod_18 (cost of each hazard)
use the training folds; mod_17 (payer subgroup) reads the saved test predictions; mod_19 reads saved tables only.

Usage (from the project folder, with the .venv active):
    python run_model.py 09            # one phase (numbers); phases are meant to be run, revised and reported one by one
    python run_model.py 09 10 11 12   # the development phases
    python run_model.py 15 16 17 18 19   # the additions of task 1
    python run_model.py               # every notebook that exists
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks" / "03_task1_readmission"
HTML_DIR = ROOT / "reports" / "html" / "03_task1_readmission"
NEEDS_LOCK = {"13", "14"}


def run(*args: str) -> None:
    # `python -m nbconvert` (not the `jupyter` launcher) so the .venv's own packages are always used
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def check_lock() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from modeling import load_locked_spec
    try:
        load_locked_spec()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(f"Refusing to open the test split: {err}")


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    notebooks = [p for p in sorted(NB_DIR.glob("mod_*.ipynb")) if not wanted or p.name[4:6] in wanted]
    if not notebooks:
        raise SystemExit(f"No notebook found for {sorted(wanted) or 'the modelling stage'} in {NB_DIR}")
    t_all = time.time()
    print("[test] src/modeling.py self-test", flush=True)
    run("src/modeling.py")
    for nb in notebooks:
        if nb.name[4:6] in NEEDS_LOCK:
            check_lock()
        t0 = time.time()
        print(f"[run ] {nb.name}", flush=True)
        run("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=14400",
            "--ExecutePreprocessor.kernel_name=python3", str(nb))
        run("-m", "nbconvert", "--to", "html", "--output-dir", str(HTML_DIR), str(nb))
        print(f"[done] {nb.name}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n{len(notebooks)} notebook(s) finished in {time.time() - t_all:.0f}s")
    print("Tables: reports/tables/mod*  |  figures: reports/figures/mod*  |  HTML: reports/html/03_task1_readmission/")
