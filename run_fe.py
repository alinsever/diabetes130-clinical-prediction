"""Re-run the whole feature-engineering stage from scratch.

1. self-test of the pipeline (python src/features.py: ICD-9 rules, leakage guard, determinism, patient-disjoint splits, ...)
2. executes notebooks/02_fe/fe_01 ... fe_08 in order. They write
     data/processed/   splits.csv, features_engineered.csv.gz, feature_sets.json, feature_dictionary.csv, sensitivity_first_encounter.csv
     reports/figures/  feNN_*.png        reports/tables/  feNN_*.csv
3. exports an HTML copy of every notebook to reports/html/02_fe

Usage (from the project folder, with the .venv active):
    python run_fe.py            # about 45-60 minutes (cross-validated model comparisons in fe_03, 05, 06, 07, 08)
    python run_fe.py 01 02      # only the given notebooks (numbers)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks" / "02_fe"
HTML_DIR = ROOT / "reports" / "html" / "02_fe"


def run(*args: str) -> None:
    # `python -m nbconvert` (not the `jupyter` launcher) so the .venv's own packages are always used
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


if __name__ == "__main__":
    wanted = set(sys.argv[1:])
    notebooks = [p for p in sorted(NB_DIR.glob("fe_0*.ipynb")) if not wanted or p.name[3:5] in wanted]
    t_all = time.time()
    print("[test] src/features.py self-test", flush=True)
    run("src/features.py")
    for nb in notebooks:
        t0 = time.time()
        print(f"[run ] {nb.name}", flush=True)
        run("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=3600",
            "--ExecutePreprocessor.kernel_name=python3", str(nb))
        run("-m", "nbconvert", "--to", "html", "--output-dir", str(HTML_DIR), str(nb))
        print(f"[done] {nb.name}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"\nAll {len(notebooks)} notebooks finished in {time.time() - t_all:.0f}s")
    print("Artefacts: data/processed/  |  figures: reports/figures/fe*  |  tables: reports/tables/fe*  |  HTML: reports/html/02_fe/")
