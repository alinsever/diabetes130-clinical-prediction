"""Re-run the whole EDA from scratch.

Executes notebooks/01_eda/01 ... 08 in order (each saves its figures to reports/figures and tables to reports/tables)
and exports an HTML copy of every notebook to reports/html/01_eda. The Quarto report reports_qd/01_eda_report.qmd is
rendered separately with `python render_report.py`.

Usage (from the project folder, with the .venv active):
    python run_eda.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = sorted((ROOT / "notebooks" / "01_eda").glob("0*.ipynb"))
HTML_DIR = ROOT / "reports" / "html" / "01_eda"


def nbconvert(*args: str) -> None:
    # `python -m nbconvert` (not the `jupyter` launcher) so the .venv's own packages are always used
    subprocess.run([sys.executable, "-m", "nbconvert", *args], check=True)


if __name__ == "__main__":
    t_all = time.time()
    for nb in NOTEBOOKS:
        t0 = time.time()
        print(f"[run ] {nb.name}", flush=True)
        nbconvert("--to", "notebook", "--execute", "--inplace",
                  "--ExecutePreprocessor.timeout=1800", "--ExecutePreprocessor.kernel_name=python3", str(nb))
        nbconvert("--to", "html", "--output-dir", str(HTML_DIR), str(nb))
        print(f"[done] {nb.name}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"\nAll {len(NOTEBOOKS)} notebooks finished in {time.time() - t_all:.0f}s")
    print("Report : python render_report.py  ->  quarto_book/01_eda_report.html (source: reports_qd/01_eda_report.qmd)")
    print("HTML   : reports/html/01_eda/")
