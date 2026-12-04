"""Render a report of reports_qd/ with this project's virtual environment and put the result in quarto_book/.

Usage (from the project folder, with the .venv active):
    python render_report.py                 # reports_qd/01_eda_report.qmd -> quarto_book/01_eda_report.html (self-contained)
    python render_report.py 02_fe_report    # reports_qd/02_fe_report.qmd  -> quarto_book/02_fe_report.html (name with or without .qmd)
    python render_report.py --to pdf        # any extra arguments are passed on to `quarto render` (pdf needs LaTeX)

The reports are numbered in reading order: 00_summary, 01_eda_report, 01b_data_quality_statistics_report, 02_fe_report,
03_task1_09_... to 03_task1_15-19_additions_report, 04_task2_los_report, 05_task3_medchange_report.

Quarto must know which Python runs the code cells. This script points it at the interpreter that runs the
script (the .venv), so nothing has to be configured by hand.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "reports_qd"     # .qmd sources (and the citation style)
OUTPUT_DIR = ROOT / "quarto_book"    # rendered reports
OUTPUT_EXT = (".html", ".pdf", ".docx")


def pick_report(args: list[str]) -> tuple[Path, list[str]]:
    """The first argument, if it does not start with '-', names the report (default: 01_eda_report)."""
    name = "01_eda_report"
    if args and not args[0].startswith("-"):
        name, args = args[0], args[1:]
    path = SOURCE_DIR / (name if name.endswith(".qmd") else f"{name}.qmd")
    if not path.exists():
        raise SystemExit(f"Report not found: {path}")
    return path, args


def find_quarto() -> str:
    exe = shutil.which("quarto")
    if exe:
        return exe
    for candidate in (Path(sys.executable).parent / "quarto.exe", Path(sys.executable).parent / "quarto"):
        if candidate.exists():                       # `pip install quarto-cli` puts it next to python
            return str(candidate)
    raise SystemExit("Quarto CLI not found. Install it from https://quarto.org/docs/get-started/ "
                     "(or `pip install quarto-cli` into the .venv) and run this script again.")


def move_outputs(report: Path, since: float) -> None:
    """Quarto writes the output beside the source; move what this render produced into quarto_book/."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for ext in OUTPUT_EXT:
        out = report.with_suffix(ext)
        if out.exists() and out.stat().st_mtime >= since:
            target = OUTPUT_DIR / out.name
            shutil.move(str(out), str(target))
            print(f"-> {target.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    env = {**os.environ, "QUARTO_PYTHON": sys.executable, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    report, extra = pick_report(sys.argv[1:])
    # Quarto keeps a Jupyter kernel alive between renders and would reuse the environment variables of the first one
    # (for example FE_REPORT_QUICK), so the kernel daemon is switched off.
    if "--no-execute-daemon" not in extra:
        extra = [*extra, "--no-execute-daemon"]
    cmd = [find_quarto(), "render", str(report), *extra]
    print(" ".join(cmd), flush=True)
    start = time.time() - 1
    code = subprocess.run(cmd, env=env).returncode
    if code == 0:
        move_outputs(report, start)
    sys.exit(code)
