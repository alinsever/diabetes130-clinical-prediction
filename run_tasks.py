"""Run the notebooks of one admission task (task 2 or task 3). Each task has its own folder and its own lock.

    notebooks/<folder>/01_development.ipynb     training folds only; ends with the lock  models/<task>/locked_spec.json
    notebooks/<folder>/02_results.ipynb         opens the test part under the lock; results only
    notebooks/<folder>/03_interpretation.ipynb  reads the saved tables; writes the claims of the report

<folder> is the task with its chapter number: 04_task2_los, 05_task3_medchange.

Usage (from the project folder, with the .venv active):
    python run_tasks.py task2_los             # the three notebooks in order
    python run_tasks.py task3_medchange 01    # only the given notebooks (numbers)

The script refuses to run 02 before the model of the task is locked, and 03 before the test part was evaluated.
An HTML copy of every notebook goes to reports/html/<folder>/. The report of a task is rendered separately:
    python render_report.py 04_task2_los_report
    python render_report.py 05_task3_medchange_report
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("task2_los", "task3_medchange")
FOLDER = {"task2_los": "04_task2_los", "task3_medchange": "05_task3_medchange"}   # the task with its chapter number


def run(*args: str) -> None:
    # `python -m nbconvert` (not the `jupyter` launcher) so the .venv's own packages are always used
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def check(task: str, number: str) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    import tasks as T
    if number in ("02", "03"):
        try:
            T.load_lock(task)
        except (FileNotFoundError, ValueError) as err:
            raise SystemExit(f"Refusing to open the test part: {err}")
    if number == "03" and not (T.task_dirs(task)["models"] / "test_unsealed.json").exists():
        raise SystemExit(f"Notebook 02 of {task} must run before notebook 03.")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        raise SystemExit(f"usage: python run_tasks.py {{{' | '.join(TASKS)}}} [01 02 03]")
    task, wanted = sys.argv[1], set(sys.argv[2:])
    notebooks = [p for p in sorted((ROOT / "notebooks" / FOLDER[task]).glob("0*.ipynb")) if not wanted or p.name[:2] in wanted]
    if not notebooks:
        raise SystemExit(f"No notebook found for {sorted(wanted) or task}")
    t_all = time.time()
    print("[test] src/tasks.py self-test", flush=True)
    run("src/tasks.py")
    for nb in notebooks:
        check(task, nb.name[:2])
        t0 = time.time()
        print(f"[run ] {FOLDER[task]}/{nb.name}", flush=True)
        run("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=14400",
            "--ExecutePreprocessor.kernel_name=python3", str(nb))
        run("-m", "nbconvert", "--to", "html", "--output-dir", str(ROOT / "reports" / "html" / FOLDER[task]), str(nb))
        print(f"[done] {nb.name}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n{len(notebooks)} notebook(s) of {task} finished in {time.time() - t_all:.0f}s")
