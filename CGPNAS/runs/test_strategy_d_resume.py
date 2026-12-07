"""
Checks that Strategy D survives interruptions: runs a tiny copy of the notebook in a temporary
folder, kills its kernel during the pilot, the search and the final training, and verifies that
each run resumes without repeating finished work, redrawing individuals or losing parameters.
Takes a few minutes on the GPU and never touches the real results.
"""
import json
import math
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_strategy_d as runner

ROOT = runner.ROOT
TINY = [                      # exact replacements that shrink the notebook, per text in its code cells
    ("POP_SIZE = 12", "POP_SIZE = 4"),
    ("N_GEN = 10 ", "N_GEN = 2 "),
    ("PILOT_NETS = {1: 21, 2: 9}", "PILOT_NETS = {1: 3, 2: 3}"),
    ("FINAL_EPOCHS = 100", "FINAL_EPOCHS = 6"),
    ("COST_BOUNDS = (60, 110)", "COST_BOUNDS = (0, 1e9)"),
    ('X_VALID, Y_VALID = X_FULL[valid_idx], Y_FULL[valid_idx]',
     'X_VALID, Y_VALID = X_FULL[valid_idx][:512], Y_FULL[valid_idx][:512]\n'
     'X_SEARCH, Y_SEARCH = X_SEARCH[:1024], Y_SEARCH[:1024]\n'
     'X_FULL, Y_FULL, X_TEST, Y_TEST = X_FULL[:1024], Y_FULL[:1024], X_TEST[:512], Y_TEST[:512]'),
    # Tiny networks cannot reach the real limits: stop some of them at epoch 3, chosen by their MACs
    ('def threshold_at(macs, s):\n    return limit_of(macs, THRESHOLDS["checkpoints"][s])',
     'def threshold_at(macs, s):\n    return 1000.0 if s == 0 or int(macs * 1000) % 3 else -1.0'),
]
KILL_AT = ["pilot net  1 | stopped by C at E1 | epoch  4",    # during the pilot
           "gen  1 | E2 =  3 ep | ind  1",                    # first generation, between checkpoints
           "gen  2 | E1 =  1 ep | ind  1",                    # needs the saved random state to redraw the same children
           "gen  2 | E3 = 10 ep",
           "A1 | epoch   3/6"]                                # final training


def build_tiny_notebook(folder):
    notebook = json.loads(runner.NOTEBOOK.read_text(encoding="utf-8"))
    pending = dict(TINY)                                      # replacements not applied yet
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])                        # source of the cell
        for old in list(pending):
            if old in text:
                text = text.replace(old, pending.pop(old))
        text = text.replace('Path("results_strategy_d")', f'Path(r"{folder / "results"}")')
        text = text.replace('Path.home() / "cgpnas_checkpoints" / "strategy_d"', f'Path(r"{folder / "live"}")')
        cell["source"] = text.splitlines(keepends=True)
    assert not pending, f"Replacements not applied: {list(pending)}"
    first = notebook["cells"][2]                              # configuration cell: the kernel starts in the temp folder
    first["source"] = [f'import os, sys; os.chdir(r"{ROOT}"); sys.path.insert(0, os.getcwd())\n'] + first["source"]
    path = folder / "tiny.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    return path


def kill_kernels_on_markers(log_path, done):
    """Kill the kernel the first time each marker appears in the log, each kill in a new session."""
    for kills, marker in enumerate(KILL_AT):
        while not done.is_set():
            log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""   # what has been printed so far
            if marker in log and log.count("--- session") > kills:
                break
            time.sleep(0.2)
        killed = False                                        # True once the kernel of this session is dead
        while not done.is_set() and not killed:
            try:
                for child in psutil.Process(runner.CURRENT_JOB.pid).children(recursive=True):
                    if "ipykernel" in " ".join(child.cmdline()):
                        child.kill()
                        killed = True
                        print(f"killed the kernel after: {marker}", flush=True)
            except psutil.Error:
                pass
            time.sleep(0.2)


def main():
    folder = Path(tempfile.mkdtemp(prefix="strategy_d_test_"))
    notebook = build_tiny_notebook(folder)
    runner.NOTEBOOK, runner.RESULTS, runner.LIVE_ROOT = notebook, folder / "results", folder / "live"
    runner.LOG, runner.STDERR_LOG = folder / "queue.log", folder / "stderr.txt"
    runner.POLL_SECONDS, runner.RETRY_SECONDS = 1, 1
    output = folder / "executed.ipynb"                        # executed notebook of the run
    run_dir = folder / "results" / "seed_1"
    log_path = run_dir / "run.log"

    done = threading.Event()                                  # tells the killer thread that the run is over
    killer = threading.Thread(target=kill_kernels_on_markers, args=(log_path, done), daemon=True)
    killer.start()
    finished = runner.run_until_done("test", 1, output)
    done.set()
    if not finished:
        print((folder / "stderr.txt").read_text(encoding="utf-8", errors="replace")[-3000:])
    assert finished, "The run did not finish"

    log = log_path.read_text(encoding="utf-8")                # everything printed across all the sessions
    assert log.count("--- session") >= len(KILL_AT) + 1, "Some kill did not happen"
    assert "does not match" not in log, "A resumed generation redrew different individuals"

    # Every line is printed after its checkpoint is saved, so a finished step must appear exactly once
    pilot_steps = Counter(re.findall(r"pilot net +(\d+) \| stopped by C at E\d \| epoch +(\d+)", log))
    assert set(pilot_steps.values()) == {1}, f"Pilot epochs repeated: {pilot_steps}"
    assert len(pilot_steps) == 6 * 10, f"Pilot epochs missing: {len(pilot_steps)}"
    search_steps = Counter(re.findall(r"gen +(\d+) \| E(\d) = +\d+ ep \| ind +(\d+)", log))
    assert set(search_steps.values()) == {1}, f"Search stages repeated: {search_steps}"
    final_steps = Counter(re.findall(r"(A\d) \| epoch +(\d+)/6", log))
    assert set(final_steps.values()) == {1} and len(final_steps) == 3 * 6, f"Final epochs wrong: {final_steps}"

    # The threshold must decide: stopped networks at E2 never reach E3, the others always do
    archive = pd.read_csv(run_dir / "search_archive.csv")
    assert len(archive) == 4 * 2 and not archive.failed.any()
    reached_e2 = archive[archive.epochs >= 3]                 # networks that passed epoch 1 (all, in this test)
    assert len(reached_e2) == 8
    for row in reached_e2.itertuples():
        assert (row.stage == 3) == (row.err_e2 <= row.thr_e2), f"Wrong decision for individual {row.gen}/{row.ind}"

    # The learning rate of the final training must follow the cosine despite the kill
    final = pd.read_pickle(run_dir / "A1_final.pkl")["history"]
    assert [row["epoch"] for row in final] == list(range(1, 7))
    expected = [0.025 * (1 + math.cos(math.pi * k / 6)) / 2 for k in range(6)]   # cosine over 6 epochs
    assert all(abs(row["lr"] - lr) < 1e-9 for row, lr in zip(final, expected)), "Learning rate schedule broken"

    # Parameters and results must be there, and the live checkpoints gone
    info = json.loads((run_dir / "run_info.json").read_text())
    assert info["thresholds"]["checkpoints"][1]["epoch"] == 3 and info["optimizer"]["lr"] == 0.025
    assert (folder / "results" / "thresholds.json").exists() and (run_dir / "final_summary.csv").exists()
    assert len((run_dir / "sessions.jsonl").read_text().splitlines()) >= len(KILL_AT) + 1
    assert output.exists(), "The executed notebook was not saved"
    assert not list((folder / "live" / "seed_1").rglob("*.pt")), "Live checkpoints were not deleted"
    print(f"ALL CHECKS PASSED ({log.count('--- session')} sessions)")
    shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
