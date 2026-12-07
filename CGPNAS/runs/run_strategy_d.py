"""
Runs Strategy D unattended: it waits until the Grid Overture test jobs are over, then executes
the notebook for seeds 1, 2 and 3 and refreshes the main notebook with all the results. A failed
job restarts and resumes from the checkpoints the notebook keeps, on battery it waits for stable
AC power, and a hung job is killed. Everything it does is appended to runs/queue_d.log.
"""
import ctypes
import msvcrt
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent           # CGPNAS folder
RUNS = ROOT / "runs"
NOTEBOOK = ROOT / "strategy_d_threshold_nas.ipynb"
RESULTS = ROOT / "results_strategy_d"
LIVE_ROOT = Path.home() / "cgpnas_checkpoints" / "strategy_d"   # same folder as LIVE_ROOT in the notebook
PYTHON = Path(sys.executable).with_name("python.exe")   # not pythonw.exe: the Jupyter kernel needs standard streams

LOG = RUNS / "queue_d.log"
STDERR_LOG = RUNS / "queue_d_stderr.txt"
LOCK = RUNS / "queue_d.lock"
STARTED = RUNS / "queue_d.started"                      # the initial wait is over: a reboot does not repeat it
FINISHED = RUNS / "queue_d.finished"
START_NOW = RUNS / "START_NOW"                          # create this file to skip the wait for Grid Overture

# Test and batch work of Grid Overture. Its dev servers (vite, gostudio) stay open forever and sit idle
BUSY_PATTERN = re.compile(r"pytest|playwright|gridoverture\.|grid_overture\.|venvs[\\/]grid-overture", re.I)
IGNORED_PATTERN = re.compile(r"gostudio|vite", re.I)
QUIET_MINUTES = 20        # Grid Overture counts as finished after this long without activity
MIN_CPU_SECONDS = 1.0     # CPU a process must use between polls to count as active; a hung test uses none
MAX_LOAD_PERCENT = 50     # total CPU load above this also delays the start, whatever is causing it
POLL_SECONDS = 60

AC_STABLE_MINUTES = 5     # returning to AC with a live CUDA context crashed the NVIDIA driver twice
HANG_MINUTES = 45         # a job without new checkpoints for this long is killed and resumed
MAX_FAILURES = 3          # consecutive failures without new checkpoints before the queue stops
RETRY_SECONDS = 60        # pause before retrying, so the driver can recover

CURRENT_JOB = None        # subprocess of the running job


def log(message):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"[runner] {datetime.now():%Y-%m-%d %H:%M:%S} {message}\n")
    except OSError:
        pass                                                    # OneDrive can lock the log; losing a line is harmless


def on_battery():
    battery = psutil.sensors_battery()
    return battery is not None and not battery.power_plugged


def busy_processes():
    """Grid Overture test and batch processes as {pid: (CPU seconds used so far, command line)}."""
    found = {}                                                  # pid -> (cumulative CPU seconds, command line)
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (process.info["name"] or "").lower()         # executable name
            command = " ".join(process.info["cmdline"] or [])   # full command line
            if name.startswith(("python", "node")) and BUSY_PATTERN.search(command) \
                    and not IGNORED_PATTERN.search(command):
                times = process.cpu_times()                     # CPU used by this process so far
                found[process.pid] = (times.user + times.system, command)
        except psutil.Error:
            continue
    return found


def wait_for_grid_overture():
    """Block until Grid Overture has been quiet for QUIET_MINUTES, or until START_NOW appears."""
    quiet_since = time.time()                                   # start of the current quiet period
    last_report = 0.0                                           # time of the last status line in the log
    previous = {}                                               # process table of the previous poll
    psutil.cpu_percent()
    while time.time() - quiet_since < QUIET_MINUTES * 60:
        if START_NOW.exists():
            START_NOW.unlink()
            log("START_NOW found: skipping the wait for Grid Overture")
            return
        time.sleep(POLL_SECONDS)
        current = busy_processes()                              # process table of this poll
        active = [command for pid, (cpu, command) in current.items()
                  if cpu - previous.get(pid, (0.0,))[0] >= MIN_CPU_SECONDS]   # processes that did work since last poll
        load = psutil.cpu_percent()                             # total CPU load since last poll
        previous = current
        if active or load > MAX_LOAD_PERCENT:
            quiet_since = time.time()
        if time.time() - last_report >= 30 * 60:
            last_report = time.time()
            quiet = (time.time() - quiet_since) / 60            # minutes without activity so far
            log(f"waiting for Grid Overture: {len(active)} active processes, CPU {load:.0f}%, quiet for {quiet:.0f} min"
                + (f", for example: {active[0][:120]}" if active else ""))
    log(f"Grid Overture has been quiet for {QUIET_MINUTES} min")


def wait_for_ac():
    """If the laptop is on battery, block until it has been back on AC for AC_STABLE_MINUTES."""
    if not on_battery():
        return
    log("on battery: waiting for stable AC power")
    stable_since = None                                         # when AC power came back; None while on battery
    while stable_since is None or time.time() - stable_since < AC_STABLE_MINUTES * 60:
        time.sleep(10)
        if on_battery():
            stable_since = None
        elif stable_since is None:
            stable_since = time.time()


def last_progress(seed):
    """Time of the newest checkpoint or result of a job; the logs do not count as progress."""
    newest = 0.0                                                # newest modification time found
    for folder in (RESULTS / f"seed_{seed}", RESULTS / "pilot", LIVE_ROOT):
        for path in folder.rglob("*"):
            try:
                if path.is_file() and path.name not in ("run.log", "sessions.jsonl") and "notebooks" not in path.parts:
                    newest = max(newest, path.stat().st_mtime)
            except OSError:
                continue
    return newest


def kill_job(process):
    try:
        for child in psutil.Process(process.pid).children(recursive=True):
            child.kill()
    except psutil.Error:
        pass                                                    # the job ended on its own in the meantime
    process.kill()


def run_job(seed, output):
    """
    Execute the whole notebook once; the executed copy is written only if every cell succeeds.

    Args:
        seed: Value of SEED in the notebook.
        output: Path of the executed notebook.

    Returns:
        True if the notebook finished without errors.
    """
    global CURRENT_JOB
    scratch = LIVE_ROOT / "notebooks"                           # outside OneDrive until the notebook is complete
    scratch.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CGPNAS_SEED": str(seed), "PYTHONHASHSEED": "0"}   # fixed hashing, for identical restarts
    command = [str(PYTHON), "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(NOTEBOOK),
               "--ExecutePreprocessor.timeout=-1", "--output-dir", str(scratch), "--output", output.stem]
    start = time.time()                                         # the hang timer never starts before the job does
    with open(STDERR_LOG, "ab") as stderr:
        CURRENT_JOB = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stderr, stderr=stderr,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
        while CURRENT_JOB.poll() is None:
            time.sleep(POLL_SECONDS)
            if time.time() - max(start, last_progress(seed)) > HANG_MINUTES * 60:
                log(f"no new checkpoint for {HANG_MINUTES} min: killing the job, it will resume")
                kill_job(CURRENT_JOB)
    if CURRENT_JOB.returncode != 0:
        return False
    for _ in range(60):                                         # OneDrive can lock a file for a moment while it syncs
        try:
            os.replace(scratch / output.name, output)
            return True
        except PermissionError:
            time.sleep(5)
    return False


def run_until_done(name, seed, output):
    """
    Run a job, resuming after every failure, until it finishes.

    Args:
        name: Name of the job in the log.
        seed: Value of SEED in the notebook.
        output: Path of the executed notebook.

    Returns:
        False if it failed MAX_FAILURES times in a row without any new checkpoint.
    """
    failures = 0                                                # consecutive failures without progress
    while True:
        wait_for_ac()
        before = last_progress(seed)                            # newest checkpoint before this attempt
        log(f"JOB START {name}")
        try:
            finished = run_job(seed, output)                    # True if every cell of the notebook succeeded
        except OSError as e:
            log(f"could not run the job: {e}")
            finished = False
        if finished:
            log(f"JOB FINISHED {name}")
            return True
        if on_battery():
            log(f"JOB PAUSED {name}: on battery")
            continue
        failures = 0 if last_progress(seed) > before else failures + 1
        log(f"JOB FAILED {name} ({failures}/{MAX_FAILURES} without progress), details in {STDERR_LOG.name}")
        if failures >= MAX_FAILURES:
            return False
        time.sleep(RETRY_SECONDS)


def main():
    lock_file = open(LOCK, "w")                                 # released by Windows even after a crash
    try:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return                                                  # another instance is already running
    # Keep the laptop awake while this thread lives: on AC it hibernates after 12 h without user activity
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

    log(f"QUEUE START pid {os.getpid()}")
    if not STARTED.exists():
        wait_for_grid_overture()
        STARTED.touch()
    jobs = [(f"seed {seed}", seed, RUNS / f"strategy_d_seed{seed}.ipynb") for seed in (1, 2, 3)]   # finished = file exists
    for name, seed, output in jobs:
        if not output.exists() and not run_until_done(name, seed, output):
            log("QUEUE STOPPED: the job keeps failing without progress")
            return
    if not FINISHED.exists() and not run_until_done("main notebook refresh", 1, NOTEBOOK):
        log("QUEUE STOPPED: the refresh of the main notebook keeps failing")
        return
    FINISHED.touch()
    log("QUEUE FINISHED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(f"QUEUE CRASHED, run this script again to resume:\n{traceback.format_exc()}")
        raise
