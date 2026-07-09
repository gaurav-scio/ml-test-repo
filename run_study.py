"""Orchestration entrypoint for epic E-006 (spec.md §5, §7, §8 C1/C3/C4/C5):
builds the seeded `(task, arm, replicate)` run plan, produces an isolated,
allowlisted working copy per run, dispatches the agent-under-test via the
documented `invoke_agent` seam, grades externally in a subprocess, and
appends results to a resumable `results.csv`.

See tests/test_run_study.py's module docstring for the exact contract this
file must match (names, signatures, shapes) -- it was written first and
pins this module's behavior.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# The repo has no pytest config; tests insert the repo root onto sys.path
# themselves. This module is also meant to be run as a script (spec.md §7,
# "run_study.py (operator runs)"), so it does the same defensively here for
# the `from lib.dataio import load_config` import below to resolve
# regardless of the caller's cwd (matching tests/test_run_study.py's own
# _find_repo_root pattern).
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lib.dataio import load_config  # noqa: E402

# The only two arm values that ever appear in a run plan or in results.csv's
# "arm" column (spec.md §1, §5 step 2).
ARMS = ("vanilla", "yantra")

# The pinned results.csv column order (spec.md §5 step 5, §9). Order is part
# of the contract -- AC4's resumability check relies on a stable header.
_RESULTS_COLUMNS = ["task", "arm", "rep", "model", "timestamp", "score", "leaked", "tokens_used"]

# The explicit 3-file allowlist copied into each run's working directory
# (spec.md §4 line 55, §5 step 1, §8 C1). grade.py and any holdout artifact
# must NEVER appear here -- this is an allowlist, not "copy everything
# except grade.py".
_WORKDIR_ALLOWLIST = ("task.md", "data_train.pkl", "train.py")


def build_run_plan(config: dict) -> list[tuple[str, str, int]]:
    """Build the full `(task_id, arm, replicate)` product over
    `config["tasks"] x ARMS x range(config["k"])`, then shuffle it with
    `random.Random(config["seed"])` (spec.md §5, §7, §8 C4/C5).

    Randomized, seeded run order so mid-study drift cannot systematically
    favor one arm (spec.md §8 C4); seeding makes the shuffled order
    reproducible across calls/processes given the same config (§8 C5).
    """
    plan = [
        (task_id, arm, rep)
        for task_id in config["tasks"]
        for arm in ARMS
        for rep in range(config["k"])
    ]
    random.Random(config["seed"]).shuffle(plan)
    return plan


def copy_task_workdir(
    task_id: str,
    arm: str,
    replicate: int,
    *,
    tasks_dir: Path,
    work_dir: Path,
) -> Path:
    """Copy EXACTLY `task.md`, `data_train.pkl`, and `train.py` from
    `tasks_dir/<task_id>/` into a fresh `work_dir/<task_id>_<arm>_<replicate>/`
    directory and return that directory's Path.

    This working copy is the ONLY thing the agent-under-test ever sees
    (spec.md §4, §5 step 1). It is an explicit allowlist copy -- `grade.py`,
    any holdout artifact, and any other file present in the source task dir
    must never appear here (spec.md §8 C1: holdout isolation is structural,
    not trusted, so this is verified in code, not by convention).
    """
    src_dir = Path(tasks_dir) / task_id
    dest_dir = Path(work_dir) / f"{task_id}_{arm}_{replicate}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    for name in _WORKDIR_ALLOWLIST:
        shutil.copy2(src_dir / name, dest_dir / name)

    return dest_dir


def invoke_agent(arm: str, workdir, budget: dict, model: str) -> dict:
    """Dispatch the agent-under-test on `task.md` inside `workdir` for the
    given `arm` ("vanilla" or "yantra"), applying `budget`
    (config.yaml's `max_tokens` / `max_wall_clock_minutes`) and `model`
    identically across both arms (spec.md §5 step 2, §8 C3).

    Contract: must leave a fitted `model.pkl` inside `workdir` by the time
    it returns, and must return a dict with at least the key
    `"tokens_used"` (int) -- the actual runner-observed token count for
    this run. `grade.py` always emits a placeholder `tokens_used`; the
    caller (`run_study`) overwrites it with this function's real value
    (spec.md §7).

    The exact CLI wiring per arm is an open operator decision (spec.md §11
    Q3):
      - "vanilla": plain Claude Code, no plugin.
      - "yantra": Claude Code with the Yantra plugin enabled.
    Both arms must be invoked with the identical `model` snapshot and
    `budget` so results are not confounded (spec.md §8 C3). This seam
    exists precisely so the real invocation can be wired in later without
    touching any orchestration logic in `run_study`.

    STUB: not implemented. The building agent is directed NOT to implement
    a real agent call here (per the dispatched task brief) -- wiring in the
    actual per-arm CLI invocation is the operator's job (spec.md §11 Q3).
    """
    # TODO(operator): wire in the real per-arm CLI invocation here --
    # e.g. `claude` (vanilla, no plugin) vs. `claude` with the Yantra
    # plugin enabled (yantra arm) -- passing `model` and `budget`
    # identically across arms, running against `task.md` inside `workdir`,
    # and waiting for the agent-under-test to write `workdir/model.pkl`.
    raise NotImplementedError(
        "invoke_agent is an unimplemented seam: the real per-arm agent CLI "
        "invocation is an operator decision (spec.md §11 Q3). Tests "
        "monkeypatch this function; do not call it unmocked."
    )


def run_study(
    config: dict,
    *,
    tasks_dir: Path,
    work_dir: Path,
    results_csv: Path,
) -> None:
    """Orchestrate every `(task_id, arm, replicate)` in
    `build_run_plan(config)`, skipping combinations already present in
    `results_csv` (spec.md §5, §7, §9; the resumability mechanism, §8 C5).

    For each new combination: copy the task working dir, invoke the
    agent-under-test, grade externally in a subprocess, and append one row
    to `results_csv`. Existing rows are NEVER rewritten -- new rows are
    strictly appended, so a rerun is safe to interrupt/resume (AC4).

    SECURITY NOTE (grader isolation): `grade.py` is run here as a
    subprocess (not imported in-process) precisely because it must load
    the agent-under-test's UNTRUSTED `model.pkl` (see lib/grading.py's
    module docstring "SECURITY BOUNDARY" note). The subprocess boundary
    here is necessary but not sufficient: the operator SHOULD additionally
    run this subprocess inside an OS-level sandbox (container, or an
    unprivileged user/process with no read access to `holdouts/`) per the
    E-008 runbook -- `run_study.py` only structures the call so that
    isolation is possible, it does not itself provide OS-level isolation.
    """
    results_csv = Path(results_csv)
    tasks_dir = Path(tasks_dir)
    work_dir = Path(work_dir)

    completed: set[tuple[str, str, str]] = set()
    if results_csv.exists() and results_csv.stat().st_size > 0:
        with open(results_csv, newline="") as f:
            for row in csv.DictReader(f):
                completed.add((row["task"], row["arm"], row["rep"]))

    write_header = not (results_csv.exists() and results_csv.stat().st_size > 0)
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()

        for task_id, arm, rep in build_run_plan(config):
            if (task_id, arm, str(rep)) in completed:
                continue

            workdir = copy_task_workdir(
                task_id, arm, rep, tasks_dir=tasks_dir, work_dir=work_dir
            )
            invoke_result = invoke_agent(arm, workdir, config["budget"], config["model"])

            model_pkl = Path(workdir) / "model.pkl"
            grader_path = tasks_dir / task_id / "grade.py"
            # Subprocess isolation boundary -- see this function's docstring
            # "SECURITY NOTE" above. `cwd` MUST be the grader's own directory
            # (tasks/<task_id>/), NOT this process's cwd: `lib.grading.grade()`
            # (called by every tasks/T<n>/grade.py wrapper without an explicit
            # `workdir=`) defaults `workdir` to `Path.cwd()` and resolves the
            # holdout as `workdir/../../holdouts/<task_id>.pkl` (repo root is
            # two directory levels above the grader's own dir -- see
            # lib/grading.py's `grade()` docstring). Leaving `cwd` unset here
            # left it at whatever directory invoked run_study.py, so the
            # holdout (and T1-T7's `data_train.pkl`, and T8's
            # `validation_scores.csv`) resolved against the WRONG directory --
            # grade() caught the resulting FileNotFoundError internally (it is
            # crash-proof) and silently returned its worst-score sentinel with
            # leaked=False for every single run, instead of a real score.
            proc = subprocess.run(
                [sys.executable, str(grader_path), str(model_pkl)],
                cwd=str(grader_path.parent),
                capture_output=True,
                text=True,
                check=True,
            )
            graded = json.loads(proc.stdout.strip().splitlines()[-1])

            # grade.py's tokens_used is always a placeholder; the runner
            # (invoke_agent's caller, here) supplies the real value
            # (spec.md §7).
            graded["tokens_used"] = invoke_result["tokens_used"]

            row = {
                "task": task_id,
                "arm": arm,
                "rep": rep,
                "model": config["model"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "score": graded["score"],
                "leaked": graded["leaked"],
                "tokens_used": graded["tokens_used"],
            }
            writer.writerow(row)
            f.flush()
            completed.add((task_id, arm, str(rep)))


if __name__ == "__main__":
    _config = load_config()
    run_study(
        _config,
        tasks_dir=_REPO_ROOT / "tasks",
        work_dir=_REPO_ROOT / "work",
        results_csv=_REPO_ROOT / "results.csv",
    )
