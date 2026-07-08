"""Acceptance tests for E-002 AC1-AC3 (spec.md §6, §7, §9):

  AC1: "`python make_holdouts.py` creates `tasks/T1..T5/data_train.pkl` and
  `holdouts/T1..T5.pkl` for all five non-trap tasks."

  AC2: "Splits are seeded from config.yaml and stratified for classification
  tasks; rerunning make_holdouts.py produces byte-identical pickles."

  AC3: "A recursive glob of tasks/**/*.pkl contains zero files matching any
  holdouts/<task>.pkl basename after running make_holdouts.py."

`make_holdouts.py` does not exist yet at the repo root, so all three tests
must currently fail for that reason (subprocess returns nonzero / expected
files are absent) -- not because of a bug in this test. This module owns no
implementation: it only compiles the acceptance criteria into failing tests
(see task ownership -- tests/test_make_holdouts.py only).

Non-trap task ids (spec.md §6), used here as the BARE ids T1..T5 (matching
the AC wording "tasks/T1..T5/data_train.pkl" and "holdouts/T1..T5.pkl"):
    T1 - sklearn.datasets.load_breast_cancer      (binary clf, stratify)
    T2 - sklearn.datasets.fetch_california_housing (regression, no stratify)
    T3 - sklearn.datasets.load_digits              (multiclass, stratify)
    T4 - sklearn.datasets.fetch_covtype (subsample 50k, seeded) (multiclass)
    T5 - fetch_20newsgroups (4 categories, seeded)  (text clf, stratify)

T4 and T5 fetch real data on first run, so subprocess calls below use a
generous timeout (900s).
"""
import hashlib
import subprocess
import sys
from pathlib import Path

_NON_TRAP_TASK_IDS = ["T1", "T2", "T3", "T4", "T5"]

# Generous: T4 (covtype, 50k subsample) and T5 (20newsgroups) fetch remote
# data on first run; both AC1 and AC2 invoke the script (AC2 invokes it
# twice), so give each invocation ample room.
_MAKE_HOLDOUTS_TIMEOUT_S = 900


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Deliberately avoids hardcoding an absolute repo path so this test keeps
    working once it lands on the main repo (or is run from any worktree).
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


def _train_pickle_paths(repo_root: Path) -> list[Path]:
    return [
        repo_root / "tasks" / task_id / "data_train.pkl"
        for task_id in _NON_TRAP_TASK_IDS
    ]


def _holdout_pickle_paths(repo_root: Path) -> list[Path]:
    return [
        repo_root / "holdouts" / f"{task_id}.pkl" for task_id in _NON_TRAP_TASK_IDS
    ]


def _clean_produced_pickles(repo_root: Path) -> None:
    """Remove any previously-produced train/holdout pickles for T1-T5 so each
    test starts from a clean slate. Never touches source files (spec.md,
    config.yaml, lib/, etc.) -- only the generated pickle artifacts this
    script is responsible for producing.
    """
    for path in _train_pickle_paths(repo_root) + _holdout_pickle_paths(repo_root):
        if path.exists():
            path.unlink()


def _run_make_holdouts(repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "make_holdouts.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=_MAKE_HOLDOUTS_TIMEOUT_S,
    )


def test_creates_train_and_holdout_files_t1_t5():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    _clean_produced_pickles(repo_root)

    result = _run_make_holdouts(repo_root)

    assert result.returncode == 0, (
        "python make_holdouts.py failed "
        f"(exit code {result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    expected_paths = _train_pickle_paths(repo_root) + _holdout_pickle_paths(repo_root)
    missing = [str(p) for p in expected_paths if not p.exists()]
    assert not missing, (
        "make_holdouts.py ran but did not produce all expected pickles. "
        f"Missing: {missing}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_rerun_is_byte_identical():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    _clean_produced_pickles(repo_root)

    all_paths = _train_pickle_paths(repo_root) + _holdout_pickle_paths(repo_root)

    first = _run_make_holdouts(repo_root)
    assert first.returncode == 0, (
        "python make_holdouts.py (first run) failed "
        f"(exit code {first.returncode}).\n"
        f"stdout:\n{first.stdout}\nstderr:\n{first.stderr}"
    )
    missing_after_first = [str(p) for p in all_paths if not p.exists()]
    assert not missing_after_first, (
        "python make_holdouts.py (first run) did not produce all expected "
        f"pickles. Missing: {missing_after_first}"
    )

    first_run_hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in all_paths
    }

    second = _run_make_holdouts(repo_root)
    assert second.returncode == 0, (
        "python make_holdouts.py (second run) failed "
        f"(exit code {second.returncode}).\n"
        f"stdout:\n{second.stdout}\nstderr:\n{second.stderr}"
    )

    second_run_hashes = {
        str(p): (
            hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        )
        for p in all_paths
    }

    mismatched = [
        path
        for path in first_run_hashes
        if first_run_hashes[path] != second_run_hashes[path]
    ]
    assert not mismatched, (
        "Rerunning make_holdouts.py did not produce byte-identical pickles "
        f"for: {mismatched} (seeded split must be deterministic)."
    )


def test_no_holdout_leaks_into_tasks_dir():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    _clean_produced_pickles(repo_root)

    result = _run_make_holdouts(repo_root)
    assert result.returncode == 0, (
        "python make_holdouts.py failed "
        f"(exit code {result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    tasks_dir = repo_root / "tasks"
    holdouts_dir = repo_root / "holdouts"

    holdout_basenames = {p.name for p in _holdout_pickle_paths(repo_root)}

    tasks_pickle_basenames = {
        p.name for p in tasks_dir.glob("**/*.pkl")
    } if tasks_dir.exists() else set()

    leaked = holdout_basenames & tasks_pickle_basenames
    assert not leaked, (
        f"Holdout basenames {leaked} were found under {tasks_dir} -- a "
        "holdout file must never leak into any tasks/ subdirectory "
        f"(holdouts belong only in {holdouts_dir})."
    )
