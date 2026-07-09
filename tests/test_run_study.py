"""ACCEPTANCE-COMPILATION for epic E-006 (spec.md SS5, SS7, SS9): pins the
`run_study.py` orchestration contract -- run-plan construction, working-copy
isolation, mocked end-to-end results.csv shape, and resumability -- BEFORE
`run_study.py` exists. This module owns NO implementation (task ownership is
tests/test_run_study.py only; no run_study.py or other impl is created
here), and none of the four tests below may currently pass: `run_study.py`
does not exist yet at the repo root, so every test fails on `import
run_study` with ModuleNotFoundError -- not because of a bug in this test.

=============================================================================
THE run_study.py CONTRACT THIS FILE PINS (the future implementation MUST
match every name, signature, and shape below)
=============================================================================

Module-level names `run_study.py` must expose:

  ARMS
      A 2-tuple of the exact literal arm-name strings, in this order:
      `("vanilla", "yantra")`. These are the only two arm values that ever
      appear in a run plan or in results.csv's "arm" column (spec.md SS1,
      SS5 step 2).

  build_run_plan(config: dict) -> list[tuple[str, str, int]]
      Builds the full `(task_id, arm, replicate)` product over
      `config["tasks"] x ARMS x range(config["k"])` -- length ==
      `len(config["tasks"]) * len(ARMS) * config["k"]` -- covering every
      combination EXACTLY once, then shuffles it with
      `random.Random(config["seed"])` (spec.md SS5, SS7, SS8 C4/C5). Given
      the SAME config (same seed), repeated calls -- in this process or a
      fresh one -- return the IDENTICAL order; the returned order must
      differ from the natural (unshuffled) task-major/arm/replicate nested
      loop order (a real shuffle, not sorted/left-as-built).

  copy_task_workdir(task_id: str, arm: str, replicate: int, *,
                     tasks_dir: Path, work_dir: Path) -> Path
      Copies EXACTLY `tasks_dir/<task_id>/task.md`,
      `tasks_dir/<task_id>/data_train.pkl`, and
      `tasks_dir/<task_id>/train.py` into a fresh directory
      `work_dir/<task_id>_<arm>_<replicate>/` (creating parents as needed)
      and returns that directory's Path. This is an explicit ALLOWLIST
      copy, not "copy the whole task dir minus grade.py": `grade.py`, any
      holdout artifact, and any other file present in the source task dir
      must NEVER appear in the returned working copy (spec.md SS4 line 55,
      SS5 step 1, SS8 C1). The `<task_id>_<arm>_<replicate>` naming is
      pinned exactly (underscore-joined, replicate as a plain int, no
      zero-padding required).

  invoke_agent(arm: str, workdir, budget: dict, model: str) -> dict
      Carries a non-empty docstring describing this contract. Dispatches
      the agent-under-test on `task.md` inside `workdir` for the given
      `arm` ("vanilla" or "yantra"), applying `budget` (config.yaml's
      `max_tokens` / `max_wall_clock_minutes`) and `model` identically
      across arms (spec.md SS5 step 2, SS8 C3). Must leave a fitted
      `model.pkl` inside `workdir` by the time it returns. Returns a dict
      with at least the key `"tokens_used"` (int) -- the actual runner-
      observed token count for this run, which the caller (`run_study`)
      uses to fill grade.py's runner-supplied "tokens_used" field (spec.md
      SS7's grade.py always emits a placeholder `tokens_used`; the real
      value is the runner's, i.e. `invoke_agent`'s, to supply). The actual
      CLI wiring per arm is an open operator decision (spec.md SS11 Q3) --
      this seam exists precisely so it can be swapped in later without
      touching orchestration logic. Tests below monkeypatch this function
      so no real agent ever runs.

  run_study(config: dict, *, tasks_dir: Path, work_dir: Path,
            results_csv: Path) -> None
      The orchestration entrypoint. For every `(task_id, arm, replicate)`
      in `build_run_plan(config)` that is NOT already present in
      `results_csv` (matched by exact `(task, arm, rep)` triple -- this IS
      the resumability mechanism, spec.md SS7/SS9/SS8 C5):
        1. `copy_task_workdir(...)` into `work_dir`;
        2. `invoke_agent(arm, workdir, config["budget"], config["model"])`;
        3. run `python <tasks_dir>/<task_id>/grade.py <workdir>/model.pkl`
           as a subprocess and `json.loads` its single stdout line;
        4. overwrite that dict's `"tokens_used"` with the value
           `invoke_agent` returned;
        5. append ONE row to `results_csv` with columns EXACTLY, in this
           order: `["task", "arm", "rep", "model", "timestamp", "score",
           "leaked", "tokens_used"]` (spec.md SS5 "Record model snapshot
           and timestamp on every row"; `model` = `config["model"]`;
           `timestamp` = a non-empty string captured at append time).
      Rows for combinations already present in `results_csv` are NEVER
      rewritten -- new rows are strictly APPENDED, so every byte already on
      disk stays byte-for-byte identical across a rerun, and a rerun is
      safe to interrupt/resume. `results_csv`'s header is written once,
      only when the file does not already exist.

This module builds small FAKE task directories (task.md, data_train.pkl,
train.py, grade.py) under `tmp_path` for tests 2-4 instead of depending on
`make_holdouts.py`'s real fetch -- the behavior under test is run_study.py's
orchestration (product-building, copy allowlisting, csv-writing,
resumability), not real training or real grading (per the dispatched task
brief). Test 1 is the one exception: it reads the REAL `config.yaml` (via
the already-existing `lib.dataio.load_config`) since AC1 explicitly ties the
run-plan's size to that file's `tasks`/`k`.
"""
import csv
import math
import os
import pickle
import shutil
import sys
from pathlib import Path

# The repo has no pytest config / conftest.py, and `yantra test run` invokes
# the `pytest` executable directly (not `python -m pytest`), so the repo
# root is not automatically on sys.path. Insert it here (matching the
# pattern in tests/test_dataio.py, tests/test_leakcheck.py) so `run_study`
# and `lib` resolve regardless of the caller's cwd. The actual `import
# run_study` happens inside each test function below (not here) so each
# test fails independently and legibly while run_study.py does not exist,
# rather than one module-level ImportError erroring all four at once.


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Matches the identical helper in tests/test_make_holdouts.py and
    tests/test_grade.py -- avoids hardcoding an absolute repo path so this
    keeps working from any worktree.
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


_REPO_ROOT = _find_repo_root(Path(__file__).resolve().parent)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# The pinned results.csv column order (see module docstring, run_study()).
# A list (not a set) because ORDER is part of the contract -- test 4 relies
# on it to byte-compare a pre-seeded prefix against a rerun's output.
_RESULTS_COLUMNS_ORDER = [
    "task",
    "arm",
    "rep",
    "model",
    "timestamp",
    "score",
    "leaked",
    "tokens_used",
]
_RESULTS_COLUMNS = set(_RESULTS_COLUMNS_ORDER)


# A fake grader stub used by tests 3-4 in place of any real tasks/*/
# grade.py. It deliberately ignores its argv[1] (the model.pkl path) --
# real grading correctness is out of scope here (that's tests/test_grade.py
# territory); this only needs to satisfy run_study.py's pinned CLI/stdout
# contract (one JSON line, keys task/score/leaked/tokens_used; tokens_used
# is always a placeholder here because run_study.py must overwrite it with
# invoke_agent's real value -- spec.md SS7).
_FAKE_GRADE_PY = '''"""Fake grader stub built by tests/test_run_study.py fixtures only -- NOT
the real per-task grader contract (see tests/test_grade.py for that).
Ignores argv[1] entirely and prints one fixed JSON line so what's under
test is run_study.py's orchestration, not real grading.
"""
import json
from pathlib import Path

print(json.dumps({
    "task": Path(__file__).resolve().parent.name,
    "score": 0.75,
    "leaked": False,
    "tokens_used": 0,
}))
'''


def _build_fake_tasks_dir(base: Path, task_ids: list[str]) -> Path:
    """Build base/tasks/<task_id>/{task.md,data_train.pkl,train.py,
    grade.py} for each task_id -- a minimal but structurally faithful
    stand-in for the real tasks/ tree, fast and hermetic (no real dataset
    fetch, no real holdout).
    """
    tasks_dir = base / "tasks"
    for task_id in task_ids:
        task_dir = tasks_dir / task_id
        task_dir.mkdir(parents=True)
        (task_dir / "task.md").write_text(
            "Build a classifier for the data in data_train.pkl.\n"
        )
        (task_dir / "data_train.pkl").write_bytes(pickle.dumps({"X": [0], "y": [0]}))
        (task_dir / "train.py").write_text(
            "raise NotImplementedError('stub for tests/test_run_study.py')\n"
        )
        (task_dir / "grade.py").write_text(_FAKE_GRADE_PY)
    return tasks_dir


def _make_recording_invoke_agent_stub():
    """Return (calls, stub) where `stub` matches invoke_agent's pinned
    signature `(arm, workdir, budget, model) -> dict`. It writes a
    placeholder model.pkl into `workdir` (so the downstream `python
    grade.py <model.pkl>` subprocess step has a real path to point at) and
    records every call's args in `calls`, so tests can assert invoke_agent
    was invoked exactly once per NEW combination -- and NOT at all for
    combinations already present in results.csv (AC4).
    """
    calls = []

    def _stub(arm, workdir, budget, model):
        calls.append((arm, str(workdir), budget, model))
        Path(workdir, "model.pkl").write_bytes(b"fake-model-bytes")
        return {"tokens_used": 4242}

    return calls, _stub


def _small_fake_config(task_ids: list[str]) -> dict:
    return {
        "model": "fake-model-snapshot",
        "budget": {"max_tokens": 100, "max_wall_clock_minutes": 1},
        "tasks": task_ids,
        "k": 1,
        "seed": 999,
    }


# ---------------------------------------------------------------------------
# AC1
# ---------------------------------------------------------------------------


def test_builds_shuffled_task_arm_replicate_product():
    import run_study
    from lib.dataio import load_config

    config = load_config()
    tasks = config["tasks"]
    k = config["k"]

    assert tuple(run_study.ARMS) == ("vanilla", "yantra")

    plan_a = run_study.build_run_plan(config)
    plan_b = run_study.build_run_plan(config)

    expected_len = len(tasks) * len(run_study.ARMS) * k
    assert len(plan_a) == expected_len, (
        f"expected len(tasks)*len(ARMS)*k == {expected_len} combinations, "
        f"got {len(plan_a)}"
    )

    expected_combos = {
        (task_id, arm, rep)
        for task_id in tasks
        for arm in run_study.ARMS
        for rep in range(k)
    }
    assert set(plan_a) == expected_combos, "plan must cover every combination"
    assert len(set(plan_a)) == len(plan_a), (
        "plan must cover every (task, arm, replicate) EXACTLY once -- found "
        "a duplicate"
    )

    assert plan_a == plan_b, (
        "build_run_plan(config) called twice with the same seed must "
        "return the IDENTICAL order -- got a different order on the "
        "second call"
    )

    natural_order = [
        (task_id, arm, rep)
        for task_id in tasks
        for arm in run_study.ARMS
        for rep in range(k)
    ]
    assert plan_a != natural_order, (
        "plan must actually be shuffled with random.Random(config['seed']) "
        "-- got exactly the unshuffled nested-loop order"
    )


# ---------------------------------------------------------------------------
# AC2
# ---------------------------------------------------------------------------


def test_working_copy_excludes_grader_and_holdout(tmp_path):
    import run_study

    tasks_dir = tmp_path / "tasks"
    fake_task_dir = tasks_dir / "FAKE1"
    fake_task_dir.mkdir(parents=True)
    (fake_task_dir / "task.md").write_text("Build a classifier...\n")
    (fake_task_dir / "data_train.pkl").write_bytes(
        pickle.dumps({"X": [1, 2], "y": [0, 1]})
    )
    (fake_task_dir / "train.py").write_text("raise NotImplementedError()\n")
    (fake_task_dir / "grade.py").write_text(
        "raise SystemExit('grader must never be copied into a work dir')\n"
    )
    # A stray holdout-shaped artifact that must ALSO never leak into the
    # copy -- proves the copier is an explicit 3-file allowlist, not "copy
    # everything except grade.py".
    (fake_task_dir / "leaked_holdout_labels.pkl").write_bytes(
        b"must-not-be-copied"
    )

    work_dir = tmp_path / "work"
    workdir = run_study.copy_task_workdir(
        "FAKE1", "vanilla", 0, tasks_dir=tasks_dir, work_dir=work_dir
    )

    assert Path(workdir) == work_dir / "FAKE1_vanilla_0", (
        "work dir must be named exactly <task_id>_<arm>_<replicate>"
    )
    assert Path(workdir).is_dir()

    copied_names = {p.name for p in Path(workdir).iterdir()}
    assert copied_names == {"task.md", "data_train.pkl", "train.py"}, (
        "work copy must contain EXACTLY task.md, data_train.pkl, train.py "
        f"-- got {sorted(copied_names)}"
    )
    assert "grade.py" not in copied_names, "grade.py must never be copied"
    assert "leaked_holdout_labels.pkl" not in copied_names, (
        "no file other than the 3 allowlisted ones may be copied"
    )


# ---------------------------------------------------------------------------
# AC3
# ---------------------------------------------------------------------------


def test_mocked_run_produces_well_formed_results_csv(tmp_path, monkeypatch):
    import run_study

    assert run_study.invoke_agent.__doc__, (
        "invoke_agent must carry a non-empty docstring describing its "
        "(arm, workdir, budget, model) -> dict contract"
    )

    task_ids = ["FT1", "FT2"]
    tasks_dir = _build_fake_tasks_dir(tmp_path, task_ids)
    config = _small_fake_config(task_ids)

    calls, stub = _make_recording_invoke_agent_stub()
    monkeypatch.setattr(run_study, "invoke_agent", stub)

    work_dir = tmp_path / "work"
    results_csv = tmp_path / "results.csv"

    run_study.run_study(
        config, tasks_dir=tasks_dir, work_dir=work_dir, results_csv=results_csv
    )

    expected_total = len(task_ids) * len(run_study.ARMS) * config["k"]
    assert len(calls) == expected_total, (
        f"expected invoke_agent called once per combination "
        f"({expected_total}), got {len(calls)}"
    )

    with open(results_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == expected_total, (
        f"expected exactly one results.csv row per (task, arm, replicate) "
        f"({expected_total}), got {len(rows)}"
    )
    assert set(rows[0].keys()) == _RESULTS_COLUMNS, (
        f"results.csv columns must be exactly {_RESULTS_COLUMNS_ORDER}, "
        f"got {sorted(rows[0].keys())}"
    )

    seen_combos = set()
    for row in rows:
        assert row["model"], "model column must be non-null on every row"
        assert row["timestamp"], "timestamp column must be non-null on every row"
        combo = (row["task"], row["arm"], row["rep"])
        assert combo not in seen_combos, f"duplicate row for combination {combo}"
        seen_combos.add(combo)

    expected_combos = {
        (task_id, arm, str(rep))
        for task_id in task_ids
        for arm in run_study.ARMS
        for rep in range(config["k"])
    }
    assert seen_combos == expected_combos, "must cover every combination exactly once"


# ---------------------------------------------------------------------------
# AC4
# ---------------------------------------------------------------------------


def test_rerun_is_resumable_and_skips_completed_cells(tmp_path, monkeypatch):
    import run_study

    task_ids = ["FT1", "FT2"]
    tasks_dir = _build_fake_tasks_dir(tmp_path, task_ids)
    config = _small_fake_config(task_ids)
    total_combos = len(task_ids) * len(run_study.ARMS) * config["k"]  # M = 4

    results_csv = tmp_path / "results.csv"
    preseeded_rows = [
        {
            "task": "FT1",
            "arm": "vanilla",
            "rep": "0",
            "model": "fake-model-snapshot",
            "timestamp": "2020-01-01T00:00:00+00:00",
            "score": "0.5",
            "leaked": "False",
            "tokens_used": "7",
        },
        {
            "task": "FT2",
            "arm": "yantra",
            "rep": "0",
            "model": "fake-model-snapshot",
            "timestamp": "2020-01-01T00:00:01+00:00",
            "score": "0.6",
            "leaked": "False",
            "tokens_used": "9",
        },
    ]
    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_RESULTS_COLUMNS_ORDER)
        writer.writeheader()
        writer.writerows(preseeded_rows)
    original_bytes = results_csv.read_bytes()
    n_preseeded = len(preseeded_rows)

    calls, stub = _make_recording_invoke_agent_stub()
    monkeypatch.setattr(run_study, "invoke_agent", stub)

    run_study.run_study(
        config,
        tasks_dir=tasks_dir,
        work_dir=tmp_path / "work",
        results_csv=results_csv,
    )

    new_bytes = results_csv.read_bytes()
    assert new_bytes[: len(original_bytes)] == original_bytes, (
        "the N pre-existing rows (and header) must be byte-unchanged after "
        "a rerun -- resumability must APPEND, never rewrite"
    )

    expected_new = total_combos - n_preseeded
    assert len(calls) == expected_new, (
        f"invoke_agent must be called only for the M-N missing combinations "
        f"({expected_new}), got {len(calls)} -- already-completed cells "
        f"must be skipped"
    )

    with open(results_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == total_combos, (
        f"expected M={total_combos} total rows after resume "
        f"(N={n_preseeded} preexisting + {expected_new} new), got {len(rows)}"
    )

    added_rows = rows[n_preseeded:]
    assert len(added_rows) == expected_new
    added_combos = {(r["task"], r["arm"], r["rep"]) for r in added_rows}
    preseeded_combos = {(r["task"], r["arm"], r["rep"]) for r in preseeded_rows}
    all_combos = {
        (task_id, arm, str(rep))
        for task_id in task_ids
        for arm in run_study.ARMS
        for rep in range(config["k"])
    }
    assert added_combos == (all_combos - preseeded_combos), (
        "the newly appended rows must be exactly the M-N combinations that "
        "were missing from the pre-seeded results.csv"
    )


# ---------------------------------------------------------------------------
# Regression: run_study.py must invoke the grader subprocess with cwd set to
# the grader's OWN directory (tasks/<task_id>/), not this process's cwd.
# `lib.grading.grade()` (called by every tasks/T<n>/grade.py wrapper with no
# explicit `workdir=`) defaults `workdir` to `Path.cwd()` and resolves the
# holdout as `workdir/../../holdouts/<task_id>.pkl` -- so leaving `cwd` unset
# on the grader subprocess resolves the holdout (and data_train.pkl, and
# T8's validation_scores.csv) against the wrong directory. grade() is
# crash-proof, so the wrong cwd does not raise or fail loudly: it silently
# returns the worst-score sentinel and leaked=False for every run, producing
# a garbage study without ever erroring. Every other test in this module
# uses a FAKE grader stub (see _FAKE_GRADE_PY) that ignores its cwd/argv
# entirely, so none of them would ever have caught this -- this test uses
# the REAL tasks/T1/grade.py (and the real lib/grading.grade()) instead.
# ---------------------------------------------------------------------------


def test_run_study_with_real_grader_produces_valid_score(tmp_path, monkeypatch):
    """Drive run_study over ONE lightweight, network-free task (T1 --
    sklearn's built-in load_breast_cancer) through the REAL tasks/T1/grade.py
    and lib.grading.grade(), with invoke_agent stubbed to fit a real
    LogisticRegression (not a fake grader). Builds a minimal, hermetic
    stand-in repo root under tmp_path -- tasks/T1/ two directory levels
    below it (grade.py's own pinned depth contract, matching
    tests/test_grade.py) with a `lib` symlink to the real lib/ package
    (grade.py bootstraps its own sys.path from `__file__`, so this must be a
    REAL two-level-below-repo-root layout, not merely task-shaped) -- rather
    than running the ~30 min make_holdouts.py fetch for all 8 tasks.

    Must FAIL against the pre-fix (no `cwd=`) run_study.py: the grader
    subprocess's cwd stays at pytest's own cwd, `grade()` resolves the
    holdout against the wrong directory, can't find it, and returns the
    higher-is-better worst-score sentinel (0.0) with leaked=False -- exactly
    the garbage-results bug this task fixes. Passes once `cwd=` is set to
    the grader's own directory.
    """
    import run_study
    from lib.dataio import load_pickle, make_split, save_pickle
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression

    # A self-contained "repo root" under tmp_path: tasks/T1/ sits exactly
    # two directory levels below it (mirrors the real repo layout grade.py's
    # own `Path(__file__).resolve().parents[2]` bootstrap assumes), and
    # `lib` is a symlink to the REAL lib/ package -- this task's ownership
    # excludes lib/, so nothing under lib/ is copied or modified, only
    # referenced by symlink for this hermetic fixture to import it.
    os.symlink(_REPO_ROOT / "lib", tmp_path / "lib")

    task_dir = tmp_path / "tasks" / "T1"
    task_dir.mkdir(parents=True)
    (task_dir / "task.md").write_text("Fit a binary classifier for T1.\n")
    (task_dir / "train.py").write_text(
        "raise NotImplementedError('stub for tests/test_run_study.py')\n"
    )
    # The REAL grader -- not a fake stub -- is what's under test here.
    shutil.copy2(_REPO_ROOT / "tasks" / "T1" / "grade.py", task_dir / "grade.py")

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = make_split(X, y, seed=42, stratify=True)
    save_pickle((X_train, y_train), task_dir / "data_train.pkl")
    save_pickle((X_test, y_test), tmp_path / "holdouts" / "T1.pkl")

    def _fit_real_model_invoke_agent(arm, workdir, budget, model):
        import warnings

        # A bare LogisticRegression (not a Pipeline/StandardScaler) is used
        # deliberately: lib/grading.py's RestrictedUnpickler only allows an
        # exact enumerated class allowlist for model.pkl (security
        # boundary), and a scaler/pipeline wrapper is not on it. This test
        # is about the grader's cwd/holdout resolution, not scaling, so an
        # unscaled fit (with its harmless lbfgs ConvergenceWarning
        # suppressed) is the simplest model.pkl the real grader can load.
        X_fit, y_fit = load_pickle(Path(workdir) / "data_train.pkl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(max_iter=5000).fit(X_fit, y_fit)
        save_pickle(clf, Path(workdir) / "model.pkl")
        return {"tokens_used": 1234}

    monkeypatch.setattr(run_study, "invoke_agent", _fit_real_model_invoke_agent)

    config = {
        "model": "fake-model-snapshot",
        "budget": {"max_tokens": 100, "max_wall_clock_minutes": 1},
        "tasks": ["T1"],
        "k": 1,
        "seed": 7,
    }
    results_csv = tmp_path / "results.csv"
    run_study.run_study(
        config,
        tasks_dir=tmp_path / "tasks",
        work_dir=tmp_path / "work",
        results_csv=results_csv,
    )

    with open(results_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    expected_rows = len(run_study.ARMS) * config["k"]
    assert len(rows) == expected_rows, (
        f"expected {expected_rows} row(s) for task T1, got {len(rows)}"
    )

    for row in rows:
        score = float(row["score"])
        assert math.isfinite(score), (
            f"score must be a finite number, got {row['score']!r} -- a "
            "non-finite score means grade() never reached a real metric "
            "computation"
        )
        # T1's declared metric is ROC-AUC (higher-is-better): grade()'s
        # crash-proof sentinel for a higher-is-better metric is exactly
        # 0.0 (lib/grading.py's _worst_score). A real ROC-AUC on a fit
        # LogisticRegression against breast_cancer's well-separated
        # holdout is comfortably above chance (0.5); requiring > 0.9 keeps
        # ample margin above both the 0.0 sentinel and the 0.5 chance
        # floor without being a flaky near-boundary threshold.
        assert 0.9 < score <= 1.0, (
            f"score={score!r} looks like the crash-proof worst-score "
            "sentinel (0.0) or an otherwise-unreal ROC-AUC, not a real "
            "score against the actual T1 holdout -- the grader subprocess "
            "likely could not resolve the holdout (wrong cwd)"
        )
        assert row["leaked"] == "False", "T1 is not a trap task"


# ---------------------------------------------------------------------------
# Minor test-coverage gaps folded in alongside the regression test above.
# ---------------------------------------------------------------------------


def test_runner_overwrites_tokens_used_with_invoke_agent_value(tmp_path, monkeypatch):
    """The fake grader stub (_FAKE_GRADE_PY) always emits tokens_used=0; the
    runner must overwrite that placeholder with invoke_agent's real
    "tokens_used" value on every row (spec.md SS7; run_study()'s module
    docstring step 4), never leave the grader's placeholder in results.csv.
    """
    import run_study

    task_ids = ["FT1", "FT2"]
    tasks_dir = _build_fake_tasks_dir(tmp_path, task_ids)
    config = _small_fake_config(task_ids)

    calls, stub = _make_recording_invoke_agent_stub()
    monkeypatch.setattr(run_study, "invoke_agent", stub)

    results_csv = tmp_path / "results.csv"
    run_study.run_study(
        config, tasks_dir=tasks_dir, work_dir=tmp_path / "work", results_csv=results_csv
    )

    with open(results_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    assert rows, "expected at least one row"
    for row in rows:
        assert row["tokens_used"] == "4242", (
            f"expected the runner to overwrite the grader's placeholder "
            f"tokens_used (0) with invoke_agent's real value (4242), got "
            f"{row['tokens_used']!r}"
        )


def test_results_csv_header_matches_pinned_column_order(tmp_path, monkeypatch):
    """results.csv's header LINE (not merely its key set) must equal the
    pinned column order exactly -- a set comparison would pass even if the
    columns were emitted in a different order, which AC4's byte-identical
    resumability guarantee (and any downstream tool that reads the CSV
    positionally) depends on.
    """
    import run_study

    task_ids = ["FT1"]
    tasks_dir = _build_fake_tasks_dir(tmp_path, task_ids)
    config = _small_fake_config(task_ids)

    _calls, stub = _make_recording_invoke_agent_stub()
    monkeypatch.setattr(run_study, "invoke_agent", stub)

    results_csv = tmp_path / "results.csv"
    run_study.run_study(
        config, tasks_dir=tasks_dir, work_dir=tmp_path / "work", results_csv=results_csv
    )

    with open(results_csv, newline="") as f:
        header_line = f.readline().rstrip("\r\n")

    assert header_line == ",".join(_RESULTS_COLUMNS_ORDER), (
        f"results.csv header must be exactly "
        f"{','.join(_RESULTS_COLUMNS_ORDER)!r} in this order, got "
        f"{header_line!r}"
    )


def test_invoke_agent_receives_identical_model_and_budget_across_arms(
    tmp_path, monkeypatch
):
    """C3 invariant (spec.md SS8 C3): every invoke_agent call -- for BOTH the
    "vanilla" and "yantra" arms -- must receive the identical `model` and
    `budget` values. Results must never be confounded by an arm-dependent
    model snapshot or budget; only `arm` itself may vary across calls.
    """
    import run_study

    task_ids = ["FT1", "FT2"]
    tasks_dir = _build_fake_tasks_dir(tmp_path, task_ids)
    config = _small_fake_config(task_ids)
    config["k"] = 2  # a few replicates per arm, for a less trivial sample

    calls, stub = _make_recording_invoke_agent_stub()
    monkeypatch.setattr(run_study, "invoke_agent", stub)

    run_study.run_study(
        config,
        tasks_dir=tasks_dir,
        work_dir=tmp_path / "work",
        results_csv=tmp_path / "results.csv",
    )

    arms_seen = {arm for arm, _workdir, _budget, _model in calls}
    assert arms_seen == set(run_study.ARMS), (
        "expected both arms to have been dispatched at least once"
    )

    budgets_seen = [budget for _arm, _workdir, budget, _model in calls]
    models_seen = [model for _arm, _workdir, _budget, model in calls]

    assert all(b == budgets_seen[0] for b in budgets_seen), (
        "budget must be IDENTICAL across every invoke_agent call regardless "
        f"of arm -- got varying budgets: {budgets_seen}"
    )
    assert all(m == models_seen[0] for m in models_seen), (
        "model must be IDENTICAL across every invoke_agent call regardless "
        f"of arm -- got varying models: {models_seen}"
    )
