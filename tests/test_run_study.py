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
import pickle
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
