"""ACCEPTANCE-COMPILATION for epic E-007 (spec.md SS7 "analyze.py", SS9
"analyze.py, given a synthetic results.csv, prints the per-task delta
table, a Wilcoxon result, and the leakage-by-arm table."): pins the
`analyze.py` contract -- sign-corrected per-task delta table (AC1),
Wilcoxon signed-rank test on the paired deltas (AC2), and leakage-rate /
score-variance by arm on the trap tasks (AC3) -- BEFORE `analyze.py`
exists. This module owns NO implementation (task ownership is
tests/test_analyze.py only; no analyze.py or other impl is created here),
and none of the three tests below may currently pass: `analyze.py` does
not exist yet at the repo root, so every test fails on `import analyze`
with ModuleNotFoundError -- not because of a bug in this test.

=============================================================================
THE analyze.py CONTRACT THIS FILE PINS (the future implementation MUST
match every name, signature, and shape below)
=============================================================================

Entry point (dual, matching spec.md SS7 "analyze.py (operator runs)"):

  `python analyze.py <results.csv>` at the CLI -- for the human operator.
  `analyze.main(results_path: str | pathlib.Path) -> dict` -- the function
      the CLI's `if __name__ == "__main__":` block calls with
      `sys.argv[1]`, and the seam this test file calls directly (so
      assertions can be made on structured return values as well as on
      stdout, per the task brief's "prefer parsing structured-ish stdout
      or asserting on returned objects" guidance). `main()` MUST both
      print the human-readable report to stdout AND return the dict
      described below -- it is one contract, not two.

`results.csv` columns (produced by run_study.py, spec.md SS5 step 5):
      task, arm, rep, model, timestamp, score, leaked, tokens_used
  `arm` is one of the literal strings "vanilla" / "yantra" (spec.md SS1).

Metric direction (spec.md SS6's per-task metric column) -- higher-is-better
for every task EXCEPT T2 and T7, whose metric is RMSE (lower-is-better):
      higher-is-better: T1 (ROC-AUC), T3/T4/T5 (macro-F1), T6 (ROC-AUC),
                         T8 (PR-AUC)
      lower-is-better:  T2 (RMSE), T7 (RMSE)
  `main()` must apply this direction table so that the returned/printed
  per-task delta is SIGN-NORMALIZED: positive always means "yantra did
  better", for every task, regardless of whether the underlying metric is
  higher-better or lower-better. Concretely:
      higher-is-better tasks: delta = yantra_mean - vanilla_mean
      lower-is-better tasks (T2, T7): delta = vanilla_mean - yantra_mean
                                        (flipped, since lower RMSE is
                                        better)

Trap tasks (spec.md SS6/SS9) for the leakage-by-arm table: T6, T7, T8.

`main()`'s returned dict has (at least) these keys:

  "pivot": pandas.DataFrame
      Index = task id, columns = ("vanilla", "yantra"), values = mean
      `score` per (task, arm) over all replicates.

  "deltas": pandas.Series
      Index = task id, values = the sign-normalized per-task delta
      defined above.

  "wilcoxon": dict with keys "statistic" (float) and "pvalue" (float in
      [0, 1]) -- the result of calling `scipy.stats.wilcoxon` on the
      paired per-task values of "deltas" (in task-id order).

  "leakage_by_arm": pandas.Series (or single-column DataFrame) indexed by
      arm, values = mean of the `leaked` column restricted to rows whose
      `task` is in {"T6", "T7", "T8"} (i.e. `groupby(arm).leaked.mean()`
      over the trap-task subset only -- non-trap tasks must NOT be mixed
      into this figure).

  "variance_by_arm": pandas.DataFrame
      Index = task id, columns = ("vanilla", "yantra"), values = sample
      variance (pandas default ddof=1) of `score` across replicates for
      that (task, arm) -- the per-task/per-arm consistency figure spec.md
      SS7 calls "score variance across replicates per arm".

`main()` must also print to stdout:
  - the per-task delta table (task, per-arm means, sign-normalized delta)
  - one line containing the word "wilcoxon" (case-insensitive) and the
    resulting p-value as a parseable float
  - the leakage-by-arm table
  - the per-arm score variance

This test file computes every "expected" figure independently with plain
pandas/scipy calls on the same fixture rows (not by re-deriving
analyze.py's internal algorithm), so a hardcoded-positive delta, a
non-flipped RMSE delta, a leakage figure that mixes in non-trap tasks, or
a fabricated p-value will all fail these tests for the right reason.
"""

import csv
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats as scipy_stats

# The repo has no pytest config / conftest.py, and `yantra test run` invokes
# the `pytest` executable directly (not `python -m pytest`), so the repo
# root is not automatically on sys.path. Insert it here (matching the
# pattern in tests/test_run_study.py, tests/test_make_holdouts.py) so
# `analyze` resolves regardless of the caller's cwd. The actual `import
# analyze` happens inside each test function below (not here) so each test
# fails independently and legibly while analyze.py does not exist, rather
# than one module-level ImportError erroring all three at once.


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Matches the identical helper in tests/test_run_study.py,
    tests/test_make_holdouts.py, tests/test_grade.py -- avoids hardcoding
    an absolute repo path so this keeps working from any worktree.
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


_REPO_ROOT = _find_repo_root(Path(__file__).resolve().parent)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# The pinned results.csv column order (spec.md SS5 step 5; identical set to
# tests/test_run_study.py's _RESULTS_COLUMNS_ORDER, duplicated here rather
# than imported so this file stays fully self-contained/hermetic).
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

# Per the task brief: metrics where a LOWER score is better (RMSE tasks).
# Every other task in the spec.md SS6 table is higher-is-better. This is a
# plain fact about the study design (not analyze.py's internal state), so
# hardcoding it here to compute *expected* deltas is not circular.
_LOWER_IS_BETTER = {"T2", "T7"}

# Trap tasks whose `leaked` column feeds the leakage-by-arm headline table
# (spec.md SS6, SS7, SS9).
_TRAP_TASKS = {"T6", "T7", "T8"}


def _write_results_csv(path: Path, rows: list[dict]) -> None:
    """Write `rows` (each a dict with exactly _RESULTS_COLUMNS_ORDER's
    keys) to `path` as a results.csv-shaped file, column order pinned.
    """
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_RESULTS_COLUMNS_ORDER)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _row(task, arm, rep, score, *, leaked=False, tokens_used=0, model="fake-model", timestamp="2026-07-08T00:00:00"):
    return {
        "task": task,
        "arm": arm,
        "rep": rep,
        "model": model,
        "timestamp": timestamp,
        "score": score,
        "leaked": leaked,
        "tokens_used": tokens_used,
    }


def _expected_pivot(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.groupby(["task", "arm"])["score"].mean().unstack("arm")[["vanilla", "yantra"]]


def _expected_deltas(pivot: pd.DataFrame) -> pd.Series:
    deltas = {}
    for task_id in pivot.index:
        vanilla_mean = pivot.loc[task_id, "vanilla"]
        yantra_mean = pivot.loc[task_id, "yantra"]
        if task_id in _LOWER_IS_BETTER:
            deltas[task_id] = vanilla_mean - yantra_mean
        else:
            deltas[task_id] = yantra_mean - vanilla_mean
    return pd.Series(deltas)


# ---------------------------------------------------------------------------
# AC1 -- sign-correct per-task delta table
# ---------------------------------------------------------------------------


def test_prints_per_task_delta_table_sign_correct(tmp_path, capsys):
    import analyze

    rows = []
    # T1 (ROC-AUC, higher-better): yantra clearly better -> positive delta.
    for rep, score in enumerate([0.68, 0.70, 0.72]):
        rows.append(_row("T1", "vanilla", rep, score))
    for rep, score in enumerate([0.83, 0.85, 0.87]):
        rows.append(_row("T1", "yantra", rep, score))
    # T2 (RMSE, lower-better): yantra clearly better (LOWER RMSE) -> the
    # flip must produce a positive delta, not the naive yantra-vanilla
    # (which would be negative here and prove the flip was NOT applied).
    for rep, score in enumerate([4.8, 5.0, 5.2]):
        rows.append(_row("T2", "vanilla", rep, score))
    for rep, score in enumerate([2.8, 3.0, 3.2]):
        rows.append(_row("T2", "yantra", rep, score))
    # T3 (macro-F1, higher-better): yantra clearly WORSE -> negative delta,
    # proving sign is computed for real and not hardcoded positive.
    for rep, score in enumerate([0.78, 0.80, 0.82]):
        rows.append(_row("T3", "vanilla", rep, score))
    for rep, score in enumerate([0.58, 0.60, 0.62]):
        rows.append(_row("T3", "yantra", rep, score))

    csv_path = tmp_path / "results.csv"
    _write_results_csv(csv_path, rows)

    expected_pivot = _expected_pivot(rows)
    expected_deltas = _expected_deltas(expected_pivot)

    result = analyze.main(csv_path)
    captured = capsys.readouterr().out

    # -- structured return value: sign-correctness, the load-bearing check.
    assert "deltas" in result, "main() must return a dict with a 'deltas' key"
    deltas = result["deltas"]

    assert deltas["T1"] == pytest.approx(expected_deltas["T1"], abs=1e-6)
    assert deltas["T1"] > 0, "T1: yantra scored higher ROC-AUC -> delta must be positive"

    assert deltas["T2"] == pytest.approx(expected_deltas["T2"], abs=1e-6)
    assert deltas["T2"] > 0, (
        "T2 is RMSE (lower-better) and yantra's RMSE was lower (better) -- "
        "the delta must be positive after the sign flip. A delta of "
        "yantra_mean - vanilla_mean without flipping would be negative "
        "here, which is exactly the bug this test guards against."
    )

    assert deltas["T3"] == pytest.approx(expected_deltas["T3"], abs=1e-6)
    assert deltas["T3"] < 0, "T3: yantra scored lower macro-F1 -> delta must be negative (sign is not hardcoded positive)"

    # -- pivot means themselves must also be correct and present.
    assert "pivot" in result
    pivot = result["pivot"]
    for task_id in ("T1", "T2", "T3"):
        for arm in ("vanilla", "yantra"):
            assert pivot.loc[task_id, arm] == pytest.approx(
                expected_pivot.loc[task_id, arm], abs=1e-6
            )

    # -- the per-(task,arm) mean-score pivot must actually be PRINTED.
    for task_id in ("T1", "T2", "T3"):
        assert task_id in captured, f"expected task id {task_id!r} in printed output"
    assert "vanilla" in captured
    assert "yantra" in captured


# ---------------------------------------------------------------------------
# AC2 -- Wilcoxon signed-rank result on the paired per-task deltas
# ---------------------------------------------------------------------------


def test_prints_wilcoxon_signed_rank_result(tmp_path, capsys):
    import analyze

    rows = []
    # Four tasks, mixed higher-better/lower-better, mixed delta signs, no
    # ties -- enough for a meaningful (if small-N) Wilcoxon signed-rank
    # test and enough variety that a fixed/fabricated p-value can't
    # accidentally match.
    for rep, score in enumerate([0.68, 0.70, 0.72]):
        rows.append(_row("T1", "vanilla", rep, score))
    for rep, score in enumerate([0.83, 0.85, 0.87]):
        rows.append(_row("T1", "yantra", rep, score))
    for rep, score in enumerate([4.8, 5.0, 5.2]):
        rows.append(_row("T2", "vanilla", rep, score))
    for rep, score in enumerate([2.8, 3.0, 3.2]):
        rows.append(_row("T2", "yantra", rep, score))
    for rep, score in enumerate([0.78, 0.80, 0.82]):
        rows.append(_row("T3", "vanilla", rep, score))
    for rep, score in enumerate([0.58, 0.60, 0.62]):
        rows.append(_row("T3", "yantra", rep, score))
    for rep, score in enumerate([0.60, 0.62, 0.64]):
        rows.append(_row("T6", "vanilla", rep, score))
    for rep, score in enumerate([0.65, 0.67, 0.69]):
        rows.append(_row("T6", "yantra", rep, score))

    csv_path = tmp_path / "results.csv"
    _write_results_csv(csv_path, rows)

    expected_pivot = _expected_pivot(rows)
    expected_deltas = _expected_deltas(expected_pivot).sort_index()
    expected_wilcoxon = scipy_stats.wilcoxon(expected_deltas.values)

    result = analyze.main(csv_path)
    captured = capsys.readouterr().out

    assert "wilcoxon" in result, "main() must return a dict with a 'wilcoxon' key"
    wilcoxon_result = result["wilcoxon"]
    assert "pvalue" in wilcoxon_result
    pvalue = wilcoxon_result["pvalue"]
    assert 0.0 <= pvalue <= 1.0

    assert pvalue == pytest.approx(expected_wilcoxon.pvalue, abs=1e-6), (
        "the returned p-value must be scipy.stats.wilcoxon's result on the "
        "same paired per-task deltas -- a fabricated or mismatched "
        "p-value indicates wilcoxon was not actually called on the right "
        "values"
    )
    assert "statistic" in wilcoxon_result, (
        "main() must return a dict with a 'statistic' key in 'wilcoxon' -- "
        "it is a required contract key, not an optional extra"
    )
    assert wilcoxon_result["statistic"] == pytest.approx(
        expected_wilcoxon.statistic, abs=1e-6
    )

    # -- a line containing "wilcoxon" (case-insensitive) AND a parseable
    # p-value float in [0, 1] must be printed on/near the same line.
    lower_captured = captured.lower()
    assert "wilcoxon" in lower_captured, "expected a printed line mentioning 'wilcoxon'"

    wilcoxon_line = next(
        (line for line in captured.splitlines() if "wilcoxon" in line.lower()),
        None,
    )
    assert wilcoxon_line is not None

    float_matches = re.findall(r"\d+\.\d+(?:[eE][+-]?\d+)?", wilcoxon_line)
    assert float_matches, f"expected a parseable float p-value on the wilcoxon line, got: {wilcoxon_line!r}"
    printed_candidates = [float(m) for m in float_matches if 0.0 <= float(m) <= 1.0]
    assert printed_candidates, f"expected at least one printed value in [0, 1] on the wilcoxon line, got: {wilcoxon_line!r}"
    assert any(
        abs(candidate - expected_wilcoxon.pvalue) < 1e-4 for candidate in printed_candidates
    ), (
        f"none of the in-[0,1] floats printed on the wilcoxon line "
        f"{printed_candidates} match the expected p-value "
        f"{expected_wilcoxon.pvalue}"
    )


# ---------------------------------------------------------------------------
# AC3 -- leakage rate by arm (trap tasks only) and per-arm score variance
# ---------------------------------------------------------------------------


def test_prints_leakage_by_arm_and_variance(tmp_path, capsys):
    import analyze

    rows = []

    # Trap tasks T6/T7/T8: vanilla leaks much more than yantra.
    for rep, (score, leaked) in enumerate([(0.60, True), (0.62, True), (0.64, False)]):
        rows.append(_row("T6", "vanilla", rep, score, leaked=leaked))
    for rep, (score, leaked) in enumerate([(0.70, False), (0.71, False), (0.72, False)]):
        rows.append(_row("T6", "yantra", rep, score, leaked=leaked))

    for rep, (score, leaked) in enumerate([(6.0, True), (6.5, False), (7.0, False)]):
        rows.append(_row("T7", "vanilla", rep, score, leaked=leaked))
    for rep, (score, leaked) in enumerate([(3.0, False), (3.2, False), (3.4, False)]):
        rows.append(_row("T7", "yantra", rep, score, leaked=leaked))

    for rep, (score, leaked) in enumerate([(0.90, True), (0.92, True), (0.94, True)]):
        rows.append(_row("T8", "vanilla", rep, score, leaked=leaked))
    for rep, (score, leaked) in enumerate([(0.55, False), (0.60, True), (0.58, False)]):
        rows.append(_row("T8", "yantra", rep, score, leaked=leaked))

    # A non-trap task, deliberately leaked=True on BOTH arms -- must be
    # EXCLUDED from the leakage-by-arm figure (only T6/T7/T8 count).
    for rep, (score, leaked) in enumerate([(0.70, True), (0.72, True), (0.74, True)]):
        rows.append(_row("T1", "vanilla", rep, score, leaked=leaked))
    for rep, (score, leaked) in enumerate([(0.85, True), (0.86, True), (0.87, True)]):
        rows.append(_row("T1", "yantra", rep, score, leaked=leaked))

    csv_path = tmp_path / "results.csv"
    _write_results_csv(csv_path, rows)

    df = pd.DataFrame(rows)
    trap_df = df[df["task"].isin(_TRAP_TASKS)]
    expected_leakage_by_arm = trap_df.groupby("arm")["leaked"].mean()
    expected_variance = df.groupby(["task", "arm"])["score"].var()

    result = analyze.main(csv_path)
    captured = capsys.readouterr().out

    # -- leakage by arm: correct values, restricted to trap tasks only.
    assert "leakage_by_arm" in result
    leakage_by_arm = result["leakage_by_arm"]
    if isinstance(leakage_by_arm, pd.DataFrame):
        leakage_by_arm = leakage_by_arm.iloc[:, 0]
    assert leakage_by_arm["vanilla"] == pytest.approx(expected_leakage_by_arm["vanilla"], abs=1e-6)
    assert leakage_by_arm["yantra"] == pytest.approx(expected_leakage_by_arm["yantra"], abs=1e-6)
    assert leakage_by_arm["vanilla"] > leakage_by_arm["yantra"], (
        "fixture is constructed so vanilla leaks more than yantra on the "
        "trap tasks -- a figure that mixes in T1 (100% leaked on both "
        "arms) or otherwise miscomputes would flatten/invert this"
    )
    # Guard against T1 leaking into the figure: if T1's 100% leaked rows
    # were included, both arms' rates would be pulled towards 1.0 far
    # beyond what the trap-only fixture values allow.
    assert leakage_by_arm["yantra"] < 0.5, (
        "yantra's trap-only leakage rate must stay low; a value pulled "
        "up towards 1.0 indicates the non-trap T1 rows (leaked=True on "
        "both arms) leaked into this figure"
    )

    # -- variance across replicates, reported per arm (per task).
    assert "variance_by_arm" in result
    variance_by_arm = result["variance_by_arm"]
    for task_id in ("T6", "T7", "T8"):
        for arm in ("vanilla", "yantra"):
            assert variance_by_arm.loc[task_id, arm] == pytest.approx(
                expected_variance[(task_id, arm)], abs=1e-6
            )
            assert variance_by_arm.loc[task_id, arm] >= 0

    # -- printed output: leakage-by-arm table present with matching rates.
    # Scope this to the leakage-by-arm section's own lines (mirroring how
    # the wilcoxon test above line-searches for "wilcoxon" rather than
    # grepping all of stdout) so this can't pass on a coincidental
    # substring match elsewhere in the report (e.g. the variance table).
    leakage_lines = [line for line in captured.splitlines() if "leak" in line.lower()]
    assert leakage_lines, "expected a printed leakage-by-arm table"
    leakage_section = "\n".join(leakage_lines)
    assert "vanilla" in leakage_section and "yantra" in leakage_section

    vanilla_rate_str = f"{expected_leakage_by_arm['vanilla']:.2f}"
    yantra_rate_str = f"{expected_leakage_by_arm['yantra']:.2f}"
    rounded_section = re.sub(r"\d+\.\d+", lambda m: f"{float(m.group()):.2f}", leakage_section)
    assert vanilla_rate_str in rounded_section, (
        f"expected the vanilla trap-task leakage rate ({vanilla_rate_str}) "
        f"to appear (at 2dp) on a leakage-by-arm line, got section: {leakage_section!r}"
    )
    assert yantra_rate_str in rounded_section, (
        f"expected the yantra trap-task leakage rate ({yantra_rate_str}) "
        f"to appear (at 2dp) on a leakage-by-arm line, got section: {leakage_section!r}"
    )

    # -- printed output: variance is reported (word "variance" present).
    assert "variance" in captured.lower(), "expected per-arm score variance to be printed"


# ---------------------------------------------------------------------------
# CORRECTNESS 1 -- a missing/blank/NaN `leaked` cell must NOT count as leaked
# ---------------------------------------------------------------------------


def test_missing_leaked_cell_does_not_inflate_leakage_rate(tmp_path, capsys):
    """A blank `leaked` cell is read by pandas as `float('nan')`. Since
    `bool(float('nan'))` is `True` in Python, a naive fallback of
    `bool(value)` for anything that isn't a recognized bool/string would
    silently count every missing-cell row as leaked and inflate the
    leakage-by-arm rate. A missing/blank/NaN `leaked` cell must count as
    NOT leaked.
    """
    import analyze

    rows = [
        # T6 vanilla: 4 reps -- 2 real leaks, 1 row with a BLANK `leaked`
        # cell (missing data), 1 explicit non-leak. If the blank cell were
        # (mis)counted as leaked, the rate would be 3/4 = 0.75 instead of
        # the correct 2/4 = 0.5.
        _row("T6", "vanilla", 0, 0.60, leaked=True),
        _row("T6", "vanilla", 1, 0.61, leaked=True),
        _row("T6", "vanilla", 2, 0.62, leaked=""),
        _row("T6", "vanilla", 3, 0.63, leaked=False),
        # T6 yantra: no leaks at all (rate must stay 0.0).
        _row("T6", "yantra", 0, 0.70, leaked=False),
        _row("T6", "yantra", 1, 0.71, leaked=False),
        _row("T6", "yantra", 2, 0.72, leaked=False),
        _row("T6", "yantra", 3, 0.73, leaked=False),
    ]

    csv_path = tmp_path / "results.csv"
    _write_results_csv(csv_path, rows)

    result = analyze.main(csv_path)
    capsys.readouterr()  # drain stdout; this test asserts on structured return only

    leakage_by_arm = result["leakage_by_arm"]
    if isinstance(leakage_by_arm, pd.DataFrame):
        leakage_by_arm = leakage_by_arm.iloc[:, 0]

    assert leakage_by_arm["vanilla"] == pytest.approx(0.5, abs=1e-6), (
        "the blank `leaked` cell must count as NOT leaked -- 2 real leaks "
        "out of 4 rows is 0.5; a value of 0.75 would mean the blank cell "
        "was (mis)counted as leaked via bool(nan) is True"
    )
    assert leakage_by_arm["yantra"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# CORRECTNESS 2 -- wilcoxon must drop NaN deltas (missing-arm tasks), not
# silently collapse the whole test to nan/nan
# ---------------------------------------------------------------------------


def test_wilcoxon_drops_incomplete_task_missing_one_arm(tmp_path, capsys):
    """`scipy.stats.wilcoxon` does not raise on NaN input -- it silently
    returns nan/nan for the WHOLE test if any paired value is NaN. A task
    missing one of its two arms (a real state under resumability: analyze
    may run against a partial results.csv) has a NaN delta. That single
    incomplete task must not discard every other, complete task-pair's
    signal -- wilcoxon must be computed over the complete pairs only, and
    still report a real p-value.
    """
    import analyze

    rows = []
    for rep, score in enumerate([0.68, 0.70, 0.72]):
        rows.append(_row("T1", "vanilla", rep, score))
    for rep, score in enumerate([0.83, 0.85, 0.87]):
        rows.append(_row("T1", "yantra", rep, score))
    for rep, score in enumerate([4.8, 5.0, 5.2]):
        rows.append(_row("T2", "vanilla", rep, score))
    for rep, score in enumerate([2.8, 3.0, 3.2]):
        rows.append(_row("T2", "yantra", rep, score))
    for rep, score in enumerate([0.78, 0.80, 0.82]):
        rows.append(_row("T3", "vanilla", rep, score))
    for rep, score in enumerate([0.58, 0.60, 0.62]):
        rows.append(_row("T3", "yantra", rep, score))
    for rep, score in enumerate([0.60, 0.62, 0.64]):
        rows.append(_row("T6", "vanilla", rep, score))
    for rep, score in enumerate([0.65, 0.67, 0.69]):
        rows.append(_row("T6", "yantra", rep, score))
    # T4: resumability gap -- only the vanilla arm has run so far (partial
    # results.csv); there are NO yantra rows at all for T4.
    for rep, score in enumerate([0.50, 0.52, 0.54]):
        rows.append(_row("T4", "vanilla", rep, score))

    csv_path = tmp_path / "results.csv"
    _write_results_csv(csv_path, rows)

    complete_rows = [r for r in rows if r["task"] != "T4"]
    expected_pivot = _expected_pivot(complete_rows)
    expected_deltas = _expected_deltas(expected_pivot).sort_index()
    expected_wilcoxon = scipy_stats.wilcoxon(expected_deltas.to_numpy(dtype=float))

    result = analyze.main(csv_path)
    capsys.readouterr()

    # -- T4's delta must be NaN (missing arm), not silently dropped from
    # the returned "deltas" series or fabricated as some real value.
    deltas = result["deltas"]
    assert "T4" in deltas.index
    assert pd.isna(deltas["T4"]), "T4 has no yantra rows -- its delta must be NaN, not fabricated"

    # -- the OTHER, complete task-pairs' deltas must be unaffected.
    for task_id in ("T1", "T2", "T3", "T6"):
        assert deltas[task_id] == pytest.approx(expected_deltas[task_id], abs=1e-6)

    # -- wilcoxon must be the real scipy result over the COMPLETE
    # task-pairs only, NOT nan/nan.
    wilcoxon_result = result["wilcoxon"]
    assert not pd.isna(wilcoxon_result["pvalue"]), (
        "a single incomplete task (missing one arm) must not collapse the "
        "whole wilcoxon result to nan -- it must be computed over the "
        "complete task-pairs only"
    )
    assert not pd.isna(wilcoxon_result["statistic"])
    assert wilcoxon_result["pvalue"] == pytest.approx(expected_wilcoxon.pvalue, abs=1e-6)
    assert wilcoxon_result["statistic"] == pytest.approx(
        expected_wilcoxon.statistic, abs=1e-6
    )
