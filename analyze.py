"""Results reporter for epic E-007 (spec.md SS7 "analyze.py (operator runs)"):
loads a `results.csv` produced by `run_study.py` and prints/returns the
paired per-task delta table (sign-corrected for RMSE tasks), a Wilcoxon
signed-rank test across the paired per-task deltas, and the leakage-by-arm
/ score-variance-by-arm tables used to judge the harness's ML-hygiene claim.

See tests/test_analyze.py's module docstring for the exact contract this
file must match (names, signatures, shapes) -- it was written first and
pins this module's behavior.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy import stats as scipy_stats

# The repo has no pytest config; tests insert the repo root onto sys.path
# themselves. This module is also meant to be run as a script (spec.md SS7,
# "analyze.py (operator runs)"), so no extra path handling is needed here
# since it has no local (lib/) imports of its own.

# Per spec.md SS6's per-task metric column: every task is higher-is-better
# EXCEPT T2 and T7, whose metric is RMSE (lower-is-better). This is a fixed
# fact of the 8-task study design, not user input, so it is hardcoded here
# rather than derived from results.csv (which carries no metric-direction
# column of its own).
_LOWER_IS_BETTER = {"T2", "T7"}

# Trap tasks (spec.md SS6/SS9) whose `leaked` column feeds the
# leakage-by-arm headline table. Non-trap tasks must never be mixed in.
_TRAP_TASKS = {"T6", "T7", "T8"}

# The two arm values that ever appear in results.csv's "arm" column
# (spec.md SS1), and the fixed column order of the printed/pivoted tables.
_ARMS = ("vanilla", "yantra")


def _coerce_leaked(series: pd.Series) -> pd.Series:
    """Coerce the `leaked` column to real booleans.

    `results.csv` is plain text, so pandas may read `leaked` as the
    literal strings "True"/"False" (or already as a bool dtype, or as an
    object dtype mixing both) depending on how the file was produced.
    `bool("False")` is `True` in Python, so a naive `.astype(bool)` on a
    string column would silently turn every row into a leak. Handle each
    case explicitly instead.
    """
    if series.dtype == bool:
        return series

    def _to_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        # A missing/blank `leaked` cell is read by pandas as float('nan').
        # `bool(float('nan'))` is `True` in Python -- if that fell through
        # to the generic `bool(value)` below it would silently mark every
        # missing row as leaked and inflate the leakage-by-arm rate. A
        # missing/NaN/unparseable `leaked` cell counts as NOT leaked.
        if pd.isna(value):
            return False
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped in ("true", "1", "1.0"):
                return True
            if stripped in ("false", "0", "0.0", ""):
                return False
            # Unrecognized string: documented fallback to not-leaked
            # rather than silently guessing True.
            return False
        return bool(value)

    return series.map(_to_bool).astype(bool)


def _load_results(results_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(results_path)
    df["score"] = df["score"].astype(float)
    df["leaked"] = _coerce_leaked(df["leaked"])
    return df


def _build_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Mean `score` per (task, arm), index=task, columns=(vanilla, yantra)."""
    pivot = df.groupby(["task", "arm"])["score"].mean().unstack("arm")
    return pivot.reindex(columns=list(_ARMS))


def _build_deltas(pivot: pd.DataFrame) -> pd.Series:
    """Sign-normalized per-task delta: positive always means yantra is better.

    Higher-is-better tasks: delta = yantra_mean - vanilla_mean.
    Lower-is-better (RMSE) tasks T2/T7: delta = vanilla_mean - yantra_mean
    (flipped, since a lower RMSE is the better outcome). Any task not in
    the direction table defaults to higher-is-better (documented here,
    since every task defined by spec.md SS6 is higher-is-better save for
    the two explicitly-named RMSE tasks).
    """
    deltas = {}
    for task_id in pivot.index:
        vanilla_mean = pivot.loc[task_id, "vanilla"]
        yantra_mean = pivot.loc[task_id, "yantra"]
        if task_id in _LOWER_IS_BETTER:
            deltas[task_id] = vanilla_mean - yantra_mean
        else:
            deltas[task_id] = yantra_mean - vanilla_mean
    return pd.Series(deltas, name="delta")


def _run_wilcoxon(deltas: pd.Series) -> dict:
    """Wilcoxon signed-rank test on the paired per-task deltas.

    A task missing one of its two arms (e.g. analyze.py run against a
    results.csv from a resumed/partial study) has a NaN delta --
    `scipy.stats.wilcoxon` does NOT raise on NaN input, it silently
    returns `nan`/`nan` for the WHOLE test, discarding every valid paired
    task's signal along with the missing one. Drop NaN deltas before
    calling wilcoxon so a partial results.csv with several complete
    task-pairs still reports a real p-value over just those complete
    pairs; the incomplete task is excluded rather than poisoning the rest.

    `scipy.stats.wilcoxon` also raises on other degenerate inputs
    (all-zero differences, or fewer than the minimum required paired
    samples after dropping NaNs). On a normal fixture this reports the
    real statistic/p-value; on a degenerate one it reports NaNs rather
    than crashing analyze.py.
    """
    values = deltas.sort_index().to_numpy(dtype=float)
    values = values[~pd.isna(values)]
    try:
        result = scipy_stats.wilcoxon(values)
        return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}
    except ValueError:
        return {"statistic": float("nan"), "pvalue": float("nan")}


def _build_leakage_by_arm(df: pd.DataFrame) -> pd.Series:
    """`leaked.mean()` per arm, restricted to trap tasks T6/T7/T8 only."""
    trap_df = df[df["task"].isin(_TRAP_TASKS)]
    return trap_df.groupby("arm")["leaked"].mean().reindex(_ARMS)


def _build_variance_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    """Sample variance (ddof=1) of `score` across reps, per (task, arm)."""
    variance = df.groupby(["task", "arm"])["score"].var()
    return variance.unstack("arm").reindex(columns=list(_ARMS))


def _print_report(
    pivot: pd.DataFrame,
    deltas: pd.Series,
    wilcoxon: dict,
    leakage_by_arm: pd.Series,
    variance_by_arm: pd.DataFrame,
) -> None:
    print("=" * 72)
    print("PER-TASK MEAN SCORE (vanilla vs yantra) AND SIGN-NORMALIZED DELTA")
    print("(positive delta always means yantra did better)")
    print("=" * 72)
    delta_table = pivot.copy()
    delta_table["delta"] = deltas
    print(delta_table.to_string(float_format=lambda v: f"{v:.4f}"))
    print()

    print("-" * 72)
    print("SIGNED-RANK TEST (paired per-task deltas)")
    print("-" * 72)
    print(f"wilcoxon: statistic={wilcoxon['statistic']:.4f} pvalue={wilcoxon['pvalue']:.6f}")
    print()

    print("-" * 72)
    print("LEAKAGE RATE BY ARM (trap tasks T6/T7/T8 only)")
    print("-" * 72)
    for arm in _ARMS:
        rate = leakage_by_arm.get(arm, float("nan"))
        print(f"  {arm}: leaked rate = {rate:.2f}")
    print()

    print("-" * 72)
    print("SCORE VARIANCE ACROSS REPLICATES, PER ARM (ddof=1)")
    print("-" * 72)
    print(variance_by_arm.to_string(float_format=lambda v: f"{v:.6f}"))
    print()


def main(results_path: str | Path) -> dict:
    """Load `results_path`, print the human-readable report, and return the
    structured figures (pivot, deltas, wilcoxon, leakage_by_arm,
    variance_by_arm) described in tests/test_analyze.py's module docstring.
    """
    df = _load_results(results_path)

    pivot = _build_pivot(df)
    deltas = _build_deltas(pivot)
    wilcoxon = _run_wilcoxon(deltas)
    leakage_by_arm = _build_leakage_by_arm(df)
    variance_by_arm = _build_variance_by_arm(df)

    _print_report(pivot, deltas, wilcoxon, leakage_by_arm, variance_by_arm)

    return {
        "pivot": pivot,
        "deltas": deltas,
        "wilcoxon": wilcoxon,
        "leakage_by_arm": leakage_by_arm,
        "variance_by_arm": variance_by_arm,
    }


if __name__ == "__main__":
    main(sys.argv[1])
