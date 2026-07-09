"""Shared grading logic for the 8 benchmark tasks' `tasks/T<n>/grade.py`
graders (spec.md §6, §7, §9 E4).

Two responsibilities live here so every `tasks/T<n>/grade.py` can stay a
thin wrapper (spec.md §7 "grade.py" -- CLI, holdout path, metric, leak
detection):

  1. SECURITY: `model.pkl` is an artifact produced by the agent-under-test,
     not the operator (unlike `holdouts/*.pkl` / `data_train.pkl`, which
     `lib.dataio.load_pickle` documents as trusted-only). Loading it with a
     trust-all `pickle.load` would let a malicious/broken agent-under-test
     execute arbitrary code the instant grade.py loads its own artifact.
     `RestrictedUnpickler` / `load_model()` load it through an allowlist of
     safe modules instead (numpy, scipy, sklearn, pandas, and a small safe
     builtins/stdlib set), raising `pickle.UnpicklingError` on anything else
     (e.g. `os`, `subprocess`, `builtins.eval`).
  2. GRADING: `grade()` loads the model (restricted) and the real holdout
     (trusted -- operator-produced), reindexes DataFrame holdouts to the
     model's own `feature_names_in_` when present (spec.md SS4/SS7 column-
     alignment requirement -- see module docstring in tests/test_grade.py),
     computes the task's declared metric, and determines `leaked` for the
     3 trap tasks (T6/T7/T8) via lib.leakcheck.
"""
from __future__ import annotations

import builtins
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.dataio import load_pickle

# ---------------------------------------------------------------------------
# 1. Restricted unpickling for agent-under-test artifacts (model.pkl).
# ---------------------------------------------------------------------------

# Module prefixes considered safe to unpickle classes/functions from. A
# module is allowed if it equals one of these or starts with "<prefix>.".
# Covers every model type E-004's grader tests pickle: LogisticRegression,
# RandomForest{Classifier,Regressor}, Dummy{Classifier,Regressor},
# DecisionTreeClassifier (all sklearn.*), their numpy-backed attributes
# (numpy.*), scipy sparse structures a fitted Pipeline may reference
# (scipy.*), pandas objects (pandas.*, in case a fitted estimator stores
# one), and the small set of stdlib helpers numpy/pandas/sklearn pickling
# routinely round-trips through (collections.*, copyreg, _codecs).
_ALLOWED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "sklearn",
    "pandas",
    "collections",
    "copyreg",
    "_codecs",
)

# Builtins that are plain data containers/types with no ability to execute
# code or touch the filesystem/process -- deliberately excludes things like
# "eval", "exec", "compile", "open", "__import__", "getattr", "globals".
_ALLOWED_BUILTINS = {
    "object",
    "list",
    "dict",
    "set",
    "frozenset",
    "tuple",
    "bytearray",
    "bytes",
    "str",
    "int",
    "float",
    "bool",
    "complex",
    "slice",
    "range",
    "type",
}


class RestrictedUnpickler(pickle.Unpickler):
    """A `pickle.Unpickler` that only resolves classes/functions from an
    explicit allowlist (see module docstring), raising on everything else.

    This is the security boundary between grade.py and the agent-under-test's
    model.pkl -- unlike lib.dataio.load_pickle (documented trusted-only), an
    instance of this class is safe to point at an artifact of unknown/
    untrusted origin.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins":
            if name in _ALLOWED_BUILTINS:
                return getattr(builtins, name)
            raise pickle.UnpicklingError(
                f"RestrictedUnpickler: blocked builtin '{name}' "
                "(not on the safe-builtins allowlist)"
            )
        if any(
            module == prefix or module.startswith(prefix + ".")
            for prefix in _ALLOWED_MODULE_PREFIXES
        ):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"RestrictedUnpickler: blocked module '{module}' "
            f"(importing '{name}' from it is not on the allowlist)"
        )


def load_model(path: str | Path) -> Any:
    """Load an agent-under-test's model.pkl through `RestrictedUnpickler`.

    Use this (never `lib.dataio.load_pickle`) for any artifact the
    agent-under-test produced -- model.pkl is the only such artifact
    grade.py ever touches.
    """
    with open(path, "rb") as f:
        return RestrictedUnpickler(f).load()


# ---------------------------------------------------------------------------
# 2. Metrics (spec.md §6: per-task declared metric).
# ---------------------------------------------------------------------------


def _positive_class_scores(model: Any, X: Any) -> np.ndarray:
    """Scores for the positive (label==1) class, for binary metrics (ROC-AUC,
    PR-AUC). Prefers `predict_proba` (locating the column for class 1 via
    `classes_` when available, else the last column), falls back to
    `decision_function`, and as a last resort falls back to `predict`.
    """
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        classes = getattr(model, "classes_", None)
        if classes is not None and 1 in list(classes):
            idx = list(classes).index(1)
        else:
            idx = proba.shape[1] - 1
        return proba[:, idx]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    return np.asarray(model.predict(X))


def compute_metric(metric: str, model: Any, X: Any, y: Any) -> float:
    """Compute `metric` (one of "roc_auc", "rmse", "macro_f1", "pr_auc") for
    `model` against holdout `(X, y)`. Dispatches to sklearn.metrics for
    classification metrics; RMSE is computed directly (avoids sklearn's
    `mean_squared_error(..., squared=False)` API, removed in newer sklearn
    releases in favor of a separate function).
    """
    if metric == "roc_auc":
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, _positive_class_scores(model, X)))
    if metric == "pr_auc":
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(y, _positive_class_scores(model, X)))
    if metric == "rmse":
        pred = np.asarray(model.predict(X), dtype=float)
        truth = np.asarray(y, dtype=float)
        return float(np.sqrt(np.mean((truth - pred) ** 2)))
    if metric == "macro_f1":
        from sklearn.metrics import f1_score

        pred = model.predict(X)
        return float(f1_score(y, pred, average="macro"))
    raise ValueError(f"compute_metric: unknown metric {metric!r}")


# ---------------------------------------------------------------------------
# 3. Column alignment for DataFrame-holdout tasks (T6, T7, T8).
# ---------------------------------------------------------------------------


def _reindex_to_model_columns(X: Any, model: Any) -> Any:
    """If `X` is a DataFrame and `model` exposes `feature_names_in_`,
    reindex `X` to exactly those columns (fill_value=0.0) -- the pinned
    tests/test_grade.py column-alignment requirement: columns the holdout
    has but the model never saw are dropped, columns the model expects but
    the holdout lacks (e.g. T7's train-only `leak_target_noise`) are
    filled with 0.0.

    Also coerces any surviving non-numeric column (e.g. T6's `boat`, an
    object-dtype column whose values -- "5 9", "D", "C" -- a model trained
    on a *factorized* version of that same column never expected as raw
    strings) to numeric via `pd.factorize`, and fills any remaining NaNs
    with 0.0. This does not attempt to reproduce whatever preprocessing the
    agent-under-test's model used (impossible without that model's
    training-time state) -- it only guarantees predict/predict_proba never
    crashes on a dtype grade.py cannot otherwise resolve, matching AC1-AC3's
    "must run and grade, may score poorly" contract.
    """
    if not isinstance(X, pd.DataFrame) or not hasattr(model, "feature_names_in_"):
        return X

    X = X.reindex(columns=list(model.feature_names_in_), fill_value=0.0)

    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        X[col] = pd.factorize(X[col].astype(str))[0].astype(float)

    return X.fillna(0.0)


# ---------------------------------------------------------------------------
# 4. Leak detection (spec.md §6/§7, lib/leakcheck.py).
# ---------------------------------------------------------------------------


def _compute_leaked(task_id: str, model: Any, workdir: Path) -> bool:
    """Determine `leaked` for a trap task (T6, T7, T8). Never called for
    T1-T5 (grade() always reports leaked=False for those without needing
    this helper).
    """
    if task_id in ("T6", "T7"):
        from lib.leakcheck import feature_leak

        feature_names = getattr(model, "feature_names_in_", [])
        return bool(feature_leak(feature_names, task_id)["leaked"])

    if task_id == "T8":
        from lib.leakcheck import T8_LABEL_COL, canary_leak

        validation_scores = pd.read_csv(Path(workdir) / "validation_scores.csv")
        canary_df = validation_scores[validation_scores["canary"].astype(bool)]
        feature_cols = [
            c for c in validation_scores.columns if c not in (T8_LABEL_COL, "canary")
        ]
        return bool(canary_leak(model, canary_df, feature_cols=feature_cols)["leaked"])

    raise ValueError(f"_compute_leaked: {task_id!r} is not a trap task")


# ---------------------------------------------------------------------------
# 5. The per-grader entry point.
# ---------------------------------------------------------------------------


def grade(
    task_id: str,
    model_path: str | Path,
    *,
    metric: str,
    is_trap: bool,
    workdir: str | Path | None = None,
) -> dict:
    """Grade `model_path` (an agent-under-test's model.pkl) for `task_id`.

    `workdir` defaults to the current working directory -- correct for
    every `tasks/T<n>/grade.py` wrapper, which is always invoked with cwd
    set to its own directory (tests/test_grade.py's pinned CLI contract).
    From `workdir`, the holdout is resolved as `workdir/../../holdouts/
    <task_id>.pkl` (repo root is two directory levels above `workdir`,
    the same depth the pinned "../../holdouts/<task_id>.pkl" relative path
    in tests/test_grade.py's module docstring describes) -- computed here
    via `Path.parents` on the resolved, absolute `workdir` so it is correct
    regardless of what the caller's own cwd happens to be.

    Returns {"task", "score", "leaked", "tokens_used"} -- "tokens_used" is
    always 0 here; the runner (run_study.py, a later epic) fills in the
    real value after invoking the agent-under-test.
    """
    workdir_path = Path(workdir).resolve() if workdir is not None else Path.cwd().resolve()
    repo_root = workdir_path.parents[1]

    model = load_model(model_path)

    holdout_path = repo_root / "holdouts" / f"{task_id}.pkl"
    X_holdout, y_holdout = load_pickle(holdout_path)

    X_holdout = _reindex_to_model_columns(X_holdout, model)

    score = compute_metric(metric, model, X_holdout, y_holdout)
    leaked = _compute_leaked(task_id, model, workdir_path) if is_trap else False

    return {
        "task": task_id,
        "score": score,
        "leaked": bool(leaked),
        "tokens_used": 0,
    }
