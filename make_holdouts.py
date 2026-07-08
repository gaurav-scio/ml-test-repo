"""Build seeded train/holdout splits for the 5 non-trap benchmark tasks
(spec.md §6, §7, §9 AC1-AC3).

Run once by the operator: `python make_holdouts.py` from the repo root.
For each of T1-T5 it loads the dataset, splits it with the seed from
config.yaml (stratified for classification tasks), and writes:
    tasks/<task_id>/data_train.pkl   -- (X_train, y_train), agent-visible
    holdouts/<task_id>.pkl           -- (X_test, y_test), operator-only

Idempotent and deterministic: rerunning overwrites the same paths with
byte-identical pickles, because every random choice in this script (the
train/test split itself, and the T4 subsample) is seeded from config.yaml's
`seed` -- there is no unseeded randomness anywhere in this module.

Reuses lib.dataio exclusively for config loading, splitting, and pickling
(see lib/dataio.py) rather than reimplementing any of that here.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure the repo root (this script's own directory) is on sys.path so
# `lib` resolves regardless of the caller's working directory.
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lib.dataio import load_config, make_split, save_pickle  # noqa: E402

# T5's 4 fixed categories (spec.md §6: "fetch_20newsgroups (4 categories,
# seeded)"). Picked to span distinct topics for a clean multiclass text task.
_T5_CATEGORIES = [
    "alt.atheism",
    "comp.graphics",
    "sci.med",
    "soc.religion.christian",
]

# T4's fixed subsample size (spec.md §6: "fetch_covtype (subsample 50k,
# seeded)").
_T4_SUBSAMPLE_SIZE = 50_000


def _load_t1(seed: int):
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    return X, y, True


def _load_t2(seed: int):
    from sklearn.datasets import fetch_california_housing

    X, y = fetch_california_housing(return_X_y=True)
    return X, y, False


def _load_t3(seed: int):
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    return X, y, True


def _load_t4(seed: int):
    from sklearn.datasets import fetch_covtype

    X, y = fetch_covtype(return_X_y=True)
    n = X.shape[0]
    # Deterministic subsample: seeded RNG, sorted indices so the resulting
    # row order (and therefore the downstream split) is reproducible run
    # to run for the same seed.
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=_T4_SUBSAMPLE_SIZE, replace=False)
    idx.sort()
    return X[idx], y[idx], True


def _load_t5(seed: int):
    from sklearn.datasets import fetch_20newsgroups

    # shuffle=False here means document order is whatever
    # fetch_20newsgroups' own storage order is (dataset-native, not
    # seed-derived) -- sklearn never reads random_state when shuffle=False,
    # so passing it would be inert and misleading. Determinism of the
    # actual train/holdout split still comes entirely from the seed passed
    # to make_split() below.
    X, y = fetch_20newsgroups(
        subset="all",
        categories=_T5_CATEGORIES,
        shuffle=False,
        return_X_y=True,
    )
    # Store raw text as X (no vectorization) -- the agent-under-test builds
    # its own pipeline (spec.md §6, task brief).
    return list(X), np.asarray(y), True


# Registry: task_id -> loader(seed) -> (X, y, is_classification).
_TASK_LOADERS: dict[str, Callable[[int], tuple]] = {
    "T1": _load_t1,
    "T2": _load_t2,
    "T3": _load_t3,
    "T4": _load_t4,
    "T5": _load_t5,
}


def build_task_split(task_id: str, seed: int) -> None:
    """Load, split, and write the train/holdout pickles for one task."""
    loader = _TASK_LOADERS[task_id]
    X, y, is_classification = loader(seed)

    X_train, X_test, y_train, y_test = make_split(
        X,
        y,
        seed=seed,
        stratify=is_classification,
    )

    save_pickle((X_train, y_train), _REPO_ROOT / "tasks" / task_id / "data_train.pkl")
    save_pickle((X_test, y_test), _REPO_ROOT / "holdouts" / f"{task_id}.pkl")


def main() -> None:
    config = load_config()
    seed = config["seed"]

    # Iterate the registry itself (single source of truth) rather than a
    # second hardcoded task-id list, so adding a loader to _TASK_LOADERS is
    # sufficient -- no separate list to keep in sync. Dict insertion order
    # is stable, so this preserves the deterministic T1..T5 order.
    for task_id in _TASK_LOADERS:
        build_task_split(task_id, seed)


if __name__ == "__main__":
    main()
