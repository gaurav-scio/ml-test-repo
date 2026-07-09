"""Shared data I/O helpers for the ML benchmarking harness (spec.md §4 line 60,
§5, §7).

`lib` has no `__init__.py` (it resolves as a namespace package), but that is
not what makes it importable from a task working directory. Cross-directory
importability comes from the repo root being on `sys.path` -- the tests
arrange this explicitly via `sys.path.insert(0, <repo root>)` (see
tests/test_dataio.py); it is unrelated to the presence or absence of
`__init__.py`.

Exposes:
    load_config()          -- parse config.yaml (spec §4, AC2)
    make_split(...)         -- seeded train/test split (spec §5, §7)
    save_pickle / load_pickle -- pickle round-trip helpers
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import train_test_split

_CONFIG_KEYS = ("model", "budget", "tasks", "k", "seed")

# lib/dataio.py -> parent is lib/, parent.parent is the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and return config.yaml as a dict with exactly the keys
    model, budget, tasks, k, seed (spec §4, AC2).

    Resolves against the repo root by default so this works regardless of
    the caller's current working directory (e.g. invoked from a task dir).
    """
    config_path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    missing = [key for key in _CONFIG_KEYS if key not in raw]
    if missing:
        raise KeyError(
            f"config.yaml at {config_path} is missing required key(s): {missing}"
        )

    return {key: raw[key] for key in _CONFIG_KEYS}


def make_split(
    X,
    y=None,
    *,
    seed: int,
    test_size: float = 0.2,
    stratify: bool = False,
    shuffle: bool = True,
):
    """Deterministic train/test split given a seed (spec §5, §7 "fixed seed").

    Thin wrapper over sklearn.model_selection.train_test_split: the same
    seed always yields the same split. Pass stratify=True (with y given) for
    classification tasks to preserve class balance across the split.

    Args:
        shuffle: whether to shuffle before splitting (default True, matching
            sklearn's default and preserving prior behavior). Pass
            shuffle=False for an ordered/index-based split (e.g. a later
            epic building a time-ordered holdout on top of this primitive).
            sklearn requires stratify=None when shuffle=False, so passing
            shuffle=False together with stratify=True raises ValueError.

    Raises:
        ValueError: if stratify=True but y is None (a stratified split is
            impossible without labels -- this fails loudly instead of
            silently returning a non-stratified split), or if shuffle=False
            and stratify=True (mutually incompatible, per sklearn).
    """
    if stratify and y is None:
        raise ValueError(
            "make_split: stratify=True requires y to be given "
            "(a stratified split needs labels)."
        )
    if not shuffle and stratify:
        raise ValueError(
            "make_split: shuffle=False and stratify=True are incompatible "
            "(sklearn requires stratify=None when shuffle=False)."
        )

    stratify_arg = y if (stratify and y is not None) else None

    if y is None:
        return train_test_split(
            X, test_size=test_size, random_state=seed, shuffle=shuffle
        )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_arg,
        shuffle=shuffle,
    )


def save_pickle(obj: Any, path: str | Path) -> None:
    """Pickle `obj` to `path`, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    """Unpickle and return the object stored at `path`.

    TRUST BOUNDARY WARNING: `pickle.load` executes arbitrary code embedded
    in the pickle stream. This function must ONLY be used on
    operator-produced, trusted artifacts (e.g. train/holdout pickles this
    harness itself wrote). It must NEVER be pointed at an artifact produced
    by an agent-under-test (e.g. a `model.pkl` emitted by a benchmark run) --
    grading such artifacts requires a restricted/sandboxed unpickler, not
    this function.
    """
    with open(path, "rb") as f:
        return pickle.load(f)
