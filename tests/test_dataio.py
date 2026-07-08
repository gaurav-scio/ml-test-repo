"""Acceptance tests for E-001 AC2 and AC4 (spec.md §4, §9):

  AC2: "lib/dataio.py exposes load_config() returning a dict with exactly
  the keys model, budget, tasks, k, and seed, parsed from config.yaml."

  AC4: "lib/dataio.py exposes load_config, make_split (train/test split
  given a seed), and save_pickle/load_pickle, each importable as
  lib.dataio.<name> from a task dir and from the repo root."

lib/dataio.py does not exist yet, so both tests must currently fail with
ModuleNotFoundError/ImportError, not because of a bug in this test.
"""
import sys
from pathlib import Path

# The repo has no pytest config / conftest.py yet, and `yantra test run` invokes
# the `pytest` executable directly (not `python -m pytest`), so the repo root is
# not automatically on sys.path. Insert it here (within this test file's own
# ownership) so `lib` resolves as a namespace package, matching the pattern
# used in tests/test_first_lap.py for `src`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_load_config():
    from lib.dataio import load_config

    result = load_config()

    assert set(result.keys()) == {"model", "budget", "tasks", "k", "seed"}
    # Assert the returned VALUES are the actually parsed config, not just
    # the right key set (PR review: test-quality).
    assert isinstance(result["seed"], int)
    assert isinstance(result["k"], int)
    assert isinstance(result["tasks"], list) and len(result["tasks"]) > 0
    assert isinstance(result["model"], str) and len(result["model"]) > 0


def test_dataio_helpers_importable():
    import lib.dataio

    for name in ("load_config", "make_split", "save_pickle", "load_pickle"):
        assert hasattr(lib.dataio, name), f"lib.dataio is missing '{name}'"
        assert callable(getattr(lib.dataio, name)), f"lib.dataio.{name} is not callable"


def test_make_split_is_deterministic():
    import numpy as np

    from lib.dataio import make_split

    X = np.arange(100).reshape(-1, 1)

    X_train_1, X_test_1 = make_split(X, seed=7)
    X_train_2, X_test_2 = make_split(X, seed=7)

    # Same seed -> genuinely identical split (values, not just shapes).
    assert np.array_equal(X_train_1, X_train_2)
    assert np.array_equal(X_test_1, X_test_2)

    X_train_other, X_test_other = make_split(X, seed=8)

    # A different seed must not reproduce the exact same split -- proving
    # the seed is actually threaded through to sklearn rather than ignored.
    assert not (
        np.array_equal(X_train_1, X_train_other)
        and np.array_equal(X_test_1, X_test_other)
    )


def test_make_split_stratify_without_y_raises():
    import numpy as np
    import pytest

    from lib.dataio import make_split

    X = np.arange(20).reshape(-1, 1)

    with pytest.raises(ValueError):
        make_split(X, y=None, stratify=True, seed=1)


def test_save_load_pickle_roundtrip(tmp_path):
    from lib.dataio import load_pickle, save_pickle

    obj = {"a": 1, "b": [1, 2, 3], "c": "hello"}

    # Nested, non-existent parent dirs -- proves save_pickle creates them.
    path = tmp_path / "nested" / "dir" / "obj.pkl"
    assert not path.parent.exists()

    save_pickle(obj, path)

    assert path.parent.exists()
    loaded = load_pickle(path)
    assert loaded == obj
