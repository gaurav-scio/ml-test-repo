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


def test_dataio_helpers_importable():
    import lib.dataio

    for name in ("load_config", "make_split", "save_pickle", "load_pickle"):
        assert hasattr(lib.dataio, name), f"lib.dataio is missing '{name}'"
        assert callable(getattr(lib.dataio, name)), f"lib.dataio.{name} is not callable"
