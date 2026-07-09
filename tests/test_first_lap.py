import sys
from pathlib import Path

# The repo has no pytest config / conftest.py yet, and `yantra test run` invokes
# the `pytest` executable directly (not `python -m pytest`), so the repo root is
# not automatically on sys.path. Insert it here (within this test file's own
# ownership) so `src` resolves as a namespace package, rather than adding a
# shared conftest.py outside this task's declared ownership.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.first_lap import greeting


def test_smoke():
    assert greeting("Yantra") == "Hello, Yantra! This is your first Yantra lap."
