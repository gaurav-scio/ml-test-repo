"""Acceptance test for E-001 AC1 (spec.md §9):

  "pip install -r requirements.txt succeeds on CPU-only Python 3.11+."

This is an acceptance-compilation test only — no implementation exists yet.
requirements.txt does not exist in the repo yet, so this must currently fail
with a nonzero pip exit code (pip reports the missing file), not because of a
bug in this test.
"""
import subprocess
import sys
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Deliberately avoids hardcoding an absolute repo path so this test keeps
    working once it lands on the main repo (or is run from any worktree).
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


def test_requirements_install():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    requirements_path = repo_root / "requirements.txt"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements_path),
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        "pip install -r requirements.txt --dry-run failed "
        f"(exit code {result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
