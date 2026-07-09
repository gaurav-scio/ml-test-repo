"""Acceptance test for E-001 AC3 (spec.md §4, §9):

  "holdouts/ and work/ are gitignored; no holdout file sits inside any
  tasks/ dir."

Compiled here as: `git check-ignore <path>` exits 0 for holdouts/, work/,
and results.csv. No .gitignore exists yet with these entries, so this must
currently fail (git check-ignore exits 1 for a path that isn't ignored).
"""
import subprocess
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


def test_gitignore_excludes_holdouts_and_work():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)

    for ignored_path in ("holdouts/", "work/", "results.csv"):
        result = subprocess.run(
            ["git", "check-ignore", ignored_path],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, (
            f"expected 'git check-ignore {ignored_path}' to exit 0 "
            f"(i.e. be ignored), got exit code {result.returncode}.\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
