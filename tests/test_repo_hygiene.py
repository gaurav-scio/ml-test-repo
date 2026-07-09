"""ACCEPTANCE-COMPILATION for epic E-008 AC2 (repo hygiene): pins two
standing invariants -- (a) `results.csv` (a generated study artifact, see
.gitignore) is never committed to git, and (b) no tasks/*/task.md leaks an
out-of-scope path via parent-directory traversal ("..") or an absolute
path (a line starting with "/").

This module owns NO implementation -- it only asserts the invariant. Unlike
AC1's README test, both conditions here already hold on main as of E-005 /
E-007 (results.csv is gitignored and never tracked; the 8 task.md files
compiled under E-005 are plain prompt text with no path references at
all), so this file is a REGRESSION-GUARD, not a red->green driver: both
tests are expected to PASS immediately, and stay green, catching any future
change that accidentally commits results.csv or lets a path leak into a
task prompt.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Matches the identical helper in tests/test_repo_skeleton.py and
    tests/test_task_prompts.py -- avoids hardcoding an absolute repo path
    so this keeps working from any worktree.
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


def test_no_real_results_committed_and_no_out_of_scope_paths_in_prompts():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)

    # (a) results.csv (a generated study artifact) must never be tracked.
    result = subprocess.run(
        ["git", "ls-files", "results.csv"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"'git ls-files results.csv' failed unexpectedly: {result.stderr}"
    )
    assert result.stdout.strip() == "", (
        "results.csv must not be tracked by git (it is a generated study "
        f"artifact, not source), but 'git ls-files results.csv' returned: "
        f"{result.stdout!r}"
    )

    # (b) no tasks/*/task.md may contain parent-dir traversal ("..") or an
    # absolute path (a line starting with "/") -- either would leak an
    # out-of-scope path to the agent-under-test.
    tasks_dir = repo_root / "tasks"
    task_md_paths = sorted(tasks_dir.glob("*/task.md"))
    assert task_md_paths, f"expected at least one tasks/*/task.md under {tasks_dir}"

    failures = []
    for task_md in task_md_paths:
        text = task_md.read_text()
        if ".." in text:
            failures.append(
                f"{task_md.relative_to(repo_root)}: contains '..' "
                "(parent-directory traversal)"
            )
        for line in text.splitlines():
            if line.startswith("/"):
                failures.append(
                    f"{task_md.relative_to(repo_root)}: contains a line "
                    f"starting with '/' (absolute path): {line!r}"
                )

    assert not failures, "\n".join(failures)
