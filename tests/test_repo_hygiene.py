"""ACCEPTANCE-COMPILATION for epic E-008 AC2 (repo hygiene): pins three
standing invariants -- (a) `results.csv` (a generated study artifact, see
.gitignore) is never committed to git, (b) no tasks/*/task.md leaks an
out-of-scope path via parent-directory traversal (a `..` path segment) or
an absolute filesystem path (anywhere in a line, not just at line start),
and (c) the per-task generated artifacts that `.gitignore` guards
(`data_train.pkl`, `validation_scores.csv`, any `model.pkl`) stay untracked
while the real tracked source under `tasks/` (`grade.py`, `train.py`,
`task.md`) stays tracked.

This module owns NO implementation -- it only asserts the invariant. Unlike
AC1's README test, all conditions here already hold on main (results.csv is
gitignored and never tracked; the 8 task.md files compiled under E-005 are
plain prompt text with no path references at all; the generated per-task
pickles/CSVs are gitignored per the E-008 .gitignore amendment and are not
committed), so this file is a REGRESSION-GUARD, not a red->green driver:
every assertion is expected to PASS immediately, and stay green, catching
any future change that accidentally commits a generated artifact, drops a
tracked source file, or lets a path leak into a task prompt.

Hardening notes (PR review, E-008 final pass):
  * The original absolute-path check only matched a line *starting* with
    "/", missing a path token that appears mid-line (e.g. prose containing
    " /Users/operator/..."). `_ABS_PATH_RE` below matches an absolute-path
    TOKEN (two or more "/"-separated segments, starting with "/", anchored
    to line-start or a preceding whitespace/quote/bracket char) anywhere in
    a line, while not false-positiving on ordinary slash-joined prose like
    "predict/predict_proba" (no leading "/" there -- the "/" is not preceded
    by whitespace/start).
  * The original ".." check was a bare substring test, which false-positives
    on an ellipsis ("wait ... for it") since "..." contains ".." as a
    substring. `_TRAVERSAL_RE` below is path-aware: it only matches ".." as
    an actual path segment (flanked by "/", whitespace, or string
    start/end on each side), so "../", "/..", and a bare ".." token all
    match, but "..." (three or more dots with no "/"/whitespace boundary
    between the first two and the rest) does not.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

# Matches an absolute-filesystem-path TOKEN anywhere in a line: a "/"
# anchored to line-start or preceded by whitespace/quote/bracket (so it
# isn't just any "/" inside a word), followed by at least two non-empty,
# slash-free segments -- i.e. genuinely path-shaped ("/Users/x", "/home/x/y"),
# not a single trailing slash or a slash-joined word pair like "and/or".
_ABS_PATH_RE = re.compile(r"""(?:^|[\s(\['"])(/[^\s/]+(?:/[^\s/]+)+)""")

# Matches ".." as an actual path segment -- flanked on both sides by "/",
# whitespace, or the start/end of the string -- so "../foo", "foo/..",
# and a bare ".." all match, but an ellipsis ("...") does not: the char
# immediately after the first two dots in "..." is another "." (not
# "/"/whitespace/end), so the lookahead fails.
_TRAVERSAL_RE = re.compile(r"(?:^|[\s/])\.\.(?=[\s/]|$)")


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


def _git_ls_files(repo_root: Path, *pathspecs: str) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", *pathspecs],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"'git ls-files {' '.join(pathspecs)}' failed unexpectedly: "
        f"{result.stderr}"
    )
    return [line for line in result.stdout.splitlines() if line]


def test_no_real_results_committed_and_no_out_of_scope_paths_in_prompts():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)

    # (a) results.csv (a generated study artifact) must never be tracked.
    tracked_results = _git_ls_files(repo_root, "results.csv")
    assert tracked_results == [], (
        "results.csv must not be tracked by git (it is a generated study "
        f"artifact, not source), but 'git ls-files results.csv' returned: "
        f"{tracked_results!r}"
    )

    # (b) no tasks/*/task.md may contain parent-dir traversal (a real ".."
    # path segment) or an absolute path token anywhere in a line -- either
    # would leak an out-of-scope path to the agent-under-test.
    tasks_dir = repo_root / "tasks"
    task_md_paths = sorted(tasks_dir.glob("*/task.md"))
    assert task_md_paths, f"expected at least one tasks/*/task.md under {tasks_dir}"

    failures = []
    for task_md in task_md_paths:
        text = task_md.read_text()
        if _TRAVERSAL_RE.search(text):
            failures.append(
                f"{task_md.relative_to(repo_root)}: contains a '..' "
                "parent-directory-traversal path segment"
            )
        for line in text.splitlines():
            match = _ABS_PATH_RE.search(line)
            if match:
                failures.append(
                    f"{task_md.relative_to(repo_root)}: contains an "
                    f"absolute path token {match.group(1)!r} in line: {line!r}"
                )

    assert not failures, "\n".join(failures)


def test_generated_task_artifacts_stay_untracked_and_source_stays_tracked():
    """Extends the results.csv guard to the per-task generated artifacts
    that the E-008 .gitignore amendment covers (`data_train.pkl`,
    `validation_scores.csv`, any `model.pkl` a run produces), and confirms
    the real tracked source under `tasks/` is unaffected by those patterns.
    """
    repo_root = _find_repo_root(Path(__file__).resolve().parent)

    # Generated artifacts: must never be tracked, no matter which task
    # directory or work/ replicate directory they land in.
    tracked_data_train = _git_ls_files(repo_root, "tasks/*/data_train.pkl")
    assert tracked_data_train == [], (
        "tasks/*/data_train.pkl must never be tracked (generated by "
        f"make_holdouts.py), but git ls-files returned: {tracked_data_train!r}"
    )

    tracked_validation_scores = _git_ls_files(
        repo_root, "tasks/*/validation_scores.csv"
    )
    assert tracked_validation_scores == [], (
        "tasks/*/validation_scores.csv must never be tracked (generated by "
        f"make_holdouts.py), but git ls-files returned: "
        f"{tracked_validation_scores!r}"
    )

    tracked_model_pkl = _git_ls_files(repo_root, "*model.pkl")
    assert tracked_model_pkl == [], (
        "no model.pkl (a run-produced artifact) must be tracked anywhere in "
        f"the repo, but git ls-files returned: {tracked_model_pkl!r}"
    )

    # Tracked source: the real prompt/grader/stub files must still be
    # tracked -- these hardened generated-artifact checks must not have
    # collided with (or been satisfied by an empty) source tree.
    for pattern in ("tasks/*/grade.py", "tasks/*/train.py", "tasks/*/task.md"):
        tracked = _git_ls_files(repo_root, pattern)
        assert tracked, f"expected {pattern} to have tracked matches, found none"
