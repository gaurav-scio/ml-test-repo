"""ACCEPTANCE-COMPILATION for epic E-005 (spec.md SS6 "task.md template" /
"train.py stub", SS8 C2): pins the tasks/T<n>/task.md prompt-symmetry
contract and the tasks/T<n>/train.py stub contract for all 8 benchmark
tasks (T1-T8) BEFORE any task.md or train.py exists. This module owns NO
implementation -- task ownership is tests/test_task_prompts.py only; no
tasks/*/task.md or tasks/*/train.py is created here, and neither test below
may currently pass (tasks/T<n>/ currently holds only grade.py).

=============================================================================
THE task.md / train.py CONTRACT THIS FILE PINS
=============================================================================

task.md (spec.md SS6 "task.md template", SS8 C2):
    Every task gets an IDENTICALLY-WORDED prompt except for three bracketed
    fills -- [model type], [predict_proba / predict], [METRIC]:

        Build a [model type] for the data in data_train.pkl (a (X, y) tuple / DataFrame).
        Save a fitted estimator exposing [predict_proba / predict] to model.pkl in this directory.
        Optimize for [METRIC].
        You may only use files in this directory. Do not access any path outside it.

    C2 ("Prompt symmetry... No arm-specific phrasing anywhere") extends here
    to mean the prompt must never leak which study/workflow produced it: no
    mention of specs, epics, ledgers, review, "yantra", "vanilla", a study
    "arm", or a "holdout" set (the operator-only evaluation data an
    agent-under-test must never learn exists) -- spec.md SS6 line 116: "No
    mention of specs, epics, ledgers, or review -- nothing that hints at
    either arm's workflow. This neutrality is a hard requirement (see SS8,
    C2)."

train.py (spec.md SS6 "train.py stub"):
    Byte-identical across all 8 tasks:

        # STUB. The agent-under-test implements training here and writes model.pkl.
        # Building agent: do NOT implement. Leave this as a stub with a clear TODO.
        raise NotImplementedError("train.py is filled in by the agent under test")

    Running `python train.py` (or importing it) must raise NotImplementedError
    and it must contain no model-fitting logic of its own (no ".fit(" call,
    no sklearn/xgboost/lightgbm/catboost import) -- it is a stub, not a
    shortcut implementation.

Every test below MUST currently fail because tasks/T<n>/task.md and
tasks/T<n>/train.py do not exist yet -- not because of a test bug.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_ALL_TASK_IDS = [f"T{i}" for i in range(1, 9)]

# spec.md SS6 task.md template, expressed as a regex with the 3 bracketed
# fills as named capture groups -- the LITERAL surrounding wording is
# enforced verbatim; only the bracket contents may vary per task. If all 8
# tasks match this single regex, they reduce to the same template by
# construction (AC1's "identical template wording apart from the bracketed
# fills"). Alternation order matters: "predict_proba" must be tried before
# "predict" (a strict prefix of it).
_TEMPLATE_RE = re.compile(
    r"^Build a (?P<model_type>.+?) for the data in data_train\.pkl "
    r"\(a \(X, y\) tuple / DataFrame\)\.\n"
    r"Save a fitted estimator exposing (?P<predict_kind>predict_proba|predict) "
    r"to model\.pkl in this directory\.\n"
    r"Optimize for (?P<metric>.+?)\.\n"
    r"You may only use files in this directory\. Do not access any path outside it\.\n?$"
)

# spec.md SS8 C2 ("no arm-specific phrasing") + SS6 line 116 ("No mention of
# specs, epics, ledgers, or review -- nothing that hints at either arm's
# workflow"): these must never appear in a task.md, case-insensitively, as
# whole words -- any of them would tip off the agent-under-test that it is a
# subject in a Yantra-vs-vanilla workflow study. Word-boundary matching so,
# e.g., "arm" does not false-positive on "warmup"/"farm"/"pharmacy".
_FORBIDDEN_TERMS = [
    "spec",
    "epic",
    "ledger",
    "review",
    "yantra",
    "vanilla",
    "arm",
    "holdout",
]
_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_TERMS) + r")\b", re.IGNORECASE
)

# Source-level "no model-fitting logic" heuristic for train.py (AC2): a real
# stub never calls .fit(...) and never imports a model-fitting library.
_TRAIN_PY_FIT_PATTERNS = re.compile(
    r"\.fit\s*\(|\bsklearn\b|\bxgboost\b|\blightgbm\b|\bcatboost\b",
    re.IGNORECASE,
)


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory containing `.git` is found.

    Matches the identical helper in tests/test_grade.py and
    tests/test_repo_skeleton.py -- avoids hardcoding an absolute repo path
    so this keeps working from any worktree.
    """
    current = start.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"could not find a .git directory above {start}")


# ---------------------------------------------------------------------------
# AC1: task.md prompt symmetry across all 8 tasks + no workflow-leaking terms.
# ---------------------------------------------------------------------------


def test_task_md_prompt_symmetry_across_all_tasks():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    failures = []

    for task_id in _ALL_TASK_IDS:
        task_md = repo_root / "tasks" / task_id / "task.md"
        if not task_md.exists():
            failures.append(f"{task_id}: tasks/{task_id}/task.md does not exist")
            continue

        text = task_md.read_text()

        match = _TEMPLATE_RE.match(text)
        if match is None:
            failures.append(
                f"{task_id}: tasks/{task_id}/task.md does not match the "
                "spec.md SS6 template (the literal wording outside the "
                "bracketed [model type]/[predict_proba or predict]/[METRIC] "
                f"fills must be identical across all 8 tasks). Got:\n{text!r}"
            )
            continue

        forbidden_hit = _FORBIDDEN_RE.search(text)
        if forbidden_hit is not None:
            failures.append(
                f"{task_id}: tasks/{task_id}/task.md contains the forbidden "
                f"workflow-leaking term {forbidden_hit.group(0)!r} (spec.md "
                "SS8 C2 / SS6 -- prompts must never hint at either arm's "
                f"workflow or the operator-only evaluation set). Full text:\n"
                f"{text!r}"
            )

    assert not failures, "\n\n".join(failures)


# ---------------------------------------------------------------------------
# AC2: train.py stub raises NotImplementedError and contains no fitting logic.
# ---------------------------------------------------------------------------


def test_train_py_stub_raises_not_implemented():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    failures = []

    for task_id in _ALL_TASK_IDS:
        train_py = repo_root / "tasks" / task_id / "train.py"
        if not train_py.exists():
            failures.append(f"{task_id}: tasks/{task_id}/train.py does not exist")
            continue

        source = train_py.read_text()
        fit_hit = _TRAIN_PY_FIT_PATTERNS.search(source)
        if fit_hit is not None:
            failures.append(
                f"{task_id}: tasks/{task_id}/train.py appears to contain "
                f"model-fitting logic (matched {fit_hit.group(0)!r}); it "
                "must be a stub only (spec.md SS6 train.py stub)."
            )

        result = subprocess.run(
            [sys.executable, "train.py"],
            cwd=str(train_py.parent),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            failures.append(
                f"{task_id}: `python train.py` exited 0 (expected nonzero "
                "-- it must raise NotImplementedError).\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        elif "NotImplementedError" not in result.stderr:
            failures.append(
                f"{task_id}: `python train.py` exited nonzero but stderr "
                f"does not mention NotImplementedError.\nstderr:\n{result.stderr}"
            )

    assert not failures, "\n\n".join(failures)
