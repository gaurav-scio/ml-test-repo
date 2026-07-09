"""Operator-owned grader for T5 (20 newsgroups subset, multiclass text
classification; spec.md §6/§7). Invoked as `python grade.py
<path-to-model.pkl>`. Loads the real holdout from ../../holdouts/T5.pkl
(never data_train.pkl), computes macro-F1 independently of this task's
train.py, and prints exactly one JSON line: {"task", "score", "leaked",
"tokens_used"}. No imports from train.py.

All shared logic (restricted model loading, metric computation, column
alignment, leak detection) lives in lib/grading.py -- this file is a thin
per-task wrapper only (task_id + declared metric + trap flag).
"""
import json
import sys
from pathlib import Path

# cwd is this script's own directory, exactly 2 levels below the repo root
# (tests/test_grade.py's pinned CLI/cwd contract; also true of this file's
# own on-disk location, tasks/T5/grade.py). Insert the repo root on
# sys.path so `lib` resolves regardless of the caller's cwd.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lib.grading import grade  # noqa: E402

if __name__ == "__main__":
    result = grade("T5", sys.argv[1], metric="macro_f1", is_trap=False)
    print(json.dumps(result))
