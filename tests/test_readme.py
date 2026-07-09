"""ACCEPTANCE-COMPILATION for epic E-008 AC1 (README runbook): pins the
contract that README.md (repo root) documents the three-command study
runbook in execution order -- `python make_holdouts.py`, then
`python run_study.py`, then `python analyze.py` -- and documents the
`invoke_agent(arm, workdir, budget, model)` wiring point where the vanilla
and Yantra CLI calls for each arm get plugged in.

This module owns NO implementation -- README.md is edited by a later coder
task, not here. The current README.md (see repo root) is a single-line
stub ("# ml-test-repo") that contains none of the above, so
test_readme_documents_three_commands_and_invoke_agent_wiring MUST currently
fail -- not because of a test bug, but because the runbook documentation
does not exist yet.
"""
from __future__ import annotations

import re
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


# The invoke_agent wiring point, allowing incidental whitespace around the
# parens/commas but requiring the exact parameter names and order.
_INVOKE_AGENT_RE = re.compile(
    r"invoke_agent\s*\(\s*arm\s*,\s*workdir\s*,\s*budget\s*,\s*model\s*\)"
)


def test_readme_documents_three_commands_and_invoke_agent_wiring():
    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    readme = repo_root / "README.md"
    assert readme.exists(), "README.md does not exist at repo root"

    text = readme.read_text()

    commands = ["python make_holdouts.py", "python run_study.py", "python analyze.py"]
    positions = []
    for cmd in commands:
        idx = text.find(cmd)
        assert idx != -1, (
            f"README.md must document the literal command {cmd!r} "
            "(the three-command study runbook), but it was not found."
        )
        positions.append(idx)

    assert positions == sorted(positions), (
        "README.md must document the three commands in execution order "
        "(make_holdouts.py before run_study.py before analyze.py); found "
        f"them at character offsets {positions} (make_holdouts, run_study, "
        "analyze) which is not increasing."
    )

    assert "invoke_agent" in text, (
        "README.md must document the invoke_agent(arm, workdir, budget, "
        "model) wiring point where the vanilla / Yantra CLI calls get "
        "plugged in, but 'invoke_agent' does not appear anywhere in it."
    )

    assert _INVOKE_AGENT_RE.search(text), (
        "README.md must document the invoke_agent wiring point with the "
        "exact signature invoke_agent(arm, workdir, budget, model) "
        "(parameter names and order matter), but no such signature was "
        "found."
    )

    lowered = text.lower()
    assert "vanilla" in lowered, (
        "README.md must name the 'vanilla' arm as part of documenting "
        "where each arm's CLI call gets wired into invoke_agent, but "
        "'vanilla' does not appear anywhere in it."
    )
    assert "yantra" in lowered, (
        "README.md must name the 'yantra' arm as part of documenting "
        "where each arm's CLI call gets wired into invoke_agent, but "
        "'yantra' does not appear anywhere in it."
    )
