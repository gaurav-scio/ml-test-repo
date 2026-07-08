# Init report (from-scratch, preset onboarding)


## Preflight warnings
Run `init --preflight` to gate on these.
- ⚠ repo platform unknown: no Python/Node/Electron manifest detected, so the test runner and enforcement adapters can't be inferred. fix: add a manifest (pyproject.toml / package.json) or set platform + test_runner in yantra.json.
- wrote a passing smoke test at tests/test_smoke.py

## First lap
Init seeded a small starter task so your first run has something to work on. First lap is optional at the onboarding preset: walk it once, from plan to a failing test to the implementation to review to close.

## Test infrastructure
No test runner was detected, so init set up pytest with a starter smoke test. Change it in yantra/yantra.json if your repo uses something else. UX boot command: not set.

## Principles
No principles are pre-loaded. Add your team's conventions in yantra/principles/ as you go.
