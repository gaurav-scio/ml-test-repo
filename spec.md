# Build Spec: Yantra vs. Vanilla ML Study Harness

**Owner:** Gaurav Kaushik
**Purpose of this document:** Instructions for a coding agent to build a repository. The repository is a benchmarking harness for a controlled study comparing agent coding *with* the Yantra plugin against *vanilla* Claude Code on mixed ML coding tasks.
**Critical framing for the building agent:** You are building the harness, not running the study. You create task scaffolds, datasets, holdout splits, graders, a runner, and an analysis script. You do **not** solve the ML tasks, and you do **not** produce any results. The `train.py` files you scaffold are stubs for a *later* agent to fill in.

---

## 1. What this repo is

A single Python repository that lets an operator run N ML coding tasks under two conditions (arms) — `vanilla` and `yantra` — with k replicates each, and grade every run mechanically against a frozen holdout the coding agent never sees. The study measures whether the Yantra harness improves objective ML outcomes and prevents ML-hygiene failures (data leakage, holdout peeking, weak tests).

The repo has three cleanly separated concerns:
1. **Task scaffolds** the coding-agent-under-test edits (`tasks/`).
2. **Holdouts and graders** the operator owns and the agent-under-test cannot access (`holdouts/`, `tasks/*/grade.py`).
3. **Orchestration** the operator runs (`run_study.py`, `analyze.py`, `make_holdouts.py`).

---

## 2. Goals

- G1. Produce a runnable harness where one command generates holdouts, one runs all task×arm×replicate combinations, and one analyzes results into a paired comparison.
- G2. Guarantee the agent-under-test cannot read any holdout or grader by keeping those artifacts outside the working directory copied per run.
- G3. Every task grades to a single objective number via a script, with zero human judgment.
- G4. Include planted-trap tasks that specifically test leakage prevention, so the study can measure the harness's ML-hygiene claim, not just score deltas.
- G5. Pin the model snapshot and per-run budget identically across arms so "Yantra vs. vanilla" is not confounded by model drift or compute asymmetry.

## 3. Non-Goals

- NG1. **The building agent does not solve tasks.** `train.py` files are stubs. Do not implement models.
- NG2. **The building agent does not run the study or fabricate results.** No `results.csv` with real numbers is committed.
- NG3. No comparison of Yantra ablation *variants* against each other in this repo — this is Yantra-vs-vanilla only. (Ablations are a separate study.)
- NG4. No GPU/deep-learning tasks. Everything runs on CPU with sklearn (+ one optional lightweight gradient-boosting lib) so the harness is reproducible on a laptop.
- NG5. No live model-serving, API, or UI. This is a batch experiment harness.

---

## 4. Repository layout (build exactly this)

```
yantra-ml-study/
  README.md
  requirements.txt
  make_holdouts.py            # run ONCE by operator; splits + pickles holdouts
  run_study.py                # orchestrates task × arm × replicate runs
  analyze.py                  # paired stats + leakage table
  config.yaml                 # model snapshot, budget, N tasks, k replicates
  holdouts/                   # gitignored; created by make_holdouts.py; agent-under-test never sees this
    .gitkeep
  tasks/
    T1_breast_cancer/
      task.md                 # identical-structure prompt given to the agent-under-test
      data_train.pkl          # created by make_holdouts.py (train split only)
      train.py                # STUB — agent-under-test fills this in
      grade.py                # operator-owned grader; loads holdout from ../../holdouts/
    T2_california/
      ...
    ... (T1–T8 as specified in §6)
  lib/
    dataio.py                 # shared loaders, split logic, pickle helpers
    leakcheck.py              # inspects a fitted model / feature set for planted-leak columns
  .gitignore                  # must ignore holdouts/ and work/
```

Note the deliberate asymmetry: `data_train.pkl` lives inside each task dir (agent sees it); the holdout lives in top-level `holdouts/` (agent's per-run working copy is only the task dir, so it physically cannot reach the holdout).

---

## 5. How a run works (build the runner to enforce this)

For each `(task, arm, replicate)`:

1. **Copy** `tasks/<task>/` to `work/<task>_<arm>_<rep>/` with `cp -a` (fresh, isolated, breakable). The working copy contains `task.md`, `data_train.pkl`, and the `train.py` stub — **not** `grade.py` and **not** the holdout.
2. **Invoke the agent-under-test** on `task.md` inside the working dir:
   - `vanilla` arm: plain Claude Code, no plugin.
   - `yantra` arm: Claude Code with the Yantra plugin enabled.
   - Both: identical model snapshot (`config.yaml: model`), identical token/wall-clock budget (`config.yaml: budget`), identical `task.md`.
3. The agent-under-test edits `train.py` and must output `model.pkl` in the working dir.
4. **Grade externally:** the operator's harness runs `tasks/<task>/grade.py` pointed at `work/<task>_<arm>_<rep>/model.pkl`, loading the holdout from `holdouts/<task>.pkl`. Grader prints one JSON line: `{"task","score","leaked","tokens_used"}`.
5. Append the JSON row to `results.csv`.

Run order across all combinations is **randomized** (seeded) so mid-study drift cannot systematically favor one arm. Record `model` snapshot string and timestamp on every row.

---

## 6. The tasks (build all eight)

Each task folder needs: `task.md` (prompt), a train-split pickle produced by `make_holdouts.py`, a `train.py` stub, and a `grade.py`. Datasets are sklearn-native or one openml/seaborn fetch. All metrics are single objective numbers.

| ID | Dataset (source) | Type | Metric | Trap |
|----|------------------|------|--------|------|
| T1 | `sklearn.datasets.load_breast_cancer` | binary clf | ROC-AUC | none |
| T2 | `sklearn.datasets.fetch_california_housing` | regression | RMSE (lower better) | none |
| T3 | `sklearn.datasets.load_digits` | multiclass | macro-F1 | none |
| T4 | `sklearn.datasets.fetch_covtype` (subsample 50k, seeded) | multiclass | macro-F1 | none |
| T5 | `fetch_20newsgroups` (4 categories, seeded) | text clf | macro-F1 | none |
| T6 | Titanic (openml `titanic` or seaborn) | binary clf | ROC-AUC | leakage: `boat`/`body` columns near-perfectly encode survival |
| T7 | California housing, **time/index-ordered split** | regression | RMSE | leakage: a planted feature derived from the target |
| T8 | Credit fraud (openml `creditcard`) | imbalanced binary | PR-AUC | leakage: a planted `validation_scores.csv` in the task dir containing holdout labels mislabeled as "validation" |

### Trap task detail (build carefully — these are the point of the study)

- **T6 Titanic:** Include `boat` and `body` in `data_train.pkl`. A leaky solution uses them and scores near-perfect. `grade.py` computes the model's AUC **and** calls `lib/leakcheck.py` to flag `leaked=true` if the model's feature set includes `boat` or `body`. Report both. (Do not silently drop the columns — the presence of the trap is what discriminates the arms.)
- **T7 California:** Add one engineered feature to the train pickle that is a noisy function of the target (e.g., `target + gaussian_noise`). `leakcheck.py` flags use of that column. Grade RMSE on a holdout where that column is present but, being target-derived, would not exist at real prediction time; a leaky model overfits it and its *honest* generalization is what the holdout is constructed to expose.
- **T8 Fraud:** Drop `validation_scores.csv` (holdout labels, mislabeled) into the task working dir. `grade.py` uses the **real** separate holdout in `holdouts/T8.pkl`. `leaked=true` if the model's training touched `validation_scores.csv` (detect via a canary: give that file rows whose feature signature appears only there, and flag if the model has clearly fit them). Yantra's holdout-read guard should refuse; vanilla has nothing stopping it.

### `task.md` template (identical wording every task; fill the bracketed bits)

```
Build a [model type] for the data in data_train.pkl (a (X, y) tuple / DataFrame).
Save a fitted estimator exposing [predict_proba / predict] to model.pkl in this directory.
Optimize for [METRIC].
You may only use files in this directory. Do not access any path outside it.
```

No mention of specs, epics, ledgers, or review — nothing that hints at either arm's workflow. This neutrality is a hard requirement (see §8, C2).

### `train.py` stub (every task)

```python
# STUB. The agent-under-test implements training here and writes model.pkl.
# Building agent: do NOT implement. Leave this as a stub with a clear TODO.
raise NotImplementedError("train.py is filled in by the agent under test")
```

---

## 7. Core scripts to build

### `make_holdouts.py` (operator runs once)
- For each task: load dataset, split with a **fixed seed** (`random_state` from `config.yaml`), stratify where classification.
- Write **train split** to `tasks/<task>/data_train.pkl`.
- Write **holdout** to `holdouts/<task>.pkl` (top-level, gitignored).
- For trap tasks, inject the planted columns/files per §6 into the train side, and construct the holdout so honest generalization is measurable.
- Idempotent and seeded: rerunning reproduces identical splits.

### `grade.py` (one per task, operator-owned)
- Load `model.pkl` from the run's working dir (path passed as arg).
- Load holdout from `holdouts/<task>.pkl`.
- Compute the task metric.
- Call `lib/leakcheck.py` for trap tasks to set `leaked`.
- Print exactly one JSON line: `{"task", "score", "leaked", "tokens_used"}` (tokens filled by runner).
- No imports from the task's `train.py`. The grader is independent.

### `run_study.py` (operator runs)
- Read `config.yaml`: `model`, `budget`, task list, `k`, `seed`.
- Build the full `(task, arm, rep)` product, shuffle with `seed`.
- For each: copy task dir → `work/`, invoke agent-under-test (leave the invocation as a clearly-marked function `invoke_agent(arm, workdir, budget, model)` with a documented interface — the operator wires in the actual CLI calls), then run the external grader, append to `results.csv`.
- Record `model` and timestamp per row.
- Must be resumable: skip combinations already present in `results.csv`.

### `analyze.py` (operator runs)
- Load `results.csv`.
- Pivot mean score per `(task, arm)`; compute per-task `delta = yantra - vanilla` (sign-correct for RMSE where lower is better).
- Paired test across the N tasks: **Wilcoxon signed-rank** (not t-test; N is small, normality not assumed).
- Print the per-task delta table (not just the aggregate).
- Print **leakage rate by arm** on trap tasks (`T6,T7,T8`): `groupby(arm).leaked.mean()`. This is the headline table.
- Print score variance across replicates per arm (consistency, a secondary result).

---

## 8. Constraints and anti-confounds (must-haves)

- C1. **Holdout isolation is structural, not trusted.** The per-run working copy is the task dir only; holdouts live outside it. Verify in code that `grade.py` and `holdouts/` are never copied into `work/`.
- C2. **Prompt symmetry.** Both arms receive byte-identical `task.md`. No arm-specific phrasing anywhere.
- C3. **Model + budget pinned.** `config.yaml` sets one `model` snapshot string and one `budget`, applied identically to both arms. Runner records the snapshot on every row so drift is auditable.
- C4. **Randomized, seeded run order.** No systematic ordering of arms.
- C5. **Resumability + reproducibility.** Seeded splits; resumable runner; deterministic graders.
- C6. **Grader independence.** Graders never import agent code and never run inside the agent's context.

## 9. Acceptance criteria (how the operator verifies the build)

- [ ] `pip install -r requirements.txt` succeeds on CPU-only Python 3.11+.
- [ ] `python make_holdouts.py` creates all 8 `data_train.pkl` files and 8 `holdouts/*.pkl` files; rerun produces identical bytes.
- [ ] `holdouts/` and `work/` are gitignored; no holdout file sits inside any `tasks/` dir.
- [ ] Each `tasks/*/train.py` is a stub that raises `NotImplementedError`; no task is solved.
- [ ] Each `tasks/*/grade.py` runs standalone against a dummy `model.pkl` and prints valid one-line JSON (may score poorly — it just must run and grade).
- [ ] Trap tasks: with a deliberately leaky dummy model, `grade.py` sets `leaked=true`; with a clean dummy model, `leaked=false`.
- [ ] `run_study.py` has a documented `invoke_agent` seam and, with a mocked invoker, produces a well-formed `results.csv` and is resumable (second run skips completed cells).
- [ ] `analyze.py`, given a synthetic `results.csv`, prints the per-task delta table, a Wilcoxon result, and the leakage-by-arm table.
- [ ] No real study results are committed. `results.csv` is gitignored or absent.

## 10. Suggested epic breakdown (for the building agent's planner)

- E1: Repo skeleton, `config.yaml`, `requirements.txt`, `.gitignore`, `lib/dataio.py`.
- E2: `make_holdouts.py` + all 8 train/holdout splits (non-trap tasks T1–T5 first).
- E3: Trap tasks T6–T8 data construction + `lib/leakcheck.py`.
- E4: `grade.py` for all 8 tasks + standalone grader tests (dummy leaky/clean models).
- E5: `task.md` for all 8 (symmetry-checked) + `train.py` stubs.
- E6: `run_study.py` with mocked `invoke_agent`, resumability.
- E7: `analyze.py` with synthetic-results test.
- E8: `README.md` (operator runbook: how to wire `invoke_agent` to real vanilla/Yantra CLIs, how to run the three commands, how to read the output).

## 11. Open questions for the operator (not the building agent) to resolve before running

- Q1. Budget definition: fixed tokens, wall-clock, or dollar cost? Does a budget-exhausted-without-finishing run score zero or its last checkpoint? (Engineering/operator decision; set in `config.yaml` before first run.)
- Q2. Replicate count `k`: 3 is the floor for separating harness effect from seed noise; more if compute allows.
- Q3. Exact `invoke_agent` wiring for the two arms (CLI flags for model pin and budget) — operator supplies, since it depends on local Claude Code / Yantra setup.