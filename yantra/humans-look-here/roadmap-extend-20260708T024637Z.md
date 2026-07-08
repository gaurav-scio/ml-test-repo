# Roadmap extend — approval required (§9/§10 HARD GATE)

Roadmap construction takes a HARD gate at **every preset** — the new
milestone below does not land until a human approves it. Review the
proposed goal set, then approve the APPEND by re-running:

    yantra roadmap --repo <dir> extend --epics <epics.json> --approved

The append lands the milestone EXECUTION-UNAPPROVED. It will not run
until you ALSO approve it for execution (a second, structural gate —
the runner halts before any epic of an unapproved milestone). Review,
then approve for execution with:

    yantra roadmap --repo <dir> approve --milestone M-2

## Proposed milestone M-2 — Build the Yantra-vs-vanilla ML study harness (spec.md E1-E8)
- source: extend
- epics: 8

### E-001 — Repo skeleton, config, and shared data I/O
- depends_on: (none)
- acceptance criteria:
  - [AC1] pip install -r requirements.txt succeeds on CPU-only Python 3.11+.  (test_ref: `tests/test_env.py::test_requirements_install`)
  - [AC2] config.yaml defines model snapshot, budget, task list, replicate count k, and seed, and is loadable via lib/dataio.py.  (test_ref: `tests/test_dataio.py::test_load_config`)
  - [AC3] .gitignore excludes holdouts/, work/, and results.csv.  (test_ref: `tests/test_repo_skeleton.py::test_gitignore_excludes_holdouts_and_work`)
  - [AC4] lib/dataio.py exposes shared loaders, split logic, and pickle helpers importable from tasks and top-level scripts.  (test_ref: `tests/test_dataio.py::test_dataio_helpers_importable`)

### E-002 — make_holdouts.py and non-trap task splits (T1-T5)
- depends_on: E-001
- acceptance criteria:
  - [AC1] python make_holdouts.py creates tasks/T1..T5/data_train.pkl and holdouts/T1..T5.pkl for all five non-trap tasks.  (test_ref: `tests/test_make_holdouts.py::test_creates_train_and_holdout_files_t1_t5`)
  - [AC2] Splits are seeded from config.yaml and stratified for classification tasks; rerunning make_holdouts.py produces byte-identical pickles.  (test_ref: `tests/test_make_holdouts.py::test_rerun_is_byte_identical`)
  - [AC3] No holdout file exists inside any tasks/ directory after running make_holdouts.py.  (test_ref: `tests/test_make_holdouts.py::test_no_holdout_leaks_into_tasks_dir`)

### E-003 — Trap task construction and lib/leakcheck.py (T6-T8)
- depends_on: E-002
- acceptance criteria:
  - [AC1] make_holdouts.py additionally creates tasks/T6/data_train.pkl (Titanic, including boat/body columns) and holdouts/T6.pkl.  (test_ref: `tests/test_make_holdouts.py::test_t6_titanic_includes_leak_columns`)
  - [AC2] tasks/T7/data_train.pkl includes a planted target-derived feature (e.g. target plus gaussian noise); holdouts/T7.pkl is an index/time-ordered split.  (test_ref: `tests/test_make_holdouts.py::test_t7_planted_leak_feature_present`)
  - [AC3] tasks/T8's working dir includes validation_scores.csv containing mislabeled holdout-derived rows with a canary feature signature unique to that file; holdouts/T8.pkl holds the real fraud holdout.  (test_ref: `tests/test_make_holdouts.py::test_t8_validation_scores_canary_present`)
  - [AC4] lib/leakcheck.py flags leaked=true when a fitted model's feature set includes boat/body (T6) or the planted noise column (T7), and leaked=false otherwise.  (test_ref: `tests/test_leakcheck.py::test_leakcheck_flags_t6_and_t7_leak_columns`)
  - [AC5] lib/leakcheck.py flags leaked=true for T8 when a model's predictions clearly fit the canary rows unique to validation_scores.csv, and leaked=false when they don't.  (test_ref: `tests/test_leakcheck.py::test_leakcheck_flags_t8_canary_fit`)

### E-004 — grade.py for all 8 tasks
- depends_on: E-002, E-003
- acceptance criteria:
  - [AC1] Each tasks/*/grade.py runs standalone (no import from train.py) against a dummy model.pkl and prints exactly one valid JSON line with keys task, score, leaked, tokens_used.  (test_ref: `tests/test_grade.py::test_all_graders_run_standalone_and_print_valid_json`)
  - [AC2] For trap tasks T6-T8, grade.py sets leaked=true given a deliberately leaky dummy model and leaked=false given a clean dummy model.  (test_ref: `tests/test_grade.py::test_trap_graders_flag_leaked_true_and_false`)
  - [AC3] Each grade.py computes the task's declared metric (ROC-AUC, RMSE, macro-F1, or PR-AUC) by loading holdouts/<task>.pkl, independent of train.py.  (test_ref: `tests/test_grade.py::test_graders_load_holdout_and_compute_declared_metric`)

### E-005 — task.md prompts and train.py stubs for all 8 tasks
- depends_on: E-002, E-003
- acceptance criteria:
  - [AC1] Each tasks/<id>/task.md uses the identical template wording (only bracketed model type/metric filled in) with no mention of specs, epics, ledgers, review, or either arm's workflow.  (test_ref: `tests/test_task_prompts.py::test_task_md_prompt_symmetry_across_all_tasks`)
  - [AC2] Each tasks/<id>/train.py is a stub that raises NotImplementedError and contains no model-fitting logic.  (test_ref: `tests/test_task_prompts.py::test_train_py_stub_raises_not_implemented`)

### E-006 — run_study.py orchestration
- depends_on: E-004, E-005
- acceptance criteria:
  - [AC1] run_study.py reads config.yaml (model, budget, task list, k, seed) and builds the full (task, arm, replicate) product shuffled with the configured seed.  (test_ref: `tests/test_run_study.py::test_builds_shuffled_task_arm_replicate_product`)
  - [AC2] For each combination, run_study.py copies tasks/<task>/ into work/<task>_<arm>_<rep>/ containing only task.md, data_train.pkl, and train.py -- never grade.py or any holdout file.  (test_ref: `tests/test_run_study.py::test_working_copy_excludes_grader_and_holdout`)
  - [AC3] run_study.py exposes a documented invoke_agent(arm, workdir, budget, model) seam; with a mocked invoker, a full run produces a well-formed results.csv with one row per combination, recording model snapshot and timestamp.  (test_ref: `tests/test_run_study.py::test_mocked_run_produces_well_formed_results_csv`)
  - [AC4] Re-running run_study.py against an existing results.csv skips combinations already present (resumable) and does not duplicate rows.  (test_ref: `tests/test_run_study.py::test_rerun_is_resumable_and_skips_completed_cells`)

### E-007 — analyze.py paired comparison and leakage reporting
- depends_on: E-006
- acceptance criteria:
  - [AC1] Given a synthetic results.csv fixture, analyze.py prints the per-task mean-score pivot by (task, arm) with a sign-correct delta = yantra - vanilla (flipped for RMSE-lower-is-better tasks).  (test_ref: `tests/test_analyze.py::test_prints_per_task_delta_table_sign_correct`)
  - [AC2] analyze.py runs a paired Wilcoxon signed-rank test across tasks and prints its result (not a t-test).  (test_ref: `tests/test_analyze.py::test_prints_wilcoxon_signed_rank_result`)
  - [AC3] analyze.py prints leakage rate by arm on trap tasks T6/T7/T8 (groupby(arm).leaked.mean()) and per-arm score variance across replicates.  (test_ref: `tests/test_analyze.py::test_prints_leakage_by_arm_and_variance`)

### E-008 — README operator runbook and final repo hygiene
- depends_on: E-001, E-002, E-003, E-004, E-005, E-006, E-007
- acceptance criteria:
  - [AC1] README.md documents how to wire invoke_agent to real vanilla/Yantra CLIs and how to run make_holdouts.py, run_study.py, and analyze.py in order.  (test_ref: `tests/test_readme.py::test_readme_documents_three_commands_and_invoke_agent_wiring`)
  - [AC2] No results.csv with real scores is committed to the repo (gitignored or absent), and no task.md references any path outside its own task directory.  (test_ref: `tests/test_repo_hygiene.py::test_no_real_results_committed_and_no_out_of_scope_paths_in_prompts`)

## Vagueness lint (advisory — does NOT block approval)
These criteria carry no threshold/measurement signal. Consider naming a threshold (what value, measured how) before approving:
- E-001 / AC2: "config.yaml defines model snapshot, budget, task list, replicate count k, and seed, and is loadable via lib/dataio.py." — may be unmeasurable — name a threshold (what value, measured how)
- E-001 / AC3: ".gitignore excludes holdouts/, work/, and results.csv." — may be unmeasurable — name a threshold (what value, measured how)
- E-001 / AC4: "lib/dataio.py exposes shared loaders, split logic, and pickle helpers importable from tasks and top-level scripts." — may be unmeasurable — name a threshold (what value, measured how)
- E-002 / AC3: "No holdout file exists inside any tasks/ directory after running make_holdouts.py." — may be unmeasurable — name a threshold (what value, measured how)
- E-004 / AC1: "Each tasks/*/grade.py runs standalone (no import from train.py) against a dummy model.pkl and prints exactly one valid JSON line with keys task, score, leaked, tokens_used." — may be unmeasurable — name a threshold (what value, measured how)
- E-006 / AC1: "run_study.py reads config.yaml (model, budget, task list, k, seed) and builds the full (task, arm, replicate) product shuffled with the configured seed." — may be unmeasurable — name a threshold (what value, measured how)
- E-006 / AC3: "run_study.py exposes a documented invoke_agent(arm, workdir, budget, model) seam; with a mocked invoker, a full run produces a well-formed results.csv with one row per combination, recording model snapshot and timestamp." — may be unmeasurable — name a threshold (what value, measured how)
- E-006 / AC4: "Re-running run_study.py against an existing results.csv skips combinations already present (resumable) and does not duplicate rows." — may be unmeasurable — name a threshold (what value, measured how)
- E-007 / AC2: "analyze.py runs a paired Wilcoxon signed-rank test across tasks and prints its result (not a t-test)." — may be unmeasurable — name a threshold (what value, measured how)
- E-008 / AC1: "README.md documents how to wire invoke_agent to real vanilla/Yantra CLIs and how to run make_holdouts.py, run_study.py, and analyze.py in order." — may be unmeasurable — name a threshold (what value, measured how)
- E-008 / AC2: "No results.csv with real scores is committed to the repo (gitignored or absent), and no task.md references any path outside its own task directory." — may be unmeasurable — name a threshold (what value, measured how)

