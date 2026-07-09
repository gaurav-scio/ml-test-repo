# Project memory

Conventions, decisions, and gotchas. Amended only at boundaries.

_Sprint S-0 closed; conventions/gotchas reviewed at the boundary._

## Gotchas learned mid-S-2 (2026-07-08, handoff to a fresh session)

- **`.yantraignore` adopted**: `yantra/** ignored` (trailer-exempt). A commit
  touching ONLY `yantra/**` paths needs no `Yantra-Task`/`Yantra-Test` trailers.
  BUT the exemption check reads the git index at the moment the commit command
  runs — `git add yantra/` and `git commit -m "..."` must be **two separate
  tool calls**, never chained with `&&`, or the exemption check sees an empty
  staged set and demands trailers anyway.
- **The auto-planner (`runner.py plan`) mis-guesses task ownership.** It
  defaults new implementation tasks to `src/<criterion-slug>.py` regardless of
  the real path named in the acceptance-criterion text. Seen twice on E-001:
  guessed `src/env.py` for AC1 (actually `requirements.txt` at repo root) and
  `src/dataio.py` for AC2/AC4 (actually `lib/dataio.py` per spec §4 layout).
  **Always inspect `task.py next`'s `ownership` before dispatching a coder**,
  and correct it with `scheduler.py expand --repo . --task <T-id> --path
  <real-path>` (a soft/predicted ownership can be freely expanded pre-dispatch).
  Tell the coder explicitly to ignore the wrong guessed path.
- **`yantra behavior`'s red-first / four-lens checks are unreliable — a known
  tooling gap, not a process failure.** `red-first` reads ONLY
  `session-log.jsonl` for a `type:gate` event carrying `data.satisfied` +
  `data.test_states`, but `gate.py`'s actual session-log write
  (`runlog.emit_gate`) uses a different shape (`gate_id`/`boundary`/`verdict`,
  no `test_states`/`satisfied`) — that richer shape only ever lands in
  `sprint-log.jsonl` (frozen to `archive/` at close), which `behavior.py` never
  reads. Likewise `four-lens` shows "untraced" whenever all four lenses come
  back with zero findings, because a clean `audit.py run` appends nothing to
  `findings.json` — no findings, no trace. Confirmed on E-000's genuinely clean
  close (gate.py returned `{"ok": true}`, all 4 lenses ran and returned empty
  lists) yet `yantra behavior --which last-closed` reported both as
  missing/untraced. **Trust `gate.py`'s own `{"ok": true}` return and the actual
  lens dispatch transcripts, not `yantra behavior`, when verifying TDD/review
  discipline actually happened.** This is a plugin bug worth reporting upstream
  (in `/Users/gaurav/yantra-current/yantra-plugin`), not something to fix in
  this repo.
- **`audit.py run --diff` takes actual changed FILE PATHS, not a commit SHA.**
  Passing a SHA produces a bogus scope-fence finding on a path that doesn't
  exist — reject it via `pipeline.py triage --decision reject` if it happens,
  then re-run with `--diff <real/path> --diff <real/path2> ...`.
- **The Claude Code "auto mode" classifier can lock down an entire session.**
  Once it flags one action (e.g. a specific `git commit`) as a bypass/retry
  pattern, it can start blocking unrelated, previously-fine commands too, with
  mismatched rationales, for the rest of the session. Self-editing
  `.claude/settings*.json` or `autoMode.allow`/`permissions.allow` from inside
  the agent to grant standing permission is **always** rejected as
  self-modification — the user's in-chat "yes, proceed" does **not** clear it;
  only the user directly running the command (`!`-prefix) or editing settings
  themselves works. The one fix that worked: the **user turning auto mode off**
  for the session restored normal per-action permission prompts, which the
  model can then act on. If this recurs, don't keep re-arguing with the
  classifier in chat — tell the user once and wait.
- Model **cannot** commit anything to `yantra/` or edit `.claude/settings*.json`
  itself when blocked by pathguard/auto-mode, regardless of how explicitly the
  human authorizes it in chat. Only a human-issued command bypasses this.
- **The Stop hook's "ungated work" check also ignores `.yantraignore`.**
  `gate.py --event stop`'s `_has_ungated_work_since_last_close` flags ANY
  trailerless commit touching a file since the last real task close as
  "ungated work" — it doesn't consult `.yantraignore`, so a legitimate,
  trailer-exempt `yantra/**`-only chore commit (made between tasks, e.g. a
  session-handoff memory update) still trips it when there's no `active` task
  in `sprint.json`. This forces the Stop-loop guard to block/continue even
  though nothing is actually wrong. It self-resolves: the guard allows at most
  2 forced continuations before letting the stop through (marking the "task"
  unverified, which is a false flag in this case, not a real problem). Don't
  fabricate an active task or a bogus trailer to work around it — just let the
  natural continuation limit run out, or start real work on the next task if
  there's something to do anyway.
