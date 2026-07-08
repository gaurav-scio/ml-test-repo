# Memory stat-drift — from sprint S-2

Long-term memory holds POINTERS, not counts/versions/inventories (§4). These lines carry a number that will go stale; prune or replace with a pointer to the canonical source:

- project.md:34 [count] close (gate.py returned `{"ok": true}`, all 4 lenses ran and returned empty
- trace.md:18 [count] - T-001.1 (acceptance-compilation): 4 failing tests written for E-001's AC1-4
- trace.md:39 [count] - After all E-001 tasks are `done`: run `mechanical-green`, dispatch the 4 PR
