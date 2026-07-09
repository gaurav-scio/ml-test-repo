# Proposed .yantraignore: please confirm

This is a PROPOSAL, not the applied file. `.yantraignore` sets how involved Yantra is per file on a four-level scale (source, untested, reference, ignored). It is human-owned: the model cannot write it, so init drafts this for you to ratify or edit, then a human saves it as `.yantraignore` at the repo root.

Levels: **source** (default) is fully disciplined (tested + reviewed); **untested** is managed and reviewed but needs no test (docs, config); **reference** is read-only context (not managed, not reviewed); **ignored** is neither read nor managed (generated or vendored trees).

## Detected

- generated/vendored trees (proposed `ignored`): none detected
- docs (proposed `untested`): README.md

## Proposed .yantraignore contents

Copy the block below into `.yantraignore` at the repo root once you agree:

```
*.md untested
```

Everything not listed stays `source` (full discipline). Downgrading real source to `reference`/`ignored` strips test and review from it, so keep this narrow.
