# Carried lows (ride the next PR in the same area)

- Found 12-17 (area: docs): CLAUDE.md drift, two spots. "Version History"
  tops out at v4.0.0 while `setup.py` carries `version="5.0.0"` (bumped in
  TASK-8, 5a21b51, 2026-12-03, without a section update); and the
  delegation section's "system Python 3.13" (the Deck runs 3.14.6 now,
  probed 12-17). Next docs-area PR: re-sync both, or drop the history
  section for git and INSTALLED as the record and fix the Python note.
