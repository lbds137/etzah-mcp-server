# Carried lows (ride the next PR in the same area)

- From PR #113 review (area: backlog store): the TASK-14 audit header says
  2026-12-17 (local date) while the frontmatter `updated_date` reads
  2026-12-18T00:46:00Z (UTC) — a reader may see a mismatch. Next store PR
  in this area: note the timezone or normalize both to UTC.

- From PR #114 review (area: registry): `ToolRegistry` has no public
  registration method — tests use the private `_register_tool_class`
  (registry.py:69). Consider a small public `register_tool_class` wrapper
  so ~12 test call sites survive a rename of the private method.
