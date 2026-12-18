# Carried lows (ride the next PR in the same area)

- From PR #114 review (area: registry): `ToolRegistry` has no public
  registration method — tests use the private `_register_tool_class`
  (registry.py:69). Consider a small public `register_tool_class` wrapper
  so ~12 test call sites survive a rename of the private method.

- From PR #118 review (area: logging): `_bounded_echo`'s docstring says
  "one-line-safe" but the helper returns the raw string prefix, newlines
  included — the one-line safety comes from the `!r` at the log call site.
  A future log caller trusting the docstring (writing `{_bounded_echo(x)}`
  without `!r`) reintroduces the newline-injection class PR #118 fixed.
  Next PR touching main.py logging: reword the docstring ("bounded, not
  escaped — log callers must format with `!r`") or add an escaping
  `_bounded_log_echo` variant.

- From PR #118 review (area: logging): a non-string requested version logs
  as `'int'`, indistinguishable from a client sending the string `"int"`.
  Diagnostics-only, ambiguous before #118 too. Next same-area PR: render
  non-strings as `<int>` in `_bounded_echo` or at the log site.

- From PR #120 review (area: backlog config): `backlog/config.yml`'s
  `labels:` list is missing five labels already in use — `security`,
  `mcp`, `standards`, `review-lows`, `models` (grep-checked against the
  task files 2026-12-17). The list isn't enforced, but the board/TUI
  label filters offer only configured labels, so TASK-15's security
  filter (one of its promote-when triggers) works only via grep today.
  Next PR touching the backlog store: add the five to `labels:`.
