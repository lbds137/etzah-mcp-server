# Carried lows (ride the next PR in the same area)

- From PR #114 review (area: registry): `ToolRegistry` has no public
  registration method — tests use the private `_register_tool_class`
  (registry.py:69). Consider a small public `register_tool_class` wrapper
  so ~12 test call sites survive a rename of the private method.

- From PR #122 review (area: logging tests): `test_executing_tool_log_bounds_echo_length`
  asserts `"y" * 130 not in ...`, which still passes if the bound were 129 — it misses
  an off-by-one. `"y" * 129` pins exactly 128. Next same-area PR: tighten the assertion.

- From PR #122 review (area: logging, optional per reviewer): a client-sent string
  `"<int>"` renders identically to a real int, in the log and in error data. A
  collision-proof tag form was named but judged not needed for #122. Next same-area PR:
  fold or rule out with a recorded reason.
