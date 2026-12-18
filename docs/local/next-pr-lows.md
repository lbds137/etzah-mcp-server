# Carried lows (ride the next PR in the same area)

- From PR #114 review (area: registry): `ToolRegistry` has no public
  registration method — tests use the private `_register_tool_class`
  (registry.py:69). Consider a small public `register_tool_class` wrapper
  so ~12 test call sites survive a rename of the private method.
