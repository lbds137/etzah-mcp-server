# Carried lows (ride the next PR in the same area)

- From PR #126 review (area: registry tests): the name-failure test
  asserts `list_tools() == []` but not `_tool_classes`. Both dicts are
  written together today; asserting
  `registry.get_tool_class("BadNameTool") is None` would also catch a
  future reorder that writes `_tool_classes` before `name` is read. Next
  same-area PR: add the assertion.

- From PR #126 review (area: registry tests, optional): only the
  name-read half of the error contract is tested — a tool whose
  `__init__` raises is untested (same `except` path; reviewer says it
  adds little). Next same-area PR: fold or rule out.
