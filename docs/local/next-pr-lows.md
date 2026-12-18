# Carried lows (ride the next PR in the same area)

- From PR #130 review (area: docs): README disclosure — "The one exception:
  changes to the review workflow itself, which the maintainer reviews and
  merges by hand." is a sentence fragment. Suggested: "The one exception is
  changes to the review workflow itself, which the maintainer reviews and
  merges by hand."

- From PR #130 review (area: docs, optional): the disclosure's first sentence
  still asserts strict "Every change lands by pull request after an automated
  AI review", qualified only by the next sentence's carve-out; "With one
  exception, every change…" would make it true on its own.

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
