---
id: TASK-4
title: 'providers: lazy-import openai (0.46 s of the 0.59 s import)'
status: Deferred
assignee: []
created_date: '2026-11-19T21:27:00Z'
updated_date: '2026-12-06T14:26:00Z'
labels:
  - providers
  - perf
  - deferred
dependencies: []
priority: low
ordinal: 4000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred; trigger: startup time still matters (the decrypt-on-first-call change it waited on shipped in PR #43). providers/openrouter.py:9 and providers/zai.py:15 pull 0.46 s of the 0.59 s import, about 4.6 s/day across background sessions (measured 2026-11-10). Cost: 26 test patches target the module-level OpenAI client, so the rewrite costs more than it saves on its own. Judged 2026-12-06 (Etzah session): stays Deferred; trigger unmet. A call-time import relocates the 0.46 s rather than removing it - startup pays it partly hidden under the parallel session start, while the first OpenRouter call would pay it fully exposed - and it breaks the 27 test patch sites that patch the module-level OpenAI attribute (recounted 2026-12-06 by grep over tests/; the note above said 26). No measurement shows startup time matters; the first tool call pays about 3 s of TPM decrypt regardless. Revisit only with a measurement showing startup latency hurts.
<!-- SECTION:DESCRIPTION:END -->
