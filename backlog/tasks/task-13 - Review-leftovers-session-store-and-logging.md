---
id: TASK-13
title: 'Review leftovers: session store and logging'
status: To Do
assignee: []
created_date: '2026-12-17T20:11:00Z'
labels:
  - review-lows
dependencies: []
priority: low
ordinal: 13000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Small leftovers from reviews of merged PRs, gathered here so they are visible. The lines were copied from the carried-lows list on 2026-12-17 and not re-checked against the code.

How to use it: a PR that touches one of these areas can take any of its lines. Tick a line when it ships (add the PR number) or when it is declined (add the reason). Check the line against the code first; a line marked "not confirmed" needs that most. The task is done when every line is ticked.

- [ ] session_manager.py: _file_lock's blocking wait (:153) and fsync (:419) run on the event loop; consider asyncio.to_thread or a shorter wait (PR #75).
- [ ] test_session_manager.py: the pending tests flush the private _save_to_disk_locked() directly (:1205, :1272); use a public call (PR #104).
- [ ] test_observability.py: import MAX_LOGGED_REPR_LEN instead of the hard-coded 256 (:454) (PR #104).
- [ ] session_manager.py: the OSError comment overclaims; narrow it to "so a failed private_only upgrade is not lost while the store is unreadable" (PR #104).
- [ ] observability.py (optional): the cap covers only values that need repr; a very long plain string in calls still logs in full (PR #104).
<!-- SECTION:DESCRIPTION:END -->
