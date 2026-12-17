---
id: TASK-13
title: 'Review leftovers: session store and logging'
status: Deferred
trigger: 'after:2027-03-17'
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

Deferred 2026-12-17 (Lila): only the event-loop line is left, and it needs a design unit that is not scheduled. Trigger: a dated review on 2027-03-17 (checked by fleet check; Lila 12-17: every Deferred trigger must be machine-checkable). Earlier if a PR changes session_manager.py's locking or disk writes, or a session-store stall is seen in real use; when deck-platform TASK-935 adds a file-change trigger, switch to touches: session_manager.py.

- [ ] session_manager.py: _file_lock's blocking wait (:153) and fsync (:419) run on the event loop; consider asyncio.to_thread or a shorter wait (PR #75). Confirmed 2026-12-17 against main 2b4064a: async execute() in tools/conversation.py calls the sync manager directly on the loop, so the poll (LOCK_WAIT_SECONDS = 1.0) and fsync do run there. Deferred, not declined: the suggested to_thread wrap at the call sites would race the manager's in-process state (_pending_private_persist, _last_stat, self.sessions rely on event-loop serialization; the flock only guards cross-process). The correct fix is a manager-owned single-worker executor or an async refactor — a design unit, not a drive-by. Severity today is bounded: the LLM call already sits outside the lock (session_manager.py:580), so the worst stall is about 1 s under cross-process contention.
- [x] test_session_manager.py: the pending tests flush the private _save_to_disk_locked() directly (:1205, :1272); use a public call (PR #104). → PR #107: both flush via mark_private after monkeypatch.undo(); pending-set asserts prove the save landed. Purpose canary: mutating mark_private's early-return to drop the pending clause leaves both tests green at base (the direct flush bypassed it) and fails both after the fix — the public path now bites.
- [x] test_observability.py: import MAX_LOGGED_REPR_LEN instead of the hard-coded 256 (:454) (PR #104). → PR #107: constant imported, assert follows it. Constant-follow canary: with the cap temporarily mutated to 100 the test still passes (the hard-coded form would fail); restored byte-identical afterwards.
- [x] session_manager.py: the OSError comment overclaims; narrow it to "so a failed private_only upgrade is not lost while the store is unreadable" (PR #104). → PR #107: reworded to exactly that.
- [x] observability.py (optional): the cap covers only values that need repr; a very long plain string in calls still logs in full (PR #104). → Declined in PR #107: no unbounded producer exists. calls[] entries come only from LLMCallRecord.to_dict() (observability.py:48-62), built solely in manager.py, where result is only "ok"/"error", route/error_type are short fixed-form strings, and model already passes _sanitize_model (256 cap). The only path that can carry an oversized value — the repr fallback — is already capped at MAX_LOGGED_REPR_LEN. If a caller with free-form strings is ever added, cap there as a one-line follow-up.
<!-- SECTION:DESCRIPTION:END -->
