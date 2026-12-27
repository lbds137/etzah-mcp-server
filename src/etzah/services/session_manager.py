"""Session manager for multi-turn AI conversations."""

import fcntl
import json
import logging
import os
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..providers.cli_sub import exclusion_message, is_excluded_model, is_model_private_allowed

logger = logging.getLogger(__name__)

STORAGE_VERSION = 1
# Short wait: the lock only wraps local JSON I/O (never LLM calls), bounding event-loop blocking.
# On timeout, _file_lock logs a warning and proceeds unlocked (best-effort) rather than failing the
# request, trading strict cross-process serialization for liveness if a lock holder stalls.
LOCK_WAIT_SECONDS = 1.0
_VALID_ROLES = frozenset({"user", "assistant"})
# Appended to the route label of a reply that did not reach the store
NOT_SAVED_STORE_NOTE = "reply not saved: the conversation store could not be written"
NOT_SAVED_REMOVED_NOTE = "reply not saved: the conversation was ended or evicted meanwhile"
END_NOT_SAVED_NOTE = "the conversation store could not be written, so it may reappear"


def _parse_datetime(value: Any) -> datetime | None:
    """Parse an ISO datetime string, normalizing timezone-aware values to naive local time."""
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ConversationSession:
    """A conversation session with a model."""

    session_id: str
    model: str
    system_prompt: str
    turns: list[ConversationTurn] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_activity: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    private_only: bool = False
    # The folder the conversation was started in. None: started before folders
    # were recorded (or by a manager without one), reachable from every folder.
    project_dir: str | None = None

    def add_turn(self, role: str, content: str) -> None:
        """Add a turn to the conversation."""
        self.turns.append(ConversationTurn(role=role, content=content))
        self.last_activity = datetime.now()

    def get_message_history(self) -> list[dict[str, str]]:
        """Get conversation history in OpenAI message format."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for turn in self.turns:
            messages.append({"role": turn.role, "content": turn.content})
        return messages

    def get_summary(self) -> str:
        """Get a brief summary of the session."""
        turn_count = len(self.turns)
        duration = (self.last_activity - self.created_at).total_seconds()
        first_message = self.turns[0].content[:100] if self.turns else "No messages"
        return (
            f"Session with {self.model}: {turn_count} turns over "
            f"{duration:.0f}s. Started with: '{first_message}...'"
        )


class SessionManager:
    """Manages multiple conversation sessions."""

    def __init__(
        self,
        max_sessions: int = 20,
        max_turns_per_session: int = 50,
        storage_path: str | Path | None = None,
        project_dir: str | None = None,
        all_projects: bool = False,
    ):
        self.sessions: dict[str, ConversationSession] = {}
        self.max_sessions = max_sessions
        self.max_turns_per_session = max_turns_per_session
        # The store is shared by every server process of the user. project_dir
        # limits this manager to the conversations of one folder; None, or
        # all_projects, reaches them all. max_sessions stays a cap on the store.
        self.project_dir = project_dir
        self.all_projects = all_projects
        self.storage_path: Path | None = (
            Path(storage_path).expanduser() if storage_path is not None else None
        )
        self._last_stat: tuple[int, int, int] | None = None
        self._last_read_error_stat: tuple[int, int, int] | None = None
        self._unreadable_on_disk: bool = False
        self._pending_private_persist: set[str] = set()
        if self.storage_path is not None:
            self._sync_from_disk()

    def _is_visible(self, session: ConversationSession) -> bool:
        """Whether this manager may list, read, continue or end the session."""
        return (
            self.project_dir is None
            or self.all_projects
            or session.project_dir is None
            or session.project_dir == self.project_dir
        )

    def _find(self, session_id: str) -> ConversationSession | None:
        """The session, unless it is absent or belongs to another folder."""
        session = self.sessions.get(session_id)
        return session if session is not None and self._is_visible(session) else None

    def _stat_storage(self) -> tuple[int, int, int] | None:
        """Return (st_mtime_ns, st_size, st_ino) for the storage file, or None if absent."""
        if self.storage_path is None:
            return None
        try:
            st = self.storage_path.stat()
        except FileNotFoundError:
            return None
        except OSError as e:
            logger.warning(f"Could not stat session store {self.storage_path}: {e}")
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    @contextmanager
    def _file_lock(self, *, exclusive: bool) -> Iterator[None]:
        """Acquire a cross-process flock on `<storage_path>.lock` (best-effort on OSError)."""
        if self.storage_path is None:
            yield
            return
        lock_path = Path(f"{self.storage_path}.lock")
        fd: int | None = None
        try:
            self.storage_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            lock_mode = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
            deadline = time.monotonic() + LOCK_WAIT_SECONDS
            while True:
                try:
                    fcntl.flock(fd, lock_mode)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        logger.warning(
                            f"Timed out waiting {LOCK_WAIT_SECONDS}s for session store lock "
                            f"{lock_path}; proceeding best-effort"
                        )
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        fd = None
                        break
                    time.sleep(0.02)
        except OSError as e:
            logger.warning(f"Could not acquire session store lock {lock_path}: {e}")
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
        except BaseException:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        try:
            yield
        finally:
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass

    @staticmethod
    def _serialize_session(session: ConversationSession) -> dict[str, Any]:
        """Serialize a ConversationSession to a JSON-compatible dict."""
        return {
            "session_id": session.session_id,
            "model": session.model,
            "system_prompt": session.system_prompt,
            "turns": [
                {
                    "role": turn.role,
                    "content": turn.content,
                    "timestamp": turn.timestamp.isoformat(),
                }
                for turn in session.turns
            ],
            "created_at": session.created_at.isoformat(),
            "last_activity": session.last_activity.isoformat(),
            "metadata": session.metadata,
            "private_only": session.private_only,
            "project_dir": session.project_dir,
        }

    def _deserialize_session(self, key: Any, entry: Any) -> ConversationSession | None:
        """Validate and deserialize a single session entry, returning None on invalid data."""
        if not isinstance(key, str) or not isinstance(entry, dict):
            logger.warning(
                f"Skipping malformed session entry {key!r} in {self.storage_path}: expected object"
            )
            return None

        session_id = entry.get("session_id")
        model = entry.get("model")
        system_prompt = entry.get("system_prompt")
        private_only = entry.get("private_only")
        metadata = entry.get("metadata")
        raw_turns = entry.get("turns")
        project_dir = entry.get("project_dir")
        created_at = _parse_datetime(entry.get("created_at"))
        last_activity = _parse_datetime(entry.get("last_activity"))

        if (
            not isinstance(session_id, str)
            or session_id != key
            or not isinstance(model, str)
            or not isinstance(system_prompt, str)
            or not isinstance(private_only, bool)
            or not isinstance(metadata, dict)
            or not isinstance(raw_turns, list)
            or created_at is None
            or last_activity is None
        ):
            logger.warning(
                f"Skipping malformed session entry {key!r} in {self.storage_path}: "
                "invalid session fields"
            )
            return None

        turns: list[ConversationTurn] = []
        for raw_turn in raw_turns:
            if not isinstance(raw_turn, dict):
                logger.warning(
                    f"Skipping malformed session entry {key!r} in {self.storage_path}: "
                    "invalid turn object"
                )
                return None
            role = raw_turn.get("role")
            content = raw_turn.get("content")
            timestamp = _parse_datetime(raw_turn.get("timestamp"))
            if (
                not isinstance(role, str)
                or role not in _VALID_ROLES
                or not isinstance(content, str)
                or timestamp is None
            ):
                logger.warning(
                    f"Skipping malformed session entry {key!r} in {self.storage_path}: "
                    "invalid turn fields"
                )
                return None
            turns.append(ConversationTurn(role=role, content=content, timestamp=timestamp))

        return ConversationSession(
            session_id=session_id,
            model=model,
            system_prompt=system_prompt,
            turns=turns,
            created_at=created_at,
            last_activity=last_activity,
            metadata=metadata,
            private_only=private_only,
            project_dir=project_dir if isinstance(project_dir, str) and project_dir else None,
        )

    def _load_from_disk_locked(self, current_stat: tuple[int, int, int] | None) -> None:
        """Load sessions from disk while holding the file lock."""
        if self.storage_path is None:
            return
        if current_stat is None:
            self.sessions = {}
            self._last_stat = None
            self._last_read_error_stat = None
            self._unreadable_on_disk = False
            self._pending_private_persist.clear()
            return

        try:
            raw_text = self.storage_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self.sessions = {}
            self._last_stat = None
            self._last_read_error_stat = None
            self._unreadable_on_disk = False
            self._pending_private_persist.clear()
            return
        except UnicodeDecodeError as e:
            logger.warning(f"Corrupt encoding in session store {self.storage_path}: {e}")
            self.sessions = {}
            self._last_stat = current_stat
            self._last_read_error_stat = None
            self._unreadable_on_disk = True
            self._pending_private_persist.clear()
            return
        # A lasting OSError is not fatal: reads keep retrying and warn once per
        # distinct stat (DEBUG on repeats). Sessions whose private_only upgrade
        # failed to save sit in _pending_private_persist and retry the save on
        # each send_message/mark_private, so a failed private_only upgrade is
        # not lost while the store is unreadable.
        except OSError as e:
            if current_stat != self._last_read_error_stat:
                logger.warning(f"Could not read session store {self.storage_path}: {e}")
                self._last_read_error_stat = current_stat
            else:
                logger.debug(f"Could not read session store {self.storage_path}: {e}")
            self._unreadable_on_disk = True
            return

        self._last_read_error_stat = None

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as e:
            logger.warning(f"Corrupt JSON in session store {self.storage_path}: {e}")
            self.sessions = {}
            self._last_stat = current_stat
            self._unreadable_on_disk = True
            self._pending_private_persist.clear()
            return

        if not isinstance(data, dict):
            logger.warning(f"Invalid session store root in {self.storage_path}: expected object")
            self.sessions = {}
            self._last_stat = current_stat
            self._unreadable_on_disk = True
            self._pending_private_persist.clear()
            return

        version = data.get("version")
        if isinstance(version, bool) or version != STORAGE_VERSION:
            logger.warning(f"Unsupported session store version {version!r} in {self.storage_path}")
            self.sessions = {}
            self._last_stat = current_stat
            self._unreadable_on_disk = True
            self._pending_private_persist.clear()
            return

        raw_sessions = data.get("sessions")
        if not isinstance(raw_sessions, dict):
            logger.warning(f"Invalid 'sessions' field in {self.storage_path}: expected object")
            self.sessions = {}
            self._last_stat = current_stat
            self._unreadable_on_disk = True
            self._pending_private_persist.clear()
            return

        loaded: dict[str, ConversationSession] = {}
        for key, entry in raw_sessions.items():
            session = self._deserialize_session(key, entry)
            if session is not None:
                loaded[session.session_id] = session

        if len(loaded) > self.max_sessions:
            keep = sorted(
                loaded.items(),
                key=lambda item: item[1].last_activity,
                reverse=True,
            )[: max(0, self.max_sessions)]
            loaded = dict(keep)

        pending_private_ids: set[str] = set()
        for sid, sess in loaded.items():
            prev = self.sessions.get(sid)
            if prev is not None and prev.private_only:
                if not sess.private_only:
                    pending_private_ids.add(sid)
                sess.private_only = True

        self.sessions = loaded
        self._last_stat = current_stat
        self._unreadable_on_disk = False
        self._pending_private_persist = pending_private_ids

    def _reload_if_changed_locked(self) -> None:
        """Reload from disk if the file stat changed since last sync (caller holds lock)."""
        if self.storage_path is None:
            return
        current_stat = self._stat_storage()
        if current_stat == self._last_stat:
            return
        self._load_from_disk_locked(current_stat)

    def _sync_from_disk(self) -> None:
        """Reload sessions from disk if the storage file changed since last sync."""
        if self.storage_path is None:
            return
        current_stat = self._stat_storage()
        if current_stat == self._last_stat:
            return
        with self._file_lock(exclusive=False):
            self._reload_if_changed_locked()

    def _save_to_disk_locked(self) -> bool:
        """Atomically persist all sessions to disk with 0o600 permissions (caller holds lock)."""
        if self.storage_path is None:
            return True
        payload = {
            "version": STORAGE_VERSION,
            "sessions": {sid: self._serialize_session(sess) for sid, sess in self.sessions.items()},
        }
        tmp_path: str | None = None
        try:
            serialized = json.dumps(payload, indent=2, default=str) + "\n"
            self.storage_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=str(self.storage_path.parent),
                prefix=".sessions.",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(serialized)
                f.flush()
                os.fsync(f.fileno())
            if self._unreadable_on_disk and self.storage_path.is_file():
                backup_path = self.storage_path.with_name(
                    f"{self.storage_path.name}.corrupt-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
                )
                try:
                    self.storage_path.rename(backup_path)
                    logger.warning(
                        f"Backed up unreadable session store {self.storage_path} to {backup_path}"
                    )
                except OSError as e:
                    logger.warning(
                        f"Could not back up unreadable session store {self.storage_path} "
                        f"to {backup_path}: {e}"
                    )
            os.replace(tmp_path, self.storage_path)
            tmp_path = None
            self._pending_private_persist.clear()
            self._last_read_error_stat = None
            self._unreadable_on_disk = False
            self._last_stat = self._stat_storage()
            return True
        except (OSError, TypeError, ValueError) as e:
            logger.warning(f"Could not save sessions to {self.storage_path}: {e}")
            if not self.storage_path.exists():
                self._last_stat = None
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False
        except BaseException:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

    def create_session(
        self,
        model: str,
        system_prompt: str = "",
        metadata: dict[str, Any] | None = None,
        *,
        private_only: bool = False,
        model_manager: Any = None,
    ) -> str:
        """Create a new conversation session.

        Args:
            model: The model to use for this session
            system_prompt: Optional system prompt to set context
            metadata: Optional metadata for the session
            private_only: Whether to restrict this session to privacy-cleared routes
            model_manager: Optional ModelManager used to validate custom CLI aliases

        Returns:
            The session ID
        """
        if is_excluded_model(model):
            raise ValueError(exclusion_message(model))
        if private_only and not is_model_private_allowed(model, model_manager):
            raise ValueError(f"Model '{model}' is excluded when private_only=True")

        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        new_session = ConversationSession(
            session_id=session_id,
            model=model,
            system_prompt=system_prompt,
            metadata=metadata or {},
            private_only=private_only,
            project_dir=self.project_dir,
        )

        with self._file_lock(exclusive=True):
            self._reload_if_changed_locked()
            # Clean up old sessions if at capacity
            while len(self.sessions) >= self.max_sessions and self.sessions:
                self._cleanup_oldest_session()
            self.sessions[session_id] = new_session
            if not self._save_to_disk_locked() and private_only:
                self._pending_private_persist.add(session_id)

        logger.info(
            f"Created session {session_id} with model {model} (private_only={private_only})"
        )
        return session_id

    def mark_private(self, session_id: str) -> None:
        """Monotonically upgrade a session to private_only=True and persist it."""
        with self._file_lock(exclusive=True):
            self._reload_if_changed_locked()
            session = self._find(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")
            if session.private_only and session_id not in self._pending_private_persist:
                return
            session.private_only = True
            if not self._save_to_disk_locked():
                self._pending_private_persist.add(session_id)

    def get_session(self, session_id: str) -> ConversationSession | None:
        """Get a session of this project folder by ID."""
        self._sync_from_disk()
        return self._find(session_id)

    def send_message(
        self,
        session_id: str,
        message: str,
        model_manager: Any,
        *,
        private_only: bool = False,
    ) -> tuple[str, str]:
        """Send a message in a session and get a response.

        Args:
            session_id: The session ID
            message: The user's message
            model_manager: The model manager to use for generation
            private_only: If True, upgrades the session monotonically to private_only

        Returns:
            Tuple of (response_text, model_used). model_used ends with a note
            when the reply did not reach the store.

        Raises:
            ValueError: If session not found (or in another project folder),
                turn limit exceeded, or model disallowed
        """
        self._sync_from_disk()
        session = self._find(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if is_excluded_model(session.model):
            raise ValueError(f"Session model '{session.model}' is excluded by policy")

        if len(session.turns) >= self.max_turns_per_session:
            raise ValueError(
                f"Session {session_id} has reached the maximum of "
                f"{self.max_turns_per_session} turns"
            )

        effective_private = session.private_only or private_only
        if effective_private and not is_model_private_allowed(session.model, model_manager):
            raise ValueError(f"Session model '{session.model}' is excluded when private_only=True")
        if effective_private and (
            not session.private_only or session_id in self._pending_private_persist
        ):
            self.mark_private(session_id)
            session = self.sessions[session_id]

        # Build prompt with history without mutating session before the LLM call
        history = session.get_message_history() + [{"role": "user", "content": message}]
        prompt = self._format_prompt_with_history(history)
        user_ts = datetime.now()

        call_kwargs: dict[str, Any] = {"model": session.model}
        if effective_private:
            call_kwargs["private_only"] = True

        # Run LLM call outside any file lock
        response_text, model_used = model_manager.generate_content(prompt, **call_kwargs)
        now = datetime.now()

        turn_count: int | None
        if self.storage_path is not None:
            with self._file_lock(exclusive=True):
                self._reload_if_changed_locked()
                current = self.sessions.get(session_id)
                if current is not None:
                    disk_was_private = (
                        current.private_only and session_id not in self._pending_private_persist
                    )
                    if effective_private and not current.private_only:
                        current.private_only = True
                        self._pending_private_persist.add(session_id)
                    if len(current.turns) >= self.max_turns_per_session:
                        if effective_private and not disk_was_private:
                            self._save_to_disk_locked()
                        raise ValueError(self._inflight_limit_error(session_id))
                    current.turns.append(
                        ConversationTurn(role="user", content=message, timestamp=user_ts)
                    )
                    current.turns.append(
                        ConversationTurn(role="assistant", content=response_text, timestamp=now)
                    )
                    current.last_activity = now
                    if not self._save_to_disk_locked():
                        model_used += f" · {NOT_SAVED_STORE_NOTE}"
                    turn_count = len(current.turns) // 2
                else:
                    turn_count = None
                    model_used += f" · {NOT_SAVED_REMOVED_NOTE}"
        else:
            if len(session.turns) >= self.max_turns_per_session:
                raise ValueError(self._inflight_limit_error(session_id))
            session.turns.append(ConversationTurn(role="user", content=message, timestamp=user_ts))
            session.turns.append(
                ConversationTurn(role="assistant", content=response_text, timestamp=now)
            )
            session.last_activity = now
            turn_count = len(session.turns) // 2

        if turn_count is not None:
            logger.info(f"Session {session_id}: Turn {turn_count} completed")
        else:
            logger.info(f"Session {session_id}: completed after concurrent removal")
        return response_text, model_used

    def _inflight_limit_error(self, session_id: str) -> str:
        """Return the error message when max turns are reached mid-request."""
        return (
            f"Session {session_id} reached the maximum of "
            f"{self.max_turns_per_session} turns while this request was in "
            "flight; the model response was discarded"
        )

    def _format_prompt_with_history(self, messages: list[dict[str, str]]) -> str:
        """Format message history into a prompt string."""
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

    def list_sessions(self) -> list[dict[str, Any]]:
        """List the active sessions of this project folder with summaries."""
        self._sync_from_disk()
        return [
            {
                "session_id": s.session_id,
                "model": s.model,
                "turns": len(s.turns),
                "private_only": s.private_only,
                "created_at": s.created_at.isoformat(),
                "last_activity": s.last_activity.isoformat(),
                "preview": s.turns[0].content[:50] if s.turns else "Empty",
            }
            for s in sorted(
                (s for s in self.sessions.values() if self._is_visible(s)),
                key=lambda x: x.last_activity,
                reverse=True,
            )
        ]

    def get_history(self, session_id: str, limit: int | None = None) -> list[dict[str, str]]:
        """Get conversation history for a session.

        Args:
            session_id: The session ID
            limit: Optional limit on number of turns to return, the latest
                ones. A limit below 1 is refused

        Returns:
            List of message dicts with role and content
        """
        self._sync_from_disk()
        session = self._find(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        turns = session.turns
        if limit is not None:
            # turns[-0:] is everything and turns[3:] (limit -3) is all but the
            # first three: neither is "the last N"
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("limit must be a positive integer")
            turns = turns[-limit:]

        return [{"role": t.role, "content": t.content} for t in turns]

    def end_session(self, session_id: str, summarize: bool = False) -> str:
        """End a session and optionally return a summary.

        Args:
            session_id: The session ID
            summarize: Whether to return a summary

        Returns:
            Summary string or confirmation message, with a note when the
            removal could not be written to the store
        """
        with self._file_lock(exclusive=True):
            self._reload_if_changed_locked()
            session = self._find(session_id)
            if not session:
                raise ValueError(f"Session {session_id} not found")

            summary = session.get_summary() if summarize else f"Session {session_id} ended"
            del self.sessions[session_id]
            self._pending_private_persist.discard(session_id)
            if not self._save_to_disk_locked():
                summary += f" (warning: {END_NOT_SAVED_NOTE})"
        logger.info(f"Ended session {session_id}")
        return summary

    def _cleanup_oldest_session(self) -> None:
        """Remove the oldest session to make room for new ones."""
        if not self.sessions:
            return
        oldest_id = min(
            self.sessions.keys(),
            key=lambda k: self.sessions[k].last_activity,
        )
        logger.warning(f"Cleaning up oldest session {oldest_id} to make room")
        del self.sessions[oldest_id]
        self._pending_private_persist.discard(oldest_id)

    def get_stats(self) -> dict[str, Any]:
        """Get session manager statistics."""
        self._sync_from_disk()
        total_turns = sum(len(s.turns) for s in self.sessions.values())
        return {
            "active_sessions": len(self.sessions),
            "visible_sessions": sum(1 for s in self.sessions.values() if self._is_visible(s)),
            "max_sessions": self.max_sessions,
            "total_turns": total_turns,
            "max_turns_per_session": self.max_turns_per_session,
        }
