"""Tests for SessionManager."""

import fcntl
import json
import logging
import os
import stat
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from etzah.services.session_manager import (
    ConversationSession,
    ConversationTurn,
    SessionManager,
)


class TestConversationTurn:
    """Tests for ConversationTurn dataclass."""

    def test_create_user_turn(self):
        """Test creating a user turn."""
        turn = ConversationTurn(role="user", content="Hello")

        assert turn.role == "user"
        assert turn.content == "Hello"
        assert isinstance(turn.timestamp, datetime)

    def test_create_assistant_turn(self):
        """Test creating an assistant turn."""
        turn = ConversationTurn(role="assistant", content="Hi there!")

        assert turn.role == "assistant"
        assert turn.content == "Hi there!"


class TestConversationSession:
    """Tests for ConversationSession dataclass."""

    def test_create_session(self):
        """Test creating a session."""
        session = ConversationSession(
            session_id="sess_test123",
            model="google/gemini-3-pro-preview",
            system_prompt="You are helpful.",
        )

        assert session.session_id == "sess_test123"
        assert session.model == "google/gemini-3-pro-preview"
        assert session.system_prompt == "You are helpful."
        assert session.turns == []
        assert isinstance(session.created_at, datetime)
        assert isinstance(session.last_activity, datetime)

    def test_add_turn(self):
        """Test adding turns to a session."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="",
        )

        session.add_turn("user", "Hello")
        session.add_turn("assistant", "Hi!")

        assert len(session.turns) == 2
        assert session.turns[0].role == "user"
        assert session.turns[0].content == "Hello"
        assert session.turns[1].role == "assistant"
        assert session.turns[1].content == "Hi!"

    def test_add_turn_updates_last_activity(self):
        """Test that add_turn updates last_activity."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="",
        )
        original_activity = session.last_activity

        session.add_turn("user", "Test")

        assert session.last_activity >= original_activity

    def test_get_message_history_empty(self):
        """Test message history with no turns."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="",
        )

        history = session.get_message_history()

        assert history == []

    def test_get_message_history_with_system_prompt(self):
        """Test message history includes system prompt."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="You are a Python expert.",
        )
        session.add_turn("user", "Hello")

        history = session.get_message_history()

        assert len(history) == 2
        assert history[0] == {"role": "system", "content": "You are a Python expert."}
        assert history[1] == {"role": "user", "content": "Hello"}

    def test_get_message_history_multiple_turns(self):
        """Test message history with multiple turns."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="",
        )
        session.add_turn("user", "Question 1")
        session.add_turn("assistant", "Answer 1")
        session.add_turn("user", "Question 2")
        session.add_turn("assistant", "Answer 2")

        history = session.get_message_history()

        assert len(history) == 4
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
        assert history[2]["role"] == "user"
        assert history[3]["role"] == "assistant"

    def test_get_summary(self):
        """Test session summary."""
        session = ConversationSession(
            session_id="sess_test",
            model="google/gemini-3-pro-preview",
            system_prompt="",
        )
        session.add_turn("user", "This is my first message to the AI")
        session.add_turn("assistant", "This is the response")

        summary = session.get_summary()

        assert "google/gemini-3-pro-preview" in summary
        assert "2 turns" in summary
        assert "This is my first message" in summary

    def test_get_summary_empty_session(self):
        """Test summary for empty session."""
        session = ConversationSession(
            session_id="sess_test",
            model="test-model",
            system_prompt="",
        )

        summary = session.get_summary()

        assert "No messages" in summary


class TestSessionManager:
    """Tests for SessionManager."""

    def test_init_defaults(self):
        """Test default initialization."""
        manager = SessionManager()

        assert manager.max_sessions == 20
        assert manager.max_turns_per_session == 50
        assert len(manager.sessions) == 0

    def test_init_custom_limits(self):
        """Test custom limits."""
        manager = SessionManager(max_sessions=5, max_turns_per_session=10)

        assert manager.max_sessions == 5
        assert manager.max_turns_per_session == 10

    def test_create_session(self):
        """Test creating a session."""
        manager = SessionManager()

        session_id = manager.create_session(
            model="google/gemini-3-pro-preview",
            system_prompt="You are helpful.",
        )

        assert session_id.startswith("sess_")
        assert len(session_id) == 17  # "sess_" + 12 hex chars
        assert session_id in manager.sessions
        assert manager.sessions[session_id].model == "google/gemini-3-pro-preview"
        assert manager.sessions[session_id].system_prompt == "You are helpful."

    def test_create_session_with_metadata(self):
        """Test creating session with metadata."""
        manager = SessionManager()

        session_id = manager.create_session(
            model="test-model",
            metadata={"purpose": "testing"},
        )

        assert manager.sessions[session_id].metadata == {"purpose": "testing"}

    def test_create_session_refuses_a_router_before_evicting(self):
        """Test a router name opens no conversation and costs nobody theirs."""
        manager = SessionManager(max_sessions=1)
        kept = manager.create_session(model="model-1")

        with pytest.raises(ValueError, match="does not name its vendor"):
            manager.create_session(model="openrouter/auto")

        assert list(manager.sessions) == [kept]

    def test_create_session_cleanup_oldest(self):
        """Test that oldest session is removed when at capacity."""
        manager = SessionManager(max_sessions=2)

        # Create first session
        id1 = manager.create_session(model="model-1")
        # Create second session
        id2 = manager.create_session(model="model-2")

        # Verify both exist
        assert len(manager.sessions) == 2

        # Create third session - should remove oldest
        id3 = manager.create_session(model="model-3")

        assert len(manager.sessions) == 2
        assert id1 not in manager.sessions  # Oldest removed
        assert id2 in manager.sessions
        assert id3 in manager.sessions

    def test_get_session_exists(self):
        """Test getting existing session."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")

        session = manager.get_session(session_id)

        assert session is not None
        assert session.session_id == session_id

    def test_get_session_not_exists(self):
        """Test getting non-existent session."""
        manager = SessionManager()

        session = manager.get_session("sess_nonexistent")

        assert session is None

    def test_send_message_success(self):
        """Test sending a message in session."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")

        mock_manager = Mock()
        mock_manager.generate_content.return_value = ("Test response", "test-model")

        response, model = manager.send_message(session_id, "Hello", mock_manager)

        assert response == "Test response"
        assert model == "test-model"
        assert len(manager.sessions[session_id].turns) == 2
        assert manager.sessions[session_id].turns[0].role == "user"
        assert manager.sessions[session_id].turns[1].role == "assistant"

    def test_failed_reply_leaves_no_stray_user_turn(self):
        """Test a failed model call drops the unanswered message, so a retry sends it once."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")
        mock_manager = Mock()
        mock_manager.generate_content.side_effect = TimeoutError("timed out")

        with pytest.raises(TimeoutError):
            manager.send_message(session_id, "Hello", mock_manager)
        assert manager.sessions[session_id].turns == []

        mock_manager.generate_content.side_effect = None
        mock_manager.generate_content.return_value = ("Hi", "test-model")
        manager.send_message(session_id, "Hello", mock_manager)

        prompt = mock_manager.generate_content.call_args[0][0]
        assert prompt.count("User: Hello") == 1
        assert [t.role for t in manager.sessions[session_id].turns] == ["user", "assistant"]

    def test_send_message_session_not_found(self):
        """Test sending message to non-existent session."""
        manager = SessionManager()
        mock_manager = Mock()

        with pytest.raises(ValueError, match="not found"):
            manager.send_message("sess_invalid", "Hello", mock_manager)

    def test_send_message_turn_limit_exceeded(self):
        """Test that turn limit is enforced."""
        manager = SessionManager(max_turns_per_session=2)
        session_id = manager.create_session(model="test-model")

        mock_manager = Mock()
        mock_manager.generate_content.return_value = ("Response", "test-model")

        # Send first message (creates 2 turns: user + assistant)
        manager.send_message(session_id, "Message 1", mock_manager)

        # Second message should fail (already at 2 turns)
        with pytest.raises(ValueError, match="maximum"):
            manager.send_message(session_id, "Message 2", mock_manager)

    def test_list_sessions_empty(self):
        """Test listing sessions when empty."""
        manager = SessionManager()

        sessions = manager.list_sessions()

        assert sessions == []

    def test_list_sessions_multiple(self):
        """Test listing multiple sessions."""
        manager = SessionManager()
        manager.create_session(model="model-1")
        manager.create_session(model="model-2")

        sessions = manager.list_sessions()

        assert len(sessions) == 2
        # Sessions should be sorted by last_activity (most recent first)
        assert all("session_id" in s for s in sessions)
        assert all("model" in s for s in sessions)
        assert all("turns" in s for s in sessions)

    def test_get_history_success(self):
        """Test getting conversation history."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")

        mock_manager = Mock()
        mock_manager.generate_content.return_value = ("Response", "test-model")
        manager.send_message(session_id, "Hello", mock_manager)

        history = manager.get_history(session_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"
        assert history[1]["role"] == "assistant"

    def test_get_history_with_limit(self):
        """Test getting limited history."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")

        mock_manager = Mock()
        mock_manager.generate_content.return_value = ("Response", "test-model")
        manager.send_message(session_id, "Message 1", mock_manager)
        manager.send_message(session_id, "Message 2", mock_manager)

        history = manager.get_history(session_id, limit=2)

        assert len(history) == 2  # Last 2 turns only

    def test_get_history_session_not_found(self):
        """Test getting history for non-existent session."""
        manager = SessionManager()

        with pytest.raises(ValueError, match="not found"):
            manager.get_history("sess_invalid")

    def test_end_session_simple(self):
        """Test ending session without summary."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")

        result = manager.end_session(session_id, summarize=False)

        assert session_id not in manager.sessions
        assert "ended" in result.lower()

    def test_end_session_with_summary(self):
        """Test ending session with summary."""
        manager = SessionManager()
        session_id = manager.create_session(model="test-model")
        manager.sessions[session_id].add_turn("user", "Hello")
        manager.sessions[session_id].add_turn("assistant", "Hi!")

        result = manager.end_session(session_id, summarize=True)

        assert session_id not in manager.sessions
        assert "test-model" in result
        assert "2 turns" in result

    def test_end_session_not_found(self):
        """Test ending non-existent session."""
        manager = SessionManager()

        with pytest.raises(ValueError, match="not found"):
            manager.end_session("sess_invalid")

    def test_get_stats(self):
        """Test getting manager stats."""
        manager = SessionManager(max_sessions=10, max_turns_per_session=25)
        manager.create_session(model="model-1")
        manager.sessions[list(manager.sessions.keys())[0]].add_turn("user", "Hello")

        stats = manager.get_stats()

        assert stats["active_sessions"] == 1
        assert stats["max_sessions"] == 10
        assert stats["total_turns"] == 1
        assert stats["max_turns_per_session"] == 25


class TestSessionManagerPersistence:
    """Tests for disk-backed SessionManager persistence, locking, and resilience."""

    def test_round_trip_create_send_end_and_eviction(self, tmp_path):
        """Test create, send_message, eviction, and end_session persist across restarts."""
        storage = tmp_path / "sessions.json"
        mgr1 = SessionManager(max_sessions=2, storage_path=storage)

        sid1 = mgr1.create_session(
            model="~openai/gpt-sol-latest",
            system_prompt="You are concise.",
            metadata={"tag": "alpha", "path": Path("/virtual/example")},
            private_only=True,
        )
        mock_model = Mock()
        mock_model.generate_content.return_value = ("First reply", "openai/gpt-5")
        mgr1.send_message(sid1, "Hello persisted", mock_model)

        # Fresh manager simulates a server reconnect
        mgr2 = SessionManager(max_sessions=2, storage_path=storage)
        reloaded = mgr2.get_session(sid1)
        assert reloaded is not None
        assert reloaded.model == "~openai/gpt-sol-latest"
        assert reloaded.system_prompt == "You are concise."
        assert reloaded.metadata == {"tag": "alpha", "path": "/virtual/example"}
        assert reloaded.private_only is True
        assert isinstance(reloaded.created_at, datetime)
        assert isinstance(reloaded.last_activity, datetime)
        assert [(t.role, t.content) for t in reloaded.turns] == [
            ("user", "Hello persisted"),
            ("assistant", "First reply"),
        ]

        # Eviction at max_sessions=2 persists
        reloaded.last_activity = datetime.now() - timedelta(minutes=10)
        sid2 = mgr2.create_session(model="model-2")
        sid3 = mgr2.create_session(model="model-3")

        mgr3 = SessionManager(max_sessions=2, storage_path=storage)
        assert mgr3.get_session(sid1) is None
        assert mgr3.get_session(sid2) is not None
        assert mgr3.get_session(sid3) is not None

        # end_session removal persists
        mgr3.end_session(sid2)
        mgr4 = SessionManager(max_sessions=2, storage_path=storage)
        assert mgr4.get_session(sid2) is None
        assert mgr4.get_session(sid3) is not None

    def test_permissions_0o600_and_lazy_file_creation(self, tmp_path):
        """Test storage file is not created until first write and has 0o600 permissions."""
        storage = tmp_path / "nested" / "sessions.json"
        mgr = SessionManager(storage_path=storage)

        assert not storage.exists()
        assert mgr.list_sessions() == []
        assert mgr.get_session("sess_missing") is None
        assert not storage.exists()

        mgr.create_session(model="test-model")
        assert storage.exists()
        assert stat.S_IMODE(storage.stat().st_mode) == 0o600
        assert stat.S_IMODE(Path(f"{storage}.lock").stat().st_mode) == 0o600

    def test_multiprocess_merge_preserves_sessions_across_managers(self, tmp_path):
        """Test two already-initialized managers merge sessions without clobbering."""
        storage = tmp_path / "sessions.json"
        mgr_a = SessionManager(storage_path=storage)
        mgr_b = SessionManager(storage_path=storage)

        sid1 = mgr_a.create_session(model="model-a")
        sid2 = mgr_b.create_session(model="model-b")

        # Both exist on disk and in both managers
        raw = json.loads(storage.read_text(encoding="utf-8"))
        assert set(raw["sessions"].keys()) == {sid1, sid2}

        assert {s["session_id"] for s in mgr_a.list_sessions()} == {sid1, sid2}
        assert {s["session_id"] for s in mgr_b.list_sessions()} == {sid1, sid2}
        assert mgr_a.get_session(sid2) is not None
        assert mgr_b.get_session(sid1) is not None

    def test_concurrent_send_message_preserves_sibling_session(self, tmp_path):
        """Test a session created by another manager during generate_content is preserved."""
        storage = tmp_path / "sessions.json"
        mgr_a = SessionManager(storage_path=storage)
        mgr_b = SessionManager(storage_path=storage)

        sid_a = mgr_a.create_session(model="~openai/gpt-sol-latest")
        created_during_call: list[str] = []
        lock_path = Path(f"{storage}.lock")

        def fake_generate(prompt, **kwargs):
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
            created_during_call.append(mgr_b.create_session(model="model-sibling"))
            return ("Answer A", "openai/gpt-5")

        mock_model = Mock()
        mock_model.generate_content.side_effect = fake_generate

        response, model_used = mgr_a.send_message(sid_a, "Hello A", mock_model)

        assert response == "Answer A"
        assert model_used == "openai/gpt-5"
        assert len(created_during_call) == 1
        sid_b = created_during_call[0]

        mgr_c = SessionManager(storage_path=storage)
        sess_a = mgr_c.get_session(sid_a)
        sess_b = mgr_c.get_session(sid_b)
        assert sess_a is not None
        assert [(t.role, t.content) for t in sess_a.turns] == [
            ("user", "Hello A"),
            ("assistant", "Answer A"),
        ]
        assert sess_b is not None
        assert sess_b.model == "model-sibling"

    def test_failed_generate_leaves_no_stray_turn_but_persists_private_upgrade(self, tmp_path):
        """Test failed generate_content leaves no user turn on disk, while private_only persists."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=False)

        mock_model = Mock()
        mock_model.generate_content.side_effect = RuntimeError("upstream failure")

        with pytest.raises(RuntimeError, match="upstream failure"):
            mgr.send_message(sid, "Sensitive message", mock_model, private_only=True)

        reloaded = SessionManager(storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.turns == []
        assert reloaded.private_only is True

    def test_mark_private_persists_and_rejects_unknown_session(self, tmp_path):
        """Test mark_private persists private_only=True across reload and rejects missing IDs."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=False)

        mgr.mark_private(sid)
        reloaded = SessionManager(storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True

        # Idempotent when already private
        mgr.mark_private(sid)

        with pytest.raises(ValueError, match="not found"):
            mgr.mark_private("sess_missing")

    def test_corrupt_and_malformed_storage_resilience(self, tmp_path, caplog):
        """Test corrupt JSON, wrong root/version, and partial malformed entries do not crash."""
        storage = tmp_path / "sessions.json"

        # 1. Invalid JSON
        storage.write_text("{not valid json", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)
        assert mgr.sessions == {}
        assert any("Corrupt JSON" in rec.message for rec in caplog.records)

        # 2. Non-dict root
        caplog.clear()
        storage.write_text("[]", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)
        assert mgr.sessions == {}
        assert any("Invalid session store root" in rec.message for rec in caplog.records)

        # 3. Unsupported version (including bool True != int 1)
        for bad_version in (99, True):
            caplog.clear()
            storage.write_text(
                json.dumps({"version": bad_version, "sessions": {}}), encoding="utf-8"
            )
            with caplog.at_level(logging.WARNING):
                mgr = SessionManager(storage_path=storage)
            assert mgr.sessions == {}
            assert any("Unsupported session store version" in rec.message for rec in caplog.records)

        # 4. Partial malformed entries (including non-bool private_only: "true") alongside valid one
        caplog.clear()
        now_iso = datetime.now().isoformat()
        payload = {
            "version": 1,
            "sessions": {
                "sess_good": {
                    "session_id": "sess_good",
                    "model": "~openai/gpt-sol-latest",
                    "system_prompt": "",
                    "turns": [{"role": "user", "content": "hi", "timestamp": now_iso}],
                    "created_at": now_iso,
                    "last_activity": now_iso,
                    "metadata": {},
                    "private_only": False,
                },
                "sess_str_priv": {
                    "session_id": "sess_str_priv",
                    "model": "~openai/gpt-sol-latest",
                    "system_prompt": "",
                    "turns": [],
                    "created_at": now_iso,
                    "last_activity": now_iso,
                    "metadata": {},
                    "private_only": "true",
                },
                "sess_bad_role": {
                    "session_id": "sess_bad_role",
                    "model": "~openai/gpt-sol-latest",
                    "system_prompt": "",
                    "turns": [{"role": "system", "content": "nope", "timestamp": now_iso}],
                    "created_at": now_iso,
                    "last_activity": now_iso,
                    "metadata": {},
                    "private_only": False,
                },
            },
        }
        storage.write_text(json.dumps(payload), encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)

        assert list(mgr.sessions.keys()) == ["sess_good"]
        warnings = "\n".join(rec.message for rec in caplog.records)
        assert "sess_str_priv" in warnings
        assert "sess_bad_role" in warnings

    def test_disk_loaded_excluded_model_rejected_by_send_message(self, tmp_path):
        """Test a disk-loaded session with an excluded xAI/Grok model is rejected on send."""
        storage = tmp_path / "sessions.json"
        now_iso = datetime.now().isoformat()
        payload = {
            "version": 1,
            "sessions": {
                "sess_grok": {
                    "session_id": "sess_grok",
                    "model": "x-ai/grok-4",
                    "system_prompt": "",
                    "turns": [],
                    "created_at": now_iso,
                    "last_activity": now_iso,
                    "metadata": {},
                    "private_only": False,
                }
            },
        }
        storage.write_text(json.dumps(payload), encoding="utf-8")

        mgr = SessionManager(storage_path=storage)
        mock_model = Mock()
        with pytest.raises(ValueError, match="excluded by policy"):
            mgr.send_message("sess_grok", "Hello", mock_model)
        mock_model.generate_content.assert_not_called()

    def test_timezone_aware_timestamps_normalize_for_sorting_and_eviction(self, tmp_path):
        """Test timezone-aware ISO timestamps on disk never raise TypeError against naive now()."""
        storage = tmp_path / "sessions.json"
        payload = {
            "version": 1,
            "sessions": {
                "sess_tz": {
                    "session_id": "sess_tz",
                    "model": "model-tz",
                    "system_prompt": "",
                    "turns": [
                        {
                            "role": "user",
                            "content": "UTC turn",
                            "timestamp": "2026-01-01T00:00:00+00:00",
                        }
                    ],
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "last_activity": "2026-01-01T00:00:00+00:00",
                    "metadata": {},
                    "private_only": False,
                }
            },
        }
        storage.write_text(json.dumps(payload), encoding="utf-8")

        mgr = SessionManager(max_sessions=2, storage_path=storage)
        loaded = mgr.get_session("sess_tz")
        assert loaded is not None
        assert loaded.created_at.tzinfo is None
        assert loaded.last_activity.tzinfo is None
        assert loaded.turns[0].timestamp.tzinfo is None

        # Adding new naive sessions + listing + eviction should not raise TypeError
        sid2 = mgr.create_session(model="model-2")
        listed = mgr.list_sessions()
        assert len(listed) == 2

        sid3 = mgr.create_session(model="model-3")
        assert mgr.get_session("sess_tz") is None
        assert mgr.get_session(sid2) is not None
        assert mgr.get_session(sid3) is not None

    def test_unwritable_storage_path_directory_logs_warning_and_keeps_working_in_memory(
        self, tmp_path, caplog
    ):
        """Test storage_path pointing at an existing directory degrades to in-memory."""
        dir_path = tmp_path / "as_dir"
        dir_path.mkdir()
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=dir_path)
            sid = mgr.create_session(model="test-model")
        assert mgr.get_session(sid) is not None
        assert any(rec.levelno >= logging.WARNING for rec in caplog.records)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permission checks")
    def test_unwritable_parent_dir_logs_warning_and_keeps_working_in_memory(self, tmp_path, caplog):
        """Test read-only parent directory degrades to in-memory."""
        ro_parent = tmp_path / "ro_parent"
        ro_parent.mkdir()
        ro_parent.chmod(0o500)
        try:
            with caplog.at_level(logging.WARNING):
                mgr = SessionManager(storage_path=ro_parent / "sessions.json")
                sid = mgr.create_session(model="test-model")
            assert mgr.get_session(sid) is not None
            assert any(rec.levelno >= logging.WARNING for rec in caplog.records)
        finally:
            ro_parent.chmod(0o700)

    def test_two_unreadable_backups_in_one_second_both_survive(self, tmp_path):
        """Two corrupt-store backups written in the same second must not overwrite each other."""
        storage = tmp_path / "sessions.json"
        bodies = ['{"version": 99, "sessions": {}}', '{"version": 98, "sessions": {}}']
        for body in bodies:
            storage.write_text(body, encoding="utf-8")
            mgr = SessionManager(storage_path=storage)
            mgr.create_session(model="~openai/gpt-sol-latest")

        backups = list(tmp_path.glob("sessions.json.corrupt-*"))
        assert len(backups) == 2
        assert {b.read_text(encoding="utf-8") for b in backups} == set(bodies)

    def test_load_truncates_to_max_sessions_keeping_most_recent(self, tmp_path):
        """Test loading more sessions than max_sessions keeps the most recently active ones."""
        storage = tmp_path / "sessions.json"
        base = datetime(2026, 6, 1, 12, 0, 0)
        sessions_data = {}
        for idx, sid in enumerate(("sess_oldest", "sess_middle", "sess_newest")):
            ts = (base + timedelta(minutes=idx * 10)).isoformat()
            sessions_data[sid] = {
                "session_id": sid,
                "model": f"model-{idx}",
                "system_prompt": "",
                "turns": [],
                "created_at": ts,
                "last_activity": ts,
                "metadata": {},
                "private_only": False,
            }
        storage.write_text(
            json.dumps({"version": 1, "sessions": sessions_data}),
            encoding="utf-8",
        )

        mgr = SessionManager(max_sessions=2, storage_path=storage)

        assert set(mgr.sessions.keys()) == {"sess_middle", "sess_newest"}
        assert mgr.get_session("sess_oldest") is None
        assert mgr.get_session("sess_middle") is not None
        assert mgr.get_session("sess_newest") is not None

    def test_replace_failure_after_backup_keeps_sessions_in_memory(self, tmp_path, monkeypatch):
        """If os.replace fails after the corrupt store is backed up, sessions stay in memory."""
        storage = tmp_path / "sessions.json"
        storage.write_text(json.dumps({"version": 99, "sessions": {}}), encoding="utf-8")
        mgr = SessionManager(storage_path=storage)
        assert mgr.list_sessions() == []

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)
        sid = mgr.create_session(model="~openai/gpt-sol-latest")
        monkeypatch.undo()

        assert list(tmp_path.glob("sessions.json.corrupt-*"))
        assert not storage.exists()
        assert mgr.get_session(sid) is not None

    def test_corrupt_or_newer_version_backed_up_only_on_write(self, tmp_path, caplog):
        """Test unsupported/corrupt store is untouched on reads and backed up before first write."""
        storage = tmp_path / "sessions.json"
        original_content = json.dumps({"version": 99, "sessions": {}})
        storage.write_text(original_content, encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)
            assert mgr.list_sessions() == []

        assert storage.read_text(encoding="utf-8") == original_content
        assert list(tmp_path.glob("sessions.json.corrupt-*")) == []

        with caplog.at_level(logging.WARNING):
            sid = mgr.create_session(model="~openai/gpt-sol-latest")

        backups = list(tmp_path.glob("sessions.json.corrupt-*"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == original_content

        persisted = json.loads(storage.read_text(encoding="utf-8"))
        assert persisted["version"] == 1
        assert set(persisted["sessions"].keys()) == {sid}

    def test_transient_oserror_on_read_recovers_on_next_read(self, tmp_path, monkeypatch, caplog):
        """A transient OSError on initial read must not cache stat and must recover once readable."""
        storage = tmp_path / "sessions.json"
        writer = SessionManager(storage_path=storage)
        sid = writer.create_session(model="~openai/gpt-sol-latest", system_prompt="Persisted")

        orig_read_text = Path.read_text
        fail_read = [True]

        def flaky_read_text(path_self, *args, **kwargs):
            if path_self == storage and fail_read[0]:
                raise OSError("transient I/O error")
            return orig_read_text(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", flaky_read_text)
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)
        assert mgr.sessions == {}
        assert any("Could not read session store" in rec.message for rec in caplog.records)

        # Transient error clears; next read retries and recovers persisted session
        fail_read[0] = False
        recovered = mgr.get_session(sid)
        assert recovered is not None
        assert recovered.session_id == sid
        assert recovered.system_prompt == "Persisted"
        assert list(tmp_path.glob("sessions.json.corrupt-*")) == []

    def test_persistent_oserror_on_read_backs_up_before_replace(
        self, tmp_path, monkeypatch, caplog
    ):
        """A persistent OSError on a regular file marks it unreadable so write backs it up first."""
        storage = tmp_path / "sessions.json"
        original_content = json.dumps({"version": 1, "sessions": {}})
        storage.write_text(original_content, encoding="utf-8")

        orig_read_text = Path.read_text

        def failing_read_text(path_self, *args, **kwargs):
            if path_self == storage:
                raise OSError("persistent read failure")
            return orig_read_text(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        with caplog.at_level(logging.WARNING):
            mgr = SessionManager(storage_path=storage)
            assert mgr.sessions == {}
            sid = mgr.create_session(model="~openai/gpt-sol-latest")
        monkeypatch.undo()

        backups = list(tmp_path.glob("sessions.json.corrupt-*"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == original_content

        persisted = json.loads(storage.read_text(encoding="utf-8"))
        assert persisted["version"] == 1
        assert set(persisted["sessions"].keys()) == {sid}
        assert any("Backed up unreadable session store" in rec.message for rec in caplog.records)

    def test_monotonic_private_only_survives_disk_reload(self, tmp_path, monkeypatch):
        """An in-memory private_only=True upgrade is never downgraded by a stale disk reload."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=False)

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)
        mgr.mark_private(sid)
        monkeypatch.undo()

        assert mgr.sessions[sid].private_only is True
        disk_before = json.loads(storage.read_text(encoding="utf-8"))
        assert disk_before["sessions"][sid]["private_only"] is False

        # Another manager writes a sibling session, changing file stat while keeping sid non-private on disk
        other = SessionManager(storage_path=storage)
        sid_other = other.create_session(model="model-sibling")

        reloaded = mgr.get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True
        assert mgr.get_session(sid_other) is not None

    def test_post_call_turn_limit_prevents_concurrent_overshoot(self, tmp_path):
        """Post-call lock re-checks max_turns_per_session after reload so concurrent calls cannot overshoot."""
        storage = tmp_path / "sessions.json"
        mgr_a = SessionManager(max_turns_per_session=2, storage_path=storage)
        mgr_b = SessionManager(max_turns_per_session=2, storage_path=storage)
        sid = mgr_a.create_session(model="~openai/gpt-sol-latest")

        mock_b = Mock()
        mock_b.generate_content.return_value = ("Reply B", "openai/gpt-5")

        def fake_generate(prompt, **kwargs):
            mgr_b.send_message(sid, "Message B", mock_b)
            return ("Reply A", "openai/gpt-5")

        mock_a = Mock()
        mock_a.generate_content.side_effect = fake_generate

        with pytest.raises(ValueError, match="maximum"):
            mgr_a.send_message(sid, "Message A", mock_a)

        reloaded = SessionManager(max_turns_per_session=2, storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert len(reloaded.turns) == 2
        assert [(t.role, t.content) for t in reloaded.turns] == [
            ("user", "Message B"),
            ("assistant", "Reply B"),
        ]

    def test_post_call_turn_limit_preserves_private_upgrade_and_in_memory_check(
        self, tmp_path, monkeypatch
    ):
        """Hitting post-call turn limit persists a private_only upgrade and also guards in-memory sessions."""
        storage = tmp_path / "sessions.json"
        mgr_a = SessionManager(max_turns_per_session=2, storage_path=storage)
        mgr_b = SessionManager(max_turns_per_session=2, storage_path=storage)
        sid = mgr_a.create_session(model="~openai/gpt-sol-latest", private_only=False)

        # Fail the pre-call mark_private save so disk still has private_only=False when mgr_b writes
        orig_replace = os.replace
        fail_once = [True]

        def fail_first_replace(src, dst):
            if fail_once[0]:
                fail_once[0] = False
                raise OSError("transient save error")
            return orig_replace(src, dst)

        monkeypatch.setattr("etzah.services.session_manager.os.replace", fail_first_replace)

        mock_b = Mock()
        mock_b.generate_content.return_value = ("Reply B", "openai/gpt-5")

        def fake_generate(prompt, **kwargs):
            mgr_b.send_message(sid, "Message B", mock_b)
            return ("Reply A", "openai/gpt-5")

        mock_a = Mock()
        mock_a.generate_content.side_effect = fake_generate

        with pytest.raises(ValueError, match="maximum"):
            mgr_a.send_message(sid, "Message A", mock_a, private_only=True)

        reloaded = SessionManager(max_turns_per_session=2, storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert len(reloaded.turns) == 2
        assert reloaded.private_only is True

        # In-memory SessionManager (storage_path=None) also enforces post-call turn limit
        mem_mgr = SessionManager(max_turns_per_session=2)
        mem_sid = mem_mgr.create_session(model="~openai/gpt-sol-latest")
        mem_inner = Mock()
        mem_inner.generate_content.return_value = ("Inner reply", "openai/gpt-5")

        def mem_fake_generate(prompt, **kwargs):
            mem_mgr.send_message(mem_sid, "Inner msg", mem_inner)
            return ("Outer reply", "openai/gpt-5")

        mem_outer = Mock()
        mem_outer.generate_content.side_effect = mem_fake_generate

        with pytest.raises(ValueError, match="maximum"):
            mem_mgr.send_message(mem_sid, "Outer msg", mem_outer)
        assert len(mem_mgr.sessions[mem_sid].turns) == 2

    def test_file_lock_timeout_logs_warning_and_proceeds_best_effort(
        self, tmp_path, monkeypatch, caplog
    ):
        """Holding LOCK_EX past LOCK_WAIT_SECONDS logs a timeout warning and proceeds best-effort."""
        storage = tmp_path / "sessions.json"
        lock_path = Path(f"{storage}.lock")
        monkeypatch.setattr("etzah.services.session_manager.LOCK_WAIT_SECONDS", 0.1)

        mgr = SessionManager(storage_path=storage)
        held_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with caplog.at_level(logging.WARNING):
                sid = mgr.create_session(model="~openai/gpt-sol-latest")
        finally:
            try:
                fcntl.flock(held_fd, fcntl.LOCK_UN)
            finally:
                os.close(held_fd)

        assert any("Timed out waiting" in rec.message for rec in caplog.records)
        assert mgr.get_session(sid) is not None
        assert SessionManager(storage_path=storage).get_session(sid) is not None

    def test_post_call_turn_limit_file_backed_discards_response(self, tmp_path):
        """File-backed post-call turn-limit errors report the discarded response and drop it."""
        storage = tmp_path / "sessions.json"
        mgr_a = SessionManager(max_turns_per_session=2, storage_path=storage)
        mgr_b = SessionManager(max_turns_per_session=2, storage_path=storage)
        sid = mgr_a.create_session(model="~openai/gpt-sol-latest")

        mock_b = Mock()
        mock_b.generate_content.return_value = ("Reply B", "openai/gpt-5")

        def fake_generate(prompt, **kwargs):
            mgr_b.send_message(sid, "Message B", mock_b)
            return ("Reply A", "openai/gpt-5")

        mock_a = Mock()
        mock_a.generate_content.side_effect = fake_generate

        with pytest.raises(ValueError) as exc_info:
            mgr_a.send_message(sid, "Message A", mock_a)

        assert str(exc_info.value) == (
            f"Session {sid} reached the maximum of 2 turns while this request was in flight; "
            "the model response was discarded"
        )
        reloaded = SessionManager(max_turns_per_session=2, storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert [(t.role, t.content) for t in reloaded.turns] == [
            ("user", "Message B"),
            ("assistant", "Reply B"),
        ]

    def test_pre_call_turn_limit_error_omits_discarded_notice(self, tmp_path):
        """Pre-call turn-limit errors do not claim a model response was discarded."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(max_turns_per_session=2, storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest")

        mock_mgr = Mock()
        mock_mgr.generate_content.return_value = ("Reply 1", "openai/gpt-5")
        mgr.send_message(sid, "Message 1", mock_mgr)

        mock_mgr.generate_content.reset_mock()
        with pytest.raises(ValueError, match="has reached the maximum of 2 turns") as pre_exc:
            mgr.send_message(sid, "Message 2", mock_mgr)
        assert "discarded" not in str(pre_exc.value)
        mock_mgr.generate_content.assert_not_called()

    def test_post_call_turn_limit_in_memory_discards_response(self):
        """In-memory post-call turn-limit errors report the discarded response and drop it."""
        mem_mgr = SessionManager(max_turns_per_session=2)
        mem_sid = mem_mgr.create_session(model="~openai/gpt-sol-latest")
        mem_inner = Mock()
        mem_inner.generate_content.return_value = ("Inner reply", "openai/gpt-5")

        def mem_fake_generate(prompt, **kwargs):
            mem_mgr.send_message(mem_sid, "Inner msg", mem_inner)
            return ("Outer reply", "openai/gpt-5")

        mem_outer = Mock()
        mem_outer.generate_content.side_effect = mem_fake_generate

        with pytest.raises(ValueError) as exc_info:
            mem_mgr.send_message(mem_sid, "Outer msg", mem_outer)

        assert str(exc_info.value) == (
            f"Session {mem_sid} reached the maximum of 2 turns while this request was in flight; "
            "the model response was discarded"
        )
        turns = mem_mgr.sessions[mem_sid].turns
        assert [(t.role, t.content) for t in turns] == [
            ("user", "Inner msg"),
            ("assistant", "Inner reply"),
        ]

    def test_persistent_oserror_on_read_warns_once_per_stat(self, tmp_path, monkeypatch, caplog):
        """Persistent OSError warns once per stat and logs DEBUG on repeats; a successful read restores reads, and a later stat change warns again."""
        storage = tmp_path / "sessions.json"
        writer = SessionManager(storage_path=storage)
        sid = writer.create_session(model="~openai/gpt-sol-latest", system_prompt="Persisted")
        initial_body = storage.read_text(encoding="utf-8")

        orig_read_text = Path.read_text
        fail_read = [True]

        def flaky_read_text(path_self, *args, **kwargs):
            if path_self == storage and fail_read[0]:
                raise OSError("persistent I/O error")
            return orig_read_text(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", flaky_read_text)

        def read_error_records(level: int) -> list[logging.LogRecord]:
            return [
                rec
                for rec in caplog.records
                if rec.levelno == level and "Could not read session store" in rec.message
            ]

        with caplog.at_level(logging.DEBUG, logger="etzah.services.session_manager"):
            # 1. First read on initial stat warns once
            mgr = SessionManager(storage_path=storage)
            assert len(read_error_records(logging.WARNING)) == 1
            assert len(read_error_records(logging.DEBUG)) == 0

            # 2. Repeated reads on the exact same stat log at DEBUG only
            caplog.clear()
            assert mgr.get_session(sid) is None
            assert mgr.list_sessions() == []
            assert len(read_error_records(logging.WARNING)) == 0
            assert len(read_error_records(logging.DEBUG)) == 2

            # 3. Changing file stat warns once again, then drops back to DEBUG
            storage.write_text(initial_body + " ", encoding="utf-8")
            caplog.clear()
            assert mgr.get_session(sid) is None
            assert len(read_error_records(logging.WARNING)) == 1
            assert len(read_error_records(logging.DEBUG)) == 0

            caplog.clear()
            assert mgr.get_session(sid) is None
            assert len(read_error_records(logging.WARNING)) == 0
            assert len(read_error_records(logging.DEBUG)) == 1

            # 4. A successful read restores reads
            fail_read[0] = False
            caplog.clear()
            recovered = mgr.get_session(sid)
            assert recovered is not None
            assert recovered.session_id == sid

            # No further assertion here: after a successful read the store is
            # re-read only when the stat changes again (_sync_from_disk
            # short-circuits on _last_stat), so the reset of
            # _last_read_error_stat has no behavioral witness through the public
            # API — asserting it directly would be the white-box check this test
            # removes.

            storage.write_text(initial_body + "  ", encoding="utf-8")
            fail_read[0] = True
            caplog.clear()
            mgr.get_session(sid)
            assert len(read_error_records(logging.WARNING)) == 1
            assert len(read_error_records(logging.DEBUG)) == 0

    def test_mark_private_retries_persist_after_failed_save(self, tmp_path, monkeypatch):
        """A repeat mark_private call retries persistence after a prior failed save without disk changes."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=False)
        stat_before = storage.stat()

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)
        mgr.mark_private(sid)
        monkeypatch.undo()

        assert mgr.sessions[sid].private_only is True
        disk_before = json.loads(storage.read_text(encoding="utf-8"))
        assert disk_before["sessions"][sid]["private_only"] is False
        stat_mid = storage.stat()
        assert (stat_mid.st_mtime_ns, stat_mid.st_size, stat_mid.st_ino) == (
            stat_before.st_mtime_ns,
            stat_before.st_size,
            stat_before.st_ino,
        )

        # Retry mark_private with no intervening disk change
        mgr.mark_private(sid)

        reloaded = SessionManager(storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True

    def test_create_private_failed_save_sets_pending_flag(self, tmp_path, monkeypatch):
        """A private session whose create-time save failed sits in the pending-persist set."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=True)
        assert mgr._pending_private_persist == {sid}
        assert mgr.sessions[sid].private_only is True
        assert not storage.exists()

        monkeypatch.undo()
        mgr.mark_private(sid)
        assert mgr._pending_private_persist == set()
        reloaded = SessionManager(storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True

    def test_send_message_retries_pending_save_before_llm_call(self, tmp_path, monkeypatch):
        """send_message persists a pending private session before the LLM call, even when it raises."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=True)
        assert mgr._pending_private_persist == {sid}
        monkeypatch.undo()

        mock_model = Mock()
        mock_model.generate_content.side_effect = RuntimeError("upstream failure")
        with pytest.raises(RuntimeError):
            mgr.send_message(sid, "msg", mock_model, private_only=True)

        assert storage.exists()
        reloaded = SessionManager(storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True
        assert reloaded.turns == []

    def test_end_session_and_cleanup_discard_pending_flag(self, tmp_path, monkeypatch, caplog):
        """end_session and oldest-session cleanup both drop the pending-persist flag."""
        storage = tmp_path / "sessions.json"

        def failing_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("etzah.services.session_manager.os.replace", failing_replace)

        # Part 1: end_session discards the pending flag (its save fails, so the
        # clear-on-success in _save_to_disk_locked never masks the discard)
        mgr = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=True)
        assert mgr._pending_private_persist == {sid}
        mgr.end_session(sid)
        assert mgr._pending_private_persist == set()
        assert sid not in mgr.sessions
        assert mgr.get_session(sid) is None

        # Part 2: oldest-session cleanup discards the pending flag for the evicted
        # session (the failing save keeps the set from being cleared)
        mgr2 = SessionManager(max_sessions=2, storage_path=storage)
        s1 = mgr2.create_session(model="~openai/gpt-sol-latest", private_only=True)
        s2 = mgr2.create_session(model="~openai/gpt-sol-latest", private_only=True)
        assert mgr2._pending_private_persist == {s1, s2}
        mgr2.sessions[s1].last_activity = datetime.now() - timedelta(minutes=10)
        caplog.set_level(logging.WARNING, logger="etzah.services.session_manager")
        caplog.clear()
        s3 = mgr2.create_session(model="~openai/gpt-sol-latest", private_only=True)
        assert mgr2._pending_private_persist == {s2, s3}
        assert s1 not in mgr2.sessions
        assert any(
            "Cleaning up oldest session" in rec.message and str(s1) in rec.message
            for rec in caplog.records
        )

        # Capstone: the pending retries ultimately landed on disk
        monkeypatch.undo()
        mgr2.mark_private(s2)
        assert mgr2._pending_private_persist == set()
        fresh = SessionManager(storage_path=storage)
        assert fresh.get_session(s1) is None
        assert fresh.get_session(s2).private_only is True
        assert fresh.get_session(s3).private_only is True

    def test_post_call_turn_limit_persists_pending_private_without_intervening_reload(
        self, tmp_path, monkeypatch
    ):
        """Post-call turn limit persists pending private_only even when file stat never changed."""
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(max_turns_per_session=2, storage_path=storage)
        sid = mgr.create_session(model="~openai/gpt-sol-latest", private_only=False)
        st_initial = storage.stat()
        stat_before = (st_initial.st_mtime_ns, st_initial.st_size, st_initial.st_ino)

        orig_replace = os.replace
        allow_save = [False]

        def gated_replace(src, dst):
            if not allow_save[0]:
                raise OSError("simulated replace failure")
            return orig_replace(src, dst)

        monkeypatch.setattr("etzah.services.session_manager.os.replace", gated_replace)
        mgr.mark_private(sid)

        assert mgr.sessions[sid].private_only is True
        assert (
            json.loads(storage.read_text(encoding="utf-8"))["sessions"][sid]["private_only"]
            is False
        )

        mock_inner = Mock()
        mock_inner.generate_content.return_value = ("Reply B", "openai/gpt-5")

        def fake_generate(prompt, **kwargs):
            # In-process concurrent send reaches max_turns while saves still fail, so file stat
            # stays unchanged and the outer post-call path performs no disk reload.
            mgr.send_message(sid, "Message B", mock_inner)
            disk_mid = json.loads(storage.read_text(encoding="utf-8"))
            assert disk_mid["sessions"][sid]["private_only"] is False
            st_mid = storage.stat()
            assert (st_mid.st_mtime_ns, st_mid.st_size, st_mid.st_ino) == stat_before
            allow_save[0] = True
            return ("Reply A", "openai/gpt-5")

        mock_outer = Mock()
        mock_outer.generate_content.side_effect = fake_generate

        with pytest.raises(ValueError) as exc_info:
            mgr.send_message(sid, "Message A", mock_outer)

        assert str(exc_info.value) == (
            f"Session {sid} reached the maximum of 2 turns while this request was in flight; "
            "the model response was discarded"
        )
        reloaded = SessionManager(max_turns_per_session=2, storage_path=storage).get_session(sid)
        assert reloaded is not None
        assert reloaded.private_only is True
        assert [(t.role, t.content) for t in reloaded.turns] == [
            ("user", "Message B"),
            ("assistant", "Reply B"),
        ]


def _legacy_store(path: Path, session_id: str = "sess_old") -> None:
    """Write a store whose one session predates the project folder field."""
    now_iso = datetime.now().isoformat()
    payload = {
        "version": 1,
        "sessions": {
            session_id: {
                "session_id": session_id,
                "model": "test-model",
                "system_prompt": "",
                "turns": [],
                "created_at": now_iso,
                "last_activity": now_iso,
                "metadata": {},
                "private_only": False,
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _reply(text: str = "answer", label: str = "test-model") -> Mock:
    model_manager = Mock()
    model_manager.generate_content.return_value = (text, label)
    return model_manager


class TestSessionManagerProjectFolder:
    """A conversation belongs to the project folder it was started in."""

    def _two_folders(self, tmp_path):
        storage = tmp_path / "sessions.json"
        return (
            SessionManager(storage_path=storage, project_dir="/work/a"),
            SessionManager(storage_path=storage, project_dir="/work/b"),
        )

    def test_session_records_its_project_folder(self, tmp_path):
        here, _other = self._two_folders(tmp_path)

        sid = here.create_session(model="test-model")

        saved = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))
        assert saved["sessions"][sid]["project_dir"] == "/work/a"
        assert saved["version"] == 1

    def test_another_folder_cannot_list_read_continue_or_end(self, tmp_path):
        here, other = self._two_folders(tmp_path)
        sid = here.create_session(model="test-model")
        here.send_message(sid, "secret plan", _reply())
        model_manager = _reply()

        assert other.list_sessions() == []
        assert other.get_session(sid) is None
        with pytest.raises(ValueError, match="not found"):
            other.get_history(sid)
        with pytest.raises(ValueError, match="not found"):
            other.send_message(sid, "hello", model_manager)
        with pytest.raises(ValueError, match="not found"):
            other.mark_private(sid)
        with pytest.raises(ValueError, match="not found"):
            other.end_session(sid)

        model_manager.generate_content.assert_not_called()
        assert [s["session_id"] for s in here.list_sessions()] == [sid]
        assert len(here.get_history(sid)) == 2

    def test_entries_without_a_folder_stay_reachable_from_every_folder(self, tmp_path):
        storage = tmp_path / "sessions.json"
        _legacy_store(storage)
        here = SessionManager(storage_path=storage, project_dir="/work/a")
        other = SessionManager(storage_path=storage, project_dir="/work/b")

        here.send_message("sess_old", "hello", _reply())

        # Continuing it does not claim it for the folder that continued it
        assert [s["session_id"] for s in other.list_sessions()] == ["sess_old"]
        assert len(other.get_history("sess_old")) == 2
        assert other.end_session("sess_old") == "Session sess_old ended"

    def test_all_projects_switch_reaches_every_folder(self, tmp_path):
        here, _other = self._two_folders(tmp_path)
        sid = here.create_session(model="test-model")
        everywhere = SessionManager(
            storage_path=tmp_path / "sessions.json", project_dir="/work/c", all_projects=True
        )

        assert [s["session_id"] for s in everywhere.list_sessions()] == [sid]
        assert everywhere.get_session(sid) is not None

    def test_manager_without_a_folder_sees_everything(self, tmp_path):
        here, _other = self._two_folders(tmp_path)
        sid = here.create_session(model="test-model")

        unscoped = SessionManager(storage_path=tmp_path / "sessions.json")

        assert unscoped.get_session(sid) is not None

    def test_stats_count_this_folder_and_the_shared_store(self, tmp_path):
        here, other = self._two_folders(tmp_path)
        here.create_session(model="test-model")
        other.create_session(model="test-model")
        other.create_session(model="test-model")

        stats = here.get_stats()

        assert stats["active_sessions"] == 3  # the cap is shared
        assert stats["visible_sessions"] == 1

    def test_a_non_string_folder_is_read_as_none(self, tmp_path):
        storage = tmp_path / "sessions.json"
        _legacy_store(storage)
        data = json.loads(storage.read_text(encoding="utf-8"))
        data["sessions"]["sess_old"]["project_dir"] = 7
        storage.write_text(json.dumps(data), encoding="utf-8")

        mgr = SessionManager(storage_path=storage, project_dir="/work/a")

        assert mgr.get_session("sess_old").project_dir is None


class TestSessionManagerUnsavedReplies:
    """The caller is told when a reply did not reach the store."""

    def test_saved_reply_has_no_note(self, tmp_path):
        mgr = SessionManager(storage_path=tmp_path / "sessions.json")
        sid = mgr.create_session(model="test-model")

        _text, label = mgr.send_message(sid, "hello", _reply())

        assert label == "test-model"

    def test_failed_save_is_said_in_the_label(self, tmp_path, monkeypatch):
        mgr = SessionManager(storage_path=tmp_path / "sessions.json")
        sid = mgr.create_session(model="test-model")
        monkeypatch.setattr(mgr, "_save_to_disk_locked", lambda: False)

        text, label = mgr.send_message(sid, "hello", _reply())

        assert text == "answer"
        assert label.startswith("test-model · ")
        assert "not saved" in label

    def test_reply_to_a_conversation_removed_meanwhile_is_said_in_the_label(self, tmp_path):
        storage = tmp_path / "sessions.json"
        mgr = SessionManager(storage_path=storage)
        elsewhere = SessionManager(storage_path=storage)
        sid = mgr.create_session(model="test-model")
        model_manager = Mock()

        def end_it_meanwhile(*_args, **_kwargs):
            elsewhere.end_session(sid)
            return "answer", "test-model"

        model_manager.generate_content.side_effect = end_it_meanwhile

        text, label = mgr.send_message(sid, "hello", model_manager)

        assert text == "answer"
        assert "not saved" in label
        assert mgr.get_session(sid) is None

    def test_end_session_says_when_the_store_was_not_written(self, tmp_path, monkeypatch):
        mgr = SessionManager(storage_path=tmp_path / "sessions.json")
        sid = mgr.create_session(model="test-model")
        monkeypatch.setattr(mgr, "_save_to_disk_locked", lambda: False)

        message = mgr.end_session(sid)

        assert message.startswith(f"Session {sid} ended")
        assert "could not be written" in message

    def test_non_positive_history_limit_is_refused(self, tmp_path):
        mgr = SessionManager(storage_path=tmp_path / "sessions.json")
        sid = mgr.create_session(model="test-model")
        mgr.send_message(sid, "hello", _reply())
        mgr.send_message(sid, "again", _reply())

        for bad in (0, -1, True, "2"):
            with pytest.raises(ValueError, match="limit must be a positive integer"):
                mgr.get_history(sid, limit=bad)
        assert [t["content"] for t in mgr.get_history(sid, limit=1)] == ["answer"]
        assert len(mgr.get_history(sid)) == 4
