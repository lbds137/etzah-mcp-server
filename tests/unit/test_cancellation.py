"""Cancelling a request: who gets a reply, and that the work behind it really ends."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest
from model_api import model_api

from etzah.cancellation import (
    CallCancelled,
    CancelToken,
    abortable_http_client,
    cancellable,
    check_cancelled,
    run_abortable,
)
from etzah.core.observability import tool_call_trace
from etzah.json_rpc import JsonRpcServer, create_result_response
from etzah.manager import ModelManager
from etzah.providers import LLMProviderError
from etzah.providers.cli_sub import _run_isolated_subprocess
from etzah.providers.openrouter import OpenRouterProvider
from etzah.providers.zai import ZaiCodingProvider
from etzah.services.session_manager import SessionManager
from etzah.tools.conversation import StartConversationTool
from etzah.tools.debate import DebateTool

WAIT = 10.0


def request(request_id, method="work"):
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method})


def cancel(request_id):
    params = {"requestId": request_id, "reason": "changed my mind"}
    return json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": params})


class Client:
    """Feeds a JsonRpcServer line by line and collects what it writes."""

    def __init__(self):
        self.server = JsonRpcServer("test")
        self.replies = []
        self.server._write_message = self.replies.append
        self.server.register_handler("ping", lambda rid, _: create_result_response(rid, {}))

    def run(self, *steps):
        """Send lines; a callable step runs between two reads. Then stdin ends."""
        lines = iter(steps)

        def read():
            for step in lines:
                if isinstance(step, str):
                    return step
                step()
            return None

        self.server._read_message = read
        self.server.run()
        return [reply["id"] for reply in self.replies]

    def until_replies(self, count):
        """A step that keeps stdin open until this many replies are out."""

        def wait():
            deadline = time.monotonic() + WAIT
            while len(self.replies) < count and time.monotonic() < deadline:
                time.sleep(0.005)

        return wait


@pytest.fixture
def client():
    return Client()


class TestWhoGetsAReply:
    def _blocking_work(self, client):
        """A handler that runs until its request is cancelled."""
        started = threading.Event()
        ended = []

        def work(rid, _):
            started.set()
            try:
                run_abortable(lambda: threading.Event().wait(WAIT))
            except CallCancelled:
                ended.append(rid)
                raise
            return create_result_response(rid, {})

        client.server.register_handler("work", work)
        return started, ended

    def test_a_cancelled_call_ends_and_the_next_message_is_served(self, client):
        started, ended = self._blocking_work(client)
        began = time.monotonic()

        answered = client.run(request(1), lambda: started.wait(WAIT), cancel(1), request(2, "ping"))

        assert answered == [2]
        assert ended == [1]
        assert time.monotonic() - began < WAIT / 2

    def test_a_queued_request_that_is_cancelled_never_runs(self, client):
        started, ended = self._blocking_work(client)
        ran = []
        client.server.register_handler("queued", lambda rid, _: ran.append(rid))

        answered = client.run(
            request(1),
            lambda: started.wait(WAIT),
            request(2, "queued"),
            request(3, "ping"),
            cancel(2),
            cancel(1),
        )

        assert answered == [3]
        assert ran == []

    def test_a_cancel_just_before_the_reply_wins(self, client):
        """The handler is done, its reply is not written yet: no reply goes out."""

        def work(rid, _):
            client.server._receive(cancel(rid))
            return create_result_response(rid, {})

        client.server.register_handler("work", work)

        assert client.run(request(1), request(2, "ping")) == [2]

    def test_a_cancel_just_after_the_reply_is_ignored(self, client):
        """The reply is being written: it goes out once, and the server goes on."""

        def write(message):
            if message["id"] == 1:
                client.server._receive(cancel(1))
            client.replies.append(message)

        client.server._write_message = write

        assert client.run(request(1, "ping"), request(2, "ping")) == [1, 2]

    def test_cancel_and_reply_racing_leave_at_most_one_outcome(self, client):
        """Many real races: each request is either answered once or cancelled."""
        cancelled = []
        real_cancel = CancelToken.cancel

        def count(token):
            cancelled.append(token)
            real_cancel(token)

        lines = [line for i in range(300) for line in (request(i, "ping"), cancel(i))]
        with patch.object(CancelToken, "cancel", count):
            answered = client.run(*lines, request("end", "ping"))

        assert len(answered) == len(set(answered))
        # "end" may still be open when stdin ends, which throws its switch too
        assert 300 <= len(cancelled) + len(answered) - 1 <= 301
        assert answered[-1] == "end"

    @pytest.mark.parametrize(
        "line",
        [
            cancel(99),
            cancel("1"),  # not the request with the number 1
            cancel(True),
            cancel(None),
            cancel([1]),
            '{"jsonrpc":"2.0","method":"notifications/cancelled"}',
            '{"jsonrpc":"2.0","method":"notifications/cancelled","params":[1]}',
        ],
    )
    def test_a_cancel_that_names_no_open_request_is_ignored(self, client, line):
        def work(rid, _):
            client.server._receive(line)
            check_cancelled()
            return create_result_response(rid, {})

        client.server.register_handler("work", work)

        steps = (request(1), request(2, "ping"), client.until_replies(2))
        assert client.run(*steps) == [1, 2]

    def test_initialize_cannot_be_cancelled(self, client):
        def initialize(rid, _):
            client.server._receive(cancel(rid))
            check_cancelled()
            return create_result_response(rid, {})

        client.server.register_handler("initialize", initialize)

        assert client.run(request(1, "initialize"), client.until_replies(1)) == [1]

    def test_an_id_used_again_after_a_cancel_gets_its_own_reply(self, client):
        started, _ = self._blocking_work(client)

        client.run(request(1), lambda: started.wait(WAIT), cancel(1), request(1, "ping"))

        assert client.replies == [create_result_response(1, {})]

    def test_end_of_input_stops_a_call_and_answers_what_needs_no_model(self, client):
        started, ended = self._blocking_work(client)

        answered = client.run(request(1), lambda: started.wait(WAIT), request(2, "ping"))

        assert answered == [2]
        assert ended == [1]


class TestRunAbortable:
    def test_without_a_token_the_call_runs_in_place(self):
        assert run_abortable(threading.current_thread) is threading.current_thread()

    def test_value_and_error_come_through(self):
        def fail():
            raise KeyError("x")

        with cancellable(CancelToken()):
            assert run_abortable(lambda: 7) == 7
            with pytest.raises(KeyError):
                run_abortable(fail)

    def test_nothing_starts_after_a_cancel(self):
        token = CancelToken()
        token.cancel()
        ran = []
        with cancellable(token), pytest.raises(CallCancelled):
            run_abortable(lambda: ran.append(1))
        assert ran == []


@pytest.mark.skipif(sys.platform == "win32", reason="process groups")
class TestLocalCli:
    def _alive(self, pid):
        try:
            with open(f"/proc/{pid}/stat") as stat:
                return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    def test_a_cancel_kills_the_cli_and_its_children_and_nothing_else(self, tmp_path):
        pids = tmp_path / "pids"
        bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)
        token = CancelToken()

        def cancel_once_running():
            deadline = time.monotonic() + WAIT
            while time.monotonic() < deadline:
                if pids.exists() and len(pids.read_text().split()) == 2:
                    break
                time.sleep(0.02)
            token.cancel()

        canceller = threading.Thread(target=cancel_once_running)
        canceller.start()
        script = f"sleep 60 & echo $$ $! > {pids}; wait"
        try:
            with cancellable(token), pytest.raises(CallCancelled):
                _run_isolated_subprocess(["sh", "-c", script], input_text="hi", timeout=30)
            canceller.join()

            cli, child = (int(pid) for pid in pids.read_text().split())
            deadline = time.monotonic() + WAIT
            while (self._alive(cli) or self._alive(child)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not self._alive(cli)
            assert not self._alive(child)
            assert bystander.poll() is None
        finally:
            os.kill(bystander.pid, signal.SIGKILL)
            bystander.wait()

    def test_a_long_prompt_reaches_a_slow_cli_whole(self):
        """More than a pipe holds, and a reader slower than the cancel check."""
        prompt = "ü" * 300_000
        with cancellable(CancelToken()):
            done = _run_isolated_subprocess(
                ["sh", "-c", "sleep 0.4; cat"], input_text=prompt, timeout=30
            )
        assert done.stdout == prompt

    def test_the_time_limit_still_holds(self):
        with cancellable(CancelToken()), pytest.raises(subprocess.TimeoutExpired):
            _run_isolated_subprocess(["sleep", "30"], timeout=0.3)

    def test_a_cli_that_does_not_read_its_input_still_answers(self):
        with cancellable(CancelToken()):
            done = _run_isolated_subprocess(
                ["sh", "-c", "exec <&-; echo ok"], input_text="x" * 300_000, timeout=30
            )
        assert done.stdout == "ok\n"


class TestStateAfterACancel:
    def test_a_cancelled_plan_call_is_not_sent_to_openrouter(self):
        with (
            patch.dict(os.environ, {"ZAI_CODING_API_KEY": "zai-key"}),
            patch("etzah.manager.ZaiCodingProvider") as zai,
            patch("etzah.manager.OpenRouterProvider") as openrouter,
        ):
            zai.return_value.resolve.return_value = "glm-5.3"
            zai.return_value.generate.side_effect = CallCancelled
            manager = ModelManager(api_key="or-key")
            with tool_call_trace() as trace, pytest.raises(CallCancelled):
                manager.generate_content("Hi", model="z-ai/glm-5.3")

        openrouter.return_value.generate.assert_not_called()
        assert (manager.failed_calls, manager.successful_calls) == (1, 0)
        assert [r.error_type for r in trace.snapshot()] == ["CallCancelled"]

    def test_an_ordinary_failure_of_the_same_call_does_fall_back(self):
        """The control for the test above."""
        with (
            patch.dict(os.environ, {"ZAI_CODING_API_KEY": "zai-key"}),
            patch("etzah.manager.ZaiCodingProvider") as zai,
            patch("etzah.manager.OpenRouterProvider") as openrouter,
        ):
            zai.return_value.resolve.return_value = "glm-5.3"
            zai.return_value.generate.side_effect = LLMProviderError("busy")
            openrouter.return_value.generate.side_effect = LLMProviderError("down")
            manager = ModelManager(api_key="or-key")
            with pytest.raises(LLMProviderError):
                manager.generate_content("Hi", model="z-ai/glm-5.3")

        openrouter.return_value.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_cancelled_first_message_leaves_no_conversation(self, tmp_path):
        """The client never gets the reply that names the session."""
        sessions = SessionManager(storage_path=tmp_path / "sessions.json")
        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=sessions),
            patch("etzah.tools.conversation.get_model_manager") as manager,
        ):
            manager.return_value.generate_content.side_effect = CallCancelled
            with pytest.raises(CallCancelled):
                await StartConversationTool().execute(
                    {"model": "openai/gpt-6-sol", "initial_message": "Hi"}
                )

        assert sessions.sessions == {}

    def test_a_cancelled_message_leaves_the_conversation_as_it_was(self, tmp_path):
        sessions = SessionManager(storage_path=tmp_path / "sessions.json")
        session_id = sessions.create_session(model="openai/gpt-6-sol")
        with patch("etzah.manager.ModelManager") as manager:
            manager.generate_content.return_value = ("Hello", "m")
            sessions.send_message(session_id, "one", manager)
            manager.generate_content.side_effect = CallCancelled
            with pytest.raises(CallCancelled):
                sessions.send_message(session_id, "two", manager)

        stored = SessionManager(storage_path=tmp_path / "sessions.json").sessions[session_id]
        assert [turn.content for turn in stored.turns] == ["one", "Hello"]


class TestRemoteCall:
    """The real SDK clients against a model API on this machine."""

    @pytest.fixture
    def api(self):
        with model_api() as api, patch("etzah.providers.openrouter.OPENROUTER_BASE_URL", api.url):
            yield api

    def _start(self, generate, prompt, token):
        """Make the call on a thread of its own; its outcome lands in the list."""
        outcome = []

        def work():
            with cancellable(token):
                try:
                    outcome.append(generate(prompt).content)
                except BaseException as e:
                    outcome.append(type(e))

        thread = threading.Thread(target=work)
        thread.start()
        return thread, outcome

    def test_a_cancel_closes_the_connection_and_nothing_is_sent_again(self, api, caplog):
        provider = OpenRouterProvider(api_key="test-key")
        token = CancelToken()
        thread, outcome = self._start(provider.generate, "one", token)
        assert api.wait_for(lambda: api.requests)

        token.cancel()
        thread.join(WAIT)

        assert outcome == [CallCancelled]
        assert api.wait_for(lambda: api.hung_up == ["one"])
        assert not api.wait_for(lambda: len(api.requests) > 1, timeout=1.5)
        assert "it may still be billed" in caplog.text

    def test_a_cancel_leaves_another_call_of_the_same_client_alone(self, api):
        provider = OpenRouterProvider(api_key="test-key")
        first, second = CancelToken(), CancelToken()
        cancelled, cancelled_outcome = self._start(provider.generate, "one", first)
        other, other_outcome = self._start(provider.generate, "two", second)
        assert api.wait_for(lambda: len(api.requests) == 2)

        first.cancel()
        cancelled.join(WAIT)
        assert api.wait_for(lambda: api.hung_up == ["one"])
        api.answer.set()
        other.join(WAIT)

        assert cancelled_outcome == [CallCancelled]
        assert other_outcome == ["the answer"]
        assert api.hung_up == ["one"]

    def test_a_call_cancelled_before_it_connects_sends_nothing(self, api):
        """The cancel lands after the call began, before there is a connection to close."""
        token = CancelToken()
        client = abortable_http_client()
        client.event_hooks["request"].append(lambda _: token.cancel())
        with (
            patch("etzah.providers.openrouter.abortable_http_client", return_value=client),
            cancellable(token),
            pytest.raises(CallCancelled),
        ):
            OpenRouterProvider(api_key="test-key").generate("one")

        assert not api.wait_for(lambda: api.requests, timeout=0.5)

    def test_a_cancel_ends_a_plan_reply_in_the_middle_of_its_stream(self):
        with (
            model_api(stream_start=True) as api,
            patch("etzah.providers.zai.ZAI_CODING_BASE_URL", api.url),
        ):
            provider = ZaiCodingProvider(api_key="test-key")
            token = CancelToken()
            thread, outcome = self._start(
                lambda prompt: provider.generate(prompt, model="glm-5.3"), "one", token
            )
            assert api.wait_for(lambda: api.requests)

            token.cancel()
            thread.join(WAIT)

            assert outcome == [CallCancelled]
            assert api.wait_for(lambda: api.hung_up == ["one"])

    def test_a_cancel_ends_every_call_of_a_debate(self, api):
        """Its debaters run at the same time, on threads of their own."""
        manager = ModelManager(api_key="test-key")
        token = CancelToken()
        records = []

        def debate(topic):
            arguments = {"topic": topic, "models": ["a/one", "b/two", "c/three"]}
            with (
                patch("etzah.tools.debate.get_model_manager", return_value=manager),
                tool_call_trace() as trace,
            ):
                try:
                    return asyncio.run(DebateTool().execute(arguments))
                finally:
                    records.extend(trace.snapshot())

        thread, outcome = self._start(debate, "Tabs or spaces", token)
        assert api.wait_for(lambda: len(api.requests) == 3)
        token.cancel()
        thread.join(WAIT)

        assert outcome == [CallCancelled]
        assert api.wait_for(lambda: len(api.hung_up) == 3)
        assert [r.error_type for r in records] == ["CallCancelled"] * 3
