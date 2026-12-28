"""A stand-in for a model API on this machine: it takes a request and answers when told to."""

import json
import socket
import threading
from contextlib import contextmanager

REPLY = {
    "id": "gen-1",
    "object": "chat.completion",
    "created": 1,
    "model": "test/model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "the answer"},
            "finish_reason": "stop",
        }
    ],
}


class ModelApi:
    """Accepts connections; each request waits for `answer` before it gets REPLY."""

    def __init__(self, stream_start=False):
        self.answer = threading.Event()
        self.requests = []  # the prompt text of each request that arrived whole
        self.hung_up = []  # the prompts whose client closed before the answer
        self.changed = threading.Condition()
        self._stream_start = stream_start
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/v1"
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self):
        self.answer.set()
        self._listener.close()

    def wait_for(self, condition, timeout=20.0):
        """Whether condition() came true in time; checked on every change."""
        with self.changed:
            return self.changed.wait_for(condition, timeout)

    def _note(self, log, prompt):
        with self.changed:
            log.append(prompt)
            self.changed.notify_all()

    def _accept(self):
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        with connection, connection.makefile("rb") as lines:
            length = 0
            while (line := lines.readline()) not in (b"\r\n", b""):
                name, _, value = line.partition(b":")
                if name.lower() == b"content-length":
                    length = int(value)
            body = lines.read(length)
            if not body:
                return
            prompt = json.loads(body)["messages"][-1]["content"]
            if self._stream_start:
                chunk = {**REPLY, "object": "chat.completion.chunk"}
                chunk["choices"] = [{"index": 0, "delta": {"content": "the "}}]
                connection.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Connection: close\r\n\r\ndata: " + json.dumps(chunk).encode() + b"\n\n"
                )
            self._note(self.requests, prompt)
            connection.settimeout(0.02)
            while not self.answer.is_set():
                try:
                    if connection.recv(1) == b"":
                        self._note(self.hung_up, prompt)
                        return
                except TimeoutError:
                    continue
                except OSError:
                    self._note(self.hung_up, prompt)
                    return
            reply = json.dumps(REPLY).encode()
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                b"Content-Length: %d\r\n\r\n" % len(reply) + reply
            )


@contextmanager
def model_api(**options):
    api = ModelApi(**options)
    try:
        yield api
    finally:
        api.close()
