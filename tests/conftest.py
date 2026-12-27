"""Pytest configuration for PyCharm compatibility"""

import atexit
import io
import sys
from pathlib import Path

import pytest

# Add the project root and src directory to Python path so tests can import properly
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# Store the original stdout/stderr
_original_stdout = sys.stdout
_original_stderr = sys.stderr


def ensure_valid_streams():
    """Ensure stdout/stderr are valid file objects"""
    # If stdout is closed or invalid, replace with a StringIO
    try:
        sys.stdout.write("")
    except (ValueError, AttributeError):
        sys.stdout = _original_stdout if _original_stdout else io.StringIO()

    try:
        sys.stderr.write("")
    except (ValueError, AttributeError):
        sys.stderr = _original_stderr if _original_stderr else io.StringIO()


# Register cleanup to run at exit
atexit.register(ensure_valid_streams)


def pytest_configure(config):
    """Configure pytest for PyCharm compatibility"""
    # Ensure streams are valid at start
    ensure_valid_streams()


def pytest_unconfigure(config):
    """Ensure streams are valid at end"""
    ensure_valid_streams()


@pytest.fixture(autouse=True)
def _isolate_session_storage(monkeypatch):
    """Prevent tests from reading or mutating the live sessions.json store."""
    import etzah.tools.conversation as conv_module

    monkeypatch.setenv("ETZAH_SESSIONS_FILE", "")
    conv_module._session_manager = None
    yield
    conv_module._session_manager = None


_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """A test whose stub misses must fail here, not call a real provider.

    Name lookups and connections to anything but this machine raise.
    """
    import socket

    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def refuse(target):
        raise RuntimeError(f"a test tried to reach the network: {target!r}")

    def connect(self, address, *args):
        if isinstance(address, tuple) and address[0] not in _LOCAL_HOSTS:
            refuse(address)
        return real_connect(self, address, *args)

    def getaddrinfo(host, *args, **kwargs):
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        if host not in _LOCAL_HOSTS:
            refuse(host)
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
