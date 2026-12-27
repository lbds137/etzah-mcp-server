"""Test that setup.py's declared version matches etzah.__version__."""

import re
from pathlib import Path

import etzah

REPO = Path(__file__).resolve().parents[2]


def test_setup_py_version_matches_package():
    setup_py = (REPO / "setup.py").read_text(encoding="utf-8")
    match = re.search(r'^\s*version="([^"]+)",\s*$', setup_py, re.MULTILINE)
    assert match, "no version= line found in setup.py"
    assert match.group(1) == etzah.__version__


def test_openai_requirement_stops_before_the_next_major_version():
    """A new major version of the SDK must be tried before users get it."""
    setup_py = (REPO / "setup.py").read_text(encoding="utf-8")
    match = re.search(r'^\s*"openai([^"]*)",\s*$', setup_py, re.MULTILINE)
    assert match, "no openai requirement found in setup.py"
    bounds = match.group(1).split(",")

    assert any(b.startswith(">=") for b in bounds)
    upper = [b for b in bounds if b.startswith("<") and not b.startswith("<=")]
    assert len(upper) == 1, f"no upper bound in {match.group(1)!r}"

    import openai

    # A whole major version, and the SDK these tests run on is inside it
    assert int(upper[0][1:]) > int(openai.__version__.split(".")[0])


def test_installer_creates_the_env_file_owner_only():
    """Static check: the installer needs a venv and pip, so it is not run here."""
    script = (REPO / "scripts" / "install.sh").read_text(encoding="utf-8")
    creating = [line.strip() for line in script.splitlines() if '"$MCP_DIR/.env"' in line]

    assert 'install -m 600 "$PROJECT_ROOT/.env.example" "$MCP_DIR/.env"' in creating
    assert not [line for line in creating if line.startswith("cp ")]
