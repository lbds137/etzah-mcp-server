"""The public docs name every tool and every setting the code has."""

import re
from pathlib import Path

from etzah.main import EtzahMCPServer

REPO = Path(__file__).resolve().parents[2]
SETTING = re.compile(r"\bETZAH_[A-Z_]+\b")


def test_readme_tables_list_exactly_the_registered_tools():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Available Tools", 1)[1].split("\n## ", 1)[0]
    listed = re.findall(r"^\| `([a-z_]+)` \|", section, re.MULTILINE)

    server = EtzahMCPServer()
    registered = [t["name"] for t in server.tool_registry.get_mcp_tool_definitions()]

    assert sorted(listed) == sorted(registered)


def test_configuration_page_names_every_setting_and_no_other():
    sources = [*(REPO / "src").rglob("*.py"), REPO / "launcher.py", REPO / "scripts/install.sh"]
    read = {name for f in sources for name in SETTING.findall(f.read_text(encoding="utf-8"))}
    page = (REPO / "docs/configuration.md").read_text(encoding="utf-8")

    assert "ETZAH_DEFAULT_MODEL" in read
    assert set(SETTING.findall(page)) == read
