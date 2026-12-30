"""Our README and the feature map name only what exists, and the README names every command.

Why it is built this way: a page about the product goes stale without a sound. What it says in code
marks can be looked up, so a test does that: a path must exist, a module must import, a command must
be one that `alpha-terminal --help` lists.
"""

from __future__ import annotations

import pkgutil
import re
from pathlib import Path

import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.cli import main

ALPHA = Path(__file__).resolve().parents[1]
DOCS = {name: (ALPHA / name).read_text(encoding="utf-8")
        for name in ("README.md", "docs/feature-map.md")}  # fmt: skip
# A name in code marks that looks like a path: it holds a slash, or ends as a file of ours does.
_PATH = re.compile(r"^\w[\w.-]*(?:/[\w.-]+)*/?$")
_ENDINGS = (".py", ".md", ".toml", ".lock", ".js", ".json", ".patch", "/")


def marked(text: str) -> list[str]:
    """What stands in code marks, outside the blocks of commands."""
    return re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))


def missing_paths(text: str, folder: Path) -> list[str]:
    """The paths of `text` that are in none of the places a reader would look."""
    places = (folder, ALPHA, ALPHA.parent, ALPHA / "terminal" / "alpha_terminal")
    named = [name for name in marked(text) if _PATH.match(name) and name.endswith(_ENDINGS)]
    return [name for name in named if not any((place / name).exists() for place in places)]


def missing_calls(text: str) -> list[str]:
    """The modules and functions of ours that `text` names and that are not there."""
    gone = []
    for name in re.findall(r"\balpha_terminal(?:\.\w+)+", text):
        try:
            pkgutil.resolve_name(name)
        except (ImportError, AttributeError):
            gone.append(name)
    return gone


def commands(capsys: pytest.CaptureFixture[str]) -> set[str]:
    with pytest.raises(SystemExit):
        main(["--help"])
    return set(re.search(r"\{([\w,-]+)\}", capsys.readouterr().out)[1].split(","))


@pytest.mark.parametrize("name", DOCS)
def test_every_path_and_call_of_a_page_exists(name: str) -> None:
    assert missing_paths(DOCS[name], (ALPHA / name).parent) == []
    assert missing_calls(DOCS[name]) == []


def test_a_path_or_a_call_that_is_gone_is_found() -> None:
    assert missing_paths("see `docs/gone.md` and `README.md`", ALPHA) == ["docs/gone.md"]
    said = "alpha_terminal.sweep.sweep and alpha_terminal.gone and alpha_terminal.sweep.gone"
    assert missing_calls(said) == ["alpha_terminal.gone", "alpha_terminal.sweep.gone"]


def test_the_readme_names_every_command_and_no_other(capsys: pytest.CaptureFixture[str]) -> None:
    named = set(re.findall(r"^uv run --project alpha alpha-terminal ([a-z][\w-]*)",
                           DOCS["README.md"], re.MULTILINE))  # fmt: skip
    assert named == commands(capsys)


def test_every_folder_of_ours_has_its_line_in_the_readme() -> None:
    folders = {path.name for path in ALPHA.iterdir() if path.is_dir() and path.name[0] not in "._"}
    lines = [line for line in DOCS["README.md"].splitlines() if line.startswith("| `")]
    assert {name for name in folders if not any(f"`{name}/" in line for line in lines)} == set()


def test_nothing_that_is_left_out_stands_in_the_list_of_tools() -> None:
    """The map lists what is not built, each by its short name; a tool of that name is built."""
    left_out = set(re.findall(r"^[|-] *`([a-z][\w-]*)`", DOCS["docs/feature-map.md"], re.MULTILINE))
    assert left_out, "the map lists nothing that is left out"
    assert left_out & {tool.id for tool in load_tools()} == set()
