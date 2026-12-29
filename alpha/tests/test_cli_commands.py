"""The table of commands of `alpha-terminal`: what each of them does when no terminal answers."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from alpha_terminal import cli
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.terminal_api import TerminalApi

NOWHERE = "http://127.0.0.1:9"
SAID = (
    f"ALPHA Terminal does not answer at {NOWHERE}. "
    "Start it with alpha-terminal, then run this command again.\n"
)
PAGE = """id = "teacher"
name = "Teacher"
teaches = ["A made-up lesson."]
how_sure = "Read twice."
corrected = [{ claim = "Gaps always fill.", correct = "Some gaps stay open." }]
gaps = ["No exit is stated."]
sources = ["A made-up book"]
"""
ASKING = [command.name for command in cli.COMMANDS if cli.URL in command.arguments]


def test_the_commands_that_ask_the_terminal_are_known() -> None:
    known = {"seed-home", "seed-rules", "seed-library", "add-shelf", "scan", "runs-table", "report"}
    assert known <= set(ASKING)


@pytest.mark.parametrize("name", ASKING)
def test_without_a_terminal_a_command_says_one_sentence_and_closes_its_client(
    name: str, tmp_path: Path, state: Path, f10, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    # An empty ledger or shelf folder would end a command before it asks the terminal.
    AlphaEngine().run("trades = []", f10(), "AAPL", "1d")
    (tmp_path / "mine" / "creators").mkdir(parents=True)
    (tmp_path / "mine" / "creators" / "teacher.toml").write_text(PAGE)
    inputs = {"add-shelf": [str(tmp_path / "mine")]}
    asked: list[str] = []
    client = httpx.Client(base_url=NOWHERE)

    def terminal(url: str) -> TerminalApi:
        asked.append(url)
        return TerminalApi(client=client)

    monkeypatch.setattr(cli, "TerminalApi", terminal)
    monkeypatch.setattr(cli, "_enable_user_packages", lambda system: None)
    capsys.readouterr()

    assert cli.main([name, *inputs.get(name, []), "--url", NOWHERE]) == 1

    told = capsys.readouterr()
    assert (told.out, told.err) == ("", SAID)
    assert asked == [NOWHERE]
    assert client.is_closed
