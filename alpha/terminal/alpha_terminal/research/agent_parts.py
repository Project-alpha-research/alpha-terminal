"""Which parts of RD-Agent are in use, which come later and which are left out, and why.

Why it is built this way: RD-Agent is a large project and only a part of it runs here. The list is a
file (`agent_parts.toml`) that ships with the product, so a change to a part changes one row, and
the owner reads the same words as whoever changes the code.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from alpha_terminal.research.agent_files import AgentError
from alpha_terminal.text import table

PARTS_FILE = Path(__file__).with_name("agent_parts.toml")
STATES = ("used", "later", "left out")


def load_parts() -> list[dict[str, str]]:
    rows = tomllib.loads(PARTS_FILE.read_text(encoding="utf-8"))["part"]
    for row in rows:
        if row["state"] not in STATES:
            raise AgentError(
                f'{PARTS_FILE.name}: "{row["state"]}" is not a state of {row["part"]}. Use one of: '
                f"{', '.join(STATES)}."
            )
    return rows


def parts() -> str:
    """The table of RD-Agent's parts.

    Example prompt: "Which parts of RD-Agent are in use, and what comes later?"
    """
    rows = [[row["part"], row["state"], row["why"]] for row in load_parts()]
    return "RD-Agent's parts in the research agent:\n" + table([["part", "state", "why"], *rows])
