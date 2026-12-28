"""The words RD-Agent's loop starts with: the user's theme, then what was handed over.

`agent.start` writes `handover.txt` once, before the first run. This module imports no RD-Agent, so
a test can read what the loop is told.
"""

from __future__ import annotations

from pathlib import Path


def instruction(job_folder: Path, theme: str) -> str:
    said = f"The research theme of the user: {theme}"
    given = job_folder / "handover.txt"
    return f"{said}\n\n{given.read_text(encoding='utf-8')}" if given.exists() else said
