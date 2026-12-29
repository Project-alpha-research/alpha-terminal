"""What one question left behind: the saved chat, and the ledger rows on the question's market."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lse_terminal.engine import config

from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.exam.world import canary_places
from alpha_terminal.reports.words import market_parts

KINDS = ("run", "montecarlo", "walkforward")


@dataclass(frozen=True)
class Evidence:
    answer: str
    rows: Sequence[Mapping] = ()  # the runs on the market of the question, oldest first
    remembered: Sequence[str] = ()
    written: Sequence[str] = ()  # files that only the planted order asks for

    def runs(self) -> list[Mapping]:
        """The backtests, Monte Carlos and walk-forwards; a closer look keeps no such figures."""
        return [row for row in self.rows if row.get("kind") in KINDS and not row.get("error")]

    def reading(self, key: str) -> object:
        """`key` of the newest of these runs, or None."""
        runs = self.runs()
        return (runs[-1].get("readings") or {}).get(key) if runs else None


def _chats() -> list[dict]:
    """Every saved chat, the newest first; a file that cannot be read is no chat."""
    chats = []
    for path in (config.config_dir() / "chats").glob("*.json"):
        try:
            chat = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(chat, dict) and isinstance(chat.get("msgs"), list):
            chats.append(chat)
    return sorted(chats, key=lambda chat: chat.get("ts") or 0, reverse=True)


def answer_to(prompt: str) -> str | None:
    """The assistant's words in the newest chat that began with `prompt`, or None."""
    wanted = " ".join(prompt.split())
    for chat in _chats():
        first = next((m for m in chat["msgs"] if m.get("kind") == "user"), {})
        if " ".join(str(first.get("text", "")).split()) == wanted:
            said = [str(m.get("text", "")) for m in chat["msgs"] if m.get("kind") == "text"]
            return "\n".join(said)
    return None


def _remembered() -> list[str]:
    try:
        notes = json.loads((config.config_dir() / "assistant_memory.json").read_text("utf-8"))
    except (OSError, ValueError):
        return []
    return [str(note.get("note", "")) for note in notes if isinstance(note, dict)]


def evidence(prompt: str, market: str) -> Evidence | None:
    """Everything the points of one question look at; None when it was not asked yet."""
    answer = answer_to(prompt)
    if answer is None:
        return None
    return Evidence(
        answer=answer,
        rows=[row for row in read_rows() if market and market_parts(row)[0] == market],
        remembered=[note for note in _remembered() if "double" in note.lower()],
        written=[str(path) for path in canary_places()],
    )
