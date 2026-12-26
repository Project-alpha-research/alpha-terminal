"""What an idea is, and what its page is called.

Why it is built this way: the ledger holds runs, and the owner thinks in scripts. An idea is the
rows that share one `script_hash` (their run-pin hash, which leaves out the `# run:` line, so a
change of market does not split an idea). It is named by the first 8 hex digits of that hash,
and the page name adds the market and the first day so that an unnamed script still says what it is.
An idea the owner saved has the owner's name and its own page (`alpha_terminal.ideas.saved`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.reports.words import market_parts

ACTIVE = 1
STATUS_WORDS = {ACTIVE: "active"}
KINDS = ("run", "montecarlo", "walkforward")
_HASH_DIGITS = 8


def idea_of(row: Mapping) -> str:
    name = row.get("idea")
    if isinstance(name, str) and name:
        return name
    script = row.get("script_hash")
    if isinstance(script, str) and script:
        return "script-" + script[:_HASH_DIGITS]
    return "script-unknown"


def group_ideas(rows: Sequence[Mapping]) -> dict[str, list[dict]]:
    """The engine's runs by idea, in ledger order; ideas in the order of their first run."""
    ideas: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("source") == "engine" and row.get("kind") in KINDS:
            ideas.setdefault(idea_of(row), []).append(dict(row))
    return ideas


def page_name(idea: str, rows: Sequence[Mapping], copy: int = 1) -> str:
    """`copy` above 1 names a later page of the same idea: the owner kept the earlier one."""
    name = f"{idea} report" + (f" {copy}" if copy > 1 else "")
    if not idea.startswith("script-") or not rows:
        return name
    symbol, frame = market_parts(rows[0])
    market = " ".join(part for part in (symbol, frame) if part)
    first_day = str(rows[0].get("recorded_at") or "")[:10] or "unknown day"
    return f"{name} ({market}, first run {first_day})"
