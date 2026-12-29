"""What an idea is, and what its page is called.

Why it is built this way: the ledger holds runs, and the owner thinks in scripts. An idea is the
rows that share one `script_hash` (their run-pin hash, which leaves out the `# run:` line, so a
change of market does not split an idea). It is named by the first 8 hex digits of that hash.
Its page is named by the market and the script's first comment, because the list of pages shows only
the start of a name and the digits say nothing to the owner; the first day follows. The scripts of
the library have no comment, and one would give them another hash, so their idea is looked up by its
runs in the file of tried ideas.
An idea the owner saved has the owner's name and its own page (`alpha_terminal.ideas.saved`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lse_terminal.backtest.contract import parse_run_pin

from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.ideas.library import LibraryError, load_records
from alpha_terminal.ideas.shelf import load_shelf
from alpha_terminal.ideas.tried import IdeaNotesError, read_tried
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import cut

ACTIVE = 1
STATUS_WORDS = {ACTIVE: "active"}
KINDS = ("run", "montecarlo", "walkforward")
_HASH_DIGITS = 8
_NAME_CHARS = 40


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


def _first_comment(rows: Sequence[Mapping]) -> str:
    """The first comment line of the idea's script that says something; "" when there is none."""
    # The rows of an idea hold one script; a run made before scripts were stored has none.
    sha = next((row["script_sha256"] for row in rows if row.get("script_sha256")), "")
    try:
        lines = load_script(sha).splitlines()
    except RunStoreError:
        return ""
    comments = (
        line.strip().lstrip("#").strip()
        for line in lines
        if line.lstrip().startswith("#") and parse_run_pin(line) is None
    )
    return next((said for said in comments if any(map(str.isalnum, said))), "")


def tried_names() -> dict[int, str]:
    """The name of the library's or the shelf's idea of each run that was made by its name.

    Read once for many pages. It only makes a name better, so a file that cannot be read gives none.
    """
    try:
        notes = read_tried()
    except IdeaNotesError:
        return {}
    if not notes:
        return {}
    try:
        records = load_records("all")
    except LibraryError:
        records = []
    names = {record.id: record.name for record in [*records, *load_shelf().ideas]}
    found: dict[int, str] = {}
    for record_id, runs in notes.items():
        name = names.get(record_id) or record_id.replace("-", " ")
        for run in runs if isinstance(runs, list) else ():
            number = run.get("run") if isinstance(run, dict) else None
            if isinstance(number, int):
                found.setdefault(number, name)
    return found


def said_name(rows: Sequence[Mapping], tried: Mapping[int, str]) -> str:
    """The first comment of the script of these rows, else its idea in `tried_names`, else ""."""
    runs = sorted(row["run_index"] for row in rows if row.get("run_index") in tried)
    return _first_comment(rows) or (tried[runs[0]] if runs else "")


def page_name(
    idea: str, rows: Sequence[Mapping], copy: int = 1, tried: Mapping[int, str] | None = None
) -> str:
    """`copy` above 1 names a later page of the same idea: the owner kept the earlier one.

    `tried` is what `tried_names` gives.
    """
    if not idea.startswith("script-") or not rows:
        return f"{idea} report" + (f" {copy}" if copy > 1 else "")
    symbol, frame = market_parts(rows[0])
    market = " ".join(part for part in (symbol, frame) if part)
    first_day = str(rows[0].get("recorded_at") or "")[:10] or "unknown day"
    name = cut(f"{market}: {said_name(rows, tried or {}) or idea.replace('-', ' ')}", _NAME_CHARS)
    return f"{name} ({first_day}{f', page {copy}' if copy > 1 else ''})"
