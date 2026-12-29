"""An earlier test that a new ledger row repeats, and the words that name it.

Why it is built this way: `looks.write_look` asks here for every row it writes, so a kind of look
that is added later is known again without a line of its own. Two rows are the same test when their
look keys are equal. A look key holds all bars, though, so one new bar makes another key; a setup
is therefore also known by the days of its matches. Such a test is a new look at new bars and
counts as a try, and only its words name the older run.

A run of the engine is known by its script (`trials.repeated_run`). A new chat writes the script
anew, so `repeated_trades` asks next for an earlier run whose stored trades are the same.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import NamedTuple

from alpha_terminal.engine.ledger import _plain
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.trials import (
    LEAST_MATCHES,
    _compared,
    is_at_market,
    is_error,
    run_words,
    same_settings,
)
from alpha_terminal.text import day


class Repeat(NamedTuple):
    """What an answer says of the earlier run of the same test; empty when there is none."""

    run: int = 0  # the newest earlier run of the same test
    sentence: str = ""
    same_look: int = 0  # the newest run with an equal look key: one more adds no try

    def before(self, line: str) -> str:
        """The sentence, directly before the one that holds the new run number."""
        return f"{self.sentence} {line}".lstrip()

    def counted(self, run: int, line: str, more: str = "") -> str:
        """The same for a look that counts as a try: `line` says so, and is true of a new look
        only. `more` follows the run number in the sentence of a repeat."""
        if self.same_look:
            line = f"The same look as run {self.same_look}, so no new try (run {run}{more})."
        return self.before(line)


def find_repeat(rows: Sequence[Mapping], row: Mapping) -> Repeat:
    """The newest earlier run of the test that `row` is about to record."""

    def earlier() -> Iterator[Mapping]:
        market = row.get("market")
        return (old for old in reversed(rows) if is_at_market(old, market) and not is_error(old))

    key, kind = _compared(row.get("look_key")), row.get("kind")
    equal = [old for old in earlier() if key and _compared(old.get("look_key")) == key]
    same_look = equal[0]["run_index"] if equal else 0
    if same := next((old for old in equal if old.get("kind") == kind), None):
        said = f"The same test was made before: {run_words(same)}."
        return Repeat(same["run_index"], said, same_look)
    alike = (old for old in earlier() if old.get("kind") == kind and _same_matches(old, row))
    if same := next(alike, None):
        said = f"A test with the same matches and settings was made before: {run_words(same)}."
        return Repeat(same["run_index"], said, same_look)
    return Repeat(same_look=same_look)


def _same_matches(old: Mapping, new: Mapping) -> bool:
    """Whether two setups have equal settings, and equal matches on the days that both cover."""
    if not all(one.get("match_dates") and one.get("usable_from") for one in (old, new)):
        return False
    if _settings(old) != _settings(new):
        return False
    first = max(old["usable_from"], new["usable_from"])
    last = day(min(old["bars_to"], new["bars_to"]))
    shared = [[at for at in one["match_dates"] if first <= at <= last] for one in (old, new)]
    moved = ""
    if old["usable_from"] != new["usable_from"]:
        # A run of days that begins before the bars of one test has another first match there.
        moved = min((dates[0] for dates in shared if dates), default="")
    ours, theirs = ([at for at in dates if at > moved] for dates in shared)
    return len(ours) >= LEAST_MATCHES and ours == theirs


def _settings(row: Mapping) -> tuple:
    return (row.get("costs") or {}).get("pct"), _plain(row.get("options") or {})


def repeated_trades(
    rows: Sequence[Mapping], own: Mapping, trades: Sequence[Mapping]
) -> tuple[int, str]:
    """The newest earlier run with the settings and the trades of `own`, whatever its script, and
    the sentence that names it; 0 and "" for none.

    `own` is the ledger row that is about to be written, as far as it is known, and `trades` are
    those of its stored result.
    """
    if len(trades) < LEAST_MATCHES:
        return 0, ""
    for old in same_settings(rows, own):
        if old.get("result_sha256") == own["result_sha256"] or _same_trades(old, own, trades):
            said = f"A test with the same trades and settings was made before: {run_words(old)}."
            return old["run_index"], said
    return 0, ""


def _same_trades(old: Mapping, new: Mapping, trades: Sequence[Mapping]) -> bool:
    """Whether a test on more bars made the trades of the old one, as far as both can have them.

    A trade that is open at the last bar is closed there, so only the trades that ended before the
    last bar of the old test are compared.
    """
    last = old.get("bars_to") or math.inf
    if old.get("bars_from") != new["bars_from"] or last >= new["bars_to"]:
        return False
    try:
        before = load_result(old.get("result_sha256") or "")["trades"]
    except RunStoreError:
        return False
    ours, theirs = (
        sorted((t["entry_ts"], t["exit_ts"], t["direction"]) for t in some if t["exit_ts"] < last)
        for some in (trades, before)
    )
    return len(ours) >= LEAST_MATCHES and ours == theirs
