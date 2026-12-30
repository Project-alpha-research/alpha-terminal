"""An earlier test that a new ledger row repeats, and the words that name it.

Why it is built this way: `looks.write_look` asks here for every row it writes, so a kind of look
that is added later is known again without a line of its own. Two rows are the same test when their
look keys are equal. A look key holds all bars, though, so one new bar makes another key; a setup
is therefore also known by the days of its matches. Such a test is a new look at new bars and
counts as a try, and only its words name the older run.

Another call is known on newer bars by its `settings_key`, when its settings say which test it was.
They do not when a rule or a ranking came as a function; that is known by what it said on the bars
of the older test (`marks.py`).

A run of the engine is known by its script (`trials.repeated_run`). A new chat writes the script
anew, so `repeated_trades` asks next for an earlier run whose stored trades are the same. A
portfolio test asks that too.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from alpha_terminal.engine.ledger import _plain
from alpha_terminal.engine.marks import Answers
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.trials import (
    LEAST_MATCHES,
    SAME_TRADES_BEFORE,
    _compared,
    is_at_market,
    is_error,
    run_words,
    same_result,
    same_settings,
)
from alpha_terminal.text import day

OLDER_BARS = "The same test was made before on older bars: "
# The names that a caller gives to a rule or a ranking; they do not say which one it was.
GIVEN_NAMES = ("name", "old_name")


class Repeat(NamedTuple):
    """What an answer says of the earlier run of the same test; empty when there is none."""

    run: int = 0  # the newest earlier run of the same test
    sentence: str = ""
    # The newest run with an equal look key or the same result on the same bars: no new try.
    same_look: int = 0

    def before(self, line: str) -> str:
        """The sentence, directly before the one that holds the new run number."""
        return f"{self.sentence} {line}".lstrip()

    def counted(self, run: int, line: str, more: str = "") -> str:
        """The same for a look that counts as a try: `line` says so, and is true of a new look
        only. `more` follows the run number in the sentence of a repeat."""
        if self.same_look:
            line = f"The same look as run {self.same_look}, so no new try (run {run}{more})."
        return self.before(line)


def settings_key(call: str, **asked: object) -> str:
    """One identity of a call on whatever bars: its name and its arguments as it uses them.

    The bars are left out, and so is a limit on the time. A call that takes a rule as a function
    has no such key, and neither has a question about today.
    """
    return hashlib.sha256(json.dumps([call, _plain(asked)], sort_keys=True).encode()).hexdigest()


def run_settings_key(call: str, row: Mapping, **settings: object) -> str | None:
    """The `settings_key` of a look at the run in `row`: another run of the same test on newer bars
    gives the same one. None when the row does not say which script it ran."""
    if not row.get("script_hash"):
        return None
    test = {name: row.get(name) for name in ("kind", "script_hash", "options")}
    pct = (row.get("costs") or {}).get("pct")
    return settings_key(call, **test, commission_pct=pct, settings=settings)


def find_repeat(
    rows: Sequence[Mapping],
    row: Mapping,
    answers: Answers | None = None,
    trades: Sequence[Mapping] = (),
) -> Repeat:
    """The newest earlier run of the test that `row` is about to record.

    `answers` is what its rule or ranking said, and `trades` are those of its stored result.
    """

    def earlier() -> Iterator[Mapping]:
        market = row.get("market")
        return (old for old in reversed(rows) if is_at_market(old, market) and not is_error(old))

    key, kind = _compared(row.get("look_key")), row.get("kind")
    equal = [old for old in earlier() if key and _compared(old.get("look_key")) == key]
    same_look = equal[0]["run_index"] if equal else same_result(rows, row)
    if same := next((old for old in equal if old.get("kind") == kind), None):
        said = f"The same test was made before: {run_words(same)}."
        return Repeat(same["run_index"], said, same_look)
    alike = (old for old in earlier() if old.get("kind") == kind and _same_matches(old, row))
    if same := next(alike, None):
        said = f"A test with the same matches and settings was made before: {run_words(same)}."
        return Repeat(same["run_index"], said, same_look)
    older = (old for old in earlier() if old.get("kind") == kind and _on_older_bars(old, row))
    if same := next((old for old in older if _same_call(old, row, answers)), None):
        return Repeat(same["run_index"], f"{OLDER_BARS}{run_words(same)}.", same_look)
    if trades and not equal:
        return Repeat(*repeated_trades(rows, row, trades), same_look)
    return Repeat(same_look=same_look)


def _on_older_bars(old: Mapping, new: Mapping) -> bool:
    last, now = old.get("bars_to"), new.get("bars_to")
    return last is not None and now is not None and last < now


def _same_call(old: Mapping, new: Mapping, answers: Answers | None) -> bool:
    """Whether a test on older bars was this one, by its settings or by what its rule said."""
    if new.get("settings_key"):
        # One name can be a market of LSE and a file in My Data.
        source = old.get("data_source") == new.get("data_source")
        return source and old.get("settings_key") == new["settings_key"]
    if answers is None or not old.get("marks") or _unnamed(old) != _unnamed(new):
        return False
    return answers.equal(old["marks"], old["bars_to"], LEAST_MATCHES)


def _unnamed(row: Mapping) -> tuple:
    pct, options = _settings(row)
    return pct, {k: v for k, v in options.items() if k not in GIVEN_NAMES}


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
            return old["run_index"], f"{SAME_TRADES_BEFORE}{run_words(old)}."
    return 0, ""


def _same_trades(old: Mapping, new: Mapping, trades: Sequence[Mapping]) -> bool:
    """Whether a test on the same or more bars made the trades of the old one, as far as both can
    have them.

    A trade that is open at the last bar is closed there, so of a test on more bars only the trades
    that ended before the last bar of the old test are compared. On the same bars the results can
    differ in the order of the trades alone, so there the prices and the sizes must be equal too.
    """
    last = old.get("bars_to") or math.inf
    if old.get("bars_from") != new["bars_from"] or last > new["bars_to"]:
        return False
    try:
        before = load_result(old.get("result_sha256") or "")["trades"]
    except RunStoreError:
        return False
    if last == new["bars_to"]:
        return _equal_trades(trades, before)
    ours, theirs = (
        sorted((t["entry_ts"], t["exit_ts"], t["direction"]) for t in some if t["exit_ts"] < last)
        for some in (trades, before)
    )
    return len(ours) >= LEAST_MATCHES and ours == theirs


def _equal_trades(ours: Sequence[Mapping], theirs: Sequence[Mapping]) -> bool:
    """Whether these are the same trades in any order; a sum in another order moves a last digit."""
    figures = ("entry_ts", "exit_ts", "entry_price", "exit_price", "qty")
    sides = [
        sorted((t["direction"], *(t.get(name) or 0.0 for name in figures)) for t in some)
        for some in (ours, theirs)
    ]
    return len(ours) == len(theirs) and all(
        one[0] == other[0] and np.allclose(one[1:], other[1:], rtol=1e-9, atol=0.0)
        for one, other in zip(*sides, strict=True)
    )
