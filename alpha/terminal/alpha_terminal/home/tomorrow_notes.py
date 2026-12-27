"""The owner's own notes in the part "Tomorrow": open news, calls that end, and what became of news.

Why it is built this way: a note on expected news helps only when somebody asks about it afterwards.
The days alone decide when the question comes, so nothing about it is stored, and it goes away by
itself after three daily scans or with the answer. Beside the question stands what the price did,
from the last close the owner could know when the note was written to the close of the brief's day.
The move is given without a reason for it: the news and the price are two facts side by side.

Both closes come from one read of the bars, so a split between them moves both. Bars after the
brief's day are cut off first. This module only reads: no note, no ledger row, no try.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta

import httpx
import pandas as pd

from alpha_terminal.notes.market import first_and_last
from alpha_terminal.notes.score import counted, unscored
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import cut, day

MAX_NEWS = 8
UNDATED_DAYS = 30  # news without a last day is open for so long
ASKED_DAYS = 3  # the last day of the news and the two days after it
TEXT_CHARS = 100
WRONG_IF_CHARS = 80
DAY_SECONDS = 86_400

ReadBars = Callable[[str], pd.DataFrame]


def _unanswered_news(rows: Sequence[Mapping]) -> list[Mapping]:
    answered = {row["note"] for row in rows if row["type"] == "outcome"}
    return [row for row in rows if row["type"] == "catalyst" and row["n"] not in answered]


def _bars_until(last_day: pd.Timestamp, symbol: str, read: ReadBars) -> pd.DataFrame | None:
    """The bars up to `last_day`, or None when there are none to read."""
    try:
        bars = read(symbol)
    except (SetupLabError, TerminalApiError, httpx.HTTPError, OSError):
        return None
    bars = bars[bars["ts"] <= last_day.timestamp()]
    return None if bars.empty else bars


# --- open news ------------------------------------------------------------------------------------


def open_news(
    rows: Sequence[Mapping], now: datetime, last_day: pd.Timestamp, after: pd.Timestamp
) -> tuple[list[str], list[str]]:
    """The news still to come until the day `after`, and a line on how many are left out."""
    first, last = f"{last_day + pd.Timedelta(days=1):%Y-%m-%d}", f"{after:%Y-%m-%d}"
    young = now - timedelta(days=UNDATED_DAYS)
    found = [
        note
        for note in _unanswered_news(rows)
        if (
            first <= note["until"] <= last
            if note["until"]
            else datetime.fromisoformat(note["at"]) > young
        )
    ]
    # The nearest day first and news without a day last; of one day, the newest note first.
    found.sort(key=lambda note: (note["until"] or "9999", -note["n"]))
    more = len(found) - MAX_NEWS
    left_out = []
    if more > 0:
        words = "note; notes() lists it" if more == 1 else "notes; notes() lists them"
        left_out = [f"{more} more open news {words}."]
    return [_news_line(note) for note in found[:MAX_NEWS]], left_out


def _news_line(note: Mapping) -> str:
    text = _sentence(note["text"], TEXT_CHARS)
    said = [f"News {note['n']}, {note['symbol']} ({note['kind']}): {text}"]
    if note["expected"]:
        said.append(f"Expected {note['expected']}.")
    if note["until"]:
        said.append(f"Until {note['until']}.")
    if note["wrong_if"].strip():
        said.append(f"Wrong if: {_sentence(note['wrong_if'], WRONG_IF_CHARS)}")
    return " ".join(said)


def _text(words: str, size: int) -> str:
    """The owner's words without their last full stop, with "..." where they were cut.

    The stop goes before the cut: half a condition without the mark would read as the whole one.
    """
    return cut(words.rstrip(". \n"), size)


def _sentence(words: str, size: int) -> str:
    """The same words closed by one full stop, or by the "..." of the cut alone."""
    said = _text(words, size)
    return said if said.endswith("...") else f"{said}."


# --- calls that end -------------------------------------------------------------------------------


def ending_calls(rows: Sequence[Mapping], last_day: pd.Timestamp, read: ReadBars) -> list[str]:
    """The open calls whose last bar is the next one, counted on the bars as the score counts."""
    lines = []
    for note in unscored(rows):
        if note["type"] != "call":
            continue
        # A market of an unknown class may trade every day, so its earliest end is counted so.
        asset_class = note["asset_class"] or "crypto"
        next_bar, _ = first_and_last(f"{last_day:%Y-%m-%d}", asset_class, 1)
        # A holiday only moves an end later, so the calendar spares the read of every other market.
        if first_and_last(note["at"], asset_class, note["bars"])[1] > next_bar:
            continue
        name = f"Call {note['n']} ({_text(note['text'], TEXT_CHARS)}, {note['chance']:g}%)"
        bars = _bars_until(last_day, note["symbol"], read)
        if bars is None:
            lines.append(f"{name}: its last bar is not known, no price for {note['symbol']}.")
            continue
        bars, _, last = counted(note, bars)
        if last != len(bars):
            continue
        said = f"{name} ends with the next bar."
        newest = day(bars["ts"].iloc[-1])
        if first_and_last(newest, asset_class, 1)[0] < next_bar:
            said += f" Its newest bar is of {newest}."
        lines.append(said)
    return lines


# --- what happened --------------------------------------------------------------------------------


def asked_news(rows: Sequence[Mapping], last_day: pd.Timestamp, read: ReadBars) -> list[str]:
    """The question on each news whose last day is `last_day` or one of the two days before it."""
    days = {f"{last_day - pd.Timedelta(days=back):%Y-%m-%d}" for back in range(ASKED_DAYS)}
    lines = []
    for note in _unanswered_news(rows):
        if note["until"] not in days:
            continue
        said = (
            f"{note['symbol']}, {_text(note['text'], TEXT_CHARS)} ({note['kind']}): what happened? "
            f"Tell the assistant: what_happened({note['n']}, ...)."
        )
        if note["expected"]:
            said += f" {_price(note, last_day, read)}"
        lines.append(said)
    return lines


def _price(note: Mapping, last_day: pd.Timestamp, read: ReadBars) -> str:
    """The market's move since the note, and whether it went the other way than expected."""
    symbol = note["symbol"]
    bars = _bars_until(last_day, symbol, read)
    # A bar is stamped at its open; its close is known a day later.
    known = datetime.fromisoformat(note["at"]).timestamp() - DAY_SECONDS
    before = None if bars is None else bars[bars["ts"] <= known]
    if bars is None or before is None or before.empty:
        return f"The move is not known: no price for {symbol}."
    if len(before) == len(bars):
        return f"{symbol} has no close since your note."
    move = round((bars["close"].iloc[-1] / before["close"].iloc[-1] - 1) * 100, 1)
    verb = "rose" if move > 0 else "fell" if move < 0 else "moved"
    said = f"It {verb} {abs(move):.1f}% since the last close before your note."
    if verb == ("fell" if note["expected"] == "up" else "rose"):
        said = (
            f"The news was expected to push it {note['expected']}. {said} The price did not follow."
        )
    newest = day(bars["ts"].iloc[-1])
    return said if newest == f"{last_day:%Y-%m-%d}" else f"{said} Newest close: {newest}."
