"""What came of the dated notes: the daily scan ends them, and `my_score` reads the ends.

A call teaches something only when someone looks back, so the scan does it. `score_notes` counts the
bars of each open call or signal and adds one `score` line to the note journal when the last bar is
there. The line keeps both prices, so a note is never scored again, also when its source changes old
bars later. Start and end come from one read, because a split between two reads would look like a
move.

A chance says little without the market's own: beside each call stands how often this market moved
that way over as many bars before the call was made. No bar after the call's `last_bar` is used.

`my_score` sets the chance that was said beside what happened, with the Brier score (Brier 1950) and
a Wilson range for each group of chances. These are records of the owner's views and no test of a
rule, so no ledger row is written and no try is counted.

Example prompt: "How good are my calls?"

    from alpha_terminal.notes import my_score
    print(my_score())
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

import httpx
import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import WEEKEND_DROPPED
from alpha_terminal.journal import JournalError
from alpha_terminal.notes.write import journal, one_line
from alpha_terminal.research.bars_store import BarsStoreError, rows_or_copy, stored_bars
from alpha_terminal.research.market_lists import in_group
from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.setup_lab.report import DAYS_AND_SURVIVORS
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, cut, day, table
from alpha_validation.proportion import wilson_interval

SCORED = ("call", "skip", "took")  # the notes that end at a bar
MIN_STARTS = 100
# The upper border of each group of chances; a chance on a border belongs to the lower group.
GROUPS = ((20, "up to 20"), (40, "20 to 40"), (60, "40 to 60"), (80, "60 to 80"), (100, "above 80"))
FEW_ALONE = 20
FEW_SIGNALS = 10


class _NoPrice(ValueError):
    """The bars hold no price a move can be worked out from; the message says which day."""


# --- ending the notes, in the daily scan ----------------------------------------------------------


def score_notes(api: TerminalApi, pacer: Pacer, now: datetime) -> list[str]:
    """Score every note whose last bar is there; a sentence for each market that cannot be read."""
    try:
        waiting = unscored(journal().read()[0])
        made, said = _ends(waiting, api, pacer, now)
        if made:
            journal().add(lambda rows: _still_missing(rows, made))
    except JournalError as error:
        return [f"Notes: nothing was scored. {error}"]
    return said


def unscored(rows: Sequence[Mapping]) -> list[Mapping]:
    """The calls and signals that no scan has ended yet."""
    done = {row["note"] for row in rows if row["type"] == "score"}
    return [row for row in rows if row["type"] in SCORED and row["n"] not in done]


def _still_missing(rows: Sequence[Mapping], made: Sequence[dict]) -> list[dict]:
    """The new lines without those that another scan wrote while this one read its bars."""
    open_now = {row["n"] for row in unscored(rows)}
    return [line for line in made if line["note"] in open_now]


def _ends(
    waiting: Sequence[Mapping], api: TerminalApi, pacer: Pacer, now: datetime
) -> tuple[list[dict], list[str]]:
    made: list[dict] = []
    said: list[str] = []
    # A small stock's file can be a week old and would keep a finished note open: read it fresh.
    held = {row["symbol"] for row in in_group(rows_or_copy()[0])}
    for symbol in dict.fromkeys(note["symbol"] for note in waiting):
        try:
            bars = stored_bars(symbol) if symbol in held else _read(symbol, api, pacer, now)
        except (BarsStoreError, SetupLabError, TerminalApiError, httpx.HTTPError, OSError) as error:
            said.append(f"Notes on {symbol}: not scored, they stay open. {error}")
            continue
        for note in waiting:
            if note["symbol"] != symbol:
                continue
            try:
                end = _end(note, bars)
            except _NoPrice as error:
                said.append(f"Note {note['n']} on {symbol}: not scored, it stays open. {error}")
                continue
            if end is not None:
                made.append(end)
    return made, said


def _read(symbol: str, api: TerminalApi, pacer: Pacer, now: datetime) -> pd.DataFrame:
    # `load_bars` counts its own calls only, and this one belongs to the calls of the whole scan.
    pacer.wait()
    try:
        return load_bars(symbol, api=api, now=now)
    finally:
        pacer.done()


def counted(note: Mapping, bars: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """The bars that count for a note, and the places of its first and its last bar in them.

    A place at or after the end of the bars is that of a bar that is not there yet.
    """
    if note["asset_class"] in WEEKEND_DROPPED:
        # `load_bars` keeps the stub bars when the terminal cannot say the class today.
        bars = bars[pd.to_datetime(bars["ts"], unit="s").dt.day_of_week < 5]
    count = note["bars"] if note["type"] == "call" else note["hold"]
    at = datetime.fromisoformat(note["at"]).timestamp()
    first = int(np.searchsorted(bars["ts"].to_numpy(), at, side="right"))
    return bars, first, first + count - 1


def _end(note: Mapping, bars: pd.DataFrame) -> dict | None:
    """The score line of a note, or None while its last bar is not there."""
    bars, first, last = counted(note, bars)
    ts = bars["ts"].to_numpy()
    if last >= len(ts):
        return None
    start, end = float(bars["open"].iloc[first]), float(bars["close"].iloc[last])
    if not start > 0:  # also a missing one, which is no number
        raise _NoPrice(f"The bar of {day(ts[first])} has no opening price.")
    line = {
        "type": "score",
        "note": note["n"],
        "symbol": note["symbol"],
        "start": day(ts[first]),
        "end": day(ts[last]),
        "open": start,
        "close": end,
        "move": (end / start - 1) * 100,
    }
    if note["type"] == "call":
        higher = note["direction"] == "higher"
        line["right"] = end > start if higher else end < start
        line["usual"] = _usual(bars, note["bars"], higher, note["last_bar"])
    return line


def _usual(bars: pd.DataFrame, count: int, higher: bool, last_bar: str) -> float | None:
    """How often, in percent, the market moved that way over `count` bars up to `last_bar`."""
    if not last_bar:
        return None
    known = bars[bars["ts"] <= pd.Timestamp(last_bar, tz="UTC").timestamp()]
    ends = known["close"].to_numpy()[count - 1 :]
    starts = known["open"].to_numpy()[: len(ends)]
    good = starts > 0
    if good.sum() < MIN_STARTS:
        return None
    moved = ends > starts if higher else ends < starts
    return float(moved[good].mean() * 100)


# --- reading the scores ---------------------------------------------------------------------------


def my_score(symbol: str = "") -> Reading:
    """How the owner's calls came out beside their chances, and signals taken beside skipped."""
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return Reading(str(error), {})
    wanted = one_line(symbol).upper()
    mine = [r for r in rows if r["type"] in SCORED and wanted in ("", r["symbol"])]
    if not mine:
        on = f" on {cut(wanted, 20)}" if wanted else ""
        return Reading(f"There are no calls or signals{on} yet.", {})
    ends = {row["note"]: row for row in rows if row["type"] == "score"}
    calls = [
        {**ends[note["n"]], "chance": note["chance"]}
        for note in mine
        if note["type"] == "call" and note["n"] in ends
    ]
    waiting = sum(note["type"] == "call" and note["n"] not in ends for note in mine)
    call_lines, data = _calls(calls, waiting)
    signal_lines, signals = _signals([note for note in mine if note["type"] != "call"], ends)
    lines = [*call_lines, *signal_lines]
    if problems:
        one = len(problems) == 1
        lines.append(
            f"{len(problems)} {'line' if one else 'lines'} of the journal "
            f"{'is not as it was' if one else 'are not as they were'} written; notes() says which."
        )
    return Reading("\n".join([*lines, DAYS_AND_SURVIVORS]), {**data, **signals})


def _calls(calls: Sequence[Mapping], waiting: int) -> tuple[list[str], dict]:
    data: dict = {"calls": len(calls), "open": waiting}
    if not calls:
        return [f"No call is scored yet; {waiting} {'is' if waiting == 1 else 'are'} open."], data
    count, right = len(calls), sum(call["right"] for call in calls)
    brier_lines, brier = _brier_lines(calls)
    groups = _groups(calls)
    alone = _alone(calls)
    most = max(groups, key=lambda group: group["calls"])
    about = "" if most["one_chance"] else "about "
    overlap = f"{count} calls, {alone} of them do not overlap."
    if alone < count:
        overlap += " Calls that overlap share the same days, so the ranges look too narrow."
    if alone < FEW_ALONE:
        overlap += " Too few calls to tell yet."
    lines = [
        f"{count} {'call' if count == 1 else 'calls'} scored, {waiting} open; {right} of {count} "
        f"were right ({right / count:.0%}). Calls are read from prices, before costs.",
        *brier_lines,
        "",
        _group_table(groups),
        f"When you said {about}{most['mean']:.0f}%, it happened {most['happened']} of "
        f"{most['calls']} times (range {most['low']:.0%} to {most['high']:.0%}).",
        "The range is the Wilson 95% range. On the line: it holds the mean chance you said. Above "
        "the line: it happened more often than you said. Below the line: less often.",
        overlap,
    ]
    return lines, {**data, "right": right, **brier, "groups": groups, "alone": alone}


def _brier(chances: Sequence[float], calls: Sequence[Mapping]) -> float:
    pairs = zip(chances, calls, strict=True)
    return float(np.mean([(chance / 100 - call["right"]) ** 2 for chance, call in pairs]))


def _brier_lines(calls: Sequence[Mapping]) -> tuple[list[str], dict]:
    """The score of what was said, of always 50%, and of the usual chance on the same calls."""
    score = _brier([call["chance"] for call in calls], calls)
    data = {"brier": score, "with_usual": 0}
    lines = [f"Brier score: {score:.3f} (0 is perfect; always saying 50% gives 0.25)."]
    known = [call for call in calls if call["usual"] is not None]
    if not known:
        lines.append(
            f"No call has a usual chance: that needs {MIN_STARTS} earlier stretches of the market "
            "as long as the call."
        )
        return lines, data
    usual = _brier([call["usual"] for call in known], known)
    same = _brier([call["chance"] for call in known], known)
    data |= {"with_usual": len(known), "brier_usual": usual, "brier_same": same}
    if len(known) == len(calls):
        lines.append(f"Always saying the usual chance gives {usual:.3f}.")
    else:
        lines.append(
            f"On the {len(known)} of {len(calls)} calls that have a usual chance: yours "
            f"{same:.3f}, the usual chance {usual:.3f}, always 50% 0.25."
        )
    lines.append(
        "The usual chance is how often the market moved that way over as many bars before you "
        "made the call."
    )
    return lines, data


def _groups(calls: Sequence[Mapping]) -> list[dict]:
    found = []
    below = 0
    for border, name in GROUPS:
        inside = [call for call in calls if below < call["chance"] <= border]
        below = border
        if not inside:
            continue
        chances = [call["chance"] for call in inside]
        happened = sum(call["right"] for call in inside)
        mean = float(np.mean(chances))
        wilson = wilson_interval(happened, len(inside))
        place = "on the line"
        if not wilson.contains(mean / 100):
            place = "above the line" if wilson.beats(mean / 100) else "below the line"
        found.append(
            {
                "said": name,
                "calls": len(inside),
                "mean": mean,
                "one_chance": len(set(chances)) == 1,
                "happened": happened,
                "low": wilson.lower,
                "high": wilson.upper,
                "place": place,
            }
        )
    return found


def _group_table(groups: Sequence[Mapping]) -> str:
    head = ("chance said", "calls", "mean said", "happened", "range", "")
    return table(
        [
            head,
            *(
                (
                    group["said"],
                    str(group["calls"]),
                    f"{group['mean']:.0f}%",
                    f"{group['happened'] / group['calls']:.0%}",
                    f"{group['low']:.0%} to {group['high']:.0%}",
                    group["place"],
                )
                for group in groups
            ),
        ]
    )


def _alone(calls: Sequence[Mapping]) -> int:
    """The largest number of calls whose days do not overlap, market by market."""
    last_end: dict[str, str] = {}
    count = 0
    # The earliest end first leaves the most room for the others, so the count is the largest.
    for call in sorted(calls, key=lambda call: call["end"]):
        if call["start"] > last_end.get(call["symbol"], ""):
            last_end[call["symbol"]] = call["end"]
            count += 1
    return count


def _signals(notes: Sequence[Mapping], ends: Mapping[int, Mapping]) -> tuple[list[str], dict]:
    """The mean move after costs in the noted direction: of the skipped and of the taken."""
    moves: dict[str, list[float]] = {"skip": [], "took": []}
    for note in notes:
        if note["n"] in ends:
            side = 1 if note["direction"] == "long" else -1
            made = side * ends[note["n"]]["move"] - 2 * DEFAULT_COMMISSION_PCT
            moves[note["type"]].append(made)
    skipped, taken = (
        {"signals": len(found), "mean": float(np.mean(found)) if found else None}
        for found in moves.values()
    )
    data = {"skipped": skipped, "taken": taken}
    if not notes:
        return [], data
    if not skipped["signals"] and not taken["signals"]:
        return ["", "No signal is scored yet."], data
    few = min(skipped["signals"], taken["signals"]) < FEW_SIGNALS
    if skipped["signals"] and taken["signals"]:
        said = (
            f"What you left out made {skipped['mean']:.2f}% on average ({skipped['signals']}), "
            f"what you took {taken['mean']:.2f}% ({taken['signals']}). The difference is "
            f"{taken['mean'] - skipped['mean']:+.2f} points{': too few to tell' if few else ''}."
        )
    elif skipped["signals"]:
        said = (
            f"What you left out made {skipped['mean']:.2f}% on average ({skipped['signals']}). "
            "No taken signal is scored yet. Too few to tell."
        )
    else:
        said = (
            f"What you took made {taken['mean']:.2f}% on average ({taken['signals']}). "
            "No skipped signal is scored yet. Too few to tell."
        )
    costs = (
        "Moves are in the direction you noted, after costs: "
        f"{DEFAULT_COMMISSION_PCT:.2f}% commission a side, two sides."
    )
    return ["", said, costs], data
