"""The follow journal: what is followed now, what each day read, and the daily update.

A follow is its first journal line (`start.py` writes it). The reruns happen before the journal is
locked, because a script may take minutes; what is still missing is decided under the lock
(`Journal.add`).

A challenger, a newer version followed beside an idea, has the same lines with one field more:
`beside`, the id of the idea. The id of the challenger is `<idea id>~<run>`. `active` leaves it out,
so whoever asks for the followed ideas sees the ideas alone.

A find of the edge hunt (`alpha_terminal.hunt.pick`) has a first line of the kind `hunt`. It holds
many markets, so its days come from `hunt/paper.py` and the bars library, not from a script on one.

The first line of a follow of a script may hold `hides_open`: whether the script writes a trade only
after it ended (`replay.hides_open_trades`). Without the field nothing was checked.

An idea that ends in an error gets one line that says so, and the next idea goes on.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from lse_terminal.backtest.contract import BacktestError

from alpha_terminal.follow.replay import (
    Seen,
    data_files,
    read_bars,
    replay,
)
from alpha_terminal.home.bars import Pacer
from alpha_terminal.journal import Journal, JournalError
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi

# What the owner's script, the bars or the terminal can raise; our own errors are RuntimeErrors.
PROBLEMS = (*RULE_ERRORS, BacktestError, OSError, SystemExit)
HUNT = "hunt"  # the kind of a follow that `alpha_terminal.hunt.pick` starts
ROUNDING = 1e-4  # a smaller difference of a day's return is no change
GONE = Seen("no bar", 0.0)
# Why a written day reads differently later.
HISTORY = "LSE changed its history, or the script reads later bars"
WROTE_LATER = "the script wrote this trade only after it ended"


def journal() -> Journal:
    return Journal(state_dir() / "follow" / "journal.jsonl", "follow journal")


def cost_words(pct: float) -> str:
    return f"commission {pct:.2f}% a side" if pct > 0 else "commission 0, not after costs"


def error_words(error: BaseException) -> str:
    plain = isinstance(error, RuntimeError | BacktestError)
    return str(error) if plain else f"{type(error).__name__}: {error}"


def running(rows: Iterable[Mapping]) -> list[Mapping]:
    """The first line of each follow that has not ended: the ideas and their challengers."""
    rows = list(rows)
    ended = {row["follow"] for row in rows if row["type"] == "end"}
    return [row for row in rows if row["type"] == "start" and row["follow"] not in ended]


def active(rows: Iterable[Mapping]) -> list[Mapping]:
    """The first line of each followed idea that has not ended, without the challengers."""
    return [row for row in running(rows) if not row.get("beside")]


def challenger_of(rows: Iterable[Mapping], plan: Mapping) -> Mapping | None:
    """The first line of the challenger that is followed beside the idea now."""
    beside = (row for row in running(rows) if row.get("beside"))
    return next((row for row in beside if row["beside"] == plan["idea"]), None)


def tested_as(plan: Mapping) -> str:
    """Which test a follow began with, in words."""
    if plan.get("kind") == HUNT:
        return f"idea {plan['number']} of the edge hunt"
    return f"run {plan['run']}"


def own_fields(plan: Mapping) -> dict:
    """What each line of a follow carries to say whose line it is."""
    return {key: plan[key] for key in ("follow", "beside") if key in plan}


def newest_seen(rows: Iterable[Mapping], follow_id: str) -> dict[str, Seen]:
    """The newest reading of each day of one follow."""
    found = {}
    for row in rows:
        if row["follow"] == follow_id and row["type"] in ("day", "changed"):
            seen = row if row["type"] == "day" else row["now"]
            names = tuple(seen.get("names", ()))
            found[row["day"]] = Seen(seen["position"], seen["return"], names)
    return dict(sorted(found.items()))


def paper_returns(rows: Iterable[Mapping], follow_id: str) -> list[float]:
    """The return of each day as it was first written, which is what the paper account made."""
    mine = [row for row in rows if row["follow"] == follow_id and row["type"] == "day"]
    return [row["return"] for row in sorted(mine, key=lambda row: row["day"])]


def changed_days(rows: Iterable[Mapping]) -> list[tuple[str, list[str]]]:
    """The days that read differently later, under each reason, from the lines of one follow.

    A day is told by its first reading beside its newest one, so it has one reason."""
    was: dict[str, str] = {}
    now: dict[str, str] = {}
    for row in rows:
        if row["type"] == "changed":
            was.setdefault(row["day"], row["was"]["position"])
            now[row["day"]] = row["now"]["position"]
    found: dict[str, list[str]] = {}
    for day in sorted(was):
        late = was[day] == "none" and now[day] in ("long", "short")
        found.setdefault(WROTE_LATER if late else HISTORY, []).append(day)
    return list(found.items())


# --- the daily update -----------------------------------------------------------------------------


def _differs(was: Seen, now: Seen) -> bool:
    held = (was.position, was.names) != (now.position, now.names)
    return held or abs(was.ret - now.ret) > ROUNDING


def _new_lines(
    rows: list[dict], plan: Mapping, fresh: Mapping[str, Seen], latest: Mapping[str, Seen]
) -> list[dict]:
    """The days not written yet, then the days that the newest rerun reads differently."""
    follow_id = plan["follow"]
    if follow_id not in {row["follow"] for row in running(rows)}:
        return []
    written = newest_seen(rows, follow_id)
    equity = math.prod(1 + ret for ret in paper_returns(rows, follow_id))
    lines = []
    for day, seen in fresh.items():
        if day not in written:
            equity *= 1 + seen.ret
            written[day] = seen
            line = {"type": "day", **own_fields(plan), "day": day, "equity": equity}
            lines.append(line | seen.as_json())
    for day, was in sorted(written.items()):
        now = latest.get(day, GONE)
        if _differs(was, now):
            line = {"type": "changed", **own_fields(plan), "day": day}
            lines.append(line | {"was": was.as_json(), "now": now.as_json()})
    return lines


def _error_line(rows: list[dict], plan: Mapping, text: str) -> list[dict]:
    """The error, unless it is what the follow's last line says already."""
    mine = [row for row in rows if row["follow"] == plan["follow"]]
    if not mine or mine[-1]["type"] == "end" or mine[-1].get("error") == text:
        return []
    return [{"type": "error", **own_fields(plan), "error": text}]


def _rerun(
    api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]
) -> tuple[dict[str, Seen], dict[str, Seen]]:
    """The days not written yet, each on the bars up to it, and all days on the bars of now."""
    if plan.get("kind") == HUNT:
        from alpha_terminal.hunt.paper import read_days

        fresh, latest = read_days(plan, written)
        return (
            {day: Seen.of_names(*one) for day, one in fresh.items()},
            {day: Seen.of_names(*one) for day, one in latest.items()},
        )
    raw, files = read_bars(api, plan["symbol"], pacer), data_files()
    latest = replay(plan, raw, files).days
    newest = max(latest, default=None)
    fresh = {
        day: latest[day] if day == newest else replay(plan, raw, files, day).days[day]
        for day in latest
        if day not in written
    }
    return fresh, latest


def _update(api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]) -> list:
    """Rerun one idea or challenger and write what is new; the sentences to say about it."""
    who = f'{"Challenger" if plan.get("beside") else "Follow of"} "{plan["name"]}"'
    try:
        fresh, latest = _rerun(api, pacer, plan, written)
    except PROBLEMS as error:
        text = error_words(error)
        journal().add(lambda rows: _error_line(rows, plan, text))
        return [f"{who}: no day was added. {text}"]
    lines = journal().add(lambda rows: _new_lines(rows, plan, fresh, latest))
    added = sum(line["type"] == "day" for line in lines)
    said = [f"{who}: {added} new {'day' if added == 1 else 'days'} written."]
    said += [
        f"{who}: {len(days)} written days now read differently, the first {days[0]}: {reason}."
        for reason, days in changed_days(lines)
    ]
    return said


def update_follows(
    api: TerminalApi, pacer: Pacer | None = None, hunt: bool | None = None
) -> list[str]:
    """Add the new completed days of every followed idea and challenger; the sentences to print.

    An idea of the edge hunt reads the bars library, which a scan fills after the other ideas:
    `hunt` True updates those ideas alone, and False the others alone.
    """
    pacer = pacer or Pacer()
    said: list[str] = []
    try:
        rows, problems = journal().read()
        said += problems
        for plan in running(rows):
            if hunt is not None and hunt != (plan.get("kind") == HUNT):
                continue
            said += _update(api, pacer, plan, newest_seen(rows, plan["follow"]))
    except JournalError as error:
        said.append(str(error))
    return said
