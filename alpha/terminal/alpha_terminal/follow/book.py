"""The follow journal: what is followed now, what each day read, and the daily update.

A follow is its first journal line (`start.py` writes it). The reruns happen before the journal is
locked, because a script may take minutes; what is still missing is decided under the lock
(`Journal.add`).

A challenger, a newer version followed beside an idea, has the same lines with one field more:
`beside`, the id of the idea. The id of the challenger is `<idea id>~<run>`. `active` leaves it out,
so whoever asks for the followed ideas sees the ideas alone.

An idea that ends in an error gets one line that says so, and the next idea goes on.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import httpx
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
PROBLEMS = (*RULE_ERRORS, BacktestError, OSError, SystemExit, httpx.HTTPError)
ROUNDING = 1e-4  # a smaller difference of a day's return is no change
GONE = Seen("no bar", 0.0)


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


def own_fields(plan: Mapping) -> dict:
    """What each line of a follow carries to say whose line it is."""
    return {key: plan[key] for key in ("follow", "beside") if key in plan}


def newest_seen(rows: Iterable[Mapping], follow_id: str) -> dict[str, Seen]:
    """The newest reading of each day of one follow."""
    found = {}
    for row in rows:
        if row["follow"] == follow_id and row["type"] in ("day", "changed"):
            seen = row if row["type"] == "day" else row["now"]
            found[row["day"]] = Seen(seen["position"], seen["return"])
    return dict(sorted(found.items()))


def paper_returns(rows: Iterable[Mapping], follow_id: str) -> list[float]:
    """The return of each day as it was first written, which is what the paper account made."""
    mine = [row for row in rows if row["follow"] == follow_id and row["type"] == "day"]
    return [row["return"] for row in sorted(mine, key=lambda row: row["day"])]


# --- the daily update -----------------------------------------------------------------------------


def _differs(was: Seen, now: Seen) -> bool:
    return was.position != now.position or abs(was.ret - now.ret) > ROUNDING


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


def _update(api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]) -> list:
    """Rerun one idea or challenger and write what is new; the sentences to say about it."""
    who = f'{"Challenger" if plan.get("beside") else "Follow of"} "{plan["name"]}"'
    try:
        raw, files = read_bars(api, plan["symbol"], pacer), data_files()
        latest = replay(plan, raw, files).days
        newest = max(latest, default=None)
        fresh = {
            day: latest[day] if day == newest else replay(plan, raw, files, day).days[day]
            for day in latest
            if day not in written
        }
    except PROBLEMS as error:
        text = error_words(error)
        journal().add(lambda rows: _error_line(rows, plan, text))
        return [f"{who}: no day was added. {text}"]
    lines = journal().add(lambda rows: _new_lines(rows, plan, fresh, latest))
    added = sum(line["type"] == "day" for line in lines)
    said = [f"{who}: {added} new {'day' if added == 1 else 'days'} written."]
    if changed := [line["day"] for line in lines if line["type"] == "changed"]:
        said.append(
            f"{who}: {len(changed)} written days now read differently, the first "
            f"{changed[0]}. LSE changed its history, or the script reads later bars."
        )
    return said


def update_follows(api: TerminalApi, pacer: Pacer | None = None) -> list[str]:
    """Add the new completed days of every followed idea and challenger; the sentences to print."""
    pacer = pacer or Pacer()
    said: list[str] = []
    try:
        rows, problems = journal().read()
        said += problems
        for plan in running(rows):
            said += _update(api, pacer, plan, newest_seen(rows, plan["follow"]))
    except JournalError as error:
        said.append(str(error))
    return said
