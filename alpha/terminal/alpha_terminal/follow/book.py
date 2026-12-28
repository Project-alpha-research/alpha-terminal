"""Start a follow, add its new days, end it.

A follow is its first journal line: the script, the market, the settings, the commission and the
start day stand in it, so a later change of the saved idea or of a default changes nothing here.
The reruns happen before the journal is locked, because a script may take minutes; what is still
missing is decided under the lock (`Journal.add`).

An idea that ends in an error gets one line that says so, and the next idea goes on.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Mapping

import httpx
import pandas as pd
from lse_terminal.backtest.contract import BacktestError

from alpha_terminal.engine import clean
from alpha_terminal.engine.datastore import store_frame
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.state import call
from alpha_terminal.follow.replay import (
    SETUP_SCRIPT,
    FollowError,
    Seen,
    cleaned,
    data_files,
    day_of,
    read_bars,
    replay,
)
from alpha_terminal.home.bars import Pacer
from alpha_terminal.ideas.saved import SETUP_LAB, saved_idea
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


def _same_name(name: str) -> str:
    return " ".join(name.split())


def active(rows: Iterable[Mapping]) -> list[Mapping]:
    """The first line of each follow that has not ended."""
    rows = list(rows)
    ended = {row["follow"] for row in rows if row["type"] == "end"}
    return [row for row in rows if row["type"] == "start" and row["follow"] not in ended]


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


# --- start ----------------------------------------------------------------------------------------


def _why_not(row: Mapping) -> str:
    """Why the run cannot be repeated on new daily LSE bars; empty when it can."""
    kind, readings = row.get("kind"), row.get("readings") or {}
    if kind == "walkforward":
        return (
            "This run tried many settings. Run a plain backtest with the ones you want "
            f"(best over all bars: {readings.get('alphaBestParams') or 'none'}), "
            "save it, then follow it."
        )
    if kind == "setup_trade":
        return (
            "This run has a stop and a target, and a follow holds each match for a number of "
            "bars. Run the same rule with setup_lab, save it, then follow it with hold=."
        )
    if kind not in ("run", "montecarlo", SETUP_LAB):
        return (
            f"This run is of the kind {kind}. A follow repeats a plain backtest, the base run of "
            "a Monte Carlo or a Setup Lab run. Run one of these, save it, then follow it."
        )
    if "error" in (row.get("labels") or []):
        return (
            "This run ended with an error, so it has no result to follow. "
            "Repair the script, test it again and save that run."
        )
    frame = str(row.get("market") or "").partition("|")[2]
    if frame != "1d":
        return (
            f"This run is on {frame or 'unknown'} bars. The daily scan reads only daily bars. "
            "Test the idea on 1d bars, save that run, then follow it."
        )
    if str(readings.get("alphaDataSource", "")).startswith("My Data file"):
        return (
            "This run is on a My Data file, which gets no new bars. "
            "Test the idea on LSE market data (provider lse), save that run, then follow it."
        )
    return ""


def _plan(idea: Mapping, row: Mapping, hold: int) -> dict:
    """The first line of the follow, but for what only the bars can tell."""
    settings = dict(row.get("options") or {})
    script = idea["code"]
    if row["kind"] == SETUP_LAB:
        if isinstance(hold, bool) or not isinstance(hold, int) or hold < 1:
            raise FollowError("hold must be a whole number of bars, 1 or more.")
        warmup = int(settings.get("warmup", 0))
        script = SETUP_SCRIPT.format(rule=script, warmup=warmup, hold=hold)
    kept = {key: settings[key] for key in ("from", "params", "capital") if key in settings}
    return {
        "type": "start",
        "follow": uuid.uuid4().hex[:8],
        "idea": idea["id"],
        "name": idea["name"],
        "run": row["run_index"],
        "kind": row["kind"],
        "symbol": idea["symbol"],
        "asset_class": clean.lookup(idea["symbol"]),
        "script": script,
        "hold": hold if row["kind"] == SETUP_LAB else None,
        # The rate the run paid, so that a later change of the default does not reach this follow.
        "options": {**kept, "commission_pct": float(row["costs"]["pct"])},
        "start": "",
        "bars_sha256": None,
        "result_sha256": row.get("result_sha256"),
    }


def _history(plan: Mapping, raw: pd.DataFrame, start_ts: int) -> str:
    """Store what a Setup Lab idea did up to the start, because its run stores no returns."""
    result = replay(plan, raw, data_files()).result
    pairs = zip(result["ts"], result["returns"], strict=True)
    past = [(ts, value) for ts, value in pairs if ts <= start_ts]
    return store_result(
        {
            **result,
            "ts": [ts for ts, _ in past],
            "returns": [value for _, value in past],
            "trades": [trade for trade in result["trades"] if trade["exit_ts"] <= start_ts],
        }
    )


def _follows_already(rows: Iterable[Mapping], idea: Mapping) -> str:
    old = next((row for row in active(rows) if row["idea"] == idea["id"]), None)
    if old is None:
        return ""
    said = f'"{old["name"]}" is followed since {old["start"]} (run {old["run"]}).'
    if old["run"] != idea["run"]:
        said += (
            f" The saved idea now holds run {idea['run']}, and the follow keeps run {old['run']}. "
            "To follow the new run, unfollow the idea first."
        )
    return said


def _start(name: str, hold: int, api: TerminalApi) -> str:
    idea = saved_idea(name)
    if idea is None:
        raise FollowError(
            f'There is no saved idea "{_same_name(name)}". Print saved_ideas() from '
            "alpha_terminal.ideas.saved to see the names."
        )
    if said := _follows_already(journal().read()[0], idea):
        return said
    row = next((row for row in read_rows() if row["run_index"] == idea["run"]), None)
    if row is None:
        raise FollowError(f"Run {idea['run']} of this idea is not in the run ledger.")
    if reason := _why_not(row):
        return reason
    plan = _plan(idea, row, hold)
    raw = read_bars(api, plan["symbol"], Pacer())
    with call("follow"):
        bars = cleaned(plan, raw)
    last = int(bars["ts"].iloc[-1])
    plan["start"] = day_of(last)
    plan["bars_sha256"] = store_frame("candles", bars)["sha256"]
    if row["kind"] == SETUP_LAB:
        plan["result_sha256"] = _history(plan, raw, last)
    if not journal().add(lambda rows: [] if _follows_already(rows, idea) else [plan]):
        return _follows_already(journal().read()[0], idea)
    held = f" Each match is held for {hold} bars." if plan["hold"] else ""
    return (
        f'"{plan["name"]}" is followed on paper after {plan["start"]}: {plan["symbol"]} daily '
        f"bars, run {plan['run']}, {cost_words(plan['options']['commission_pct'])}.{held} "
        "Each daily scan adds the new days. No order is sent."
    )


def follow(name: str, hold: int = 5, *, api: TerminalApi | None = None) -> str:
    """Follow the saved idea `name` on paper from its last completed day on, and say so in words.

    `hold` is the number of bars each match of a Setup Lab idea is held; a script has its own exits.
    """
    client = api or TerminalApi()
    try:
        return _start(name, hold, client)
    except PROBLEMS as error:
        return f"Nothing is followed. {error_words(error)}"
    finally:
        if api is None:
            client.close()


def unfollow(name: str) -> str:
    """End the follow of the saved idea `name`; its lines stay in the journal."""
    wanted = _same_name(name)

    def end(rows: list[dict]) -> list[dict]:
        return [
            {"type": "end", "follow": row["follow"]}
            for row in active(rows)
            if row["name"] == wanted
        ]

    try:
        if journal().add(end):
            return f'"{wanted}" is no longer followed. Its lines stay in the journal.'
        return f'"{wanted}" is not followed.'
    except JournalError as error:
        return str(error)


# --- the daily update -----------------------------------------------------------------------------


def _differs(was: Seen, now: Seen) -> bool:
    return was.position != now.position or abs(was.ret - now.ret) > ROUNDING


def _new_lines(
    rows: list[dict], follow_id: str, fresh: Mapping[str, Seen], latest: Mapping[str, Seen]
) -> list[dict]:
    """The days not written yet, then the days that the newest rerun reads differently."""
    if follow_id not in {row["follow"] for row in active(rows)}:
        return []
    written = newest_seen(rows, follow_id)
    equity = math.prod(1 + ret for ret in paper_returns(rows, follow_id))
    lines = []
    for day, seen in fresh.items():
        if day not in written:
            equity *= 1 + seen.ret
            written[day] = seen
            line = {"type": "day", "follow": follow_id, "day": day, "equity": equity}
            lines.append(line | seen.as_json())
    for day, was in sorted(written.items()):
        now = latest.get(day, GONE)
        if _differs(was, now):
            line = {"type": "changed", "follow": follow_id, "day": day}
            lines.append(line | {"was": was.as_json(), "now": now.as_json()})
    return lines


def _error_line(rows: list[dict], follow_id: str, text: str) -> list[dict]:
    """The error, unless it is what the follow's last line says already."""
    mine = [row for row in rows if row["follow"] == follow_id]
    if not mine or mine[-1]["type"] == "end" or mine[-1].get("error") == text:
        return []
    return [{"type": "error", "follow": follow_id, "error": text}]


def _update(api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]) -> list:
    """Rerun one idea and write what is new; the sentences to say about it."""
    follow_id, name = plan["follow"], plan["name"]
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
        journal().add(lambda rows: _error_line(rows, follow_id, text))
        return [f'Follow of "{name}": no day was added. {text}']
    lines = journal().add(lambda rows: _new_lines(rows, follow_id, fresh, latest))
    added = sum(line["type"] == "day" for line in lines)
    said = [f'Follow of "{name}": {added} new {"day" if added == 1 else "days"} written.']
    if changed := [line["day"] for line in lines if line["type"] == "changed"]:
        said.append(
            f'Follow of "{name}": {len(changed)} written days now read differently, the first '
            f"{changed[0]}. LSE changed its history, or the script reads later bars."
        )
    return said


def update_follows(api: TerminalApi, pacer: Pacer | None = None) -> list[str]:
    """Add the new completed days of every followed idea; the sentences for the scan to print."""
    pacer = pacer or Pacer()
    said: list[str] = []
    try:
        rows, problems = journal().read()
        said += problems
        for plan in active(rows):
            said += _update(api, pacer, plan, newest_seen(rows, plan["follow"]))
    except JournalError as error:
        said.append(str(error))
    return said
