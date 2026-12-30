"""Start and end a follow, and a challenger beside it.

A follow is its first journal line: the script, the market, the settings, the commission and the
start day stand in it, so a later change of the saved idea or of a default changes nothing here.

A challenger is a newer version of an idea on the same new days, one at a time. It begins and is
kept in the same way as the idea, on lines of its own, so nothing it does can touch the idea's.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping

import pandas as pd

from alpha_terminal.engine import clean
from alpha_terminal.engine.datastore import store_frame
from alpha_terminal.engine.kinds import kind_words, market_parts
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_script, store_result
from alpha_terminal.engine.state import call
from alpha_terminal.follow.book import (
    HUNT,
    PROBLEMS,
    active,
    challenger_of,
    cost_words,
    error_words,
    journal,
    own_fields,
)
from alpha_terminal.follow.replay import (
    MATCHES_AS,
    SETUP_SCRIPT,
    FollowError,
    cleaned,
    data_files,
    day_of,
    hides_open_trades,
    read_bars,
    replay,
)
from alpha_terminal.ideas.saved import SETUP_LAB, saved_idea, with_name
from alpha_terminal.journal import JournalError
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.setup_lab.controls import EVENTS, TRADES
from alpha_terminal.terminal_api import TerminalApi

WRITES_LATE = (
    " This script writes a trade only after it ended, so an open trade is not seen on paper. Add "
    "at its end: when a trade is still open, close it on the last bar. Test it, save that run and "
    "follow it."
)


def _same_name(name: str) -> str:
    return " ".join(name.split())


def why_not(row: Mapping) -> str:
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
            f"This run is of the kind {kind_words(kind)}. A follow repeats a plain backtest, the "
            "base run of a Monte Carlo or a Setup Lab run. Run one of these, save it, then "
            "follow it."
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
    if clean.row_source(row).startswith("My Data file"):
        return (
            "This run is on a My Data file, which gets no new bars. "
            "Test the idea on LSE market data (provider lse), save that run, then follow it."
        )
    return ""


def _plan(idea: Mapping, row: Mapping, hold: int) -> dict:
    """The first line of the follow, but for what only the bars can tell."""
    settings = dict(row.get("options") or {})
    script, counted = idea["code"], None
    if row["kind"] == SETUP_LAB:
        if isinstance(hold, bool) or not isinstance(hold, int) or hold < 1:
            raise FollowError("hold must be a whole number of bars, 1 or more.")
        warmup = int(settings.get("warmup", 0))
        # The way of the run stays the way of the follow: new days never change it.
        counted = (row.get("readings") or {}).get("counted", EVENTS)
        script = SETUP_SCRIPT.format(
            rule=script, warmup=warmup, hold=hold, matches=MATCHES_AS[counted]
        )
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
        "counted": counted,
        # The rate the run paid, so that a later change of the default does not reach this follow.
        "options": {**kept, "commission_pct": float(row["costs"]["pct"])},
        "start": "",
        "bars_sha256": None,
        "result_sha256": row.get("result_sha256"),
    }


def _history(plan: Mapping, raw: pd.DataFrame, start_ts: int) -> str:
    """Store what a Setup Lab idea did up to the start, because its run stores no returns.

    A trade that is open at the start ends there, so that its days count as held."""
    result = replay(plan, raw, data_files()).result
    pairs = zip(result["ts"], result["returns"], strict=True)
    past = [(ts, value) for ts, value in pairs if ts <= start_ts]
    return store_result(
        {
            **result,
            "ts": [ts for ts, _ in past],
            "returns": [value for _, value in past],
            "trades": [
                trade | {"exit_ts": min(trade["exit_ts"], start_ts)}
                for trade in result["trades"]
                if trade["entry_ts"] <= start_ts
            ],
        }
    )


def _finding(plan: Mapping, raw: pd.DataFrame) -> dict:
    """The field that says whether the script hides an open trade; empty when nothing was checked.

    An error of the script on these bars does not stop the follow: a rerun on few bars may fail
    where the daily update works, and the update writes down an error of its own."""
    try:
        hides = hides_open_trades(plan, raw, data_files())
    except PROBLEMS:
        return {}
    return {} if hides is None else {"hides_open": hides}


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


def _saved(name: str) -> Mapping:
    idea = saved_idea(name)
    if idea is None:
        raise FollowError(
            f'There is no saved idea "{_same_name(name)}". Print saved_ideas() from '
            "alpha_terminal.ideas.saved to see the names."
        )
    if idea["run"] is None:
        raise FollowError(
            f'"{idea["name"]}" has no test yet. '
            "Test it and save the run under the same name, then follow it."
        )
    return idea


def _begin(idea: Mapping, row: Mapping, hold: int, api: TerminalApi) -> dict:
    """The whole first line of a follow that begins after the last completed bar."""
    plan = _plan(idea, row, hold)
    raw = read_bars(api, plan["symbol"], Pacer())
    with call("follow"):
        bars = cleaned(plan, raw)
    last = int(bars["ts"].iloc[-1])
    plan["start"] = day_of(last)
    plan["bars_sha256"] = store_frame("candles", bars)["sha256"]
    if row["kind"] == SETUP_LAB:
        plan["result_sha256"] = _history(plan, raw, last)
        return plan
    return plan | _finding(plan, raw)


def _held(plan: Mapping) -> str:
    return f" Each match is held for {plan['hold']} bars." if plan["hold"] else ""


def _counting(plan: Mapping, row: Mapping) -> str:
    """How the follow counts, for a rule that is true often and for a run of before that count."""
    if plan["counted"] == TRADES:
        return (
            " The days of the rule lie close together, so each match that comes when no trade is "
            "open is a trade."
        )
    read = row.get("readings") or {}
    days, matches = read.get("match_days", 0), read.get("matches", 0)
    if row["kind"] != SETUP_LAB or "counted" in read or days == matches:
        return ""
    return (
        f" Its run joined {days} days into {matches} match{'' if matches == 1 else 'es'}, and the "
        "follow counts in the same way. To count as Setup Lab does today, run the rule again with "
        "setup_lab, save it and follow that run."
    )


def _late(plan: Mapping) -> str:
    return WRITES_LATE if plan.get("hides_open") else ""


def _start(name: str, hold: int, api: TerminalApi) -> str:
    idea = _saved(name)
    if said := _follows_already(journal().read()[0], idea):
        return said
    row = next((row for row in read_rows() if row["run_index"] == idea["run"]), None)
    if row is None:
        raise FollowError(f"Run {idea['run']} of this idea is not in the run ledger.")
    if reason := why_not(row):
        return reason
    plan = _begin(idea, row, hold, api)
    if not journal().add(lambda rows: [] if _follows_already(rows, idea) else [plan]):
        return _follows_already(journal().read()[0], idea)
    return (
        f'"{plan["name"]}" is followed on paper after {plan["start"]}: {plan["symbol"]} daily '
        f"bars, run {plan['run']}, {cost_words(plan['options']['commission_pct'])}.{_held(plan)}"
        f"{_counting(plan, row)} Each daily scan adds the new days. No order is sent.{_late(plan)}"
    )


# --- the challenger -------------------------------------------------------------------------------


def _version(challenger: int | str) -> tuple[Mapping, Mapping]:
    """A run number or the name of a saved idea, as an idea that can be followed, and its row."""
    idea = _saved(challenger) if isinstance(challenger, str) else None
    run = challenger if idea is None else idea["run"]
    rows = [] if isinstance(run, bool) else read_rows()
    row = next((row for row in rows if row["run_index"] == run), None)
    if row is None:
        raise FollowError(f"There is no run {run} in the run ledger.")
    if reason := why_not(row):
        raise FollowError(reason)
    if idea is not None:
        return idea, row
    if row["kind"] == SETUP_LAB:
        raise FollowError(
            f"Run {run} is a Setup Lab run, which keeps no rule text. Save it with save_idea and "
            "code=, then give the name of the saved idea here."
        )
    code = load_script(row["script_sha256"])
    return {"name": f"run {run}", "symbol": market_parts(row)[0], "code": code}, row


def _challenge(name: str, challenger: int | str, hold: int, api: TerminalApi) -> str:
    """Follow a second version beside the followed idea `name`; the one before it ends."""
    idea_id = _saved(name)["id"]

    def followed_now(rows: Iterable[Mapping]) -> Mapping | None:
        return next((plan for plan in active(rows) if plan["idea"] == idea_id), None)

    rows = journal().read()[0]
    if (idea := followed_now(rows)) is None:
        raise FollowError("The idea itself is not followed.")
    version, row = _version(challenger)
    key = f"{idea_id}~{row['run_index']}"
    known = challenger_of(rows, idea)
    if known is not None and known["idea"] == key:
        return f"Run {known['run']} is followed beside it since {known['start']}."
    plan = {**_begin({**version, "id": key}, row, hold, api), "beside": idea_id}
    ended: list[str] = []

    def make(now: list[dict]) -> list[dict]:
        # Another program may have ended the idea, or started this one, while the bars were read.
        still = followed_now(now)
        before = challenger_of(now, still) if still else None
        if still is None or (before is not None and before["idea"] == key):
            return []
        if before is None:
            return [plan]
        ended.append(f" Run {before['run']} is no longer followed; its lines stay.")
        return [{"type": "end", **own_fields(before)}, plan]

    if not journal().add(make):
        raise FollowError("The follow changed in the meantime. Ask again.")
    return (
        f"Run {plan['run']} ({plan['symbol']} daily bars, "
        f"{cost_words(plan['options']['commission_pct'])}) is followed beside it after "
        f"{plan['start']}.{_held(plan)}{_counting(plan, row)}{''.join(ended)} "
        f"Nothing changes by itself: the followed idea stays the followed idea.{_late(plan)}"
    )


# --- the calls ------------------------------------------------------------------------------------


def follow(
    name: str,
    hold: int = 5,
    *,
    challenger: int | str | None = None,
    api: TerminalApi | None = None,
) -> str:
    """Follow the saved idea `name` on paper from its last completed day on, and say so in words.

    `hold` is the number of bars each match of a Setup Lab idea is held; a script has its own exits.
    `challenger` is the number of a plain backtest, or the name of a saved idea, to follow beside
    it.
    """
    client = api or TerminalApi()
    said: list[str] = []
    try:
        said.append(_start(name, hold, client))
        if challenger is not None:
            said.append(_challenge(name, challenger, hold, client))
    except PROBLEMS as error:
        what = "No challenger is followed." if said else "Nothing is followed."
        said.append(f"{what} {error_words(error)}")
    finally:
        if api is None:
            client.close()
    return " ".join(said)


def unfollow(name: str) -> str:
    """End the follow of the saved idea `name` and its challenger; their lines stay."""
    wanted, of_hunt = _same_name(name), False

    def end(rows: list[dict]) -> list[dict]:
        nonlocal of_hunt, wanted
        live = active(rows)
        # As `follow` finds the saved idea: the exact name first, then other capitals.
        if (found := with_name(live, wanted)) is not None:
            wanted = found["name"]
        ideas = [plan for plan in live if plan["name"] == wanted]
        of_hunt = any(plan.get("kind") == HUNT for plan in ideas)
        beside = [challenger_of(rows, plan) for plan in ideas]
        return [{"type": "end", **own_fields(plan)} for plan in (*beside, *ideas) if plan]

    try:
        if not journal().add(end):
            return f'"{wanted}" is not followed.'
    except JournalError as error:
        return str(error)
    said = f'"{wanted}" is no longer followed. Its lines stay in the journal.'
    if of_hunt:
        from alpha_terminal.hunt.page import refresh_page

        said = f"{said} {refresh_page()}".strip()  # its page counts the followed ideas
    return said
