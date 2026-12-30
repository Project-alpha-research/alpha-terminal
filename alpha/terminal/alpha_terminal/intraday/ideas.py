"""Known day rules, ready to run, and the night against the day.

Example prompts: "Test the opening range breakout on SPY." and "Does SPY earn its money at night or
during the day?"

    from alpha_terminal.intraday.ideas import day_idea, night_day
    print(day_idea("opening-range", "SPY"))
    print(night_day("SPY"))

Why it is built this way: a day rule goes through `sweep`, so it gets the same engine, cost,
look-ahead check and ledger row as every other backtest. What a day rule adds is said beside it: it
trades so often that the commission can be larger than the move. The night against the day is no
trade rule; it is read from the sessions, and its row counts two tries, one for each half.

Sources for the night and the day: Cliff, Cooper and Gulen 2008, "Return Differences between
Trading and Non-Trading Hours" (working paper); Lou, Polk and Skouras 2019, "A Tug of War"
(Journal of Financial Economics 134).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pandas as pd

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.costs import cost_note
from alpha_terminal.engine.ledger import LedgerError, market_key, read_rows
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.split import last_third
from alpha_terminal.intraday.day_ideas import SCRIPTS, night_and_day
from alpha_terminal.intraday.load import MINUTES, IntradayError, load_intraday
from alpha_terminal.intraday.report import (
    CLOCK,
    NEW_YORK_HOURS,
    hours_lines,
    running_session,
)
from alpha_terminal.intraday.sessions import day_table, session_faults, sessions
from alpha_terminal.setup_lab.blocks import mean_range
from alpha_terminal.setup_lab.study import read_market, record
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day, fit, table

KIND = "night_day"
YEAR_SECONDS = 365.25 * 86_400
SESSIONS_A_YEAR = 252
WEEK = 7
MOST_BARS = (
    "The terminal loads at most 100,000 bars: all of a stock's ten years, about the last six years "
    "of a coin."
)
DIVIDEND = "The night's move holds the dividend's fall but not the dividend."
BETWEEN = 'The "night" here is the time between two New York sessions, weekends included.'

# --- the day rules --------------------------------------------------------------------------------


def _few(value: float) -> str:
    """252, 50 and 4, but 0.4: a small number must not be shown as nothing."""
    return f"{value:,.0f}" if value >= 10 else f"{round(value, 1):g}"


def _cost_line(row: Mapping, ledger: Sequence[Mapping]) -> str | None:
    """The first bar of a run and what its trades pay a year; None for a run not recorded."""
    if not row["ok"] or not row["runId"]:
        return None
    run = ledger[row["runId"] - 1]
    years = (run["bars_to"] - run["bars_from"]) / YEAR_SECONDS
    if years <= 0:
        return None
    trades, both = row["trades"] / years, 2 * row["commissionPct"]
    if both:
        # Two digits, or more where two would round the owner's fee away.
        rate = max(f"{both:.2f}", f"{round(both, 4):g}", key=len)
        cost = f"x {rate}% = {_few(trades * both)}% a year in commission"
    else:
        cost = "at commission 0, so not after costs"
    return (
        f"{row['symbol']}: the first bar is of {day(run['bars_from'])}; "
        f"about {_few(trades)} trades a year {cost}."
    )


def _cost_lines(rows: Sequence[Mapping]) -> list[str]:
    try:
        ledger = read_rows()
    except LedgerError:
        return []  # the runs say themselves that they are not recorded
    return [line for row in rows if (line := _cost_line(row, ledger))]


def day_idea(
    name: str | None = None,
    symbol: str | None = None,
    seconds: float = 540,
    *,
    commission_pct: float | None = None,
    params: Mapping[str, float] | None = None,
    api: TerminalApi | None = None,
) -> Reading:
    """Backtest one of the known day rules on 30-minute bars; without a name, list them.

    Run it through `run_python` with a timeout of 600. Without `symbol` it runs the rule's usual
    markets. `commission_pct` is the owner's own fee in percent a side, and `params` a rule's own
    setting: `vwap-return` takes `{"away": 0.7}` (0.5 when not given). Each is a new run and a new
    try.
    """
    idea = SCRIPTS.get(name)
    if idea is None:
        lead = "The day rules are:" if name is None else f"No day rule is named {name!r}. They are:"
        lines = [lead, *(f"{key}: {one.rule}" for key, one in SCRIPTS.items())]
        return Reading("\n".join(lines), {"names": list(SCRIPTS)})
    options: dict = {} if commission_pct is None else {"commission_pct": commission_pct}
    if params:
        options["params"] = dict(params)
    markets = [symbol] if symbol else list(idea.markets)
    with contextlib.redirect_stdout(io.StringIO()):  # `sweep` prints; its text is shown below
        found = sweep(
            idea.script, markets, timeframe="30m", options=options, seconds=seconds, api=api
        )
    lines = [f"{name}: {idea.rule}", f"Source: {idea.source}"]
    if params:
        sent = ", ".join(f"{key} = {value}" for key, value in params.items())
        lines.append(f"Parameters sent: {sent}, in place of the rule's own.")
    lines += [found["text"], *_cost_lines(found["rows"]), MOST_BARS]
    if found["left"]:
        calls = ", ".join(f'day_idea("{name}", "{left}")' for left in found["left"])
        lines.append(f"For a market that is left, the call here is {calls}.")
    return Reading("\n".join(lines), {"name": name, "sweep": found})


# --- the night and the day ------------------------------------------------------------------------


def _half(moves: pd.Series) -> dict:
    mean = float(moves.mean())
    return {
        "mean": mean,
        "above": float(100 * moves.gt(0).mean()) if len(moves) else math.nan,
        "year": mean * SESSIONS_A_YEAR,
        "spread": float(moves.std()),
    }


def _parts(moves: pd.DataFrame, ts: pd.Series) -> dict[str, dict]:
    """The figures over all sessions, the split reading, and each calendar year, newest first."""
    early = ts < last_third(ts.iloc[0], ts.iloc[-1])
    years = pd.Series([date.year for date in moves.index], index=moves.index)
    chosen = {"All": moves, "Earlier part": moves[early], "Last third": moves[~early]}
    chosen |= {str(year): moves[years == year] for year in sorted(years.unique(), reverse=True)}
    return {
        name: {"sessions": len(part), "night": _half(part["night"]), "day": _half(part["day"])}
        for name, part in chosen.items()
    }


def _ranges(moves: pd.DataFrame, ts: pd.Series, symbol: str) -> dict:
    """One seed for all three, so that each is read from the same drawn weeks."""
    values = {
        "night": moves["night"],
        "day": moves["day"],
        "difference": moves["night"] - moves["day"],
    }
    return {
        name: mean_range(ts.to_numpy(), one.to_numpy(), WEEK, symbol)[0]
        for name, one in values.items()
    }


def _cells(half: Mapping) -> list[str]:
    forms = {"mean": "+z.3f", "above": ".0f", "year": "+z.1f", "spread": ".2f"}
    return ["-" if math.isnan(half[k]) else format(half[k], form) for k, form in forms.items()]


def _table(parts: Sequence[tuple[str, dict]]) -> list[str]:
    head = ["", "sessions"]
    head += [f"{half} {name}" for half in ("night", "day") for name in ("mean", "up", "x252", "sd")]
    rows = [
        [name, f"{part['sessions']:,}", *_cells(part["night"]), *_cells(part["day"])]
        for name, part in parts
    ]
    return [table([head, *rows])]


def _range_line(ranges: Mapping) -> str:
    if ranges["night"] is None:
        return "No 95% range: the sessions lie in one week."
    named = {"night": "night", "day": "day", "difference": "night less day"}
    shown = [
        f"{word} {ranges[key][0]:+z.3f}% to {ranges[key][1]:+z.3f}%" for key, word in named.items()
    ]
    return f"95% range of the mean, from whole weeks drawn again: {', '.join(shown)}."


def _text(data: Mapping, lead: Sequence[str]) -> str:
    symbol, pct = data["symbol"], data["commission_pct"]
    net = data["after_costs"]
    lines = [_range_line(data["ranges"]), cost_note(pct, data["commission_from"])]
    if pct:
        lines.append(
            "Buying each evening and selling each morning pays the commission twice a session: the "
            f"mean night is then {net['night']:+z.3f}%, x252 "
            f"{net['night'] * SESSIONS_A_YEAR:+z.1f}%. Buying each morning and selling each "
            f"evening: {net['day']:+z.3f}%, x252 {net['day'] * SESSIONS_A_YEAR:+z.1f}%."
        )
    if NEW_YORK_HOURS in lead:
        lines.append(BETWEEN)
    if "/" not in symbol and not symbol.upper().endswith(".F"):
        lines.append(DIVIDEND)
    lines += [CLOCK, *data["notes"]]
    if data["run_id"]:
        market = market_key(symbol, data["timeframe"])
        said = f"Recorded as run {data['run_id']}: 2 tries on {market}."
        lines.append(data["repeat"].counted(data["run_id"], said))
    head = [
        *lead,
        "Night: from the last close to the open. Day: from the open to the close. In percent a "
        "session, before costs: mean, share above 0 (up), mean x 252, standard deviation (sd). "
        "The last third is by time.",
    ]
    return fit(
        head,
        list(data["parts"].items()),
        lines,
        left_out=lambda count: f"Earlier years not shown: {count}; all are in .data." * (count > 0),
        draw=_table,
    )


def night_day(
    symbol: str,
    timeframe: str = "30m",
    commission_pct: float | None = None,
    *,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """What `symbol` made from each close to the next open, and from each open to its close.

    `commission_pct` is the owner's own fee in percent a side. `data["moves"]` has one row a
    session.
    """
    now = now or datetime.now(UTC)
    try:
        bars = load_intraday(symbol, timeframe, api=api, now=now)
        marked = sessions(bars, timeframe, max(30, MINUTES[timeframe]))
    except (IntradayError, TerminalApiError) as error:
        return Reading(str(error), {})
    running = running_session(now)
    over = marked[marked["day"] != running]
    whole = day_table(over, timeframe)
    moves = night_and_day(whole)
    lead = [f"{symbol}: {bars.attrs['note']}", *hours_lines(symbol, timeframe)]
    lead.append(
        f"{len(moves):,} sessions. Left out: {whole.attrs['incomplete']:,} incomplete (without "
        f"their first or last bar), {len(whole) - len(moves):,} without a whole session before."
    )
    if contracts := contract_note(symbol, bars):
        lead.append(contracts)
    if running:
        lead.append(f"The session of {running} is still running, so it is not counted.")
    if moves.empty:
        # No move was looked at, so there is no try to record.
        lead.append(
            "No two whole sessions follow each other here, so there is no night to measure."
        )
        return Reading("\n".join(lead), {})
    ts = whole.loc[moves.index, "ts"]
    data = {
        **read_market(bars, symbol, 0, commission_pct, 0),
        "timeframe": timeframe,
        "moves": moves,
        "incomplete": whole.attrs["incomplete"],
        "parts": _parts(moves, ts),
        "ranges": _ranges(moves, ts, symbol),
    }
    data["notes"] += session_faults(over)
    pct = data["commission_pct"]
    data["after_costs"] = {half: float(moves[half].mean()) - 2 * pct for half in moves}
    key = json.dumps([KIND, symbol, timeframe, data["bars_to"], pct])
    same = settings_key(KIND, market=symbol, timeframe=timeframe, commission_pct=pct)
    record(KIND, data, 2, {}, hashlib.sha256(key.encode()).hexdigest(), settings_key=same)
    return Reading(_text(data, lead), data)
