"""A plan written down before the trade, and later the closed trade beside it.

Example prompts: "Write down my plan for NVDA: buy at 100, stop 94, out after 10 days, wrong if it
closes below the 50-day line." and "Did I keep my plans?"

    from alpha_terminal.own_trades.plan import plan_trade, plans, plan_kept
    print(plan_trade("NVDA", entry=100, stop=94, exit="after 10 days",
                     wrong_if="closes below the 50-day average", why="pullback"))
    print(plans())
    print(plan_kept("paper"))

Why it is built this way: a plan that is remembered later is always a good plan, so it is one line
of the dated notes, which nobody can change unseen. A trade gets the newest plan that was there
before it was opened, and a plan written later never counts. What is said of a trade is worked out
from the owner's own prices and days alone, so no market price is needed and a later split changes
neither side. `wrong_if` is shown and not judged: only the owner knows whether it came true.

Plans and trades are private: nothing goes to the ledger or a log, and nothing here sends an order.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from numbers import Real

import numpy as np

from alpha_terminal.ideas.saved import SavedIdeaError, saved_idea
from alpha_terminal.journal import JournalError
from alpha_terminal.notes.market import class_of
from alpha_terminal.notes.show import chain_state, leaving
from alpha_terminal.notes.write import (
    MAX_HOLD,
    PLAN,
    NoteError,
    answer,
    damaged,
    days_in,
    journal,
    market_name,
    one_line,
    one_of,
    store,
)
from alpha_terminal.own_trades.beside import (
    FACTS,
    SIDES,
    bars_held,
    facts,
    late_lines,
    plan_of_each,
)
from alpha_terminal.own_trades.read import OwnTrade, OwnTradesError
from alpha_terminal.own_trades.review import PAPER, PRIVATE, count, own_trades_from, rest_lines
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, cut, day, fit, table

PLANS_SHOWN, TRADES_SHOWN = 15, 12


# --- writing --------------------------------------------------------------------------------------


def _above_zero(value: object, what: str) -> float:
    real = isinstance(value, Real) and not isinstance(value, bool)
    if not real or not math.isfinite(value) or value <= 0:
        raise NoteError(f"{what} is a number above 0.")
    return float(value)


def _amount(value: float) -> str:
    """Two decimals, and more only for a price that has more, such as that of a currency."""
    exact = float(f"{value:.10g}")  # without the noise of a subtraction
    return f"{exact:,.2f}" if round(exact, 2) == exact else f"{exact:,.6g}"


def _read(
    symbol: str, entry: float, stop: float, side: str, target: float | None, days: int | None
) -> dict:
    """The parts of a plan that a program checks; raises `NoteError` for what cannot be one."""
    side = one_of(side, tuple(SIDES), "the direction is long or short.")
    paid, out = _above_zero(entry, "the entry"), _above_zero(stop, "the stop")
    goal = None if target is None else _above_zero(target, "the target")
    under, over = ("below", "above") if side == "long" else ("above", "below")
    if SIDES[side] * (paid - out) <= 0:
        raise NoteError(f"the stop of a {side} is {under} the entry.")
    if goal is not None and SIDES[side] * (goal - paid) <= 0:
        raise NoteError(f"the target of a {side} is {over} the entry.")
    whole = isinstance(days, int) and not isinstance(days, bool)
    if days is not None and not (whole and 1 <= days <= MAX_HOLD):
        raise NoteError(f"days is a whole number of bars from 1 to {MAX_HOLD}, such as 10.")
    return {
        "type": PLAN,
        "symbol": market_name(symbol),
        "direction": side,
        "entry": paid,
        "stop": out,
        "target": goal,
        "days": days,
    }


def _idea_words(name: str) -> str:
    said = f' followed() shows it under the idea "{cut(name, 60)}".'
    try:
        there = saved_idea(name) is not None
    except SavedIdeaError as error:
        return f"{said} {error}"
    return said if there else f"{said} There is no saved idea of that name yet."


def plan_trade(
    symbol: str,
    entry: float,
    stop: float | None = None,
    exit: str = "",
    wrong_if: str = "",
    *,
    direction: str = "long",
    target: float | None = None,
    days: int | None = None,
    qty: float | None = None,
    why: str = "",
    idea: str = "",
) -> str:
    """Store a plan before the trade: entry, stop, exit, and what would show that it is wrong.

    `exit` is free text. `target` (a price) and `days` (bars to hold at most) are the parts of it
    that `plan_kept` can check; "after 10 days" as the whole exit sets `days`. `idea` names a saved
    idea, so that `followed()` shows the plan under it.
    """
    if stop is None:
        return "Say at which price you are out when it goes against you: the stop."
    if not one_line(exit):
        return "Say when you leave the trade: the exit."
    if not one_line(wrong_if):
        return "Say what would show that you are wrong."

    def write() -> str:
        row = store(
            {
                **_read(
                    symbol, entry, stop, direction, target, days_in(exit) if days is None else days
                ),
                "qty": None if qty is None else _above_zero(qty, "the quantity"),
                "exit": str(exit),
                "wrong_if": str(wrong_if),
                "why": str(why),
                "idea": one_line(idea),
            }
        )
        risk = abs(row["entry"] - row["stop"])
        said = (
            f"Plan {row['n']} is stored: {row['symbol']} {row['direction']} at "
            f"{row['entry']:.10g}, stop {row['stop']:.10g}, out {cut(leaving(row), 400)}. "
            f"Wrong if: {cut(row['wrong_if'].rstrip('. '), 400)}."
        )
        if one_line(why):
            said += f" Why: {cut(why, 400)}."
        said += f" Risk: {_amount(risk)} a share, {100 * risk / row['entry']:.1f}% of the entry"
        if row["qty"] is not None:
            said += f"; {risk * row['qty']:,.2f} in money for {row['qty']:,.10g}"
        said += ". It is a note; no order is sent."
        if row["target"] is None and row["days"] is None:
            said += " Without target= or days=, only the stop can be checked later."
        return said + (_idea_words(row["idea"]) if row["idea"] else "")

    return answer(write)


# --- the list -------------------------------------------------------------------------------------


def _rows_of(rows: Iterable[Mapping | None]) -> list[Mapping]:
    return [row for row in rows if row is not None and row["type"] == PLAN]


def written_plans() -> tuple[list[Mapping], str]:
    """The plans in the order they were written, and a sentence when a line cannot be used."""
    rows, problems = journal().read()
    return _rows_of(rows), damaged(problems)


def _more(what: str) -> Callable[[int], str]:
    """The sentence on what is left out."""

    def said(number: int) -> str:
        if not number:
            return ""
        return f"{number} more {what if number == 1 else what + 's'} {_are(number)} not shown."

    return said


def _are(number: int) -> str:
    return "is" if number == 1 else "are"


def _plan_table(rows: Sequence[Mapping]) -> list[str]:
    head = ("no.", "day", "market", "", "entry", "stop", "exit", "wrong if")
    return [
        table(
            [
                head,
                *(
                    (
                        str(row["n"]),
                        row["at"][:10],
                        row["symbol"],
                        row["direction"],
                        f"{row['entry']:.10g}",
                        f"{row['stop']:.10g}",
                        cut(leaving(row), 50),
                        cut(row["wrong_if"], 50),
                    )
                    for row in rows
                ),
            ]
        )
    ]


def plans(symbol: str = "", open_only: bool = False) -> str:
    """The newest plans, after a line that says whether the chain of the notes is whole.

    A plan is open until `what_happened(<its number>, text)` says how it ended.
    """
    try:
        lines, cuts = journal().lines()
    except JournalError as error:
        return str(error)
    answered = {line.row["note"] for line in lines if line.row and line.row["type"] == "outcome"}
    rows = _rows_of(line.row for line in lines)
    wanted = one_line(symbol).upper()
    found = [
        row
        for row in reversed(rows)
        if wanted in ("", row["symbol"]) and not (open_only and row["n"] in answered)
    ]
    if not lines:
        return " ".join([*cuts, "There are no plans yet."])
    if not found:
        none = "No plan fits what you asked for." if rows else "There are no plans yet."
        return f"{chain_state(lines, cuts)}\n{none}"
    shown = found[:PLANS_SHOWN]
    hidden = len(found) - len(shown)
    return fit(
        [chain_state(lines, cuts)],
        shown,
        [],
        left_out=lambda n: _more("plan")(n + hidden),
        draw=_plan_table,
    )


# --- the trades beside their plans ----------------------------------------------------------------


def _first_day(start: object) -> date | None:
    try:
        return None if start is None else date.fromisoformat(one_line(start))
    except ValueError:
        raise OwnTradesError('start= is the first day to count, such as "2026-12-01".') from None


def _mean(trades: Sequence[Mapping]) -> str:
    return f"{np.mean([t['pct'] for t in trades]):+.2f}% ({len(trades)})" if trades else "none (0)"


def _trade_table(seen: Sequence[Mapping]) -> list[str]:
    head = ("closed", "market", "", "plan", "entry", "result", "what it did", "wrong if")
    body = []
    for one in seen:
        row = one["plan"]
        done = "; ".join(fact + number for fact, number in one["facts"].items())
        body.append(
            (
                one["closed"],
                cut(one["symbol"], 12),
                one["direction"],
                "none" if row is None else str(row["n"]),
                "" if row is None else f"{one['entry_pct']:+.1f}%",
                f"{one['pct']:+.2f}%",
                done,
                "" if row is None else cut(row["wrong_if"], 40),
            )
        )
    return [table([head, *body])] if body else []


def _beside(
    trades: Sequence[OwnTrade], pairs: Sequence[Mapping | None], api: TerminalApi
) -> tuple[list[dict], list[str]]:
    """One record for each trade, newest first, and the markets of an unknown kind."""
    classes: dict[str, str] = {}
    seen = []
    for trade, row in zip(trades, pairs, strict=True):
        if row is not None and row["days"] is not None and trade.symbol not in classes:
            classes[trade.symbol] = class_of(trade.symbol, api)[0]
        bars = bars_held(trade, classes.get(trade.symbol, ""))
        seen.append(
            {
                "closed": day(trade.closed.timestamp()),
                "symbol": trade.symbol,
                "direction": "long" if trade.side == 1 else "short",
                "pct": trade.pct,
                "plan": row,
                "entry_pct": None if row is None else 100 * (trade.entry / row["entry"] - 1),
                "facts": {} if row is None else facts(trade, row, bars),
            }
        )
    return seen[::-1], [symbol for symbol, known in classes.items() if not known]


def _count_lines(seen: Sequence[Mapping]) -> list[str]:
    """How often each fact holds, and the mean results with and without a plan."""
    held = [one for one in seen if one["plan"] is not None]
    lines = []
    if held:
        times = Counter(fact for one in held for fact in one["facts"])
        said = ", ".join(f"{fact} {times[fact]}" for fact in FACTS if times[fact])
        lines.append(f"Trades with a plan: {len(held)}. Of these: {said}. One can have several.")
    alone = [one for one in seen if one["plan"] is None]
    return [
        *lines,
        f"Mean result with a plan {_mean(held)}, without a plan {_mean(alone)}. "
        "Trades with a plan may differ in other ways too.",
    ]


def _how_read(seen: Sequence[Mapping], unknown: Sequence[str]) -> list[str]:
    """What the columns mean; nothing when no trade has a plan."""
    if all(one["plan"] is None for one in seen):
        return []
    said = (
        "Entry: the price paid against the planned one. Bars held: the weekdays after the opening "
        "day (every day for crypto); holidays are not known here. Whether you were wrong in the "
        "way you wrote down, only you know."
    )
    if unknown:
        said += f" Kind of market not known, counted in weekdays: {cut(', '.join(unknown), 80)}."
    return [said]


def plan_kept(source: str, start: str | None = None, *, api: TerminalApi | None = None) -> Reading:
    """Each closed trade beside the plan that was written before it was opened.

    `source` is what `review_trades` takes: "paper", "paper:<account name>" or a CSV file. `start`
    is the first day to count, such as "2026-12-01": trades opened before it are left out.
    """
    client = api or TerminalApi()
    try:
        since = _first_day(start)
        found = own_trades_from(source, api=client)
        rows, broken = written_plans()
        every = [*found.trades, *found.still_open]
        # Before `start` cuts the list: a plan that an earlier trade used is not free again.
        pairs = plan_of_each(every, rows)
        kept = [
            (trade, row)
            for trade, row in zip(every, pairs, strict=True)
            if since is None or trade.opened.date() >= since
        ]
        closed = [(trade, row) for trade, row in kept if isinstance(trade, OwnTrade)]
        seen, unknown = _beside([t for t, _ in closed], [row for _, row in closed], client)
    except (OwnTradesError, TerminalApiError, JournalError) as error:
        return Reading(str(error), {})
    finally:
        if api is None:
            client.close()
    with_plan = sum(one["plan"] is not None for one in seen)
    head = [f"{count(len(seen), 'closed trade', 'closed trades')}, {with_plan} with a plan."]
    if since is not None:
        head[0] += f" Only trades opened from {since} on (UTC) are counted."
    used = {row["n"] for row in pairs if row is not None}
    tail = [
        *(_count_lines(seen) if seen else []),
        *late_lines([trade for trade, _ in kept], rows, used),
        *_how_read(seen, unknown),
        *rest_lines(found),
        *([broken] if broken else []),
        *([] if found.kind == PAPER else [PRIVATE]),
    ]
    shown = seen[:TRADES_SHOWN]
    hidden = len(seen) - len(shown)
    text = fit(
        [*head, *found.notes],
        shown,
        tail,
        left_out=lambda n: _more("trade")(n + hidden),
        draw=_trade_table,
    )
    return Reading(text, {"trades": seen})
