"""Why did a recorded run lose in one stretch of days: what each of six causes can account for.

Example prompts: "Why did it lose in spring 2022?" and "Why is the idea I follow losing?"

    from alpha_terminal.why_losing import why_losing
    print(why_losing(12, "2022-03-01", "2022-05-31"))
    print(why_losing("Turn of the month on SPY"))  # an idea followed on paper

Why it is built this way: a story about a loss is cheap, so each cause gets a figure on one scale
(`engine/loss_parts.py`), and the first line names a cause only when one stands out. This module
picks the stretch, finds the days the causes need, and puts the figures into words.

The shares of the data, the releases and the costs use the stretch alone. Those of the market, the
trades and the volatility compare it with the whole run (its average position, its usual losing
trade, its usual daily move), so bars after the stretch can move them. That is no look-ahead in a
test: the call explains a finished run, and nothing it finds goes back into one. It chooses
nothing, so it writes one ledger row that adds no try. For a followed idea it writes no row: the
idea was chosen before these days came, and its journal is the record (`follow/losing.py`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np
import pandas as pd

from alpha_terminal import checks
from alpha_terminal.engine.loss_parts import (
    DAY,
    HALF,
    WORST_TRADES,
    Part,
    Stretch,
    first_cause,
    how_common,
    pick_stretch,
    shares,
    trades_inside,
)
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.run_series import equity_by_bar, exposure_by_bar, returns_by_bar
from alpha_terminal.follow.losing import NotFollowed, OnPaper, on_paper
from alpha_terminal.markets.bars import JUMP_WORDS, gaps_and_jumps
from alpha_terminal.setup_lab.events import TITLES, release_days
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, cut, day, table

LITTLE = 0.05  # a smaller share is only named
UNUSUAL = 5  # of 100 redrawn histories
NOT_DAILY = "the bars of this run are not daily"
CHOSEN = "This stretch was chosen because the run lost in it, so it always shows a loss."
OVERLAP = "The causes overlap, so the shares do not add up to 100%."
OVER_ALL = "A share over 100% means that something else in the run made up for a part of it."
NO_INCOME = "Dividends and interest are not part of any trade here."
PAPER_ONLY = "Paper only. No order was sent."
LOOKS_BACK = "This looks back on days that are known now. It explains and does not predict."
# The name of a cause on the line of those that account for little or nothing.
SHORT_NAMES = {
    "market": "market",
    "trades": "worst trades",
    "costs": "costs",
    "releases": "releases",
    "data": "data jumps",
    "volatility": "larger moves",
}
# The entry in the table of checks (`checks.toml`) that looks closer at a cause.
NEXT = {"costs": "cost-fragile", "market": "bull-or-bear", "trades": "lucky-trades"}


@dataclass(frozen=True)
class _Days:
    """The bar times that two of the causes need, and why a cause was not looked at."""

    jumps: Collection[int] = ()
    releases: Collection[int] = ()
    left_out: Mapping[str, str] = field(default_factory=dict)


def _unreadable(rec: Recorded, who: str) -> str:
    """Why the parts of this loss cannot be worked out; empty when they can."""
    equity = equity_by_bar(rec)
    trades = rec.result["trades"]
    if not trades:
        return f"{who} made no trades, so it has no loss to explain."
    if any(t.get(k) is None for t in trades for k in ("entry_price", "exit_price", "qty")):
        return f"Run {rec.run} was recorded before trade prices were kept. Run the test again."
    if equity.iloc[-1] <= 0:
        return (
            f"{who} lost the whole account by {day(equity.index[-1])}, so there is no "
            "account left to measure the causes against. Test it with a smaller position."
        )
    times = {t[k] for t in trades for k in ("entry_ts", "exit_ts")}
    if not equity.index.isin(rec.bars["ts"]).all() or not times <= set(equity.index):
        return (
            f"The script of run {rec.run} changes the times of its bars, so its trades cannot be "
            "laid on the market's bars."
        )
    return ""


def _days(rec: Recorded, stretch: Stretch, api: TerminalApi) -> _Days:
    """The bars with a price jump and the bars of release days, for a run on daily bars."""
    if rec.market[1] != "1d":
        return _Days(left_out={"data": NOT_DAILY, "releases": NOT_DAILY})
    ts = rec.bars["ts"].to_numpy(dtype="int64")
    _, found = gaps_and_jumps(rec.bars.set_axis(pd.to_datetime(ts, unit="s")))
    jumps = [int(jump.day.timestamp()) for jump in found]
    released: list[np.ndarray] = []
    why = ""
    try:
        for event in TITLES:
            days = release_days(api, event, datetime.now(UTC))
            # A list that begins later would read as "no release lost anything".
            if not len(days):
                why = f'the calendar holds no days for "{event}"'
            elif days[0] * DAY > stretch.start:
                why = f'the calendar begins on {day(int(days[0]) * DAY)} for "{event}"'
            released.append(days)
    except TerminalApiError as error:
        why = cut(error, 250).rstrip(".")
    if why:
        return _Days(jumps, left_out={"releases": why})
    return _Days(jumps, ts[np.isin(ts // DAY, np.concatenate(released))].tolist())


def _names(held: float, parts: Sequence[Part]) -> dict[str, str]:
    """What the first line calls each cause."""
    return {
        "market": "the market's fall" if held > 0 else "the market's rise",
        "trades": "the three worst trades" if len(parts) >= WORST_TRADES else "the worst trades",
        "costs": "the commission",
        "releases": "the release days",
        "data": "the price jumps",
        "volatility": "the market's larger moves",
    }


def _ranked(found: Mapping[str, float]) -> list[str]:
    return sorted(found, key=lambda name: -found[name])


def answer(found: dict[str, float], names: Mapping[str, str]) -> str:
    """The first line: the cause that stands out, or why none does."""
    first, (top, second) = first_cause(found), _ranked(found)[:2]
    if first:
        return f"The largest cause is {names[first]}: about {found[first]:.0%} of the loss."
    if not found[top] > 0:
        return "Not settled: none of the causes accounts for a part of the loss."
    if found[top] < HALF:
        return (
            f"Not settled: no cause accounts for half of the loss. The largest is {names[top]}, "
            f"with about {found[top]:.0%}."
        )
    return (
        f"Not settled: {names[top]} and {names[second]} can each account for about the same part."
    )


def _causes(
    found: Mapping[str, float],
    held: float,
    parts: Sequence[Part],
    stretch: Stretch,
    days: _Days,
    names: Mapping[str, str],
) -> list[str]:
    """One line for each cause with a share worth words, largest first, then the others by name."""
    inside = {
        name: [ts for ts in times if stretch.start < ts <= stretch.end]
        for name, times in (("jumps", days.jumps), ("releases", days.releases))
    }
    part = {name: f"about {share:.0%}" for name, share in found.items()}
    part |= dict.fromkeys(days.left_out, "")
    size = f"{abs(held):.0%} of the account{', short' if held < 0 else ''}"
    aside = " outside the days with a price jump" if inside["jumps"] else ""
    jumped = ", ".join(day(ts) for ts in inside["jumps"][:3])
    if len(inside["jumps"]) > 3:
        jumped += f" and {len(inside['jumps']) - 3} more"
    unit = "daily move" if "data" in found else "move from bar to bar"
    words = {
        "market": f"The market {'fell' if held > 0 else 'rose'}{aside}. With the position it holds "
        f"on average ({size}), the run would have lost {part['market']} of this anyway.",
        "trades": f"What {names['trades']} lost beyond a usual losing trade of this run"
        f"{aside} is {part['trades']} of the loss.",
        "costs": f"The commission paid in the stretch, {sum(p.paid for p in parts):.1%} of the "
        f"account, is {part['costs']} of the loss.",
        "releases": f"Days of Fed decisions, US inflation and payrolls ({len(inside['releases'])} "
        f"in this stretch) lost more than that many days would take: {part['releases']} of the "
        "loss.",
        "data": f"Days with a one-day move {JUMP_WORDS} ({jumped}) lost {part['data']} of this. "
        "Check that the prices are real.",
        "volatility": f"The market's usual {unit} was larger than in the rest of the run. With "
        f"moves of the usual size the same trades would have lost {part['volatility']} less. It "
        "says that the days were wilder, not which way they went.",
    }
    ranked = _ranked(found)
    lines = [f"- {words[name]}" for name in ranked if found[name] >= LITTLE]
    little = [SHORT_NAMES[name] for name in ranked if found[name] < LITTLE]
    if little:
        lines.append(f"Little or nothing: {', '.join(little)}.")
    for name, why in days.left_out.items():
        lines.append(f"{SHORT_NAMES[name].capitalize()} were not looked at: {why}.")
    lines.append(OVERLAP)
    if any(share > 1.005 for share in found.values()):
        lines.append(OVER_ALL)
    return lines


def _worst(
    rec: Recorded, stretch: Stretch, last_real: float = float("inf")
) -> tuple[list[str], list[dict]]:
    """The trades that lost most inside the stretch, jump days included.

    A trade that leaves after `last_real`, the last real bar of a followed idea, is still open.
    """
    worst = sorted(trades_inside(rec, stretch), key=lambda p: p.moved)[:WORST_TRADES]
    rows = [
        {
            "entry": day(p.trade["entry_ts"]),
            "exit": day(p.trade["exit_ts"]) if p.trade["exit_ts"] <= last_real else "still open",
            "side": p.trade["direction"],
            "result": p.moved,
        }
        for p in worst
    ]
    if not rows:
        return ["No trade was open in the stretch."], []
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    cells = [
        [r["entry"], r["exit"], r["side"], f"{round(r['result'], 3) + 0.0:+.1%}"] for r in rows
    ]
    head = (
        "The worst trades, with their result inside the stretch only, in percent of the account "
        "before commission:"
    )
    return [head, table([["entry", "exit", "side", "result"], *cells])], rows


def _common(
    rec: Recorded, stretch: Stretch, depth: float, paper: OnPaper | None
) -> tuple[list[str], float | None]:
    returns = returns_by_bar(rec)
    if paper:  # the backtest alone: the followed days are not in the pool
        returns = returns[returns.index <= paper.start_ts]
    if len(returns) < 2:
        return ["The run has too few bars to redraw its history."], None
    named = f"why-losing:{rec.run}:{day(stretch.start)}:{day(stretch.end)}"
    seed = int.from_bytes(sha256(named.encode()).digest()[:8])
    share = how_common(returns.to_numpy(), depth, seed, length=paper.days if paper else None)
    count = round(share * 100)
    line = (
        f"In {count} of 100 redrawn stretches of {paper.days_words} the backtest fell at least "
        "this deep."
        if paper
        else f"In {count} of 100 redrawn histories as long as this run, there was a fall at least "
        "this deep."
    )
    if count <= UNUSUAL:
        line += " So this fall was unusual for this rule."
    if not paper:
        line += " The redrawn histories use all days of the run, these too."
    return [line], share


def _next(cause: str, run: int) -> list[str]:
    found = checks.shown([check for check in checks.table() if check.id == NEXT.get(cause)])
    return [f"To look at next: {check.code(run)} tells {check.reason}." for check in found]


def why_losing(
    run: int | str,
    start: str | None = None,
    end: str | None = None,
    *,
    api: TerminalApi | None = None,
) -> Reading:
    """What each of six causes can account for in the loss of run `run` from `start` to `end`.

    Text in place of a run number is the name of an idea followed on paper; only its days since the
    follow began are read. Digits that name no followed idea are a run number.
    Without dates it reads the deepest fall. `api` is for tests.
    """
    client = api or TerminalApi()
    paper = None
    try:
        if isinstance(run, str):
            try:
                paper = on_paper(run, start, end, client)
            except NotFollowed:
                if not run.isdecimal():
                    raise
        if paper:
            rec, equity, who = paper.rec, paper.equity, paper.who
        else:
            rec = load_run(run)
            equity, who = equity_by_bar(rec), f"Run {rec.run}"
        if problem := _unreadable(rec, who):
            raise RecordedError(problem)
        stretch = pick_stretch(who, equity, start, end)
    except RecordedError as error:
        return Reading(str(error), {})
    lost = 1 - float(equity[stretch.end] / equity[stretch.start])
    own = returns_by_bar(rec)
    if not own[stretch.holds(own.index.to_numpy())].sum() < 0:
        # Up 50% and down 40% loses a tenth, yet the two add up to a gain: no share of it exists.
        return Reading(
            f"{who} lost {lost:.1%} from {day(stretch.start)} to {day(stretch.end)}, but its "
            "returns there add up to a gain: large moves up and down cost it the difference, so "
            "the loss cannot be split over causes.",
            {},
        )
    return _explained(rec, stretch, lost, paper, client, chosen=start is None and end is None)


def _explained(
    rec: Recorded,
    stretch: Stretch,
    lost: float,
    paper: OnPaper | None,
    api: TerminalApi,
    *,
    chosen: bool,
) -> Reading:
    """The causes of the loss in words and figures; `paper` is set for a followed idea."""
    days = _days(rec, stretch, api)
    found = shares(rec, stretch, fault_days=days.jumps, release_days=days.releases)
    found = {name: share for name, share in found.items() if name not in days.left_out}
    held, parts = float(exposure_by_bar(rec).mean()), trades_inside(rec, stretch)
    names = _names(held, parts)
    close = rec.bars.set_index("ts")["close"]
    market = float(close[stretch.end] / close[stretch.start] - 1)
    count = int(stretch.holds(returns_by_bar(rec).index.to_numpy()).sum())
    worst_lines, worst = _worst(rec, stretch, *([paper.last_real] if paper else []))
    common_lines, common = _common(rec, stretch, lost, paper)
    said, beside = paper.beside_journal(stretch) if paper else ([], {})
    readings = rec.row.get("readings") or {}
    asked = {"from": day(stretch.start), "to": day(stretch.end)}
    lines = [
        answer(found, names),
        paper.headline() if paper else rec.headline(),
        f"From the close of {asked['from']} to the close of {asked['to']} ({count} bars) "
        f"the {'rerun' if paper else 'run'} lost {lost:.1%} and the market moved {market:+.1%}.",
        *said,
        *([CHOSEN] if chosen else []),
        "How much of the loss would be gone without each cause:",
        *_causes(found, held, parts, stretch, days, names),
        *([NO_INCOME] if {"alphaDividends", "alphaCashInterest"} & set(readings) else []),
        *worst_lines,
        *common_lines,
        # These calls read a recorded run, so they would not show the followed days.
        *([] if paper else _next(_ranked(found)[0], rec.run)),
        LOOKS_BACK,
        SURVIVORS,
        PAPER_ONLY if paper else record_look(rec.row, "why_losing", asked),
    ]
    figures = {
        **asked,
        "lost": lost,
        "market": market,
        "shares": found,
        "first_cause": first_cause(found),
        "worst_trades": worst,
        "how_common": common,
        **beside,
    }
    return Reading("\n".join(lines), figures)
