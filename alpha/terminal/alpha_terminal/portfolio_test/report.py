"""The text of a portfolio test, short enough for the assistant to quote whole. It only formats."""

from __future__ import annotations

from collections.abc import Sequence

from alpha_terminal.engine.costs import SHORT_COST
from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.engine.lookahead import OTHER_CAUSES
from alpha_terminal.portfolio_test.trades import Found, days_with_both
from alpha_terminal.reports.words import LOST_MONEY, NO_EDGE_FACT, NOT_DEFINED
from alpha_terminal.research.panel_report import CHOSEN, sentences_of
from alpha_terminal.text import day, fit

NO_RANDOM_DATES = (
    "Random dates are not worked out for an account of several markets; sweep shows them for each "
    "market alone."
)
SHOWN = 3
NAMED = 5
ROWS = (
    ("total return", "return_pct", "{:+.1f}%"),
    ("return a year", "per_year_pct", "{:+.1f}%"),
    ("Sharpe", "sharpe", "{:.2f}"),
    ("worst fall", "worst_fall_pct", "{:.1f}%"),
    ("earlier return a year", "alphaEarlierReturnPerYearPct", "{:+.1f}%"),
    ("earlier Sharpe", "alphaEarlierSharpe", "{:.2f}"),
    ("earlier worst fall", "alphaEarlierMaxDrawdownPct", "{:.1f}%"),
    ("recent return a year", "alphaRecentReturnPerYearPct", "{:+.1f}%"),
    ("recent Sharpe", "alphaRecentSharpe", "{:.2f}"),
    ("recent worst fall", "alphaRecentMaxDrawdownPct", "{:.1f}%"),
)


def _named(symbols: Sequence[str]) -> str:
    more = f" and {len(symbols) - NAMED} more" if len(symbols) > NAMED else ""
    return ", ".join(str(s)[:20] for s in symbols[:NAMED]) + more


def _show(shape: str, value: float | None) -> str:
    return NOT_DEFINED if value is None else shape.format(value)


def _taken(data: dict) -> str:
    """How many trades there were, and why some were cut or left out."""
    text = (
        f"Recent is the last third of the time, from {data['alphaSplitDate']}. Trades: "
        f"{data['taken']} ({data['alphaEarlierTrades']} earlier, {data['alphaRecentTrades']} "
        f"recent). {data['cut']} were made smaller and {data['full']} not taken, because the "
        "account was full."
    )
    if data["empty"]:
        text += f" {data['empty']} more were not taken, because nothing was left in the account."
    return text


def _money(items: list[tuple[str, float]]) -> str:
    return ", ".join(f"{name} {value:+,.0f}" for name, value in items)


def _size(data: dict) -> str:
    n = len(data["symbols"])
    if data["size"] == "risk":
        return f"equal risk: shares of all {n} markets add up to 1, a calmer market gets more"
    return f"equal: 1/{n} of the account a trade"


def _left_out(count: int) -> str:
    if not count:
        return ""
    return f"{count} more note{' is' if count == 1 else 's are'} in .data['notes']."


def _idle_cash(share: float) -> str:
    """What the rest of the account earned; "" when there was no rest to speak of."""
    rest = 100 - round(share * 100)  # so that it adds up to 100% with the share as printed
    return f" The rest, {rest}% on average, was cash and earned nothing." if rest > 0 else ""


def render(data: dict) -> str:
    pct = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    costs = f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")
    limits = " ".join([*sentences_of(data["classes"]), CHOSEN])
    inside = (
        f" {data['inside']} fills use the script's own price inside the bar."
        if data["inside"]
        else ""
    )
    lines = [
        f"Portfolio test: {len(data['symbols'])} markets as one account, daily bars "
        f"{day(data['bars_from'])} to {day(data['bars_to'])} ({data['bar_count']} days). "
        f"UTC days. {limits}",
        f"Engine: Nautilus. Fills at the open of the bar the script names.{inside} Size, "
        f"{_size(data)}; parts of a share allowed. Never above 1x at an entry. "
        f"Start {data['capital']:,.0f}. Costs: {costs}.",
        "figure | the account | holding the same markets equally",
    ]
    for words, key, shape in ROWS:
        lines.append(f"{words} | {_show(shape, data[key])} | {_show(shape, data['hold'][key])}")
    lines.append(NO_RANDOM_DATES)
    if data["sharpe_range"]:
        low, high = data["sharpe_range"]
        lines.append(f"The account's Sharpe range: {low:.2f} to {high:.2f}.")
    lines.append(_taken(data))
    lines.append(
        f"Share of the account in the market: {data['mean_exposure']:.0%} on average, "
        f"{data['highest_exposure']:.2f}x at most at a close, {data['highest_at_entry']:.2f}x at "
        f"most just after an entry. Commission paid: {data['commission_paid']:,.0f}."
        f"{_idle_cash(data['mean_exposure'])}"
    )
    money = list(data["by_market"].items())
    shown = min(SHOWN, len(money) // 2)
    if shown:
        lines.append(
            f"Money by market, most: {_money(money[:shown])}; least: {_money(money[-shown:])}."
        )
    lines += fault_lines(data["faults"], len(data["symbols"]), held="trade")
    return fit(lines, data["notes"], [data["recorded"]], left_out=_left_out)


def _script_facts(found: Found) -> list[str]:
    """What the script did that a reader of the figures must know."""
    facts = []
    if found.errors:
        symbol, error = next(iter(found.errors.items()))
        facts.append(
            f"The script stopped on {len(found.errors)} markets, which stay in cash; "
            f"the first is {symbol}: {error}."
        )
    if found.not_reached:
        facts.append(
            f"The time ran out before {len(found.not_reached)} markets were run "
            f"({_named(found.not_reached)}). They are left out of both columns."
        )
    if found.flagged:
        facts.append(
            f"Look-ahead suspected on {len(found.flagged)} markets ({_named(found.flagged)}"
            "): trades changed when later bars, or the bar's own high, low, close and volume, were "
            f"changed. The script may read future bars; {OTHER_CAUSES}"
        )
    facts += found.best_price.sentences
    facts.append(
        f"Look-ahead: checked at {found.checked} cut points"
        + (f"; {found.check_errors} reruns stopped and say nothing" if found.check_errors else "")
        + (f"; {found.unchecked} markets not checked for lack of time" if found.unchecked else "")
        + "."
    )
    if found.fills_outside:
        facts.append(
            f"{found.fills_outside} fills lie outside their bar's low to high and could not have "
            "happened, so these numbers are not reliable."
        )
    if found.own_sizes:
        facts.append("The script's own sizes were not used.")
    if both := days_with_both(found.trades):
        facts.append(
            f"On {both} days an exit and a new entry both fill inside the bar. Daily bars do not "
            "show which came first; the exit is taken first, so its money can pay for the entry."
        )
    return facts


def facts(found: Found, data: dict) -> list[str]:
    """The plain facts of the test, one sentence each."""
    out = []
    if data["missing"]:
        out.append(f"Not in the bars library: {_named(data['missing'])}.")
    if not found.trades:
        out.append("The script made no trade on any of these markets, so the account is all cash.")
    if data["return_pct"] < 0:
        out.append(LOST_MONEY if data["commission_pct"] else "Lost money.")
    if (span := data["sharpe_range"]) and span[0] <= 0 <= span[1]:
        out.append(NO_EDGE_FACT)
    if any(not trade["long"] for trade in found.trades):
        out.append(SHORT_COST)
    out += _script_facts(found)
    if data["risk_unknown"]:
        out.append(
            f"{data['risk_unknown']} entries came before 20 returns were known and got an equal "
            "share."
        )
    return out
