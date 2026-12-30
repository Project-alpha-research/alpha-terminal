"""The answer of `search_markets` in plain words, its page, and the script that goes on from a find.

Every market is named, also those where nothing was found, because "I went through all of them" must
be true. Markets with a corrected number above `SHOWN_TO` share one line in the text and keep their
own row on the page: that is a matter of room and no judgement.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx
import numpy as np

from alpha_terminal.engine.clean import DIVIDENDS_OUT, contracts_note, dividend_note
from alpha_terminal.engine.costs import SHORT_COST
from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.market_search.luck import MORE_DRAWS
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.words import SPLIT_NOTE
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.setup_lab.load import file_line
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import day, fit

LIMIT = 9000  # more than the usual 3,000: a search of 40 markets can hold 20 finds, all to be told
SHOWN_TO = 0.20
REASONS = 5  # markets that were not read whose reason stands in the text
LEAST = 1 / (1 + MORE_DRAWS)  # the smallest share the draws can tell
# How many of 100 planted edges were named with a corrected number of 5% or less, by the t the edge
# has for someone who knows the rule: 40 fresh made-up searches with buys only, 20 with shorts too.
EDGE_T = (5.6, 3.0, 1.5)
POWER = {False: (86, 48, 12), True: (75, 38, 9)}
LINKED_FROM = 0.1
LINKED = " Its days follow each other a little, so its luck number is too good."
SHRINK = (
    "A shown gain is that of the best of many rules, so expect less in new years. In made-up "
    "searches the true gain was about five sixths of the shown one for a corrected number to 5%, "
    "and about one fifth from 5% to 20%."
)
NOT_NOTHING = "Nothing found is not nothing there."
LISTS = (
    "Daily bars are UTC days with extended hours. Stock and fund lists hold survivors only, so "
    "buys look a little better than they were."
)
OWN_USUAL = "Each part is set against its own usual day, so both can lie under the whole."
KNOWN = "These years are known: the search read all of them. New days on paper are the clean test."


def _often(p: float, least: float) -> str:
    """A share of luck as people say it: "3 in 100", "1 in 5,000"; `least` is the smallest told."""
    if p >= 0.01:
        return f"{100 * p:.0f} in 100"
    said = f"1 in {float(f'{1 / p:.2g}'):,.0f}"
    return f"under {said}" if p <= least else said


def _gain(part: Mapping) -> str:
    return "no day in it" if part["over"] is None else f"{part['over']:+.2f}%"


def _hold(row: Mapping) -> str:
    """How long a trade lasts. A calendar rule is about the day it buys on, every other rule about
    the day before: without these words "every Tuesday" could be bought on Wednesday."""
    if row["family"] in ("weekday", "holiday"):
        return f"in at its open, {_days(row['hold'])}"
    if row["family"] in ("turn of the month", "part of the month", "months", "expiry"):
        return "in from the first open of these days to the open after the last"
    return _days(row["hold"]) if row["hold"] else "in for as long as it is so"


def _days(hold: int) -> str:
    return f"hold {hold} day{'' if hold == 1 else 's'}"


def rule_words(row: Mapping) -> str:
    side = "sell short, " if row["side"] == -1 else ""
    return f"{row['words']}; {side}{_hold(row)}"


def _find(row: Mapping, pct: float) -> str:
    whole, costs = row["whole"], "after costs" if pct else "not after costs"
    return (
        f"{row['symbol']}: {rule_words(row)}.\n"
        f"  A day in it paid {_gain(whole)} over a usual day ({whole['usual']:+.2f}%), "
        f"{costs}; earlier years {_gain(row['earlier'])}, recent years {_gain(row['recent'])}. "
        f"{whole['trades']} trades, {whole['days']} days in.\n"
        f"  Luck gives one as good: {_often(row['p'], LEAST)} on one market, "
        f"{_often(row['search_luck'], 0)} in a whole search like this. "
        f"Corrected number {_percent(row['corrected'])}."
        + (LINKED if abs(row["link"]) > LINKED_FROM else "")
    )


def _percent(value: float) -> str:
    return (
        "under 0.1%"
        if value < 0.001
        else f"{100 * value:.1f}%"
        if value < 0.1
        else f"{100 * value:.0f}%"
    )


def script_of(row: Mapping) -> str:
    """The rule as a script for `run_backtest`: the same days, in the engine's account."""
    trades = "in_out(inside)"
    if row["side"] == -1:
        trades = '[trade | {"dir": "short"} for trade in in_out(inside)]'
    return (
        f"# run: {row['symbol']} 1d\n"
        "from alpha_terminal.ideas.steps import in_out\n"
        "from alpha_terminal.market_search.effects import one_rule\n\n"
        f"inside = one_rule(df, {row['words']!r}, {row['hold']})\n"
        f"trades = {trades}\n"
    )


def _head(data: Mapping) -> list[str]:
    rows, pct = data["markets"], data["commission_pct"]
    tries = sum(row["tries"] for row in rows)
    costs = f"after {pct:g}% a side" if pct else "not after costs"
    first, last = min(r["bars_from"] for r in rows), max(r["bars_to"] for r in rows)
    at_five = sum(row["corrected"] <= 0.05 for row in rows)
    return [
        f"Search of single markets: {len(rows)} read, daily bars {day(first)} to {day(last)}, "
        f"{max(r['tries'] for r in rows):,} rules on each ({tries:,} tries), "
        f"{'buys and shorts' if data['shorts'] else 'buys only'}, in at the next open, {costs}.",
        "Below is the best rule of each market, the least likely to be luck first. "
        "A corrected number of 5% means: of the markets down to that line, about 1 in 20 is luck. "
        f"Markets with 5% or less: {at_five} of {len(rows)}.",
    ]


def _seen(data: Mapping) -> str:
    """What size of edge this search can see, in the moves of the middle market of the search."""
    rows = data["markets"]
    swing, bars = np.median([r["swing"] for r in rows]), np.median([r["bars"] for r in rows])
    # A rule that is in on one day of five: error of its mean less the usual day.
    said = ", ".join(
        f"{share} of 100 when it pays {2 * t * swing / np.sqrt(bars):.2f}% a day over usual days"
        for t, share in zip(EDGE_T, POWER[data["shorts"]], strict=True)
    )
    return (
        f"{NOT_NOTHING} In made-up searches of 40 markets over ten years this one named, of "
        f"planted edges that are in on one day of five: {said}. "
        "Effects that are not on the list are not seen."
    )


def _about(data: Mapping) -> list[str]:
    """What the figures hold and leave out, for the text and for the page."""
    rows = data["markets"]
    files = [row["symbol"] for row in rows if row["file"]]
    others = [row["symbol"] for row in rows if not row["file"]]
    lines = [_seen(data), SHRINK, f"{SPLIT_NOTE} {OWN_USUAL} {KNOWN}"]
    lines += fault_lines(data["faults"], len(rows), held="trade")
    lines += [
        file_line(files)
        if len(files) < 6
        else f"Data: {len(files)} My Data files, local files and not LSE market data."
    ]
    lines += [LISTS if others else "", contracts_note(others)]
    # The long histories of `import_long` are files, and they too leave dividends out.
    sources = {name: "" for name in others} | {name: "My Data file" for name in files}
    unpaid = any(dividend_note(name, None, source) for name, source in sources.items())
    lines += [DIVIDENDS_OUT if unpaid else ""]
    lines += [SHORT_COST if data["shorts"] else "", *data["notes"]]
    return [line for line in lines if line]


def _left(data: Mapping) -> list[str]:
    if not data["left"]:
        return []
    names = ", ".join(data["left"])
    return [f"The {data['seconds']:g} seconds were used up. Not read yet: {names}."]


def _not_read(data: Mapping, most: int | None = None) -> list[str]:
    """The markets that gave no bars: the first `most` with the reason, the others by name."""
    unread = list(data["not_read"].items())
    lines = [f"{name} was not read. {why}" for name, why in unread[:most]]
    if others := unread[len(lines) :]:
        named = ", ".join(name for name, _ in others)
        lines.append(f"Also not read, with each reason in .data: {named}.")
    return lines


def _tail(data: Mapping, quiet: list[Mapping], page: str) -> list[str]:
    lines = []
    if quiet:
        named = ", ".join(row["symbol"] for row in quiet)
        lines.append(
            f"No rule stands apart from luck in {len(quiet)}: {named}. "
            f"Their corrected numbers are over {SHOWN_TO:.0%}."
        )
    lines += _about(data)
    lines += [*_not_read(data, REASONS), *_left(data)]
    if data["run_id"]:
        said = f"Recorded as run {data['run_id']}: each rule counts as a try at each market."
        lines.append(data["repeat"].counted(data["run_id"], said))
    lines.append(page)
    if len(quiet) < len(data["markets"]):
        best = data["markets"][0]
        lines += [
            f"To go on with {best['symbol']}, send this to run_backtest. For another line put "
            'its market, words and hold in; 0 is "as long as it is so". It adds holding, random '
            "dates, the account and the look-ahead check:",
            script_of(best),
        ]
    return lines


def render(data: dict) -> str:
    if not data["markets"]:
        why = [*_not_read(data, REASONS), *_left(data)]
        return "\n".join(["No market was read, so there are no figures.", *why])
    shown = [row for row in data["markets"] if row["corrected"] <= SHOWN_TO]
    quiet = data["markets"][len(shown) :]
    items = [_find(row, data["commission_pct"]) for row in shown]
    return fit(
        _head(data),
        items,
        _tail(data, quiet, write_page(data)),
        limit=LIMIT,
        left_out=lambda n: (
            f"{n} more with a corrected number to {SHOWN_TO:.0%} are on the page." if n else ""
        ),
    )


def write_page(data: Mapping) -> str:
    """Every market with its best rule, in the owner's Notebooks; the sentence to print."""
    lines = [Line("Search of single markets", 28, bold=True), *(Line(s, 14) for s in _head(data))]
    lines += [
        Line(
            _find(row, data["commission_pct"])
            if row["words"]
            else f"{row['symbol']}: no rule traded often enough.",
            13,
        )
        for row in data["markets"]
    ]
    lines += [Line(line, 14) for line in (*_not_read(data), *_left(data), *_about(data))]
    try:
        page = write_named_page("market-search", "Search of single markets", layout(lines)[0]).name
    except (ReportError, TerminalApiError, httpx.HTTPError, OSError) as error:
        return f"The page was not written. {error}"
    return f"Every market has its line on the page: open Workspace, Notebook, {page}."
