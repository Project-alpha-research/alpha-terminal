"""The words of a rank account: the first line, the table and what the owner must know beside it.

Why it is built this way: `rank_account` books and records; what the result says about itself is
kept here, so a change of wording never touches the money. The sentences on a class of markets are
those of the panel test. A text that gets too long shortens its lists of symbols, never its
sentences. Nothing here calculates a return and nothing decides anything.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.engine.split import MIN_BARS
from alpha_terminal.markets.bars import DAY_DEFINITION
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.panel_report import CHOSEN, sentences_of, winners_sentence
from alpha_terminal.research.rank_book import GONE_BARS
from alpha_terminal.research.sectors import NO_WORDS
from alpha_terminal.text import cut, fit, table

MOST_NAMES = 20
LISTED = 200  # characters for a list of symbols
LEAST_BARS = 2  # a market of the caller's own list needs this many
ROW_WORDS = {
    "rule": "The rule",
    "no_band": "Without a band (hold = buy)",
    "no_limit": "The rule without the sector limit",
    "all": "All ranked names",
    "chance": "By chance, middle",
}
_FILLS = (
    "Orders fill at the first price of the UTC day. For stocks that is a trade outside New York "
    "hours."
)
_SAME_LIST = "The accounts by chance use the same list, so they do not take this out."
_COMPARE = "The settings are there to compare; they are not best values."


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _pct(value: float, sign: str = "+") -> str:
    return f"{value:{sign}.1f}%" if math.isfinite(value) else NOT_DEFINED


def _names(size: str, now: int) -> str:
    return f"{size} of the ranked names ({now} at the last ranking)" if "%" in size else size


def _band(hold: str, used: int) -> str:
    """The hold band of the last ranking; a hold given as a number can be below buy."""
    if "%" in hold or int(hold) == used:
        return _names(hold, used)
    return f"{used} (hold {hold} is read as buy)"


def left_out(missing: Sequence[str], short: Sequence[str], size: int = LISTED) -> list[str]:
    """A sentence for the symbols the library lacks, and one for those with too few bars."""
    found = {
        "Not in the bars library": missing,
        f"Too few bars (fewer than {LEAST_BARS})": short,
    }
    return [f"{said}: {cut(', '.join(names), size)}." for said, names in found.items() if names]


def _first_line(data: Mapping, size: int) -> str:
    s = data["settings"]
    if s["symbols"] is None:
        what = f"{data['markets']} {data['classes'][0]} markets"
    else:
        what = f"{data['markets']} markets of your list ({cut(', '.join(s['symbols']), size)})"
    apart = f", {_plural(s['sleeves'], 'sleeve')}"
    if s["no_trade"]:
        apart += f", no trade within {s['no_trade']:g}% of a seat"
    if data["limited"]:
        each = " in each sleeve" if s["sleeves"] > 1 else ""
        apart += f", at most {_plural(s['max_per_sector'], 'new name')} of one sector{each}"
    pct = s["commission_pct"]
    paid = f"commission {pct:g}% a side" if pct > 0 else "commission 0, so not after costs"
    if data["commission_from"] == "default":
        paid += " (the default)"
    return (
        f'Rank account "{cut(s["name"], 80)}": {what}, {data["first"]} to {data["last"]} '
        f"({data['days']:,} days). Seats: {_names(s['buy'], data['seats'])}; a name leaves when "
        f"its place is below {_band(s['hold'], data['band'])}; {_plural(s['every'], 'day')} "
        f"between rankings{apart}; {paid}."
    )


def _holds_line(data: Mapping, most: int) -> str:
    held = data["holds"]
    more = f" and {len(held) - most} more" if len(held) > most else ""
    names = ", ".join(held[:most]) or "nothing"
    return f"Holds now: {names}{more}; last ranked on {data['last_ranked']}."


def _table(data: Mapping) -> str:
    rows = [
        ["", "Return a year", "Sharpe", "Worst fall", "Names bought a year", "Commission a year"]
    ]
    for key, found in data["rows"].items():
        rows.append(
            [
                ROW_WORDS[key],
                _pct(found["year_pct"]),
                f"{found['sharpe']:.2f}",
                _pct(found["fall_pct"], ""),
                f"{found['bought_a_year']:.1f}",
                f"{found['cost_pct_a_year']:.2f}%",
            ]
        )
    chance = data["rows"]["chance"]
    between = f"{_pct(chance['low_pct'])} to {_pct(chance['high_pct'])}"
    rows.append(["By chance, 5th to 95th percentile", between, "", "", "", ""])
    return table(rows)


def _limit_said(data: Mapping) -> list[str]:
    """What the limit did, each with its count and only when it happened."""
    said = []
    if data["passed_over"]:
        times = _plural(data["passed_over"], "time")
        said.append(f"The limit passed a stronger name over {times}.")
    if data["stayed"]:
        said.append(
            "A name that has a seat is not sent away by the limit. "
            f"{_plural(data['stayed'], 'time')} such a name stayed before a stronger one of its "
            "sector."
        )
    if data["unsectored"]:
        have = "market has" if data["unsectored"] == 1 else "markets have"
        said.append(
            f"{data['unsectored']} of the {data['markets']} {have} no sector word, "
            "so the limit does not count them."
        )
    if data["empty_seats"]:
        said.append(
            f"On {data['empty_seats']:,} of the {data['rankings']:,} rankings the limit left a "
            "seat empty; its money stayed in cash."
        )
    return said


def _sector_lines(data: Mapping) -> list[str]:
    """The account by sector, what the limit did, and always the day of the words."""
    if data["unsectored"] == data["markets"]:
        if data["settings"].get("max_per_sector") is None:
            return []
        why = "None of these markets has a sector word." if data["sector_day"] else NO_WORDS
        return [f"{why} So the account ran without the limit."]
    parts = ", ".join(f"{cut(word, 30)} {part:.0%}" for word, part in data["sectors_now"].items())
    said = [f"The account by sector now: {parts or 'nothing held'}."]
    if data["limited"]:
        said += _limit_said(data)
    said.append(
        f"The sector words are those of {data['sector_day']}. A company that changed its sector "
        "is counted under today's word in all years."
    )
    return [" ".join(said)]


def _split_lines(data: Mapping) -> list[str]:
    split = data["split"]

    def both(key: str, form: str) -> str:
        return " beside ".join(format(split[f"alpha{p}{key}"], form) for p in ("Earlier", "Recent"))

    at = split["alphaSplitDate"]
    lines = [
        f"The rule, earlier part ({data['first']} to {at}) beside recent part ({at} to "
        f"{data['last']}): return a year in percent {both('ReturnPerYearPct', '+.1f')}; "
        f"Sharpe {both('Sharpe', '.2f')}; worst fall in percent {both('MaxDrawdownPct', '.1f')}."
    ]
    for part in ("Earlier", "Recent"):
        if split[f"alpha{part}Bars"] < MIN_BARS:
            bars = _plural(split[f"alpha{part}Bars"], "day")
            lines.append(f"The {part.lower()} part has {bars}, so its numbers say little.")
    return lines


def _market_lines(data: Mapping) -> list[str]:
    known = sentences_of(data["classes"], data["first_list_day"])
    if data["settings"]["symbols"] is not None:
        chosen = CHOSEN
    elif flattered := winners_sentence(data["classes"][0]):
        chosen = f"{flattered} {_SAME_LIST}"
    else:
        chosen = "The markets are those of today's list, not of the list of each past day."
    return [" ".join([*known, chosen]), f"{DAY_DEFINITION} {_FILLS}"]


def _counted(data: Mapping) -> str:
    if not data["run_id"]:
        return "Not counted as a try."
    tries = "1 try" if data["variants"] == 1 else f"{data['variants']} tries"
    so_far = "1 try" if data["tries"] == 1 else f"{data['tries']} tries"
    run, more = data["run_id"], f"; {so_far} so far"
    said = f"Counted as {tries} at {data['market']} (run {run}{more})."
    return data["repeat"].counted(run, said, more)


def text_of(data: Mapping, notes: Sequence[str]) -> str:
    """The whole text. `notes` are the problems of this call; they stand before the figures."""
    return fit(
        [],
        range(MOST_NAMES),
        [],
        left_out=lambda count: "",  # each list says itself that it was cut
        draw=lambda shown: _lines(data, notes, max(1, len(shown))),
    )


def _lines(data: Mapping, notes: Sequence[str], most: int) -> list[str]:
    """The lines with at most `most` held names, and the other lists cut in the same part."""
    size = max(LISTED * most // MOST_NAMES, 20)
    looked, many = data["lookahead"], data["accounts_by_chance"]
    lines = [
        _first_line(data, size),
        *notes,
        *left_out(data["missing"], data["short"], size),
        *fault_lines(data["faults"], data["markets"]),
        _holds_line(data, most),
        _table(data),
        f"The rule made more than {data['more_than']} of {many} accounts by chance: the same "
        "rule, seats and days with the names swapped at random, so sleeves share names as often."
        + (" The accounts by chance keep no sector limit." if data["limited"] else ""),
        *_sector_lines(data),
        "Commission a year is in percent of the mean account.",
        *_split_lines(data),
        f"Orders without a price, not filled: {data['no_price']:,}. Holdings sold at their last "
        f"close because the bars stopped for {GONE_BARS} days: {data['gone']:,}. "
        f"Cash was {data['cash_pct']:.1f}% of the account on average.",
        *_market_lines(data),
    ]
    if looked["checked"] and not looked["flags"]:
        lines.append(f"Look-ahead: none found on {looked['checked']} shorter panels.")
    return [*lines, _COMPARE, _counted(data)]
