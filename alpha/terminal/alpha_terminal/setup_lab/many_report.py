"""The text of a setup on many markets, short enough for the assistant to quote whole.

Every group and horizon keeps its row. When the text is too long the lines by year go first, then
the look-ahead sentences from the end, one of each market before a second one of any, then the names
of the markets with a fault in their bars, and last the earlier and recent parts of the two readings
beside all coins, or in the other groups the random means and the weeks; each cut is said. It only
formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from datetime import date
from itertools import chain, zip_longest

from alpha_terminal.engine.clean import CONTRACTS_JOINED
from alpha_terminal.home.bars import GAP_DAYS, JUMP_WORDS
from alpha_terminal.setup_lab.controls import TRADES
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.report import (
    costs_line,
    day_text,
    part_text,
    percent,
)
from alpha_terminal.setup_lab.scan_report import (
    CLOSE_TOGETHER,
    first_names,
    gap_words,
    jump_words,
    not_read_text,
    skipped_text,
)
from alpha_terminal.text import MAX_TEXT, fit

WIDE = "crypto-wide"  # the group that also holds the coins that left
GROUP_WORDS = {"stock": "stocks", "etf": "ETFs", "crypto": "coins"}
BLOCKS_NOTE = (
    "Rows on the same days are one event, so whole blocks of days are drawn again. "
    "With few blocks the true range is wider."
)
WIDE_NOTE = (
    "A coin that left or merged exits at its last close when its bars end before the horizon. "
    "Total loss: -100% less costs instead, for each match and random date where a coin left."
)
NO_YEARS = "The lines by calendar year are left out to keep this short; they are in .data."
NO_PARTS = (
    "So are the earlier and recent diffs of the coins that still trade and of the total loss."
)
# The random mean is the mean less the diff, so no figure is lost with it.
NO_RANDOM = "So are the random means (mean less diff) and the counts of weeks."

NO_NAMES = "The markets are named in .data."


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _left(data: dict) -> str:
    return f"{_count(data['left'], 'market')} {'is' if data['left'] == 1 else 'are'} left"


def _group_word(group: str) -> str:
    return GROUP_WORDS.get(group, group or "class not known")


def _horizon_lines(horizon: int, row: dict, in_full: bool) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    one_block = row["blocks"] < 2
    limits = (
        f"no range: {'all matches fall in one block of days' if one_block else 'too few matches'}"
    )
    if row["range"]:
        low, high = row["range"]
        limits = f"{percent(low)} to {percent(high)}, {row['blocks']} blocks"
    weeks = f", {_count(row['weeks'], 'week')}" if in_full else ""
    random = f"random {percent(row['random_mean'])} " if in_full else ""
    return [
        f"h={horizon} n={row['n']} ({_count(row['markets'], 'market')}{weeks}) "
        f"mean {percent(row['mean'])} {random}diff {percent(row['diff'])} ({limits}) "
        f"above {row['share_above']:.0%}",
        f"  diff earlier {part_text(row['earlier'])} | recent {part_text(row['recent'])}",
    ]


def _side_line(name: str, row: dict, with_parts: bool) -> str:
    """One reading beside all coins, on one line: its random mean and range are in `.data`."""
    if not row["n"]:
        return f"  {name}: n=0 no complete matches"
    line = f"  {name}: n={row['n']} mean {percent(row['mean'])} diff {percent(row['diff'])}"
    if not with_parts:
        return line
    return f"{line}, earlier {part_text(row['earlier'])} | recent {part_text(row['recent'])}"


def _side_lines(side: dict, with_parts: bool) -> list[str]:
    matches = f"{side['past_end']} match{'' if side['past_end'] == 1 else 'es'}"
    return [
        _side_line("coins that still trade", side["trading"], with_parts),
        _side_line(f"all coins, total loss on {matches}", side["total_loss"], with_parts),
    ]


def _group_lines(group: str, found: dict, with_years: bool, in_full: bool) -> list[str]:
    sides = found.get("sides")  # only the wide group has them
    close = f"; {CLOSE_TOGETHER}" if found["counted"] == TRADES else ""
    lines = [f"{'all ' if sides else ''}{_group_word(group)} ({found['markets']} read{close})"]
    for horizon, row in found["horizons"].items():
        lines += _horizon_lines(horizon, row, in_full or bool(sides))
        if sides:
            lines += _side_lines(sides[horizon], in_full)
    if with_years and found["years"]:
        years = ", ".join(f"{year} {part_text(p)}" for year, p in found["years"].items())
        lines.append(f"  diff by year, h={next(iter(found['horizons']))}: {years}")
    return lines


def _fact_lines(groups: dict) -> list[str]:
    """Each plain fact once, with the groups and horizons it holds for."""
    where: dict[str, dict[str, list[str]]] = {}
    for group, found in groups.items():
        for horizon, facts in found["facts"].items():
            for fact in facts:
                places = where.setdefault(fact, {})
                places.setdefault(_group_word(group), []).append(f"h={horizon}")
    return [
        f"{fact}: " + "; ".join(f"{group} {', '.join(hs)}" for group, hs in places.items())
        for fact, places in where.items()
    ]


def fault_lines(data: dict, with_names: bool) -> list[str]:
    """One line for each kind of fault in the bars, with the markets that have it."""
    kinds = {
        "jump": (f"a one-day move {JUMP_WORDS}", jump_words),
        "gap": (f"a gap over {GAP_DAYS} days", gap_words),
    }
    lines = []
    for kind, (what, words) in kinds.items():
        if found := data["faults"][kind]:
            verb = "has" if len(found) == 1 else "have"
            named = first_names([f"{fault['symbol']} ({words(fault)})" for fault in found])
            count = f"{len(found)} of {_count(data['markets'], 'market')}"
            lines.append(f"{count} {verb} {what}" + (f": {named}." if with_names else "."))
    return [*lines, NO_NAMES] if lines and not with_names else lines


def _lookahead_lines(checks: dict) -> list[tuple[str, str]]:
    """Market and sentence, the first sentence of every market before the second of any."""
    by_market = [[(s, fact) for fact in lookahead_facts(check)] for s, check in checks.items()]
    return [line for line in chain(*zip_longest(*by_market)) if line]


def _lookahead_left_out(left: list[tuple[str, str]]) -> str:
    if not left:
        return ""
    names = ", ".join(dict.fromkeys(symbol for symbol, _ in left))
    words = "sentence is" if len(left) == 1 else "sentences are"
    return f"{len(left)} more look-ahead {words} left out, on: {names}."


def _reading_lines(data: dict) -> list[str]:
    skipped = skipped_text(data)
    lines = [f"Markets read: {data['markets']}. Skipped: {skipped}.{not_read_text(data)}"]
    if data["first_error"]:
        lines.append(f"First error, on {data['first_error']}")
    return lines


def _nothing_read(data: dict) -> str:
    if data["left"]:
        sentence = (
            f"The {data['seconds']:g} seconds were used up before one market was read, so there "
            f"are no figures; {_left(data)}."
        )
    else:
        sentence = "No market could be read, so there are no figures."
    skipped = skipped_text(data) != "none"
    return "\n".join([sentence, *(_reading_lines(data) if skipped else [])])


def _head(data: dict) -> list[str]:
    return [
        f'Setup on many markets "{data["name"][:60]}": daily bars '
        f"{day_text(data['bars_from'])} to {day_text(data['bars_to'])}, each group apart. "
        f"{costs_line(data['commission_pct'], data['commission_from'])}",
        "random = mean of random dates on the same markets; diff = mean less random, with its 95% "
        "range; above = share of these markets whose mean is above their own random dates, "
        "about half by luck alone.",
        BLOCKS_NOTE,
        *([WIDE_NOTE] if data["group"] == WIDE else []),
    ]


def _held_line(data: dict) -> str:
    """What the bars hold and leave out, with their last day."""
    if data["group"] != WIDE:
        line = f"Library's last day: {data['last_day']}. UTC days; stock lists hold survivors only."
        return f"{line} {CONTRACTS_JOINED}" if "futures" in data["groups"] else line
    last = date.fromisoformat(data["last_day"])
    return (
        "Only pairs that began on Binance by August 2020. "
        f"Files end on {last.day} {last:%B %Y}. Coins that left may still trade elsewhere, so a "
        "total loss is harsher than life. UTC days."
    )


def _tail(data: dict) -> list[str]:
    lines = _reading_lines(data)
    if data["left"]:
        lines.append(
            f"The {data['seconds']:g} seconds were used up: {_left(data)} and not in this answer."
        )
    lines += [_held_line(data), *data["notes"]]
    if data["run_id"]:
        horizons = len(next(iter(data["groups"].values()))["horizons"])
        tries = "1 try" if data["tries"] == 1 else f"{data['tries']} tries"
        lines.append(
            f"Recorded as run {data['run_id']}, {tries} "
            f"({_count(data['markets'], 'market')}, {_count(horizons, 'horizon')})."
        )
    return lines


def render_many(data: dict) -> str:
    if not data["markets"]:
        return _nothing_read(data)
    checks = _lookahead_lines(data["lookahead"])
    said = [f"{symbol}: {fact}" for symbol, fact in checks]

    no_more = NO_PARTS if data["group"] == WIDE else NO_RANDOM

    def head(with_years: bool, with_names: bool = True, in_full: bool = True) -> list[str]:
        rows = [_group_lines(g, found, with_years, in_full) for g, found in data["groups"].items()]
        cuts = [*([] if with_years else [NO_YEARS]), *([] if in_full else [no_more])]
        return [
            *_head(data),
            *chain(*rows),
            *cuts,
            *_fact_lines(data["groups"]),
            *fault_lines(data, with_names),
        ]

    full = "\n".join([*head(True), *said, *_tail(data)])
    if len(full) < MAX_TEXT:
        return full

    def shorter(with_names: bool, in_full: bool) -> str:
        # The first look-ahead sentence always stays, so it goes with the head.
        return fit(
            [*head(False, with_names, in_full), *said[:1]],
            said[1:],
            _tail(data),
            left_out=lambda count: _lookahead_left_out(checks[len(checks) - count :]),
        )

    for with_names in (True, False):
        text = shorter(with_names, in_full=True)
        if len(text) < MAX_TEXT:
            return text
    return shorter(with_names=False, in_full=False)
