"""The text of a setup on many markets, short enough for the assistant to quote whole.

Every group and horizon keeps its row. When the text is too long the lines by year go first, then
the look-ahead sentences from the end, one of each market before a second one of any; each cut is
said and counted. It only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from itertools import chain, zip_longest

from alpha_terminal.setup_lab.report import (
    costs_line,
    day_text,
    part_text,
    percent,
    skipped_text,
)
from alpha_terminal.setup_lab.study import lookahead_facts

MANY_CHARS = 3000
GROUP_WORDS = {"stock": "stocks", "etf": "ETFs", "crypto": "coins"}
BLOCKS_NOTE = (
    "Rows on the same days are one event, so whole blocks of days are drawn again. "
    "With few blocks the true range is wider."
)
NO_YEARS = "The lines by calendar year are left out to keep this short; they are in .data."


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _left(data: dict) -> str:
    return f"{_count(data['left'], 'market')} {'is' if data['left'] == 1 else 'are'} left"


def _group_word(group: str) -> str:
    return GROUP_WORDS.get(group, group or "class not known")


def _horizon_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    limits = "no range: all matches fall in one block of days"
    if row["range"]:
        low, high = row["range"]
        limits = f"{percent(low)} to {percent(high)}, {row['blocks']} blocks"
    return [
        f"h={horizon} n={row['n']} ({_count(row['markets'], 'market')}, "
        f"{_count(row['weeks'], 'week')}) mean {percent(row['mean'])} "
        f"random {percent(row['random_mean'])} diff {percent(row['diff'])} ({limits}) "
        f"above {row['share_above']:.0%}",
        f"  diff earlier {part_text(row['earlier'])} | recent {part_text(row['recent'])}",
    ]


def _group_lines(group: str, found: dict, with_years: bool) -> list[str]:
    lines = [f"{_group_word(group)} ({found['markets']} read)"]
    for horizon, row in found["horizons"].items():
        lines += _horizon_lines(horizon, row)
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


def _lookahead_lines(checks: dict) -> list[tuple[str, str]]:
    """Market and sentence, the first sentence of every market before the second of any."""
    by_market = [[(s, fact) for fact in lookahead_facts(check)] for s, check in checks.items()]
    return [line for line in chain(*zip_longest(*by_market)) if line]


def _shown_lookahead(lines: list[tuple[str, str]], shown: int) -> list[str]:
    said = [f"{symbol}: {fact}" for symbol, fact in lines[:shown]]
    left = lines[shown:]
    if left:
        names = ", ".join(dict.fromkeys(symbol for symbol, _ in left))
        words = "sentence is" if len(left) == 1 else "sentences are"
        said.append(f"{len(left)} more look-ahead {words} left out, on: {names}.")
    return said


def _reading_lines(data: dict) -> list[str]:
    lines = [f"Markets read: {data['markets']}. Skipped: {skipped_text(data)}."]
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
    ]


def _tail(data: dict) -> list[str]:
    lines = _reading_lines(data)
    if data["left"]:
        lines.append(
            f"The {data['seconds']:g} seconds were used up: {_left(data)} and not in this answer."
        )
    lines += [
        f"Library's last day: {data['last_day']}. UTC days; stock lists hold survivors only.",
        *data["notes"],
    ]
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

    def text(with_years: bool, shown: int) -> str:
        rows = [_group_lines(g, found, with_years) for g, found in data["groups"].items()]
        return "\n".join(
            [
                *_head(data),
                *chain(*rows),
                *([] if with_years else [NO_YEARS]),
                *_fact_lines(data["groups"]),
                *_shown_lookahead(checks, shown),
                *_tail(data),
            ]
        )

    full = text(True, len(checks))
    shown = len(checks)
    while len(full) >= MANY_CHARS:
        full = text(False, shown)
        if shown <= 1:
            break
        shown -= 1
    return full
