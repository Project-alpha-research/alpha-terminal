"""The words of a mix of ideas: the four accounts, each idea alone, and the money each one gets.

Why it is built this way: `mix` reads and records; the text is made here from its data alone. With
many ideas only those with the most money are shown and the rest is counted, so the text can be
quoted whole. No way is called the best: the ranges say what the days can tell.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from alpha_terminal.engine.clean import DIVIDENDS_OUT, dividend_note
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.follow.book import cost_words
from alpha_terminal.ideas.memory_records import joined
from alpha_terminal.ideas.together import said_lines
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import cut, day, fit, table

SHOWN = 6
NAME = 26  # characters of a name in the text; `data` holds the whole name
SAID = 200  # characters for the lines on what was left out
NAMED = 3  # ideas without money that are named
_NO_DIVIDENDS = ("crypto", "forex", "futures")  # groups of a rank account that pay none
_CHARGED = (
    "Moving money is charged as if each idea were fully invested, so this cost is on the high side."
)
_WORDS = (
    "Equal parts need no estimate. The other three are worked out from past days only.",
    "An idea that is often out of the market looks calm, so the last three give it more money.",
    "The ideas were chosen after their tests were seen, so every row looks better than the future "
    "will.",
)


def text_of(data: dict) -> str:
    ideas, ranked = data["ideas"], _most_money(data)

    def left_out(count: int) -> str:
        shown = min(len(ranked), SHOWN) - count
        return not_shown(
            [ideas[i] for i in ranked[shown:]], f"The {shown} with the most money are shown"
        )

    return fit(
        [*data["notes"], _headline(data), *said_lines(data["left_out"], SAID)],
        ranked[:SHOWN],
        [
            _beside_equal(data["beside_equal"]),
            *_still(data),
            *closing_lines(data, _WORDS),
        ],
        left_out=left_out,
        draw=lambda shown: _of_the_ideas(data, sorted(shown)),
    )


def closing_lines(data: dict, words: Sequence[str]) -> list[str]:
    """What stands under the figures of every mix, with the `words` of this one."""
    no_spy = "Calm and falling days are left out: SPY's bars cannot be read."
    return [
        *([no_spy] if data["fell"] is None else []),
        *words,
        SURVIVORS,
        *([DIVIDENDS_OUT] if any(_pays_dividends(idea.symbol) for idea in data["ideas"]) else []),
        *dict.fromkeys(idea.contracts for idea in data["ideas"] if idea.contracts),
        *_counted(data),
    ]


def _most_money(data: dict) -> list[int]:
    """The numbers of the ideas, first those with the most money in any way now.

    Equal parts are left out: they are the same for each and would hide the smaller differences.
    """
    ways = [found for way, found in data["weights"].items() if way != "equal"]
    most = [max(weights.iloc[-1, i] for weights in ways) for i in range(len(data["ideas"]))]
    return sorted(range(len(most)), key=lambda i: (-most[i], i))


def not_shown(ideas: Sequence, shown: str) -> str:
    """How many ideas are left out and what they pay, after `shown`: the words on those shown."""
    if not ideas:
        return ""
    low, high = min(idea.pct for idea in ideas), max(idea.pct for idea in ideas)
    paid = f"{low:.2f}%" if low == high else f"{low:.2f}% to {high:.2f}%"
    are = "idea is" if len(ideas) == 1 else "ideas are"
    free = sum(idea.pct == 0 for idea in ideas)
    return (
        f"{shown}; {len(ideas)} more {are} not shown. Their "
        f"commission is {paid} a side{f', and {free} not after costs' if free else ''}."
    )


def _headline(data: dict) -> str:
    what = "paper days" if data["paper"] else "recorded runs"
    return (
        f"{len(data['ideas'])} ideas in one account, from their {what}: {data['bar_count']:,} "
        f"common days, read from {data['first']} to {day(data['bars_to'])}. The parts are set "
        f"at each month's last close from the {data['past_days']} days before. Moving money: "
        f"{cost_words(data['commission_pct'])}."
    )


def _of_the_ideas(data: dict, shown: Sequence[int]) -> list[str]:
    """The lines and tables that have a row for each shown idea."""
    return [
        *idea_lines(data, shown),
        *account_lines(data, shown),
        *_weights(data, shown),
    ]


def _name(data: dict, i: int) -> str:
    return cut(data["ideas"][i].name, NAME)


def idea_lines(data: dict, shown: Sequence[int]) -> list[str]:
    """The number, the market and the commission of each shown idea, and each doubt once.

    The ideas that are not shown count in the accounts, so a doubt counts them too.
    """
    lines, doubts = [], {}
    costs = dict.fromkeys(cost_words(data["ideas"][i].pct) for i in shown)
    for i in shown:
        idea = data["ideas"][i]
        cost = f", {cost_words(idea.pct)}" if len(costs) > 1 else ""
        lines.append(f"{i + 1}: {_name(data, i)}, {cut(idea.symbol, NAME)}{cost}")
    if len(costs) == 1:
        lines.append(f"Each of these ideas by itself: {next(iter(costs))}.")
    for i, idea in enumerate(data["ideas"]):
        for doubt in idea.doubts:
            doubts.setdefault(doubt, []).append(i)
    for doubt, found in doubts.items():
        named = [str(i + 1) for i in found if i in shown]
        more = len(found) - len(named)
        who = [*named, *([f"{more} not shown"] if more else [])]
        lines.append(f"{joined(who)}: {doubt}")
    return lines


def account_lines(data: dict, shown: Sequence[int]) -> list[str]:
    """The table of the accounts and of each shown idea alone, with what must be said of it."""
    head = ["", "a year", "Sharpe", "worst fall", "moving a year"]
    if data["fell"] is not None:
        head += ["calm days", "falling days"]

    def row(name: str, found: dict, key: object) -> list[str]:
        cells = [
            name,
            f"{found['return']:+z.1f}%",
            NOT_DEFINED if found["sharpe"] is None else f"{found['sharpe']:z.2f}",
            f"{found['fall']:.1f}%",
            f"{found['moved']:.2f}%" if "moved" in found else "",
        ]
        if data["fell"] is not None:
            by_day = data["weather"][key]
            cells += [_percent(by_day["calm"]), _percent(by_day["falling"])]
        return cells

    rows = [row(way, found, way) for way, found in data["rows"].items()]
    rows += [row(f"{i + 1} alone", data["singles"][i], i) for i in shown]
    lines = [table([head, *rows])]
    if data["fell"] is not None:
        lines.append(
            f"Last two columns: mean return a year on {data['calm_days']:,} calm and "
            f"{data['falling_days']:,} falling days (SPY 10% or more under its 252-bar high the "
            "evening before)."
        )
    return [*lines, *([_CHARGED] if data["commission_pct"] > 0 else [])]


def _percent(value: float) -> str:
    return "none" if math.isnan(value) else f"{value:+z.1f}%"


def _beside_equal(found: dict) -> str:
    said = []
    for way, one in found.items():
        if one is None:
            said.append(f"{way}: too few days, or returns that do not vary")
            continue
        low, high = one["low"], one["high"]
        same = ", cannot be told apart from equal parts" if low <= 0 <= high else ""
        said.append(f"{way} {one['difference']:+z.2f} ({low:+z.2f} to {high:+z.2f}{same})")
    return f"Sharpe less that of equal parts, with its 95% range: {'; '.join(said)}."


def _weights(data: dict, shown: Sequence[int]) -> list[str]:
    weights = {way: found for way, found in data["weights"].items() if way != "equal"}
    rows = [["money now", *weights]]
    for i in shown:
        parts = [found.iloc[:, i] * 100 for found in weights.values()]
        cells = [f"{p.iloc[-1]:.0f}% ({p.min():.0f}-{p.max():.0f})" for p in parts]
        rows.append([f"{i + 1}", *cells])
    equal = data["weights"]["equal"]
    return [
        table(rows),
        "In brackets the lowest and highest so far. Equal parts: always "
        f"{1 / equal.shape[1]:.0%} each. Last set for {equal.index[-1]:%Y-%m-%d} on.",
    ]


def _still(data: dict) -> list[str]:
    still = data["still"]
    if not still:
        return []
    named = [_name(data, i) for i in still[:NAMED]]
    more = [f"{len(still) - NAMED} more"] if len(still) > NAMED else []
    who = "it" if len(still) == 1 else "they"
    return [
        f"{joined([*named, *more])} did not move in the last {data['past_days']} days, so {who} "
        "got no money in the last three ways."
    ]


def _pays_dividends(symbol: str) -> bool:
    """Whether one of the markets can pay dividends. A rank account names a group or a list."""
    names = symbol.removeprefix("PANEL:").split("+")
    return any(dividend_note(name, None) for name in names if name not in _NO_DIVIDENDS)


def _counted(data: dict) -> list[str]:
    if not data["run_id"]:
        return []  # the notes say that it is not recorded
    so_far = f"{_tries(data['tries'])} so far"
    said = (
        f"Recorded as run {data['run_id']}; it counts as {_tries(data['own_tries'])} at MIX|1d "
        f"({so_far})."
    )
    return [data["repeat"].counted(data["run_id"], said, f"; {so_far}")]


def _tries(count: int) -> str:
    return "1 try" if count == 1 else f"{count} tries"
