"""The words of one more idea beside the ideas already held.

Why it is built this way: `mix` reads and records; the text is made here from its data alone. What
the idea brings of its own comes first, because a good account with it can still be the work of the
old ideas. The new idea is always shown; of many old ones the first are shown and the rest is
counted. The text gives no advice to add the idea or not.
"""

from __future__ import annotations

from collections.abc import Sequence

from alpha_terminal.follow.book import cost_words
from alpha_terminal.ideas.mix_report import (
    SAID,
    SHOWN,
    account_lines,
    closing_lines,
    idea_lines,
    not_shown,
)
from alpha_terminal.ideas.together import said_lines
from alpha_terminal.text import day, fit

MAX_CHARS = 2500
REPEATS = 0.999  # a larger share explained is a copy; the rest is rounding or another commission
_WORDS = (
    "This looks back. The new idea was chosen after its test was seen, so its part looks better "
    "than it will be.",
)


def text_with(data: dict) -> str:
    *old, _ = data["ideas"]

    def draw(shown: Sequence[int]) -> list[str]:
        return idea_lines(data, [*shown, len(old)])

    def left_out(count: int) -> str:
        shown = min(len(old), SHOWN) - count
        return not_shown(old[shown:], f"The new idea and {shown} of the others are shown")

    return fit(
        [_own(data), *data["notes"], _headline(data), *said_lines(data["left_out"], SAID)],
        range(min(len(old), SHOWN)),
        [
            *account_lines(data, []),
            _sharpe_line(data["beside"]),
            *_place(data),
            _bets(data["bets"], len(old)),
            *closing_lines(data, _WORDS),
        ],
        left_out=left_out,
        limit=MAX_CHARS,
        draw=draw,
    )


def nothing_left(days: int | str) -> str:
    return f"Too few common days ({days}), or the idea never traded."


def _own(data: dict) -> str:
    own = data["own"]
    if own is None:
        return nothing_left(data["bar_count"])
    low, high = own["range"]
    said = (
        f"The ideas you have explain {own['explained']:.0%} of its daily moves. What is left: "
        f"{own['left']:+z.1%} a year, 95% range {low:+z.1%} to {high:+z.1%}."
    )
    if own["explained"] > REPEATS:
        return f"{said} This idea repeats what you have. It adds nothing of its own."
    return f"{said} This cannot be told apart from nothing." if low <= 0 <= high else said


def _headline(data: dict) -> str:
    past = "" if data["way"] == "equal" else f" from the {data['past_days']} days before"
    return (
        f"The new idea is number {len(data['ideas'])} below. {data['bar_count']:,} common days, "
        f"the accounts read from {data['first']} to {day(data['bars_to'])}. The parts "
        f"({data['way']}) are set at each month's last close{past}. "
        f"Moving money: {cost_words(data['commission_pct'])}."
    )


def _sharpe_line(found: dict | None) -> str:
    if found is None:
        return "Sharpe with it less without it: too few days, or returns that do not vary."
    low, high = found["low"], found["high"]
    same = " This cannot be told apart from no difference." if low <= 0 <= high else ""
    return (
        f"Sharpe with it less without it: {found['difference']:+z.2f}, 95% range {low:+z.2f} to "
        f"{high:+z.2f}.{same}"
    )


def _place(data: dict) -> list[str]:
    """The weight of the new idea now, and what that does to the old ones."""
    weights = data["weights"].iloc[:, -1]
    if weights.iloc[-1] == 0:
        return [
            f"Its place now: it did not move in the last {data['past_days']} days, so it gets no "
            "money."
        ]
    # `family` can move money from a near-copy of the new idea to another old one.
    who = "each old idea gets" if data["each_less"] else "the old ideas together get"
    return [
        f"Its place now: {weights.iloc[-1]:.0%} of the account, last set for "
        f"{weights.index[-1]:%Y-%m-%d} on.",
        f"With it, {who} less money: the account stays the same size.",
    ]


def _bets(found: tuple[float | None, float | None], count: int) -> str:
    before, after = found
    if before is None or after is None:
        return "Separate bets: not computed, because none of the ideas you have moved."
    who = "Your 1 idea behaves" if count == 1 else f"Your {count} ideas behave"
    return f"{who} like about {before:.1f} separate bets; with this one, like about {after:.1f}."
