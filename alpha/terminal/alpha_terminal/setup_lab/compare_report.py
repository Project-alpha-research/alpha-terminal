"""The text of a setup beside its comparisons, short enough for the assistant to quote whole.

The five lines keep their place and their number, also a line without a figure, so a poor one
cannot be left out. Only look-ahead sentences are cut when the text is too long, and the cut is
counted. It only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from alpha_terminal.setup_lab.report import (
    costs_line,
    market_line,
    percent,
    random_dates_line,
    row_lines,
)
from alpha_terminal.setup_lab.study import lookahead_facts

COMPARE_CHARS = 3000
ERROR_CHARS = 100
NAMED_COPIES = 5
# The comparisons with a range, as the plain facts name them.
NAMES = {
    "same_kind": "other dates in the same kind of market",
    "drift": "plain drift",
    "mirror": "the same entries sold short",
    "random_exits": "the same entries with random exits",
}
SHUFFLE_NOTE = (
    "Shuffling also removes trends, calm and wild spells and calendar effects, so a result above "
    "it can come from those."
)


def _line(title: str, row: dict, why_left_out: str = "") -> str:
    left = row["left_out"]
    count = f"{left} match{'' if left == 1 else 'es'} left out ({why_left_out})"
    if not row["n"]:
        return f"{title}: no figure, {count}."
    low, high = row["range"]
    text = (
        f"{title}: mean {percent(row['mean'])}, setup less this {percent(row['diff'])} "
        f"({percent(low)} to {percent(high)})."
    )
    if left:
        text += f" {count}; the setup's mean over the other {row['n']} is {percent(row['setup'])}."
    return text


def _shuffled_line(found: dict) -> str:
    counts = []
    if found["no_match"]:
        counts.append(f"{found['no_match']} had no match.")
    if errors := found["errors"]:
        named = ", ".join(str(copy) for copy in list(errors)[:NAMED_COPIES])
        named += " and more" if len(errors) > NAMED_COPIES else ""
        first = " ".join(next(iter(errors.values())).split())[:ERROR_CHARS]
        word = "copy" if len(errors) == 1 else "copies"
        counts.append(
            f"The rule raised an error on {len(errors)} ({word} {named}; the first: {first})."
        )
    if found["problem"]:
        counts.append(f"The bars cannot be shuffled: {found['problem']}.")
    elif found["read"] < found["asked"]:
        counts.append(
            f"{found['read']} of {found['asked']} shuffled histories were read in "
            f"{found['seconds']:g} seconds."
        )
    if not found["with_match"]:
        return " ".join(["2. The same rule on shuffled histories: no figure.", *counts])
    head = (
        f"2. The same rule on {found['read']} shuffled histories: middle mean "
        f"{percent(found['middle'])}, 5th to 95th percentile {percent(found['low'])} to "
        f"{percent(found['high'])}; {found['share']:.1%} of the {found['with_match']} with a match "
        "did at least as well as the setup."
    )
    return " ".join([head, *counts, SHUFFLE_NOTE])


def _comparison_lines(data: dict) -> list[str]:
    lines, horizon = data["lines"], data["horizon"]
    longest = 2 * horizon - 1
    return [
        _line(
            "1. Other dates in the same kind of market (same side of the 200-bar average, same "
            "volatility third)",
            lines["same_kind"],
            "a label not known yet, or no other bar of its kind",
        ),
        _shuffled_line(data["shuffled"]),
        _line(f"3. Plain drift, all {data['usable']} usable bars held as long", lines["drift"]),
        _line(
            f"4. The mirror, the same entries sold short (borrow cost {data['borrow_pct']:.2f}% a "
            "year, an assumption)",
            lines["mirror"],
        ),
        _line(
            f"5. Own entries, random exits (1 to {longest} bars, {horizon} on average)",
            lines["random_exits"],
            f"fewer than {longest} bars after it",
        ),
    ]


def render_compare(data: dict) -> str:
    checks = lookahead_facts(data["lookahead"])

    def text(shown: int) -> str:
        left = len(checks) - shown
        words = "sentence is" if left == 1 else "sentences are"
        return "\n".join(
            [
                market_line(data),
                *data["notes"],
                *([data["bars_note"]] if data["bars_note"] else []),
                costs_line(data["commission_pct"], data["commission_from"]),
                *row_lines(data["horizon"], data["horizons"][data["horizon"]]),
                *_comparison_lines(data),
                *data["facts"],
                *checks[:shown],
                *([f"{left} more look-ahead {words} left out."] if left else []),
                "In brackets: 95% range of the difference, the matches drawn again 2,000 times. "
                + random_dates_line(data["seed"]),
                *(["Recorded as one try."] if data["run_id"] else []),
            ]
        )

    shown = len(checks)
    full = text(shown)
    while len(full) >= COMPARE_CHARS and shown > 1:
        shown -= 1
        full = text(shown)
    return full
