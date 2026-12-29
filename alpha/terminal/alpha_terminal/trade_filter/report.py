"""The text of a trade filter, short enough for the assistant to quote whole. It only formats.

A filter that looks better than all trades is easy to find by chance, so the difference never stands
alone: its range and the filters that learned from chance are on the same line.
"""

from __future__ import annotations

from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.setup_lab.many_report import library_fault_lines
from alpha_terminal.setup_lab.report import SHORT_COST, costs_words, exit_words
from alpha_terminal.setup_lab.scan_report import skipped_text
from alpha_terminal.text import day, fit

FEW = 100  # below this many read trades the text says so; nothing is withheld
LARGEST = 3
RANDOM = "random"
METHOD = (
    "A second model (a random forest) looked at each trade on the bar before its entry and learned "
    "only from trades that had ended. About half are kept: above the middle chance of the trades "
    "it learned from. No level was tuned."
)
LESS_MONEY = "Fewer trades also mean less money at work: compare the sum too."
SELDOM = "In studies of this kind a filter seldom adds much."
NOT_BUILT = "To trade it, the model would have to run each day. That is not built."


def _left_out_words(count: int) -> str:
    were = "trade was" if count == 1 else "trades were"
    return (
        f"{count} more {were} left out: a value is missing on the bar before the entry, as on the "
        "first 252 bars of a market."
    )


def too_few(count: int, learn: int, least: int, left_out: int) -> str:
    said = (
        f"Too few trades for a filter: of {count} the first 40% are only learned from "
        f"({int(count * 0.4)}), {learn} of those had ended more than 5 days before the next trade, "
        f"and at least {least} are needed to learn from."
    )
    return f"{said} {_left_out_words(left_out)}" if left_out else said


def weigh_line(count: int, separate: float) -> str:
    alone = max(1, round(separate))
    return (
        f"Trades on the same days are one event; these {count:,} trades weigh as much as "
        f"{alone:,} separate one{'' if alone == 1 else 's'}."
    )


def rule_line(data: dict) -> list[str]:
    """The first lines for a rule: the markets read, the exits, the costs and the faults."""
    lines = [
        f"A rule on {data['markets']} markets of the library (group {data['group']}), daily bars "
        f"{day(data['bars_from'])} to {day(data['bars_to'])}. Skipped: {skipped_text(data)}.",
        f"{exit_words(data['exits'])} "
        f"Costs: {costs_words(data['commission_pct'], data['commission_from'])}.",
    ]
    if data["exits"]["direction"] == "short":
        lines.append(SHORT_COST)
    if data["first_error"]:
        lines.append(f"First error, on {data['first_error']}")
    if data["left"]:
        lines.append(
            f"The {data['seconds']:g} seconds were used up: markets left and not in this answer: "
            f"{data['left']}."
        )
    lines += library_fault_lines(data, True, held="trade")
    if data["contracts"]:
        lines.append(data["contracts"])
    return lines


def _group_line(name: str, group: dict, after: str) -> str:
    return (
        f"{name}: {group['n']:,} trades, mean {group['mean']:+.2f}%, gains "
        f"{group['share_gain']:.0%}, sum {group['sum']:+.1f}% ({after})."
    )


def _half(name: str, half: dict) -> str:
    def mean(group: dict) -> str:
        shown = "none" if group["mean"] is None else f"{group['mean']:+.2f}%"
        return f"{shown} (n={group['n']})"

    return f"{name}: kept {mean(half['kept'])}, all {mean(half['all'])}"


def _dealt_words(dealt: list[float]) -> str:
    if not dealt:
        return "The filters that learned from outcomes dealt out at random kept no trade."
    return (
        f"{len(dealt)} filters that learned from outcomes dealt out at random: "
        f"{min(dealt):+.2f} to {max(dealt):+.2f} points."
    )


def _kept_lines(data: dict, after: str) -> list[str]:
    kept, every = data["kept"], data["all"]
    if not kept["n"]:
        return [f"The model kept no trade of the {every['n']:,} it read."]
    lines = [_group_line("Kept", kept, after)]
    if kept["n"] == every["n"]:
        lines.append(f"Every trade was kept, so the difference is 0. {_dealt_words(data['dealt'])}")
    else:
        limits = "no range: all trades fall in one block of days"
        if data["range"]:
            low, high = data["range"]
            limits = f"95% range {low:+.2f} to {high:+.2f}, blocks of {data['block_days']} days"
        lines.append(
            f"Kept less all: {data['diff']:+.2f} points a trade ({limits}). "
            f"{_dealt_words(data['dealt'])}"
        )
        if data["range"] and data["range"][0] <= 0 <= data["range"][1]:
            lines.append("The kept trades cannot be told apart from all trades.")
    halves = [_half(name, data[name]) for name in ("earlier", "recent")]
    return [*lines, f"Half of the read trades, {' | '.join(halves)}.", LESS_MONEY]


def _use_line(use: dict[str, float]) -> str:
    known = {name: value for name, value in use.items() if value == value}
    if not known:
        return "What it used: not measured, because the read trades all ended the same way."
    largest = sorted(known, key=lambda name: -known[name])[:LARGEST]
    named = dict.fromkeys([*largest, RANDOM])
    shown = ", ".join(
        f"{'random number' if name == RANDOM else name} {known[name]:+.3f}" for name in named
    )
    return (
        f"What it used (how much worse it tells gains from losses when that column is mixed): "
        f"{shown}. A column below the random number says nothing."
    )


def _notes_left_out(count: int) -> str:
    return f"More notes in .data['notes']: {count}." if count else ""


def render(data: dict) -> str:
    after = "after costs" if data["commission_pct"] > 0 else "not after costs"
    every = data["all"]
    head = [
        *data["headline"],
        METHOD,
        f"Trades: {data['trades']:,}. The first 40% are only learned from; the model was read on "
        f"the later {every['n']:,}.",
        *([_left_out_words(data["left_out"])] if data["left_out"] else []),
        _group_line("All read", every, after),
        *_kept_lines(data, after),
        *([f"Only {every['n']} read, few trades: the range is wide."] if every["n"] < FEW else []),
        weigh_line(data["trades"], data["separate"]),
        _use_line(data["use"]),
        SELDOM,
        NOT_BUILT,
    ]
    return fit(head, data["notes"], [SURVIVORS, data["recorded"]], left_out=_notes_left_out)
