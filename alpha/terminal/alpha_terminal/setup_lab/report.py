"""The text of each Setup Lab answer, short enough for the assistant to quote whole.

Every horizon gets its row, also an empty one, so a poor horizon cannot be left out by shortening.
Every slice with a match gets its line in the fixed order, never by size, for the same reason.
A scan is cut by whole markets, never by a poor figure, and says how many it left out.
It only formats: every figure is worked out before it gets here. The page of a saved Setup Lab idea
uses the same sentences (`alpha_terminal.reports.setup_page`).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime

from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS

MAX_MARKETS = 25
SCAN_CHARS = 3000
# The questions of a slice in as few letters as keep it clear: 27 lines must fit in one answer.
SHORT_NAMES = {
    "weekday": "",
    "fall from the 60-bar high": "fall ",
    "gap at the open": "gap ",
    "bars since the last match": "last match ",
}


def day_text(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def percent(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}%"


def _row_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    low, high = row["range"]
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"h={horizon} n={row['n']} mean {percent(row['mean'])} median {percent(row['median'])} "
        f"random {percent(row['random_mean'])} diff {percent(row['diff'])} "
        f"({percent(low)} to {percent(high)}) gains {row['share_gain']:.0%}",
        f"  earlier {percent(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {percent(recent['mean'])} (n={recent['n']})",
    ]


def market_line(facts: Mapping, title: str = "Setup Lab") -> str:
    """`facts` is a result's data or its ledger row: both name the market and the bars alike."""
    return (
        f"{title}: {facts['symbol']} daily bars {day_text(facts['bars_from'])} to "
        f"{day_text(facts['bars_to'])} ({facts['bar_count']} bars). "
        "UTC days; stock lists hold survivors only."
    )


def matches_line(match_days: int, matches: int) -> str:
    return (
        f"Matches: {match_days} bars met the rule; {matches} separate "
        f"matches (a bar within {CLUSTER_GAP_BARS} bars of the previous one joins it)."
    )


def _costs(pct: float, came_from: str) -> str:
    source = "default" if came_from == "default" else "as sent"
    return f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")


def costs_line(pct: float, came_from: str) -> str:
    return f"Entry: next bar's open. Costs: {_costs(pct, came_from)}."


def random_dates_line(seed: int, alike: str = "same market, same count") -> str:
    return (
        f"Random dates: {alike}, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {seed}."
    )


def _head(title: str, data: dict) -> list[str]:
    return [market_line(data, title), *([data["bars_note"]] if data["bars_note"] else [])]


def _recorded(counted: str, data: dict) -> str:
    return (
        f"{counted} counted as one try (run {data['run_id']})."
        if data["run_id"]
        else "Not recorded; not in the try count."
    )


def render(data: dict) -> str:
    lines = _head("Setup Lab", data)
    lines.append(
        f"{matches_line(data['match_days'], len(data['match_bars']))} "
        f"{costs_line(data['commission_pct'], data['commission_from'])}"
    )
    for horizon, row in data["horizons"].items():
        lines += _row_lines(horizon, row)
    lines += data["notes"]
    lines.append(f"{_recorded('Each horizon', data)} {random_dates_line(data['seed'])}")
    return "\n".join(lines)


def _r(value: float | None) -> str:
    return "none" if value is None else f"{value:+.2f}R"


def _exit_words(exits: dict) -> str:
    if exits["stop_pct"] is not None:
        stop = f"{exits['stop_pct']:g}% from the entry"
    else:
        stop = f"{exits['stop_atr']:g} times the 14-bar average true range at the match"
    target = "none" if exits["target_r"] is None else f"{exits['target_r']:g}R"
    return (
        f"Trade: {exits['direction']} at the next bar's open. Stop: {stop} (that risk is 1R). "
        f"Target: {target}. Time limit: the close of bar {exits['max_bars']}."
    )


def _trade_lines(row: dict, after: str) -> list[str]:
    if not row["n"]:
        return ["n=0 no complete trades"]
    low, high = row["range"]
    earlier, recent, ended = row["earlier"], row["recent"], row["ended"]
    return [
        f"Trades n={row['n']} gains {row['share_gain']:.0%} mean {_r(row['mean'])} "
        f"median {_r(row['median'])} mean {percent(row['mean_pct'])} ({after})",
        f"  worst run of losses {row['losing_run']}; ended by stop {ended['stop']}, "
        f"target {ended['target']}, time {ended['time']}; mean bars held {row['mean_held']:.1f}",
        f"  earlier {_r(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {_r(recent['mean'])} (n={recent['n']})",
        f"Same exits on random dates: mean {_r(row['random_mean'])} "
        f"diff {_r(row['diff'])} (95% range {_r(low)} to {_r(high)})",
    ]


def render_trade(data: dict) -> str:
    lines = _head("Setup trade", data)
    lines.append(
        f"{_exit_words(data['exits'])} "
        f"Costs: {_costs(data['commission_pct'], data['commission_from'])}."
    )
    lines.append(
        f"{matches_line(data['match_days'], len(data['match_bars']))} "
        f"{data['dropped_open']} dropped because a trade was still open."
    )
    after = "after costs" if data["commission_pct"] > 0 else "not after costs"
    lines += _trade_lines(data["trades"], after)
    lines += data["notes"]
    dates = random_dates_line(data["seed"], "same market, same count, same exits")
    lines.append(f"{_recorded('This call', data)} {dates}")
    return "\n".join(lines)


def part_text(part: dict) -> str:
    return f"{percent(part['mean'])} n={part['n']}"


def _match_lines(match: dict) -> str:
    since, past = match["bars_since"], match["past"]
    ago = "1 bar ago" if since == 1 else f"{since} bars ago"
    line = f"{match['symbol']} {day_text(match['ts'])} close {match['close']:.7g}, {ago}\n  "
    if isinstance(past, str):
        return line + past
    return line + (
        f"n={past['n']} mean {percent(past['mean'])} random {percent(past['random_mean'])} "
        f"({part_text(past['earlier'])} | {part_text(past['recent'])})"
    )


def skipped_text(data: dict) -> str:
    reasons = [
        (data["short"], "with too few bars"),
        (data["rule_errors"], "where the rule raised an error"),
        (data["bad_prices"], "with a missing or zero open price"),
        (
            data["unreadable"],
            "with a bars file that cannot be read (run alpha-terminal scan to write it)",
        ),
    ]
    return ", ".join(f"{count} {reason}" for count, reason in reasons if count) or "none"


def render_scan(data: dict) -> str:
    within, matches, read = data["within"], data["matches"], data["markets"]
    where = "the newest completed bar"
    if within:
        where += f" or up to {within} bar{'s' if within > 1 else ''} before it"
    head = [
        f'Setup scan "{data["name"][:60]}": {len(matches)} of {read} markets match on {where}. '
        "UTC days.",
    ]
    if matches:
        head.append(
            f"Under each: earlier matches n, mean {data['horizon']} bars later after costs of "
            f"{data['commission_pct']:.2f}% a side ({data['commission_from']}), mean of random "
            "dates (earlier years | recent years)."
        )
    tail = [f"Markets read: {read}. Skipped: {skipped_text(data)}."]
    if data["first_error"]:
        tail.append(f"First error, on {data['first_error']}")
    tail += [
        f"Library's last day: {data['last_day']}; survivors only.",
        "A match is a reading, not a signal to buy.",
        *data["notes"],
    ]
    if data["run_id"]:
        tail.append(f"Recorded as run {data['run_id']}, a look at {read} markets.")
    shown = [_match_lines(match) for match in matches[:MAX_MARKETS]]
    while True:
        left = len(matches) - len(shown)
        words = "market matches and is" if left == 1 else "markets match and are"
        more = [f"{left} more {words} not shown."] if left else []
        text = "\n".join([*head, *shown, *more, *tail])
        if len(text) < SCAN_CHARS or not shown:
            return text
        shown.pop()


def _slice_name(question: str, label: str) -> str:
    return SHORT_NAMES.get(question, f"{question} ") + label


def _slice_line(row: dict) -> str:
    def bare(value: float | None) -> str:
        return percent(value).rstrip("%")

    earlier, recent = row["earlier"], row["recent"]
    return (
        f"{_slice_name(row['question'], row['label'])} | "
        f"{row['n']} {bare(row['mean'])} {bare(row['ordinary'])} | "
        f"{bare(earlier['mean'])} {earlier['n']}, {bare(recent['mean'])} {recent['n']} | "
        f"{row['p']:.4f} {row['corrected_p']:.3f}"
    )


def _label_lines(data: dict) -> list[str]:
    """What the table does not hold: slices without a match, and matches without a label."""
    questions, rows = data["questions"], data["slices"]
    shown = {(row["question"], row["label"]) for row in rows}
    empty = [
        _slice_name(question, label)
        for question, labels in questions.items()
        for label in labels
        if (question, label) not in shown
    ]
    labels = [match["labels"] for match in data["matches"]]
    unknown = {question: sum(row[question] is None for row in labels) for question in questions}
    missing = [f"{question} {count}" for question, count in unknown.items() if count]
    return [
        *([f"No match in: {', '.join(empty)}."] if empty else []),
        *([f"Matches with a label not known yet: {', '.join(missing)}."] if missing else []),
        *([] if "volume" in questions else ["Volume is left out: this market reports none."]),
    ]


def render_when(data: dict) -> str:
    horizon, recent = data["horizon"], data["too_recent"]
    later = "1 bar later" if horizon == 1 else f"{horizon} bars later"
    count = len(data["matches"])
    lines = [
        f"{data['symbol']} daily {day_text(data['bars_from'])} to {day_text(data['bars_to'])}: "
        f"{count} match{'' if count == 1 else 'es'}, mean {percent(data['mean'])} {later}; "
        f"all {data['usable']} usable bars {percent(data['usable_mean'])}."
        + (
            f" {recent} more {'match is' if recent == 1 else 'matches are'} too recent."
            if recent
            else ""
        ),
        *data["notes"],
        *([data["bars_note"]] if data["bars_note"] else []),
        "slice | n, mean %, ordinary % | earlier % n, recent % n | p, corrected p",
        *(_slice_line(row) for row in data["slices"]),
        *_label_lines(data),
        f"{len(data['slices'])} slices were looked at. By luck alone about 1 in 20 has a p under "
        "0.05. The corrected p counts all of them.",
        "The slices overlap: one effect can show in several.",
    ]
    if horizon > CLUSTER_GAP_BARS:
        lines.append("Matches can overlap at this horizon, so the p values are too small.")
    lines.append(
        "Ordinary: all usable bars of the slice. Recent: the last third of the time. "
        "UTC days with extended hours; survivors only. "
        f"Costs: {_costs(data['commission_pct'], data['commission_from'])}."
    )
    if data["run_id"]:
        lines.append("Recorded; each slice counts as one try.")
    return "\n".join(lines)
