"""The text of each Setup Lab answer, short enough for the assistant to quote whole.

Every horizon gets its row, also an empty one, so a poor horizon cannot be left out by shortening.
Every slice with a match gets its line in the fixed order, never by size, for the same reason.
A scan is cut by whole markets, never by a poor figure, and says how many it left out.
It only formats: every figure is worked out before it gets here. The page of a saved Setup Lab idea
uses the same sentences (`alpha_terminal.reports.setup_page`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from alpha_terminal.engine.costs import SHORT_COST
from alpha_terminal.engine.held import empty_line
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS
from alpha_terminal.text import MAX_TEXT, fit
from alpha_terminal.text import day as day_text

MAX_MARKETS = 25
RECORD_LINE_CHARS = 100  # room for the ledger line that `when_trades` adds
DAYS_AND_SURVIVORS = "UTC days with extended hours; survivors only."
# The questions of a slice in as few letters as keep it clear: 27 lines must fit in one answer.
SHORT_NAMES = {
    "weekday": "",
    "fall from the 60-bar high": "fall ",
    "gap at the open": "gap ",
    "bars since the last match": "last match ",
}


def percent(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}%"


def range_words(
    limits: tuple[float, float] | None, form: Callable[[float | None], str] = percent
) -> str:
    """The range of a row that has a match, each end as `form` writes it."""
    if limits is None:
        return "no range: one match"
    low, high = limits
    return f"{form(low)} to {form(high)}"


def row_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"h={horizon} n={row['n']} mean {percent(row['mean'])} median {percent(row['median'])} "
        f"random {percent(row['random_mean'])} diff {percent(row['diff'])} "
        f"({range_words(row['range'])}) gains {row['share_gain']:.0%}",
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


def costs_words(pct: float, came_from: str) -> str:
    source = "default" if came_from == "default" else "as sent"
    return f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")


def costs_line(pct: float, came_from: str) -> str:
    return f"Entry: next bar's open. Costs: {costs_words(pct, came_from)}."


def random_dates_line(seed: int, alike: str = "same market, same count") -> str:
    return (
        f"Random dates: {alike}, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {seed}."
    )


def _head(title: str, data: dict) -> list[str]:
    return [market_line(data, title), *([data["bars_note"]] if data["bars_note"] else [])]


def _recorded(counted: str, data: dict, again: bool) -> str:
    if not data["run_id"]:
        return "Not recorded; not in the try count."
    if again:
        return f"The same look was made before, so it adds no try (run {data['run_id']})."
    return f"{counted} counted as one try (run {data['run_id']})."


def render(data: dict, again: bool) -> str:
    """`again` is the answer of `record`: the same look was recorded before."""
    lines = _head("Setup Lab", data)
    lines.append(
        f"{matches_line(data['match_days'], len(data['match_bars']))} "
        f"{costs_line(data['commission_pct'], data['commission_from'])}"
    )
    for horizon, row in data["horizons"].items():
        lines += row_lines(horizon, row)
    lines += data["notes"]
    lines.append(f"{_recorded('Each horizon', data, again)} {random_dates_line(data['seed'])}")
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
    limits = range_words(row["range"], _r)
    if row["range"] is not None:
        limits = f"95% range {limits}"
    earlier, recent, ended = row["earlier"], row["recent"], row["ended"]
    return [
        f"Trades n={row['n']} gains {row['share_gain']:.0%} mean {_r(row['mean'])} "
        f"median {_r(row['median'])} mean {percent(row['mean_pct'])} ({after})",
        f"  worst run of losses {row['losing_run']}; ended by stop {ended['stop']}, "
        f"target {ended['target']}, time {ended['time']}; mean bars held {row['mean_held']:.1f}",
        f"  earlier {_r(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {_r(recent['mean'])} (n={recent['n']})",
        f"Same exits on random dates: mean {_r(row['random_mean'])} "
        f"diff {_r(row['diff'])} ({limits})",
    ]


def render_trade(data: dict, again: bool) -> str:
    lines = _head("Setup trade", data)
    lines.append(
        f"{_exit_words(data['exits'])} "
        f"Costs: {costs_words(data['commission_pct'], data['commission_from'])}."
    )
    if data["exits"]["direction"] == "short":
        lines.append(SHORT_COST)
    lines.append(
        f"{matches_line(data['match_days'], len(data['match_bars']))} "
        f"{data['dropped_open']} dropped because a trade was still open."
    )
    after = "after costs" if data["commission_pct"] > 0 else "not after costs"
    lines += _trade_lines(data["trades"], after)
    lines += data["notes"]
    dates = random_dates_line(data["seed"], "same market, same count, same exits")
    lines.append(f"{_recorded('This call', data, again)} {dates}")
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

    def left_out(count: int) -> str:
        left = count + len(matches) - len(shown)
        words = "market matches and is" if left == 1 else "markets match and are"
        return f"{left} more {words} not shown." if left else ""

    return fit(head, shown, tail, left_out=left_out)


def _slice_name(question: str, label: str) -> str:
    return SHORT_NAMES.get(question, f"{question} ") + label


def bare(value: float | None) -> str:
    return percent(value).rstrip("%")


def parts_cell(row: dict) -> str:
    earlier, recent = row["earlier"], row["recent"]
    return f"{bare(earlier['mean'])} {earlier['n']}, {bare(recent['mean'])} {recent['n']}"


def _slice_line(row: dict, own: str) -> str:
    """`own` holds the cells that differ between the two tables of slices."""
    return (
        f"{_slice_name(row['question'], row['label'])} | {own} | {parts_cell(row)} | "
        f"{row['p']:.4f} {row['corrected_p']:.3f}"
    )


def _label_lines(data: dict, one: str = "match", many: str = "Matches") -> list[str]:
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
        *([f"No {one} in: {', '.join(empty)}."] if empty else []),
        *([f"{many} with a label not known yet: {', '.join(missing)}."] if missing else []),
        *([] if "volume" in questions else ["Volume is left out: this market reports none."]),
    ]


def _luck_lines(count: int) -> list[str]:
    return [
        f"{count} slices were looked at. By luck alone about 1 in 20 has a p under "
        "0.05. The corrected p counts all of them.",
        "The slices overlap: one effect can show in several.",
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
        *(
            _slice_line(row, f"{row['n']} {bare(row['mean'])} {bare(row['ordinary'])}")
            for row in data["slices"]
        ),
        *_label_lines(data),
        *_luck_lines(len(data["slices"])),
    ]
    if horizon > CLUSTER_GAP_BARS:
        lines.append("Matches can overlap at this horizon, so the p values are too small.")
    lines.append(
        "Ordinary: all usable bars of the slice. Recent: the last third of the time. "
        f"{DAYS_AND_SURVIVORS} "
        f"Costs: {costs_words(data['commission_pct'], data['commission_from'])}."
    )
    if data["run_id"]:
        lines.append("Recorded; each slice counts as one try.")
    return "\n".join(lines)


def _trade_counts(row: dict) -> str:
    return f"{row['n']} {row['winners']} {row['losers']} {row['share'] * 100:.0f}"


def render_when_trades(data: dict) -> str:
    every, frame, split_day = data["all"], data["timeframe"], data["split_day"]
    recent = (
        f"entries from {split_day} on" if split_day else "entries in the last third of the time"
    )
    lines = [
        data["headline"],
        f"{every['n']} trade{'' if every['n'] == 1 else 's'}: {data['long']} long, "
        f"{data['short']} short.",
        *([empty_line(data["empty"])] if data["empty"] else []),
        "This describes trades that are already known. A rule made from it is a new idea and "
        "needs its own test.",
    ]
    first_bar = (
        [f"Entered on the first bar, so in no slice: {data['no_state']}."]
        if data["no_state"]
        else []
    )
    if not data["slices"]:
        # Every trade is on the first bar, so there is no table for the other lines to explain.
        return "\n".join([*lines, *first_bar, DAYS_AND_SURVIVORS])
    lines.append("Each slice describes the bar before the entry; the weekday is that bar's day.")
    if frame != "1d":
        lines.append(f"The number of bars in a slice counts {frame} bars, not days.")
    lines += [
        *first_bar,
        "slice | trades, won, lost, won % | mean %, others % | earlier % n, recent % n | "
        "p, corrected p",
        f"all trades | {_trade_counts(every)} | {bare(every['mean'])} | {parts_cell(every)}",
        *(
            _slice_line(row, f"{_trade_counts(row)} | {bare(row['mean'])} {bare(row['others'])}")
            for row in data["slices"]
        ),
        *_label_lines(data, "trade", "Trades"),
        *_luck_lines(len(data["slices"])),
        f"Recent: {recent}. {DAYS_AND_SURVIVORS}",
    ]
    text = "\n".join(lines)
    # Thousands of trades make every cell wider. The space goes then, never a figure or a slice.
    return text if len(text) < MAX_TEXT - RECORD_LINE_CHARS else text.replace(" | ", "|")
