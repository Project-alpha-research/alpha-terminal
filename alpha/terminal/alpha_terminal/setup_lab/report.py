"""The text of a Setup Lab result or a setup scan, short enough for the assistant to quote whole.

Every horizon gets its row, also an empty one, so a poor horizon cannot be left out by shortening.
A scan is cut by whole markets, never by a poor figure, and says how many it left out.
It only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS

MAX_MARKETS = 25
SCAN_CHARS = 3000


def day_text(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def pct_text(value: float | None) -> str:
    return "none" if value is None else f"{value * 100:+.2f}%"


def _row_lines(horizon: int, row: dict) -> list[str]:
    if not row["n"]:
        return [f"h={horizon} n=0 no complete matches"]
    low, high = row["range"]
    earlier, recent = row["earlier"], row["recent"]
    return [
        f"h={horizon} n={row['n']} mean {pct_text(row['mean'])} median {pct_text(row['median'])} "
        f"random {pct_text(row['random_mean'])} diff {pct_text(row['diff'])} "
        f"({pct_text(low)} to {pct_text(high)}) gains {row['share_gain']:.0%}",
        f"  earlier {pct_text(earlier['mean'])} (n={earlier['n']}) | "
        f"recent {pct_text(recent['mean'])} (n={recent['n']})",
    ]


def costs_text(data: dict) -> str:
    pct = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    return f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")


def render(data: dict) -> str:
    lines = [
        f"Setup Lab: {data['symbol']} daily bars {day_text(data['bars_from'])} to "
        f"{day_text(data['bars_to'])} ({data['bar_count']} bars). "
        "UTC days; stock lists hold survivors only.",
    ]
    if data["bars_note"]:
        lines.append(data["bars_note"])
    lines.append(
        f"Matches: {data['match_days']} bars met the rule; {len(data['match_bars'])} separate "
        f"matches (a bar within {CLUSTER_GAP_BARS} bars of the previous one joins it). "
        f"Entry: next bar's open. Costs: {costs_text(data)}."
    )
    for horizon, row in data["horizons"].items():
        lines += _row_lines(horizon, row)
    lines += data["notes"]
    recorded = (
        f"Each horizon counted as one try (run {data['run_id']})."
        if data["run_id"]
        else "Not recorded; not in the try count."
    )
    lines.append(
        f"{recorded} Random dates: same market, same count, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {data['seed']}."
    )
    return "\n".join(lines)


def part_text(part: dict) -> str:
    return f"{pct_text(part['mean'])} n={part['n']}"


def _match_lines(match: dict) -> str:
    since, past = match["bars_since"], match["past"]
    ago = "1 bar ago" if since == 1 else f"{since} bars ago"
    line = f"{match['symbol']} {day_text(match['ts'])} close {match['close']:.7g}, {ago}\n  "
    if isinstance(past, str):
        return line + past
    return line + (
        f"n={past['n']} mean {pct_text(past['mean'])} random {pct_text(past['random_mean'])} "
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
