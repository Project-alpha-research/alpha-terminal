"""The text of a setup scan, and the words it shares with the text on many markets.

A scan is cut by whole markets, never by a poor figure, and names those it left out. The markets
with old bars stand under their own head, so none of them reads as a match of today. It only
formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from collections.abc import Mapping

from alpha_terminal.home.bars import GAP_DAYS
from alpha_terminal.home.universe import KINDS
from alpha_terminal.setup_lab.controls import TRADES
from alpha_terminal.setup_lab.report import part_text, percent
from alpha_terminal.text import day as day_text
from alpha_terminal.text import fit

# What a line says of a rule that is true often.
CLOSE_TOGETHER = "days close together, so trades that do not overlap are counted"
MAX_MARKETS = 25
MAX_NAMES = 5  # markets named in one line of a text on many markets
MAX_NAMES_TEXT = 1200  # characters for the names of the matches without a block
OLD_AFTER_DAYS = 4  # a long weekend is shorter, so it does not make a library old


def jump_words(jump: Mapping) -> str:
    """One market's largest jump, as `engine.data_flags.largest_faults` gives it."""
    said = f"{jump['size']:+.0%} on {jump['day']}"
    if not jump["open_on"]:
        return said
    where = "" if jump["open_on"] == jump["day"] else f" on the jump of {jump['open_on']}"
    return f"{said}, a match was open{where}"


def gap_words(gap: Mapping) -> str:
    return f"{gap['size']} days, from {gap['day']}"


def first_names(names: list[str], between: str = ", ") -> str:
    """At most `MAX_NAMES` of them, and how many more there are; all of them are in `.data`."""
    more = len(names) - MAX_NAMES
    return between.join(names[:MAX_NAMES]) + (f" and {more} more" if more > 0 else "")


def _all_names(names: list[str]) -> str:
    """The names in at most `MAX_NAMES_TEXT` characters, and how many more there are."""
    said = ", ".join(names) + "."
    kept = len(names)
    while len(said) > MAX_NAMES_TEXT:
        kept -= 1
        more = f"{len(names) - kept} more; all are in the result's data, under matches."
        said = f"{', '.join(names[:kept])} and {more}"
    return said


def _match_lines(match: dict) -> str:
    since, past = match["bars_since"], match["past"]
    ago = "1 bar ago" if since == 1 else f"{since} bars ago"
    line = f"{match['symbol']} {day_text(match['ts'])} close {match['close']:.7g}, {ago}\n  "
    if isinstance(past, str):
        line += past
    else:
        line += (
            f"n={past['n']} mean {percent(past['mean'])} random {percent(past['random_mean'])} "
            f"({part_text(past['earlier'])} | {part_text(past['recent'])})"
        )
        if match["counted"] == TRADES:
            line += f"; {CLOSE_TOGETHER}"
    faults = match["faults"]
    said = [
        *([f"Largest one-day move {jump_words(faults['jump'])}."] if "jump" in faults else []),
        *(
            [f"Longest gap over {GAP_DAYS} days: {gap_words(faults['gap'])}."]
            if "gap" in faults
            else []
        ),
    ]
    return line + (f"\n  {' '.join(said)}" if said else "")


def _old_line(old: list[dict]) -> str:
    named = [
        f"{m['symbol']}, bars end {day_text(m['bars_to'])}"
        + (f" (its class: {m['class_last']})" if m["class_last"] else "")
        for m in old
    ]
    return f"Bars that are old, so not counted as a match now: {first_names(named, '; ')}."


def _counted(count: int, asset_class: str) -> str:
    """So many markets of a class in words: 1 commodity, 30 currency pairs."""
    word = KINDS.get(asset_class, "a market").partition(" ")[2]
    if count == 1:
        return f"1 {word}"
    if word.endswith("y"):
        return f"{count} {word[:-1]}ies"
    return f"{count} {word}{'es' if word.endswith('x') else 's'}"


def _unread_line(unread: Mapping[str, Mapping]) -> str:
    named = [
        f"{_counted(row['markets'], name)} (bars to {row['last']})" for name, row in unread.items()
    ]
    return f"Not read in the newest scan, so not looked at for now: {', '.join(named)}."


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


def not_read_text(data: dict) -> str:
    """The sentence on the small stocks, to follow the markets read; "" when none are held."""
    small = data["small"]
    if not small:
        return ""
    stocks, their = ("stock", "its") if small == 1 else ("stocks", "their")
    return f" Not read: {small} small {stocks}, because {their} bars can be a week old."


def _old_library(data: dict) -> list[str]:
    if data["days_old"] <= OLD_AFTER_DAYS:
        return []
    return [
        f"The library's bars end on {data['last_day']}, {data['days_old']} days ago, so this is "
        "not a scan of today. Run alpha-terminal scan first."
    ]


def render_scan(data: dict) -> str:
    within, matches, read = data["within"], data["matches"], data["markets"]
    where = "the newest completed bar"
    if within:
        where += f" or up to {within} bar{'s' if within > 1 else ''} before it"
    head = [
        *_old_library(data),
        f'Setup scan "{data["name"][:60]}": {len(matches)} of {read} markets match on {where}. '
        "UTC days.",
        *([_unread_line(data["unread"])] if data["unread"] else []),
    ]
    if matches:
        head.append(
            f"Under each: earlier matches n, mean {data['horizon']} bars later after costs of "
            f"{data['commission_pct']:.2f}% a side ({data['commission_from']}), mean of random "
            "dates (earlier years | recent years)."
        )
    behind = f", {data['behind']} of them with old bars" if data["behind"] else ""
    tail = [
        *([_old_line(data["old"])] if data["old"] else []),
        f"Markets read: {read}{behind}. Skipped: {skipped_text(data)}.{not_read_text(data)}",
    ]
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
        left = [match["symbol"] for match in matches[len(shown) - count :]]
        words = "market matches" if len(left) == 1 else "markets match"
        return f"{len(left)} more {words}: {_all_names(left)}" if left else ""

    return fit(head, shown, tail, left_out=left_out)
