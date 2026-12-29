"""What a market does around scheduled US releases: Fed, inflation and jobs days, or any title.

The study is Setup Lab's own; this module only finds the days. The match is the last bar before the
release day, because the day of a scheduled release is known in advance and the entry at the next
open is then one a person could have made. Only titles and times are read from the calendar, never
the released figure: the feed corrects figures later, so a rule on them could look ahead. The
events of one company come from its own filings and not from the calendar
(`alpha_terminal.company.events`).

The assistant uses it for a question like "What does this market do around Fed days?",
"What does NVDA do after its earnings?" or "What happens after insiders buy a stock?".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from difflib import get_close_matches

import numpy as np
import pandas as pd

from alpha_terminal.setup_lab.ahead import cut_counts
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS
from alpha_terminal.setup_lab.load import SetupLabError, read_bars
from alpha_terminal.setup_lab.report import day_text, render
from alpha_terminal.setup_lab.study import SetupLabResult, look_key, read_horizons, record
from alpha_terminal.terminal_api import TerminalApi

KIND = "event_days"
HORIZONS = (1, 3, 5, 10)
DAY_SECONDS = 86400
PAGE_ROWS = 5000  # the most the calendar route gives in one call
# The start of the title, since most titles end in their month. Titles with "CPI" start only in
# 2021, so inflation goes by the older name.
TITLES = {
    "fed": "Fed Interest Rate Decision",
    "cpi": "Inflation Rate YoY",
    "jobs": "Non Farm Payrolls",
}
NOT_A_RELEASE = "annual revision"  # the yearly correction of the jobs figures
# Fed decisions between two meetings: nobody could be in the market for them on purpose.
UNFORESEEN = (date(2020, 3, 3), date(2020, 3, 15))
PERIOD = re.compile(r"\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|Q[1-4])$", re.IGNORECASE)


@dataclass(frozen=True)
class Placed:
    """The release days on the bars of one market; days are counted from 1970."""

    inside: np.ndarray  # the release days the bars cover
    kept: list[int]  # the match bars of the study
    unforeseen: int  # days inside that nobody could know in advance
    crowded: int  # days inside that are too close to the kept one before


def _calendar(api: TerminalApi, text: str) -> list[dict]:
    """Every US row whose title holds `text`, oldest first.

    A plan can give fewer rows a call than asked for, so a short page is not taken as the last one:
    the pages end when the last day stays the same. A day read twice does no harm.
    """
    rows: list[dict] = []
    params: dict[str, object] = {"region": "US", "event": text, "order": "asc", "limit": PAGE_ROWS}
    while page := api.get("/api/economic-calendar", params):
        rows += page
        last = page[-1]["datetime"][:10]
        if last == params.get("start"):
            break
        params["start"] = last
    return rows


def release_days(api: TerminalApi, event: str, now: datetime) -> np.ndarray:
    """The UTC days up to `now` with a release of `event`, each once."""
    title = TITLES.get(event)

    def wanted(name: str) -> bool:
        name = name.casefold()
        if title is None:
            return event in name
        return name.startswith(title.casefold()) and NOT_A_RELEASE not in name

    times = [
        row["datetime"] for row in _calendar(api, title or event) if wanted(row.get("event") or "")
    ]
    stamps = pd.DatetimeIndex(pd.to_datetime(times, utc=True, format="ISO8601"))
    seconds = stamps[stamps <= now].as_unit("s").asi8
    return np.unique(seconds // DAY_SECONDS)


def _nothing_found(api: TerminalApi, event: str) -> str:
    """One sentence with the three nearest titles among the newest rows of the calendar."""
    params = {"region": "US", "order": "desc", "limit": PAGE_ROWS}
    names = [row.get("event") or "" for row in api.get("/api/economic-calendar", params)]
    titles = {title.casefold(): title for name in names if (title := PERIOD.sub("", name))}
    near = get_close_matches(TITLES.get(event, event).casefold(), titles, n=3, cutoff=0)
    listed = ", ".join(f'"{titles[key]}"' for key in near)
    return f'The calendar holds no past US release for "{event}"' + (
        f"; the closest titles are {listed}." if listed else "."
    )


def _place(bar_days: np.ndarray, releases: np.ndarray, unforeseen: Sequence[int]) -> Placed:
    """Put each release day on the last bar before it, and keep those far enough apart.

    A day after the last bar is left out: it would mark the last bar, whatever its distance.
    """
    inside = releases[(releases > bar_days[0]) & (releases <= bar_days[-1])]
    known = inside[~np.isin(inside, unforeseen)]
    kept: list[int] = []
    for bar in np.searchsorted(bar_days, known).tolist():
        match = bar - 1
        # From the last KEPT one: from the last release, a weekly event would leave one match.
        if not kept or match - kept[-1] > CLUSTER_GAP_BARS:
            kept.append(match)
    return Placed(inside, kept, len(inside) - len(known), len(known) - len(kept))


def _moves(df: pd.DataFrame, bar_days: np.ndarray, inside: np.ndarray) -> dict:
    """The mean high-to-low move on release days and on the other days of the same years."""
    since = int(np.searchsorted(bar_days, inside[0])) - 1
    part = df.iloc[since:]
    move = (part["high"] - part["low"]) / part["open"]
    on = np.isin(bar_days[since:], inside)

    def mean(values: pd.Series) -> dict:
        return {"n": int(values.count()), "mean": float(values.mean()) if values.count() else None}

    return {
        "from": int(part["ts"].iloc[0]),
        "release": mean(move[on]),
        "other": mean(move[~on]),
        "no_bar": len(inside) - int(on.sum()),
    }


def _about(event: str, symbol: str, releases: np.ndarray, placed: Placed, start: int) -> list[str]:
    """The sentences above the study: which days, how many of them are used, and why."""
    first, last = (day_text(int(day) * DAY_SECONDS) for day in (releases[0], releases[-1]))
    outside = len(releases) - len(placed.inside)
    left_out = [
        (outside, f"not within the bars of {symbol}"),
        (placed.unforeseen, "not known in advance"),
        (placed.crowded, f"closer than {CLUSTER_GAP_BARS} bars to the one before"),
    ]
    reasons = ", ".join(f"{count} {reason}" for count, reason in left_out if count)
    title = TITLES.get(event)
    days = "day" if len(releases) == 1 else "days"
    lines = [
        f'Event days "{event}": US releases whose title '
        + (f'starts with "{title}".' if title else "holds this text."),
        f"{len(releases)} release {days} found, {first} to {last}; the study uses "
        f"{len(placed.kept)}." + (f" Left out: {reasons}." if reasons else ""),
        "The dates of these scheduled releases are known in advance."
        if title
        else "The dates are taken as known in advance; that is true for scheduled releases only.",
    ]
    if event == "fed":
        lines.append(
            f"The Fed decisions of {' and '.join(map(str, UNFORESEEN))} came without notice: the "
            "study leaves them out, and the size of move counts them as release days."
        )
    lines.append(
        "A match is the last bar before the release day; the released figure is never used. The "
        f"study and its random dates start at the first match bar, {day_text(start)}."
    )
    return lines


def _move_lines(moves: dict) -> list[str]:
    def line(name: str, row: dict) -> str:
        mean = "none" if row["mean"] is None else f"{row['mean']:.2%}"
        return f"  {name}: {mean} (n={row['n']})"

    lines = [
        f"Mean size of move since {day_text(moves['from'])}, high to low in percent of the open:",
        line("release days", moves["release"]),
        line("all other days", moves["other"]),
    ]
    if count := moves["no_bar"]:
        lines.append(
            f"{count} release {'day has' if count == 1 else 'days have'} no bar (a weekend or a "
            "holiday): the entry after such a day comes after the release."
        )
    return lines


def event_days(
    symbol: str,
    event: str,
    *,
    commission_pct: float | None = None,
    seed: int = 7,
    my_data: bool = False,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> SetupLabResult:
    """What `symbol` did after the bar before each release, beside random dates.

    `event` is `fed`, `cpi`, `jobs`, or words from a title of the US economic calendar; or
    `earnings`, `insiders` (each form with a purchase by an insider) or `3 insiders` (3 people
    within 30 days), the company's own filings, where the match is the bar of the filing itself. A
    first reading of the insiders' forms takes minutes, so give `run_python` a timeout of 600.
    With `my_data` the bars come from the file named `symbol` in My Data.
    """
    from alpha_terminal.company import events  # here, because it uses Setup Lab itself

    if events.is_company_event(event):
        return events.company_event_days(
            symbol,
            event,
            commission_pct=commission_pct,
            seed=seed,
            my_data=my_data,
            api=api,
            now=now,
        )
    event = event.strip().casefold()
    if not event:
        raise SetupLabError('Name the event: "fed", "cpi", "jobs" or words from a calendar title.')
    api, now = api or TerminalApi(), now or datetime.now(UTC)
    # Without a match no return is looked at, so there is no try to record.
    nothing = {"symbol": symbol, "match_bars": [], "horizons": {}}
    releases = release_days(api, event, now)
    if not len(releases):
        return SetupLabResult(text=_nothing_found(api, event), data=nothing)
    file_call = f'event_days("{symbol}", "{event}", my_data=True)'
    df = read_bars(symbol, my_data=my_data, api=api, now=now, call=file_call)
    bar_days = df["ts"].to_numpy(dtype=np.int64) // DAY_SECONDS
    epoch = date(1970, 1, 1)
    unforeseen = [(day - epoch).days for day in UNFORESEEN] if event == "fed" else []
    placed = _place(bar_days, releases, unforeseen)
    if not placed.kept:
        text = (
            f'No release day of "{event}" that was known in advance falls within the bars of '
            f"{symbol} ({day_text(int(df['ts'].iloc[0]))} to {day_text(int(df['ts'].iloc[-1]))})."
        )
        return SetupLabResult(text=text, data=nothing)
    # Random dates come from the bars given, so the years before the first release are cut off.
    cut = df.iloc[placed.kept[0] :].reset_index(drop=True)
    matched = df["ts"].iloc[placed.kept].tolist()
    data = read_horizons(
        cut,
        lambda bars: bars["ts"].isin(matched),
        symbol=symbol,
        warmup=0,
        commission_pct=commission_pct,
        horizons=HORIZONS,
        seed=seed,
    )
    data |= {
        "event": event,
        "release_days": len(releases),
        "match_dates": [day_text(ts) for ts in matched],
        "moves": _moves(df, bar_days, placed.inside),
    }
    settings = [KIND, symbol, event, data["match_bars"], list(HORIZONS), data["commission_pct"]]
    options = {"event": event, "horizons": list(HORIZONS)}
    key = look_key(cut, [*settings, seed])
    seen = cut_counts(data["lookahead"])
    again = record(KIND, data, len(HORIZONS), options, key, source="setup_lab", lookahead=seen)
    about = _about(event, symbol, releases, placed, data["bars_from"])
    text = "\n".join([*about, *_move_lines(data["moves"]), render(data, again)])
    return SetupLabResult(text=text, data=data)
