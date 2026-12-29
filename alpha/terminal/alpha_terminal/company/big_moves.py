"""Whether big moves of stocks come back, with and without a filing beside them.

For the question "Do big moves without news come back?". Chan 2003, "Stock price reaction to news
and no-news" (Journal of Financial Economics 70), sorted stocks by headlines. Here the news is a
filing with the SEC, so "without a filing" is not "without news": a story in a paper leaves none.

A big day and its group use facts known when its bar ends. The window of a big day begins 20 hours
after the start of the bar before, because a bar ends at 00:00 UTC and a filing after the New York
close is answered on the next bar. It ends with the bar itself, and the entry is the next open.

A filing counts from the moment at which the SEC showed it, and that needs one request for each
filing. So the big days are worked out from the stored bars first, and only a filing that can lie
in the window of one of them is opened. A day that cannot be sorted for certain is left out and
counted: "without" must mean that somebody looked.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.company.filings import Filings, taken_between
from alpha_terminal.company.grouped import (
    count_of,
    groups_text,
    stocks_held,
    study_groups,
    times_lines,
)
from alpha_terminal.company.many import reading_lines, timed_filings_of
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS
from alpha_terminal.setup_lab.study import SetupLabResult, each_horizon

USUAL_CHANGES = 60
TIMES_USUAL = 3
WINDOW_FROM = 20 * 3600  # seconds after the start of the bar before the big day
DAY_SECONDS = 86_400
FORMS = ("8-K", "10-Q", "10-K")
WITH, WITHOUT = "with a filing", "without a filing"
GROUPS = tuple(f"{way}, {filed}" for way in ("up", "down") for filed in (WITH, WITHOUT))
INTRO = (
    f"Big days of stocks: the change from close to close is larger in size than {TIMES_USUAL} "
    f"times the standard deviation of the {USUAL_CHANGES} daily changes before it. With a filing: "
    "an 8-K, 10-Q or 10-K was first shown from 20:00 UTC on the trading day before to the end of "
    "the big day. No filing does not mean no news."
)
BUYING = (
    "The returns are those of buying, also after a fall: a positive mean after a fall is a move "
    "back, after a rise a move on."
)
SPACED = (
    f"A big day at most {CLUSTER_GAP_BARS} bars after another one of its group is not counted "
    "again."
)
SOURCE = (
    'Source: Chan 2003, "Stock price reaction to news and no-news", Journal of Financial '
    "Economics 70; that study used headlines, not filings."
)
LEFT_OUT = {
    "before_list": "before the first day of the SEC's list that was read",
    "after_list": "that ended after the SEC's list was read",
    "no_time": "with a filing near it for which the SEC gave no time",
}


def _big_days(df: pd.DataFrame) -> pd.DataFrame:
    """Each big day: the start of its bar, its change, and the window for a filing in seconds."""
    ts, change = df["ts"].to_numpy(dtype=np.int64), df["close"].pct_change().to_numpy()
    big = np.zeros(len(df), dtype=bool)
    if len(df) > USUAL_CHANGES + 1:
        # Change 0 does not exist, so the first bar with 60 changes before it is bar 61.
        spans = np.lib.stride_tricks.sliding_window_view(change[1:-1], USUAL_CHANGES)
        usual = spans.std(axis=1, ddof=1)
        big[USUAL_CHANGES + 1 :] = np.abs(change[USUAL_CHANGES + 1 :]) > TIMES_USUAL * usual
    bars = np.flatnonzero(big)
    return pd.DataFrame(
        {
            "match_ts": ts[bars],
            "change": change[bars],
            "start": ts[bars - 1] + WINDOW_FROM,
            "end": ts[bars] + DAY_SECONDS,
        }
    )


def _seconds(moments: pd.Series) -> np.ndarray:
    return moments.to_numpy(dtype="datetime64[s]").astype(np.int64)


def _may_lie_in(days: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """For each big day (row) and filing (column): can the filing lie in the day's window?"""
    first, _ = taken_between(table)
    begins, ends = days["start"].to_numpy()[:, None], days["end"].to_numpy()[:, None]
    return (_seconds(first) <= ends) & (_seconds(table["known_from"]) >= begins)


def _known_in(days: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    known = _seconds(table["known_from"])
    begins, ends = days["start"].to_numpy()[:, None], days["end"].to_numpy()[:, None]
    return (known >= begins) & (known <= ends)


def _listed(days: pd.DataFrame, filings: Filings) -> pd.Series:
    """For each big day the reason why the list of filings does not cover it, or nothing."""
    first = int(pd.Timestamp(filings.covered_from).timestamp())
    reasons = pd.Series("", index=days.index)
    reasons[days["end"] > filings.read_at.timestamp()] = "after_list"
    reasons[days["match_ts"] < first] = "before_list"
    return reasons


def _to_open(days: pd.DataFrame, filings: Filings) -> pd.Series:
    """True for each filing whose time decides the group of a big day."""
    table = filings.table
    covered = days[_listed(days, filings) == ""]
    return table["form"].isin(FORMS) & _may_lie_in(covered, table).any(axis=0)


def _sorted_days(days: pd.DataFrame, filings: Filings) -> tuple[list[dict], Counter]:
    """Each big day with its group, and how many are in none and why."""
    table = filings.table[filings.table["form"].isin(FORMS)]
    timed = table["accepted_at"].notna()
    filed = _known_in(days, table[timed]).any(axis=1)
    unsure = _may_lie_in(days, table[~timed]).any(axis=1) & ~filed
    reasons = _listed(days, filings)
    reasons[(reasons == "") & unsure] = "no_time"
    told = [
        {
            "match_ts": int(day.match_ts),
            "group": f"{'up' if day.change > 0 else 'down'}, {WITH if has else WITHOUT}",
            "change": float(day.change),
        }
        for day, has, reason in zip(days.itertuples(), filed, reasons, strict=True)
        if not reason
    ]
    return told, Counter(reason for reason in reasons if reason)


def big_moves(
    horizons: Sequence[int] = (5, 20),
    seconds: float = 300,
    *,
    commission_pct: float | None = None,
) -> SetupLabResult:
    """What stocks did after a big day with a filing and after one without, beside random dates.

    For the question "Do big moves without news come back?".
    `seconds` limits the reading of filings only, so give `run_python` a timeout of 600 on a first
    call. Each filing near a big day is opened once for its time, so a first reading takes several
    calls: each call goes on where the last one stopped.
    """
    horizons = each_horizon(horizons)
    held, problem = stocks_held(horizons)
    if problem:
        return _no_figures([problem])
    big: dict[str, pd.DataFrame] = {}
    unreadable: list[str] = []

    def pick(filings: Filings) -> pd.Series:
        try:
            big[filings.symbol] = _big_days(stored_bars(filings.symbol))
        except BarsStoreError:
            unreadable.append(filings.symbol)
            return pd.Series(False, index=filings.table.index)
        return _to_open(big[filings.symbol], filings)

    found, unknown, left, times = timed_filings_of([row["symbol"] for row in held], pick, seconds)
    days: dict[str, list[dict]] = {}
    left_out = Counter(dict.fromkeys(LEFT_OUT, 0))
    for symbol in big.keys() - times.waiting.keys():
        days[symbol], missed = _sorted_days(big[symbol], found[symbol])
        left_out.update(missed)
    rows = [row for row in held if row["symbol"] in days]
    days = {row["symbol"]: days[row["symbol"]] for row in rows}
    reading = [*reading_lines(found, unknown, left), *times_lines(times, "filing")]
    other_forms = sum(not found[symbol].table["form"].isin(FORMS).any() for symbol in days)
    counted = _count_lines(left_out, len(unreadable), other_forms)
    chosen = {
        group: {s: [d["match_ts"] for d in told if d["group"] == group] for s, told in days.items()}
        for group in GROUPS
    }
    data = study_groups("big_moves", rows, chosen, horizons, commission_pct)
    if not data["markets"]:
        return _no_figures([*reading, *counted, "No company could be used, so no figures."])
    data |= {"days": days, "left_out": dict(left_out), "left": int(left), "unknown": unknown}
    data["waiting"] = times.waiting
    text = groups_text(
        data,
        word="Big days",
        intro=[INTRO, *reading, BUYING],
        counted=[SPACED, *counted],
        about=[SOURCE],
    )
    return SetupLabResult(text, data)


def _no_figures(lines: Sequence[str]) -> SetupLabResult:
    return SetupLabResult("\n".join(lines), {"markets": 0, "groups": {}, "days": {}})


def _count_lines(left_out: Counter, unreadable: int, other_forms: int) -> list[str]:
    said = ", ".join(f"{left_out[name]} {why}" for name, why in LEFT_OUT.items() if left_out[name])
    lines = [f"Big days left out: {said}."] if said else []
    if unreadable:
        lines.append(
            f"The bars of {count_of(unreadable, 'company', 'companies')} could not be read."
        )
    if other_forms:
        lines.append(
            f"{count_of(other_forms, 'company has', 'companies have')} no 8-K, 10-Q or 10-K in "
            f"{'its' if other_forms == 1 else 'their'} list, as most foreign ones do, so all "
            f"{'its' if other_forms == 1 else 'their'} big days are without a filing."
        )
    return lines
