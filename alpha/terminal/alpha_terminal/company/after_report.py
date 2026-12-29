"""Whether stocks keep moving after a report, pooled over the stocks of the bars library.

For the question "Do stocks keep moving after a good report?". One stock has about 40 reports in
ten years, too few to say much, so all stocks are read together. Bernard and Thomas 1989,
"Post-Earnings-Announcement Drift" (Journal of Accounting Research 27), found that prices drift on
in the direction of the surprise. They measure the surprise in the earnings; here it is the price
itself, as in Chan, Jegadeesh and Lakonishok 1996, "Momentum Strategies" (Journal of Finance 51).
Martineau 2022, "Rest in Peace Post-Earnings Announcement Drift" (Critical Finance Review 11),
finds the drift gone in large stocks, and the library holds large stocks.

The groups are made from facts of the first days alone. A bar ends at 00:00 UTC, hours after the
New York close, so the bar in which the SEC took the report already holds the first reaction. The
reaction therefore runs from the close before that bar to the close two bars after the bar in which
the filing was shown, and the entry is the next open. "Usual" is the deviation of the 60 daily
changes before the reaction, times the square root of the number of bars in it.

A reaction needs the exact time of its report, so a company counts only when the header of each of
its reports was opened, and a report for which the SEC gives no time is left out and counted.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.company.filings import Filings, is_earnings, match_bars
from alpha_terminal.company.grouped import (
    count_of,
    groups_text,
    stocks_held,
    study_groups,
    times_lines,
)
from alpha_terminal.company.many import Times, reading_lines, timed_filings_of
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.setup_lab.study import SetupLabResult

USUAL_CHANGES = 60
REACTION_BARS = 2  # after the bar in which the filing was shown
GROUPS = ("up, larger", "up, not larger", "down, larger", "down, not larger")
INTRO = (
    "After earnings reports, by the move of the first three days: up or down, and "
    "larger or not than the stock's usual move over as many days."
)
SOURCES = (
    "Sources: Bernard and Thomas 1989 found such a drift; Martineau 2022 finds it gone in large "
    "stocks, and this library holds large stocks."
)


def sorted_reports(
    df: pd.DataFrame, known: pd.Series, accepted: pd.Series
) -> tuple[list[dict], dict]:
    """Each report with its group and its match bar, and how many could not be sorted and why."""
    ts, close = df["ts"].to_numpy(dtype=np.int64), df["close"].to_numpy(dtype=float)
    changes = np.diff(close) / close[:-1]
    left_out = {"few_changes": 0, "not_over": 0, "outside": 0}
    told = []
    shown, taken = match_bars(ts, known), match_bars(ts, accepted)
    for m, b in zip(shown.tolist(), taken.tolist(), strict=True):
        before, last = b - 1, m + REACTION_BARS
        if m < 0 or b < 0:
            left_out["outside"] += 1
        elif last >= len(ts):
            left_out["not_over"] += 1
        elif before < USUAL_CHANGES:
            left_out["few_changes"] += 1
        else:
            # Change i leads to bar i + 1, so these are the 60 that end at bar `before`.
            usual = changes[before - USUAL_CHANGES : before].std(ddof=1) * np.sqrt(last - before)
            reaction = float(close[last] / close[before] - 1)
            size = "larger" if abs(reaction) > usual else "not larger"
            told.append(
                {
                    "match_ts": int(ts[last]),
                    "group": f"{'up' if reaction > 0 else 'down'}, {size}",
                    "reaction": reaction,
                    "usual": float(usual),
                    "bars": last - before,
                }
            )
    return told, left_out


def after_report(
    horizons: Sequence[int] = (5, 20, 60),
    seconds: float = 300,
    *,
    commission_pct: float | None = None,
) -> SetupLabResult:
    """What stocks did from the third day after a report, by the first move, beside random dates.

    For the question "Do stocks keep moving after a good report?".
    `seconds` limits the reading of filings only, so give `run_python` a timeout of 600. Each report
    is opened once for its time, so a first reading of 300 companies takes 40 minutes or more: a
    later call goes on where this one stopped.
    """
    horizons = tuple(dict.fromkeys(horizons))
    held, problem = stocks_held(horizons)
    if problem:
        return _no_figures([problem])
    symbols = [row["symbol"] for row in held]
    found, unknown, left, times = timed_filings_of(symbols, _results, seconds)
    reading = [*reading_lines(found, unknown, left), *times_lines(times, "report")]
    reports, left_out, companies = _all_reports(found, times)
    counted = [*_left_out_lines(left_out, companies)]
    if not reports:
        return _no_figures(
            [*reading, *counted, "No report could be read, so there are no figures."]
        )
    rows = [row for row in held if row["symbol"] in reports]
    chosen = {
        group: {
            s: [r["match_ts"] for r in told if r["group"] == group] for s, told in reports.items()
        }
        for group in GROUPS
    }
    data = study_groups("after_report", rows, chosen, horizons, commission_pct)
    if not data["markets"]:
        return _no_figures([*reading, *counted, "No bars could be read, so there are no figures."])
    data |= {"reports": reports, "left_out": left_out, "left": int(left), "unknown": unknown}
    data["waiting"] = times.waiting
    text = groups_text(
        data,
        word="Reports",
        intro=[INTRO, *reading],
        counted=counted,
        about=[SOURCES],
        entry="The entry comes after the first three days.",
    )
    return SetupLabResult(text, data)


def _results(filings: Filings) -> pd.Series:
    return is_earnings(filings.table)


def _no_figures(lines: Sequence[str]) -> SetupLabResult:
    return SetupLabResult("\n".join(lines), {"markets": 0, "groups": {}, "reports": {}})


def _all_reports(
    found: dict[str, Filings], times: Times
) -> tuple[dict[str, list[dict]], dict, dict]:
    """The sorted reports by company, what was left out, and the companies left out and why."""
    reports: dict[str, list[dict]] = {}
    left_out = {"few_changes": 0, "not_over": 0, "outside": 0, "no_time": times.missing}
    companies = {"no_results": 0, "no_bars": 0}
    for symbol, filings in found.items():
        table = filings.table[is_earnings(filings.table)]
        if table.empty:
            companies["no_results"] += 1
            continue
        if symbol in times.waiting:
            continue
        try:
            df = stored_bars(symbol)
        except BarsStoreError:
            companies["no_bars"] += 1
            continue
        table = table[table["accepted_at"].notna()]
        told, missed = sorted_reports(df, table["known_from"], table["accepted_at"])
        for reason, count in missed.items():
            left_out[reason] += count
        if told:
            reports[symbol] = told
    return reports, left_out, companies


def _left_out_lines(left_out: dict, companies: dict) -> list[str]:
    reasons = [
        (left_out["few_changes"], f"with fewer than {USUAL_CHANGES} daily changes before it"),
        (left_out["not_over"], "whose first three days are not over"),
        (left_out["outside"], "outside the bars"),
        (left_out["no_time"], "for which the SEC gave no time"),
    ]
    said = ", ".join(f"{count} {why}" for count, why in reasons if count)
    lines = [f"Reports left out: {said}."] if said else []
    if count := companies["no_results"]:
        files = count_of(count, "company files", "companies file")
        lines.append(f"{files} no results as an 8-K with item 2.02, so its reports are unknown.")
    if count := companies["no_bars"]:
        lines.append(f"The bars of {count_of(count, 'company', 'companies')} could not be read.")
    return lines
