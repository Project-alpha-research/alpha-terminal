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

from alpha_terminal.company.accepted import waiting_line
from alpha_terminal.company.filings import Filings, is_earnings, match_bars
from alpha_terminal.company.many import Times, reading_lines, timed_filings_of
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.state import call
from alpha_terminal.research.bars_store import BarsStoreError, index, stored_bars
from alpha_terminal.setup_lab.many import pool_markets
from alpha_terminal.setup_lab.many_report import fault_lines
from alpha_terminal.setup_lab.report import costs_line, part_text, percent
from alpha_terminal.setup_lab.scan import EMPTY, SEED, library_look_key
from alpha_terminal.setup_lab.scan_report import skipped_text
from alpha_terminal.setup_lab.study import Rule, SetupLabResult, record
from alpha_terminal.text import MAX_TEXT, fit

USUAL_CHANGES = 60
REACTION_BARS = 2  # after the bar in which the filing was shown
GROUPS = ("up, larger", "up, not larger", "down, larger", "down, not larger")
SOURCES = (
    "Sources: Bernard and Thomas 1989 found such a drift; Martineau 2022 finds it gone in large "
    "stocks, and this library holds large stocks."
)
NO_PARTS = "The earlier and recent parts are left out to keep this short; they are in .data."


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
    if not horizons or any(h < 1 for h in horizons):
        return _no_figures(["horizons must be one or more numbers of 1 or more."])
    library = index()
    if not library:
        return _no_figures([EMPTY])
    held = [row for row in library if row.get("asset_class") == "stock"]
    if not held:
        return _no_figures(["The bars library holds no stocks, and only companies file reports."])
    symbols = [row["symbol"] for row in held]
    found, unknown, left, times = timed_filings_of(symbols, _results, seconds)
    reading = [*reading_lines(found, unknown, left), *_times_lines(times)]
    reports, left_out, companies = _all_reports(found, times)
    counted = [*_left_out_lines(left_out, companies)]
    if not reports:
        return _no_figures(
            [*reading, *counted, "No report could be read, so there are no figures."]
        )
    with call("setup_many") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    rows = [row for row in held if row["symbol"] in reports]
    pools = {group: _pool(rows, reports, group, horizons, pct) for group in GROUPS}
    data = _data(pools, horizons, pct, source) | {"notes": list(state.notes)}
    data |= {"reports": reports, "left_out": left_out, "left": int(left), "unknown": unknown}
    data["waiting"] = times.waiting
    data["last_day"] = max(row["last"] for row in library)
    if not data["markets"]:
        return _no_figures([*reading, *counted, "No bars could be read, so there are no figures."])
    looks = [pools[group]["looks"] for group in GROUPS]
    key = library_look_key("after_report", [list(horizons), pct], looks)
    options = {"group": "stock", "name": "after report", "horizons": list(horizons)}
    data["tries"] = data["markets"] * len(horizons) * len(GROUPS)
    record("setup_many", data, data["tries"], options, key)
    return SetupLabResult(_text(data, reading, counted), data)


def _results(filings: Filings) -> pd.Series:
    return is_earnings(filings.table)


def _no_figures(lines: Sequence[str]) -> SetupLabResult:
    return SetupLabResult("\n".join(lines), {"markets": 0, "groups": {}, "reports": {}})


def _times_lines(times: Times) -> list[str]:
    """How many companies wait for the times of their reports, and how long that takes."""
    if not times.waiting:
        return []
    who = _count(len(times.waiting), "company waits and is", "companies wait and are")
    still = waiting_line(sum(times.waiting.values()), "report")
    lines = [f"{who} not in the figures yet: {still}"]
    return [*lines, *([times.why] if times.why else [])]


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


def _pool(
    rows: list[dict],
    reports: dict[str, list[dict]],
    group: str,
    horizons: Sequence[int],
    pct: float,
) -> dict:
    chosen = {
        s: [r["match_ts"] for r in told if r["group"] == group] for s, told in reports.items()
    }

    def rule_for(symbol: str) -> Rule:
        return lambda df: df["ts"].isin(chosen[symbol])

    return pool_markets(rows, rule_for, warmup=0, horizons=horizons, pct=pct)


def _data(pools: dict[str, dict], horizons: Sequence[int], pct: float, source: str) -> dict:
    # Every pool reads the same companies, so the counts of the first one hold for all.
    first = pools[GROUPS[0]]
    kept = ("markets", "bar_count", "bars_from", "bars_to")
    kept += ("short", "rule_errors", "bad_prices", "unreadable")
    return {key: first[key] for key in kept} | {
        "symbol": "library",
        "warmup": 0,
        "seed": SEED,
        "horizons": list(horizons),
        "commission_pct": pct,
        "commission_from": source,
        "faults": {kind: _faults(pools, kind) for kind in ("jump", "gap")},
        "groups": {
            group: pool["groups"]["stock"]["horizons"] if pool["markets"] else {}
            for group, pool in pools.items()
        },
        "markets_of": {group: pool["per_market"] for group, pool in pools.items()},
    }


def _faults(pools: dict[str, dict], kind: str) -> list[dict]:
    """Each market's fault once; the one on which a match was open, in whichever group it was."""
    found: dict[str, dict] = {}
    for pool in pools.values():
        for fault in pool["faults"][kind]:
            if fault.get("open_on") or fault["symbol"] not in found:
                found[fault["symbol"]] = fault
    return list(found.values())


def _count(number: int, word: str, words: str) -> str:
    return f"{number} {word if number == 1 else words}"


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
        files = _count(count, "company files", "companies file")
        lines.append(f"{files} no results as an 8-K with item 2.02, so its reports are unknown.")
    if count := companies["no_bars"]:
        lines.append(f"The bars of {_count(count, 'company', 'companies')} could not be read.")
    return lines


def _row(horizon: int, row: dict, with_parts: bool) -> str:
    if not row["n"]:
        return f"  h={horizon} n=0"
    limits = f"no range, {'one block of days' if row['blocks'] < 2 else 'too few reports'}"
    if row["range"]:
        limits = f"{percent(row['range'][0])} to {percent(row['range'][1])}"
    line = (
        f"  h={horizon} n={row['n']} in {row['markets']} mean {percent(row['mean'])} random "
        f"{percent(row['random_mean'])} diff {percent(row['diff'])} ({limits})"
    )
    if not with_parts:
        return line
    return f"{line} | {part_text(row['earlier'])} | {part_text(row['recent'])}"


def _table(data: dict, with_parts: bool) -> list[str]:
    return [
        line
        for group, rows in data["groups"].items()
        for line in (f"{group}:", *(_row(h, row, with_parts) for h, row in rows.items()))
    ]


def _head(reading: Sequence[str], with_parts: bool) -> list[str]:
    parts = " | earlier diff | recent diff" if with_parts else ""
    return [
        "After earnings reports, by the move of the first three days: up or down, and "
        "larger or not than the stock's usual move over as many days.",
        *reading,
        "h = bars after the entry; n = reports in how many companies; diff = mean less "
        f"random dates of the same stocks, with its 95% range{parts}.",
    ]


def _tail(data: dict, counted: Sequence[str], with_names: bool) -> list[str]:
    skipped = skipped_text(data)
    recorded = f"Recorded as run {data['run_id']}, {data['tries']} tries."
    return [
        "Reports on the same days are one event, so whole blocks of days are drawn again. "
        "A range that holds 0 cannot be told apart from random dates.",
        *counted,
        *([] if skipped == "none" else [f"Skipped: {skipped}."]),
        *fault_lines(data, with_names),
        SOURCES,
        f"{costs_line(data['commission_pct'], data['commission_from'])} The entry comes "
        "after the first three days.",
        f"Library's last day: {data['last_day']}. UTC days; stock lists hold survivors only.",
        *data["notes"],
        *([recorded] if data["run_id"] else []),
    ]


def _text(data: dict, reading: Sequence[str], counted: Sequence[str]) -> str:
    """The whole text, or without the parts, then the names, and last without the last rows."""
    full = "\n".join([*_head(reading, True), *_table(data, True), *_tail(data, counted, True)])
    if len(full) < MAX_TEXT:
        return full
    head, rows = _head(reading, False), _table(data, False)
    short = "\n".join([*head, *rows, NO_PARTS, *_tail(data, counted, True)])
    if len(short) < MAX_TEXT:
        return short
    tail = [NO_PARTS, *_tail(data, counted, False)]
    return fit(head, rows, tail, left_out=_rows_left_out)


def _rows_left_out(count: int) -> str:
    return f"{count} more lines of the table are left out; they are in .data." if count else ""
