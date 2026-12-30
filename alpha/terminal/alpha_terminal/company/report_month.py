"""Whether stocks do better in the month in which they are expected to report.

For the question "Do stocks do better in the month they report?". Frazzini and Lamont 2007, "The
Earnings Announcement Premium and Trading Volume" (NBER working paper 13090), rank all US stocks and
find higher returns in the expected month; the bars library holds about 300 large ones that still
exist.

The real month of a report is not known before it begins, and a company that moves its report often
does so for a reason. So a report is expected in a month when the company filed results in the same
month one year earlier, and nothing later is asked. A company counts from the month after its first
results on, because before that nothing says when it reports.

A return is set beside the mean of all stocks of the library in the same month, so the market's own
move goes out, and with it most of the season. The stocks of one month share its news and are one
event, so the range draws whole months again.

The month of a report can depend on its time only at the end of a month, so those few reports alone
are opened (`company.accepted`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.company.accepted import Read, time_lines
from alpha_terminal.company.filings import Filings, is_earnings, taken_between
from alpha_terminal.company.grouped import left_out_lines, times_lines
from alpha_terminal.company.many import Times, reading_lines, timed_filings_of
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import by_kind, largest_faults
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.owner_settings import SEC_CONTACT_MISSING
from alpha_terminal.research.bars_store import BarsStoreError, index, stored_bars
from alpha_terminal.setup_lab.blocks import BLOCK_DRAWS, DAY_SECONDS, paired_range
from alpha_terminal.setup_lab.many_report import library_fault_lines
from alpha_terminal.setup_lab.report import costs_words, part_text, percent
from alpha_terminal.setup_lab.scan import EMPTY, SEED, library_look_key
from alpha_terminal.setup_lab.study import part, record
from alpha_terminal.text import MAX_TEXT, Reading, table

KIND = "report_month"
YEAR = 12
EDGE_SECONDS = 5 * DAY_SECONDS  # a month's bars begin and end this near to its own ends
QUARTER_MONTHS = ("first", "second", "third")
SOURCE = (
    "Source: Frazzini and Lamont 2007, NBER working paper 13090. They rank all US stocks and use "
    "the expected month in the same way; this library holds about 300 large stocks that still "
    "exist (survivors only)."
)


def _months(moments: pd.Series) -> np.ndarray:
    """The UTC month of each moment as one running number, so that a year is 12."""
    return (moments.dt.year * YEAR + moments.dt.month - 1).to_numpy(dtype=np.int64)


def _name(month: int) -> str:
    return f"{month // YEAR}-{month % YEAR + 1:02d}"


def _starts(months: np.ndarray) -> np.ndarray:
    """The first second of each month."""
    return (months - 1970 * YEAR).astype("datetime64[M]").astype("datetime64[s]").astype(np.int64)


def month_returns(df: pd.DataFrame, pct: float) -> tuple[pd.Series, int]:
    """The return of each whole month by its number, and how many had no opening price.

    The last month of the bars is left out: only a bar of a later month shows that it is over.
    """
    ts = df["ts"].to_numpy(dtype=np.int64)
    months = _months(pd.to_datetime(df["ts"], unit="s"))
    last = np.flatnonzero(np.diff(months))
    first = np.r_[0, last + 1][:-1]
    held = months[last]
    begins = ts[first] - _starts(held) <= EDGE_SECONDS
    ends = _starts(held + 1) - (ts[last] + DAY_SECONDS) <= EDGE_SECONDS
    opened = df["open"].to_numpy(dtype=float)[first]
    closed = df["close"].to_numpy(dtype=float)[last]
    whole, priced = begins & ends, np.isfinite(opened) & (opened > 0)
    used = whole & priced
    returns = closed[used] / opened[used] - 1 - 2 * pct / 100
    return pd.Series(returns, index=held[used]), int((whole & ~priced).sum())


def _month_unsure(filings: Filings) -> pd.Series:
    """The reports whose month depends on the time at which the SEC took them."""
    first, _ = taken_between(filings.table)
    return is_earnings(filings.table) & (_months(first) != _months(filings.table["known_from"]))


def _plan(symbol: str, filings: Filings, reports: np.ndarray, returns: pd.Series) -> pd.DataFrame:
    """The months of one company that count, and in which of them a report was expected."""
    covered = filings.covered_from
    # The first month that the list covers whole; the same month one year later can have a plan.
    whole = covered.year * YEAR + covered.month - 1 + (covered.day > 1)
    returns = returns[returns.index >= max(whole + YEAR, reports.min() + 1)]
    months = returns.index.to_numpy(dtype=np.int64)
    read = filings.read_at.year * YEAR + filings.read_at.month - 1
    return pd.DataFrame(
        {
            "symbol": symbol,
            "month": months,
            "return": returns.to_numpy(),
            "expected": np.isin(months - YEAR, reports),
            "reported": np.isin(months, reports),
            "list_covers": months < read,  # else a report can be missing from the copy
        }
    )


def _read_bars(symbols: Sequence[str], pct: float) -> tuple[pd.DataFrame, dict]:
    """The returns by month and stock, and what the result says of the bars."""
    returns: dict[str, pd.Series] = {}
    faults: dict[str, dict] = {}
    looks: dict[str, int] = {}
    bars = {"bar_count": 0, "no_open": 0}
    first = []
    for symbol in symbols:
        try:
            df = stored_bars(symbol)
        except BarsStoreError:
            continue
        returns[symbol], no_open = month_returns(df, pct)
        bars["no_open"] += no_open
        bars["bar_count"] += len(df)
        first.append(int(df["ts"].iloc[0]))
        looks[symbol] = int(df["ts"].iloc[-1])
        faults[symbol] = largest_faults(df, [])
    return pd.DataFrame(returns), bars | {
        "markets": len(returns),
        "bars_from": min(first, default=None),
        "bars_to": max(looks.values(), default=None),
        "last_bars": looks,
        "faults": by_kind(faults),
    }


def _stock_months(
    found: dict[str, Filings], times: Times, returns: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row for each stock and month that counts, and the companies left out and why."""
    companies = {"no_results": 0, "no_bars": 0}
    parts = []
    for symbol, filings in found.items():
        reports = np.unique(_months(filings.table.loc[is_earnings(filings.table), "known_from"]))
        if not len(reports):
            companies["no_results"] += 1
        elif symbol not in returns:
            companies["no_bars"] += 1
        elif symbol not in times.waiting:
            parts.append(_plan(symbol, filings, reports, returns[symbol].dropna()))
    if not parts:
        return pd.DataFrame({"month": []}), companies
    rows = pd.concat(parts, ignore_index=True)
    # Every stock of the library is in the mean, also one whose reports are not known.
    rows["excess"] = rows["return"] - rows["month"].map(returns.mean(axis=1))
    return rows, companies


def _compare(rows: pd.DataFrame) -> dict:
    expected = part(rows.loc[rows["expected"], "excess"].to_numpy())
    other = part(rows.loc[~rows["expected"], "excess"].to_numpy())
    both = expected["n"] and other["n"]
    diff = expected["mean"] - other["mean"] if both else None
    return {"expected": expected, "other": other, "diff": diff}


def _figures(rows: pd.DataFrame, pct: float) -> dict:
    months = np.unique(rows["month"])
    # The split reading: the last third of the months.
    earlier, late = np.split(months, [len(months) - len(months) // 3])
    recent = rows["month"].isin(late)
    excess, expected = rows["excess"].to_numpy(), rows["expected"].to_numpy(dtype=bool)
    # A month stands for one day here, so that each month is one block.
    limits, _ = paired_range(
        rows["month"].to_numpy() * DAY_SECONDS,
        excess,
        excess,
        expected,
        ~expected,
        1,
        f"{KIND}|{pct}|{SEED}",
    )
    due = rows[rows["expected"] & rows["list_covers"]]
    return {
        "months": len(months),
        "month_from": _name(months[0]),
        "month_to": _name(months[-1]),
        "earlier_to": _name(earlier[-1]),
        "recent_from": _name(late[0]) if len(late) else None,
        "stocks": rows["symbol"].nunique(),
        "all": _compare(rows),
        "range": limits,
        "earlier": _compare(rows[~recent]),
        "recent": _compare(rows[recent]),
        "quarter_months": [_compare(rows[rows["month"] % 3 == m]) for m in range(3)],
        "did_report": (int(due["reported"].sum()), len(due)),
    }


def report_month(seconds: float = 300, *, commission_pct: float | None = None) -> Reading:
    """What stocks returned in the months in which a report was expected, beside other months.

    For the question "Do stocks do better in the month they report?".
    `seconds` limits the reading of filings only, so give `run_python` a timeout of 600. A later
    call goes on where this one stopped.
    """
    library = index()
    if not library:
        return _no_figures([EMPTY])
    symbols = [row["symbol"] for row in library if row.get("asset_class") == "stock"]
    if not symbols:
        return _no_figures(["The bars library holds no stocks, and only companies file reports."])
    found, unknown, left, times = timed_filings_of(symbols, _month_unsure, seconds)
    if not found and left.why == SEC_CONTACT_MISSING:
        return _no_figures([SEC_CONTACT_MISSING])
    with call(KIND) as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    returns, bars = _read_bars(symbols, pct)
    rows, companies = _stock_months(found, times, returns)
    reading = [
        *reading_lines(found, unknown, left),
        *times_lines(times, "report"),
        *time_lines(Read(0, times.missing), "report"),
        *left_out_lines(**companies),
    ]
    if rows.empty:
        return _no_figures(
            [*reading, "No whole month with a known plan was found, so there are no figures."]
        )
    last_bars = bars.pop("last_bars")
    data = bars | _figures(rows, pct)
    data |= {"symbol": "library", "warmup": 0, "seed": SEED, "notes": list(state.notes)}
    data |= {"commission_pct": pct, "commission_from": source, "stock_months": rows}
    data |= {"unknown": unknown, "left": int(left), "waiting": times.waiting}
    data["last_day"] = max(row["last"] for row in library)
    looks = [
        [symbol, last_bars[symbol], own.loc[own["expected"], "month"].tolist()]
        for symbol, own in rows.groupby("symbol")
    ]
    options = {"group": "stock", "name": "report month"}
    same = settings_key(KIND, commission_pct=pct)
    record(KIND, data, 1, options, library_look_key(KIND, [pct], looks), settings_key=same)
    text = _text(data, reading, True)
    return Reading(text if len(text) < MAX_TEXT else _text(data, reading, False), data)


def _no_figures(lines: Sequence[str]) -> Reading:
    return Reading("\n".join(lines), {"stocks": 0})


def _table(data: dict) -> str:
    named = [("all months", data["all"]), (f"earlier, to {data['earlier_to']}", data["earlier"])]
    if data["recent_from"]:
        named.append((f"recent, from {data['recent_from']}", data["recent"]))
    quarter = zip(QUARTER_MONTHS, data["quarter_months"], strict=True)
    named += [(f"{word} month of a quarter", row) for word, row in quarter]
    head = ["", "expected", "other", "difference"]
    cells = [
        [name, part_text(row["expected"]), part_text(row["other"]), percent(row["diff"])]
        for name, row in named
    ]
    return table([head, *cells])


def _cost_lines(data: dict) -> list[str]:
    """The commission of the figures, and what it costs to trade the difference."""
    pct, diff = data["commission_pct"], data["all"]["diff"]
    lines = [
        f"Costs: {costs_words(pct, data['commission_from'])}. Both groups pay the same commission, "
        "so the difference holds none."
    ]
    if diff is not None:
        lines.append(
            f"The difference is {diff * 100:.2f}% a month. Holding a stock for such a month alone "
            f"costs {2 * pct:.2f}%, about four times a year."
        )
    return lines


def _text(data: dict, reading: Sequence[str], with_names: bool) -> str:
    limits = "none, because one of the two groups is empty or all lie in one month"
    if data["range"]:
        limits = f"{percent(data['range'][0])} to {percent(data['range'][1])}"
    came, due = data["did_report"]
    lost = data["no_open"]
    no_open = f"{lost} month{'' if lost == 1 else 's'} of a stock {'has' if lost == 1 else 'have'}"
    lines = [
        "The month in which a stock is expected to report: it filed results in the same month one "
        "year earlier, so the plan is known before the month.",
        *reading,
        f"{data['months']} months ({data['month_from']} to {data['month_to']}), "
        f"{data['stocks']} stocks, {len(data['stock_months'])} stock-months (n). Each figure is "
        "the return of the month less the mean of all stocks of the library in that month.",
        _table(data),
        f"95% range of the difference: {limits}. All stocks of one month are one event, so whole "
        f"months are drawn again, {BLOCK_DRAWS:,} times.",
        f"Expected months that did bring a report: {came} of {due}.",
        *_cost_lines(data),
        *(
            [f"{no_open} no opening price and {'is' if lost == 1 else 'are'} left out."]
            * bool(lost)
        ),
        *library_fault_lines(data, with_names),
        SOURCE,
        f"Library's last day: {data['last_day']}. A daily bar is a UTC day with extended hours.",
        *data["notes"],
        *(
            [data["repeat"].counted(data["run_id"], f"Recorded as run {data['run_id']}, 1 try.")]
            if data["run_id"]
            else []
        ),
    ]
    return "\n".join(lines)
