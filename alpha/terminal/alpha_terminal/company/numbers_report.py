"""What a company earned, and what was known on a given day, in plain words.

For the question "What did AAPL earn, and what did people know in March 2022?". Every figure is
the version that counted on that day, from the US business morning after its filing day
(`facts.known_days`), so a later correction never reaches back; the corrections are told apart, over
all filings, because a test meets both values. The market value is the day's
close times the shares, both on today's split basis. LSE's screener is a check on it for today
only, since it holds no past. It tests nothing: no ledger row, no try, and no opinion.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from alpha_terminal.company.facts import load_facts
from alpha_terminal.company.numbers import NEAR, PARTS, basis, history, splits
from alpha_terminal.company.sec import CompanyError, SecClient
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.research.universe import US_EXCHANGES
from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import fit

CLOSE_DAYS = 5  # a close may be this old: a long weekend with a holiday
OLD_DAYS = 200  # a company that files has a report at least twice a year
SHOWN = 5
ROUNDING = 0.001
APART = 0.10
UNKNOWN = "unknown"
COUNTED = (
    "A figure counts from the US business morning after its filing day, because a report that came "
    "late in the evening is shown only then: mostly one trading day late. It is too early only "
    "when the SEC set a filing day back by more than one business day; its file does not show that."
)
NO_CORRECTION = "Corrections: no period was told with another value later, over all filings."
SEEN = (
    "A test sees the first value until the second one counts. Differences under 0.1% are left "
    "out as rounding."
)
WORDS = {"revenue": "Sales", "income": "Profit", "shares": "Shares"}
SIZES = ((1e12, "trillion", 2), (1e9, "billion", 1), (1e6, "million", 1))
WHY_APART = (
    "They are more than 10% apart. The usual reasons: the company has two kinds of shares, or it "
    "split its shares after its newest report. The price holds a split at once, the reports only "
    "from the next one on."
)
_Told = tuple[str, float]  # filing day, value


def short(value: float) -> str:
    """A number as a person says it: 391.0 billion."""
    if not np.isfinite(value):
        return UNKNOWN
    for size, word, digits in SIZES:
        if abs(value) >= size:
            return f"{value / size:,.{digits}f} {word}"
    return f"{value:,.0f}"


def company_numbers(
    symbol: str,
    on: str | date | None = None,
    *,
    client: SecClient | None = None,
    now: datetime | None = None,
) -> str:
    """The company's sales, profit, value and F-score parts, today or as known on the day `on`.

    `client` and `now` are for tests.
    """
    symbol, now = symbol.strip().upper(), now or datetime.now(UTC)
    try:
        day = now.date() if on is None else date.fromisoformat(str(on)[:10])
    except ValueError:
        return f"The day {on!r} cannot be read. Write it as 2022-03-01."
    if day > now.date():
        return f"{day} has not come yet in UTC, so nothing is known on it."
    try:
        facts = load_facts(symbol, client, now)
    except CompanyError as error:
        return str(error)
    table = history(facts)
    seen = table.loc[: pd.Timestamp(day)]
    if seen.empty:
        return (
            f"Nothing is known of {symbol} on {day}: its first filing with figures is from "
            f"{table['filed'].iloc[0]} and counts from {table.index[0]:%Y-%m-%d}."
        )
    row = seen.iloc[-1]
    filed = date.fromisoformat(row["filed"])
    lines = [f"{facts.attrs['company']} ({symbol})"]
    if on is not None:
        lines.append(f"Known on {day}. Later corrections are not in it.")
    lines += [*_figures(row, seen.index[-1].date()), *_waiting(table, day)]
    if (age := (day - filed).days) > OLD_DAYS:
        lines.append(f"Its newest figures are {age} days old.")
    lines += _value(symbol, row, day, check=on is None)
    lines += _parts(row)
    jumps = splits(facts)
    found = _corrections(facts, jumps)
    if found:
        lines.append(f"Corrections over all filings: {len(found)}, the newest first.")
    else:
        lines.append(NO_CORRECTION)
    tail = [*([SEEN] if found else []), *_splits(jumps), COUNTED]
    tail.append(f"The SEC's figures were read on {facts.attrs['read_on']}.")

    def left_out(count: int) -> str:
        hidden = count + max(len(found) - SHOWN, 0)
        return f"{hidden} more are not shown." if hidden else ""

    return fit(lines, found[:SHOWN], tail, left_out=left_out)


def _waiting(table: pd.DataFrame, day: date) -> list[str]:
    """The report that was filed by `day` and does not count yet."""
    later = table[(table.index > pd.Timestamp(day)) & (table["filed"] <= day.isoformat())]
    return [
        f"A report filed {row.filed} counts from {row.Index.date()}." for row in later.itertuples()
    ]


def _figures(row: pd.Series, known: date) -> list[str]:
    period = f"The last twelve months to {row['period_end']}, " if row["period_end"] else ""
    before = row["revenue_before"]
    change = "change against the year before unknown"
    if before > 0 and np.isfinite(row["revenue"]):
        change = f"{row['revenue'] / before - 1:+.1%} against the year before"
    return [
        f"Filed {row['filed']}, counted from {known}. {period or 'All '}in US dollars.",
        f"Sales: {short(row['revenue'])} ({change})",
        f"Profit: {short(row['income'])}",
        f"Cash made: {short(row['cash_flow'])}",
        f"Assets: {short(row['assets'])}",
        f"Own capital: {short(row['equity'])}",
        f"Shares: {short(row['shares'])} (counted as after every later split, like the price)",
    ]


def _close(symbol: str, day: date) -> tuple[float, date] | None:
    """The close of the last daily bar on or before `day`, at most `CLOSE_DAYS` old."""
    for read in (stored_bars, load_bars):
        try:
            bars = read(symbol)
        except (BarsStoreError, SetupLabError, TerminalApiError):
            continue
        days = pd.to_datetime(bars["ts"], unit="s").dt.date
        held = bars.loc[(days <= day) & (days >= day - timedelta(days=CLOSE_DAYS)), "close"]
        if len(held):
            return float(held.iloc[-1]), days[held.index[-1]]
    return None


def _value(symbol: str, row: pd.Series, day: date, *, check: bool) -> list[str]:
    found = _close(symbol, day)
    if found is None or not row["shares"] > 0:
        return ["Market value: unknown."]
    close, close_day = found
    value = close * row["shares"]

    def share(name: str) -> str:
        return f"{row[name] / value:.1%}" if np.isfinite(row[name]) else UNKNOWN

    lines = [
        f"Market value: {short(value)} (close {close:,.6g} on {close_day}). "
        f"Own capital over market value: {share('equity')}. "
        f"Profit over market value: {share('income')}."
    ]
    theirs = screener_values().get(symbol) if check else None
    if theirs is not None:
        apart = abs(value / theirs - 1) > APART
        lines.append(f"LSE's screener says {short(theirs)}." + (f" {WHY_APART}" if apart else ""))
    return lines


def screener_values() -> dict[str, float | None]:
    """The market values in LSE's screener today: None for one it lacks, {} without an answer."""
    try:
        answer = TerminalApi().get("/api/screener", {"provider": "lse"})
    except TerminalApiError:
        return {}
    found: dict[str, float | None] = {}
    for row in answer.get("data") or []:
        # Another exchange or a fund can use the same letters, and the SEC's companies are here.
        if row.get("asset_class") == "stock" and row.get("exchange") in US_EXCHANGES:
            value = row.get("market_cap")
            usable = isinstance(value, int | float) and value > 0
            found.setdefault(row.get("symbol"), float(value) if usable else None)
    return found


def _parts(row: pd.Series) -> list[str]:
    said = {1.0: "yes", 0.0: "no"}
    lines = ["The nine parts of the F-score, from its last full year:"]
    lines += [f"{said.get(row[name], UNKNOWN)}: {words}" for name, words in PARTS.items()]
    yes = int(row[list(PARTS)].eq(1).sum())
    lines.append(f"{int(row['f_known'])} of {len(PARTS)} known, {yes} yes. Source: Piotroski 2000.")
    if np.isnan(row["f_liquid"]) and np.isnan(row["f_margin"]):
        lines.append(
            "A bank or an insurer reports no current assets and no cost of sales, so those parts "
            "are unknown for it."
        )
    return lines


def _splits(jumps: list[tuple[str, float]]) -> list[str]:
    """A line for each split that was read out of the share counts, the newest first."""
    lines = []
    for filed, factor in reversed(jumps[-SHOWN:]):
        counted = f"each {1 / factor:g} shares count as 1"
        if factor > 1:
            counted = f"each share counts as {factor:g}"
        lines.append(f"Read as a split: from the report of {filed} on, {counted}.")
    if len(jumps) > SHOWN:
        lines.append(f"{len(jumps) - SHOWN} earlier splits are not shown.")
    if jumps:
        lines.append(
            f"A share count told across a split may differ by up to {NEAR:.0%}: that is left out "
            "as rounding too."
        )
    return lines


def _corrections(facts: pd.DataFrame, jumps: list[tuple[str, float]]) -> list[str]:
    """A line for each period whose sales, profit or shares were told with another value later.

    Share counts are compared on today's split basis, so a split is no correction. Each side of a
    split gets a line of its own, so that the rounding at the split hides no correction after it.
    """
    found = []
    table = facts[facts["name"].isin(list(WORDS))].sort_values(["filed", "form"])
    for (name, start, end), told in table.groupby(["name", "start", "end"], sort=False):
        of_shares = jumps if name == "shares" else []
        by_tag: dict[int, float] = {}
        by_day: dict[str, float] = {}
        for fact in told.itertuples():
            by_tag[fact.order] = fact.value * basis(of_shares, fact.filed)
            by_day[fact.filed] = by_tag[min(by_tag)]  # the tag `history` reads
        for (first_day, first), (last_day, last) in _changed(by_day, of_shares):
            line = (
                f"{WORDS[name]}, {start} to {end}: {short(first)} ({first_day}), then "
                f"{short(last)} ({last_day})"
            )
            if basis(of_shares, first_day) != 1:
                line += ", counted as after every later split"
            found.append((last_day, line))
    return [line for _, line in sorted(found, reverse=True)]


def _changed(by_day: dict[str, float], jumps: list[tuple[str, float]]) -> list[tuple[_Told, _Told]]:
    """The first and the last value of each run of values that differ by more than rounding.

    A split that is told again within `NEAR` begins a new run: from there on, counts are on one
    basis again and compare to `ROUNDING`.
    """
    runs: list[list[_Told]] = []
    for day, value in by_day.items():
        if not runs:
            runs.append([(day, value)])
            continue
        before_day, before = runs[-1][-1]
        apart = abs(value - before)
        if basis(jumps, before_day, day) != 1 and apart <= NEAR * abs(before):
            runs.append([(day, value)])
        elif apart > ROUNDING * abs(before):
            runs[-1].append((day, value))
    ends = [(run[0], run[-1]) for run in runs]
    return [(a, b) for a, b in ends if abs(b[1] - a[1]) > ROUNDING * abs(a[1])]
