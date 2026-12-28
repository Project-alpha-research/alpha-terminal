"""Which outside data the code of a record reads, and the sentences that say how far it reaches.

Why it is built this way: a file of outside data ends some day, and on later bars a rule that reads
it answers False, which looks the same as "no signal". So the result names each series with its
first and last day. A script does this itself (`context.in_script.known`), but a Setup Lab rule has
no place for notes. The names are read from the code as text, because that costs no second run. The
run is on record by then, so a series that cannot be read again is a sentence and hides no figure.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from alpha_terminal.context import known_on
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research.bars_store import BarsStoreError

_CALLS = ("known", "known_on")
# `known_on` says the bars and their two days first, and how old the numbers are after them.
_AFTER_THE_DAYS = re.compile(r"(?<= to \d{4}-\d\d-\d\d\.) ")

Asked = tuple[str, str | None]  # a series, and the coin or stock it is read for


def _text(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def series_in(code: str) -> list[Asked]:
    """What the code asks `known` or `known_on` for, each once, in the code's order."""
    found: list[Asked] = []
    for node in ast.walk(ast.parse(code)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id not in _CALLS:
            continue
        given = dict(zip(("df", "names", "symbol"), node.args, strict=False))
        given |= {part.arg: part.value for part in node.keywords if part.arg}
        names, symbol = given.get("names"), _text(given.get("symbol"))
        if isinstance(names, ast.List | ast.Tuple):
            found += [(name, symbol) for part in names.elts if (name := _text(part))]
    return list(dict.fromkeys(found))


def _said(df: pd.DataFrame, series: Asked) -> str:
    name, symbol = series
    try:
        return known_on(df, [name], symbol).attrs["known"][0]
    except LocalDataError as error:
        return f"{name}: how far it reaches is not known. {error}"


def sentences(code: str, looks: Sequence[tuple[pd.DataFrame, Mapping]]) -> list[str]:
    """For each series the code reads: its words, on how many bars, from which day to which.

    `looks` holds the bars and the data of `setup_lab` for each run. With more than one market each
    has a line with its own bars and days. How old the numbers are is mostly the same for all, so
    it stands once for the markets that share it, or a full table would be too long to quote.
    """
    asked = series_in(code)
    if not asked:
        return []
    bars = {data["symbol"]: df for df, data in looks}  # several versions read the same bars
    if len(bars) == 1:
        return [_said(df, series) for df in bars.values() for series in asked]
    reach: list[str] = []
    ages: dict[str, list[str]] = {}  # what is said of the age, and the markets it is true for
    for market, df in bars.items():
        for series in asked:
            days, *age = _AFTER_THE_DAYS.split(_said(df, series), maxsplit=1)
            reach.append(f"{market}: {days}")
            if age:
                ages.setdefault(f"{series[0]}: {age[0]}", []).append(market)
    return reach + [
        f"{'Each market' if len(named) == len(bars) else ', '.join(named)}: {age}"
        for age, named in ages.items()
    ]


def in_group(code: str, data: Mapping, load: Callable[[str], pd.DataFrame]) -> list[str]:
    """The sentences for a run on many markets, read on the one whose bars span the most days.

    A sentence for each of hundreds of markets would hide the result, and a file ends on the same
    day for all of them. `data` is that of `setup_many`; `load` gives the bars of one market.
    """
    if not series_in(code):
        return []
    longest = max(data["per_market"], key=lambda row: row["bars_to"] - row["bars_from"])["symbol"]
    try:
        bars = load(longest)
    except (BarsStoreError, LocalDataError) as error:
        return [f"How far the outside data reaches is not known. {error}"]
    said = sentences(code, [(bars, {"symbol": longest})])
    return [f"{longest}, the market with the longest bars: {line}" for line in said]
