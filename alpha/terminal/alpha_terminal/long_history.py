"""Daily bars that go back further than LSE's 10 years, from files on this computer.

Why it is built this way: the files hold prices as they were traded that day, and a list of splits
and dividends as they were paid. A test needs one price level, so each bar before a split is divided
by the split's ratio, and so is each dividend that was paid before it. Dividends stay in their own
column: the prices leave them out, as LSE's prices do.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alpha_terminal.local_data import LocalDataError, data_dir, read_table

FOLDER = "main/store"
PRICES = ("open", "high", "low", "close")
NOTE = (
    "Data: {symbol}, {rows} daily bars from {first} to {last}, from files on this computer (Yahoo "
    "Finance, regular trading hours). LSE's bars also hold the hours before and after. Prices are "
    "adjusted for splits and leave dividends out."
)


def long_names() -> list[str]:
    """The names that have a long history here."""
    return sorted(path.stem for path in (data_dir() / FOLDER / "bars").glob("*.parquet"))


def _actions(symbol: str) -> tuple[pd.Series, pd.Series]:
    """Split ratios and dividends in dollars a share, each by its ex-date."""
    path = data_dir() / FOLDER / "actions" / f"{symbol}.json"
    try:
        rows = json.loads(path.read_bytes())
        found = {
            kind: pd.Series(
                {
                    pd.Timestamp(row["ex_date"]): float(row[field])
                    for row in rows
                    if row["action_type"] == kind
                },
                dtype=float,
            )
            for kind, field in (("split", "ratio"), ("dividend", "amount"))
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LocalDataError(
            f"The splits and dividends of {symbol} cannot be read ({error}), "
            "so its long history is not used."
        ) from None
    return found["split"], found["dividend"]


def _later_splits(days: pd.DatetimeIndex, splits: pd.Series) -> np.ndarray:
    """For each day, the product of the ratios of all splits after that day."""
    factor = np.ones(len(days))
    for ex_date, ratio in splits.items():
        factor[days < ex_date] *= ratio
    return factor


def load_long(symbol: str) -> pd.DataFrame:
    """Columns ts (seconds, 00:00 UTC), open, high, low, close, volume and `dividend`.

    `dividend` is the cash a share on its ex-date in today's shares, else 0. `attrs["note"]` says
    what the bars are.
    """
    symbol = symbol.upper().removesuffix("_LONG")
    names = long_names()
    if symbol not in names:
        have = ", ".join(names) or "none"
        raise LocalDataError(f"No long history of {symbol} on this computer. Names here: {have}.")
    raw = read_table(f"{FOLDER}/bars/{symbol}.parquet")
    days = pd.DatetimeIndex(raw["ts"]).tz_localize(None)
    splits, dividends = _actions(symbol)
    factor = _later_splits(days, splits)
    bars = pd.DataFrame({"ts": days.as_unit("s").asi8})
    for name in PRICES:
        bars[name] = raw[name].to_numpy() / factor
    bars["volume"] = raw["volume"].to_numpy() * factor
    paid = (dividends / _later_splits(pd.DatetimeIndex(dividends.index), splits)).sort_index()
    # The first bar on or after the ex-date: a file without a bar that day loses no dividend.
    at = days.searchsorted(pd.DatetimeIndex(paid.index))
    cash = np.zeros(len(bars))
    held = at < len(bars)
    np.add.at(cash, at[held], paid.to_numpy()[held])
    bars["dividend"] = cash
    bars.attrs["note"] = NOTE.format(
        symbol=symbol, rows=len(bars), first=f"{days[0]:%Y-%m-%d}", last=f"{days[-1]:%Y-%m-%d}"
    )
    return bars
