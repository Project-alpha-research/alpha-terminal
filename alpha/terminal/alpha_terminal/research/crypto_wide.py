"""Daily bars of 140 coins against USDT on Binance, 2017 to October 2026, with those that left.

Why it is built this way: a list of today's coins holds only survivors. These files hold every pair
that began by August 2020, also the pairs that Binance took off later. Three faults of the raw files
would each look like a profit or a loss, so they are put right here, once:

1. A coin that got a new name goes on in one column, with its older prices in the new unit.
2. A coin that changed its unit under one name has its older prices in the new unit.
3. LUNA after May 2022 is another coin than LUNA before it, so it has a column of its own.

A pair that left Binance is not always worthless: Monero left and still trades elsewhere. So a coin
is marked `left`, never `dead`. Three more columns say who traded: `TRADES`. The 10,653 monthly
files are joined once into one file in the bars folder, which the daily backup leaves out because it
can be made again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.local_data import LocalDataError, data_dir
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import ResearchPanel

FOLDER = "crypto-wide"
ADDITIONS = "UNIVERSE-ADDITIONS-2026-11-17.json"
JOINED = "crypto-wide-trades.parquet"
FIELDS = ("open", "high", "low", "close", "volume")
# Who traded: dollars, a plain count and dollars, so a new name or unit of a coin changes none.
TRADES = ("quote_volume", "trade_count", "taker_buy_quote_volume")
# An old price times this is the price in the new coin's unit (1 when it is not here). Checked
# against the last old close and the first new open of each pair.
NEW_UNIT = {
    "LENDUSDT": 100.0,
    "ERDUSDT": 1000.0,
    "MFTUSDT": 100.0,
    "NPXSUSDT": 1000.0,
    "BTTUSDT": 0.001,
    "BZRXUSDT": 0.1,
    "GXSUSDT": 0.1,
    "MKRUSDT": 1 / 24000,
    "VENUSDT": 0.01,
    "STRATUSDT": 0.1,  # one for one into STRAX, whose own unit changed in 2024 (below)
}
# The same, for a change of unit under one name: every bar before the day.
UNIT_CHANGES = {
    "COCOSUSDT": ("2021-01-23", 1000.0),
    "DREPUSDT": ("2021-04-02", 100.0),
    "STRAXUSDT": ("2024-03-28", 0.1),
}
# OCEAN went into FET, which already traded, so the two cannot be one column.
MERGED = {"OCEANUSDT": "FETUSDT"}
LUNA, OLD_LUNA, NEW_LUNA_DAY = "LUNAUSDT", "LUNA-OLD", "2022-05-31"
TRADING, LEFT, MERGED_WORD = "trading", "left", "merged"


@dataclass(frozen=True)
class Coin:
    first: pd.Timestamp
    last: pd.Timestamp
    state: str  # trading, left or merged
    earlier_names: tuple[str, ...]


@dataclass(frozen=True)
class WidePanel(ResearchPanel):
    coins: Mapping[str, Coin]
    # In dollars, as a count, and what impatient buyers paid; None when the files do not have it.
    quote_volume: pd.DataFrame | None = None
    trade_count: pd.DataFrame | None = None
    taker_buy_quote_volume: pd.DataFrame | None = None


@dataclass(frozen=True)
class WideFacts:
    """What the files hold, without the prices."""

    names: tuple[str, ...]
    days: pd.DatetimeIndex
    left: int
    trades: tuple[str, ...]  # which of `TRADES` they have


def _links() -> dict[str, str]:
    """Old pair to new pair, from the list that came with the files."""
    path = data_dir() / FOLDER / ADDITIONS
    try:
        found = json.loads(path.read_bytes())
        links = {row["for_old_pair"]: row["instrument"] for row in found["added"]}
        for new, old in found["already_in_store_as_successor"].items():
            links[f"{old}USDT"] = new
    except FileNotFoundError:
        raise LocalDataError(f"This computer has no file {path}.") from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LocalDataError(f"The data file {path} cannot be read: {error}.") from None
    return links


def _monthly_files() -> pd.DataFrame:
    """Every daily bar as stored: pair, day, prices and volume."""
    root = data_dir() / FOLDER
    frames = []
    try:
        pairs: dict[str, str] = {}  # some files have two manifests; each file is read once
        for path in sorted((root / "crypto" / "manifests").glob("*.json")):
            told = json.loads(path.read_bytes())
            if told["artifact_kind"] == "normalized":
                pairs[told["artifact_key"]] = told["dataset"]["instrument"]
        for key, pair in pairs.items():
            table = pd.read_parquet(root / "bulk" / key)
            wanted = ["open_time", "open", "high", "low", "close", "base_volume"]
            trades = [name for name in TRADES if name in table.columns]
            frames.append(table[[*wanted, *trades]].assign(pair=pair))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LocalDataError(f"The crypto files in {root} cannot be read: {error}.") from None
    if not frames:
        raise LocalDataError(f"This computer has no crypto files in {root}.")
    bars = pd.concat(frames, ignore_index=True)
    bars["day"] = bars.pop("open_time").dt.tz_localize(None).dt.as_unit("us")
    return bars.rename(columns={"base_volume": "volume"})


def join_names(bars: pd.DataFrame, links: Mapping[str, str]) -> pd.DataFrame:
    """One name for each coin, in one unit: columns coin, pair, day, prices, volume."""
    bars = bars.copy()
    factor = pd.Series(1.0, index=bars.index)
    for pair, (day, unit) in UNIT_CHANGES.items():
        factor[(bars["pair"] == pair) & (bars["day"] < day)] *= unit
    for pair, unit in NEW_UNIT.items():
        factor[bars["pair"] == pair] *= unit
    for name in ("open", "high", "low", "close"):
        bars[name] = bars[name] * factor
    bars["volume"] = bars["volume"] / factor
    joined = {old: new for old, new in links.items() if old not in MERGED}
    bars["coin"] = bars["pair"].replace(joined)
    old_luna = (bars["pair"] == LUNA) & (bars["day"] < NEW_LUNA_DAY)
    bars.loc[old_luna, "coin"] = OLD_LUNA
    # From its first day on the new pair's bars win; a stray later bar of the old one is dropped.
    is_old = bars["pair"].isin(joined)
    starts = bars[~is_old].groupby("coin")["day"].min()
    late = is_old & (bars["day"] >= bars["coin"].map(starts))
    kept = bars[~late].sort_values(["coin", "day"], kind="stable")
    trades = [name for name in TRADES if name in kept.columns]
    kept = kept.astype(dict.fromkeys(trades, float))
    return kept[["coin", "pair", "day", *FIELDS, *trades]].reset_index(drop=True)


def _joined() -> pd.DataFrame:
    path = state_dir() / "bars" / JOINED
    if not path.exists():
        write_whole(path, join_names(_monthly_files(), _links()).to_parquet(index=False))
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError):
        raise LocalDataError(
            f"The joined crypto file {path} cannot be read. Delete it; the next call makes it."
        ) from None


def _coins(bars: pd.DataFrame) -> dict[str, Coin]:
    end = bars["day"].max()
    coins = {}
    for name, group in bars.groupby("coin"):
        first, last = group["day"].iloc[0], group["day"].iloc[-1]
        state = TRADING if last == end else MERGED_WORD if name in MERGED else LEFT
        pairs = tuple(p for p in dict.fromkeys(group["pair"]) if p != name)
        coins[name] = Coin(first, last, state, pairs)
    return coins


def _trades(bars: pd.DataFrame) -> tuple[str, ...]:
    return tuple(name for name in TRADES if name in bars.columns and bars[name].notna().any())


def wide_facts() -> WideFacts:
    bars = _joined()
    left = sum(coin.state == LEFT for coin in _coins(bars).values())
    days = pd.DatetimeIndex(np.sort(bars["day"].unique()))
    return WideFacts(tuple(sorted(bars["coin"].unique())), days, left, _trades(bars))


def wide_panel() -> WidePanel:
    """The panel of `bars_store.load_panel`, one column for each coin; no bar on a day is NaN."""
    bars = _joined()
    coins = _coins(bars)
    wide = {
        name: bars.pivot(index="day", columns="coin", values=name)
        for name in (*FIELDS, *_trades(bars))
    }
    for frame in wide.values():
        frame.index.name = frame.columns.name = None
    return WidePanel(
        **wide,
        markets=tuple(Market(name, "crypto") for name in wide["close"].columns),
        missing=(),
        short=(),
        coins=coins,
    )
