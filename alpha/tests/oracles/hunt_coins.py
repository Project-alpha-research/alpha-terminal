"""Made-up files of coins and of numbers from outside the price, for the tests of the edge hunt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from alpha_terminal.context.sources import COT
from hunt_world import moves, slow

COIN_DAYS, COINS, COIN_START = 2200, 120, "2019-04-29"
PRICES = ("open", "high", "low", "close")
TRADES = ("quote_volume", "trade_count", "taker_buy_quote_volume")


def coin_table(close: np.ndarray, start: str = COIN_START, **more: object) -> pd.DataFrame:
    """The raw bars of one coin, a coin a day: each day opens at the close before it."""
    days = pd.date_range(start, periods=len(close), freq="D", tz="UTC")
    open_ = np.concatenate([close[:1], close[:-1]])
    table = pd.DataFrame({"open_time": days, "open": open_, "close": close})
    table["high"], table["low"] = np.maximum(open_, close), np.minimum(open_, close)
    given = {"base_volume": 1e6, "quote_volume": 100.0, "trade_count": 10}
    return table.assign(**given | {"taker_buy_quote_volume": 50.0} | more)


def store_coins(data: Path, coins: dict[str, pd.DataFrame], links: dict | None = None) -> None:
    root = data / "crypto-wide"
    (root / "crypto" / "manifests").mkdir(parents=True)
    (root / "bulk").mkdir()
    given = {"added": [], "already_in_store_as_successor": links or {}}
    (root / "UNIVERSE-ADDITIONS-2026-11-17.json").write_text(json.dumps(given))
    for pair, table in coins.items():
        table.to_parquet(root / "bulk" / f"{pair}.parquet", index=False)
        told = {"artifact_kind": "normalized", "artifact_key": f"{pair}.parquet"}
        told["dataset"] = {"instrument": pair}
        (root / "crypto" / "manifests" / f"{pair}.json").write_text(json.dumps(told))


def many_coins(seed: int = 0, gain: float = 0.0, leave: int = 40) -> dict[str, pd.DataFrame]:
    """Coins that nobody can tell apart, or with `gain` a day after days of impatient buying.

    `leave` of them end on a day of their own, any day, with a fall of 30% to 90%.
    """
    rng = np.random.default_rng(seed)
    haste = slow(rng, COIN_DAYS, COINS, keeps=0.95)
    made = moves(rng, COIN_DAYS, COINS) * 1.5
    made[1:] += gain * haste[:-1]
    ends = np.full(COINS, COIN_DAYS)
    ends[rng.permutation(COINS)[:leave]] = rng.integers(400, COIN_DAYS - 20, leave)
    close = 10 * np.exp(np.cumsum(np.clip(made, -0.5, 0.5), 0))
    money = np.exp(rng.normal(15, 1, COINS) + rng.normal(0, 0.3, made.shape))
    count = np.exp(rng.normal(8, 0.5, COINS) + rng.normal(0, 0.3, made.shape)).round()
    share = 0.5 + 0.05 * haste + rng.normal(0, 0.02, made.shape)
    found = {}
    for coin, end in enumerate(ends):
        path = close[:end, coin].copy()
        if end < COIN_DAYS:
            path[-1] *= rng.uniform(0.1, 0.7)
        found[f"C{coin:03d}USDT"] = coin_table(
            path,
            base_volume=money[:end, coin] / path,
            quote_volume=money[:end, coin],
            trade_count=count[:end, coin].astype(int),
            taker_buy_quote_volume=(money * share)[:end, coin],
        )
    return found


# --- numbers from outside the price ----------------------------------------------------------


def _store(data: Path, name: str, table: pd.DataFrame) -> None:
    path = data / "main" / "context" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))


def store_fred(data: Path, series: str, values: pd.Series, known: object = None) -> None:
    """Each value is first usable at the close of its day, or of the day given in `known`."""
    days = values.index if known is None else pd.DatetimeIndex(known)
    table = pd.DataFrame(
        {
            "obs_date": (values.index - pd.Timedelta(days=1)).date,
            "value": values.to_numpy(),
            "known_from": days.date,
            "series_id": series,
            "known_until": None,
        }
    )
    _store(data, f"fred/{series}", table)


def store_crowd(data: Path, market: str, weeks: int = 600, start: str = "2015-01-06") -> None:
    """Weekly reports; the share of the speculators goes up and down."""
    days = pd.date_range(start, periods=weeks, freq="7D")
    long = 100 + 50 * np.sin(np.arange(weeks) / 9)
    facts = {"noncomm_long": long, "noncomm_short": 100.0, "open_interest": 1000.0}
    known = (days + pd.Timedelta(days=3, hours=20)).tz_localize("UTC")
    table = pd.DataFrame({"report_date": days.date, **facts, "known_from": known})
    _store(data, f"cftc/cot/{COT[market]}", table.assign(known_basis="stamp"))


def store_funding(data: Path, exchange: str, rate: float, first: str, last: str) -> None:
    """Three settlements a day, each of them `rate`."""
    folder = {"binance": "binance/um/funding", "bybit": "bybit/linear/funding"}[exchange]
    known = pd.date_range(first, last, freq="8h", tz="UTC")
    wave = rate * (1 + 0.1 * np.sin(np.arange(len(known)) / 50))
    table = pd.DataFrame({"known_from": known, "funding_rate": wave, "interval_hours": 8})
    _store(data, f"{folder}/BTCUSDT", table)
