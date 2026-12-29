"""The markets Home reads: the owner's LSE watchlist first, then a list we ship.

Why it is built this way: the watchlist lives in the page's `shell` workspace section (their page
keeps starred instruments there, by source), so we read that and no other. The class of each
watchlist symbol comes from their catalogue, which the terminal caches; the shipped list carries
its classes in the file, so it costs no call. The list is cut at a size one scan can read.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from alpha_terminal.terminal_api import TerminalApi

# Their catalogue category, lower-cased, to the screener's `asset_class` value.
ASSET_CLASSES = {
    "stocks": "stock",
    "etfs": "etf",
    "crypto": "crypto",
    "forex": "forex",
    "indices": "index",
    "futures": "futures",
    "commodities": "commodity",
    "volatility": "volatility",
}
CLASS_CODES = {
    "stock": 1,
    "etf": 2,
    "crypto": 3,
    "forex": 4,
    "index": 5,
    "futures": 6,
    "commodity": 7,
    "volatility": 8,
}
CLASS_WORDS = {
    1: "Stock",
    2: "ETF",
    3: "Crypto",
    4: "Forex",
    5: "Index",
    6: "Futures",
    7: "Commodity",
    8: "Volatility",
}
# One market of a class, inside a sentence.
KINDS = {
    "stock": "a stock",
    "etf": "an ETF",
    "crypto": "a crypto market",
    "forex": "a currency pair",
    "index": "an index",
    "futures": "a future",
    "commodity": "a commodity",
    "volatility": "a volatility index",
}
# The one rule for bars on a weekend or on a day the US exchanges were closed, and the owner's: only
# these two classes lose them. Theirs are stub bars; a Sunday bar of a currency, a future or a
# commodity is real trading.
WEEKEND_DROPPED = frozenset({"stock", "etf"})
# Classes that rest at the weekend, so their open can gap. It does not say which bars are dropped.
WEEKDAY_CLASSES = frozenset(CLASS_CODES) - {"crypto"}
# The two groups of the bars library: the small stocks, and all other markets (`research.universe`).
DAILY, SMALL = "daily", "small"
# At 40 bar calls a minute, a full scan of this many markets takes about 3 minutes.
MAX_MARKETS = 120
_LISTED = 10
# Their search fills the limit with prefix matches first, so a short symbol such as `V` can have
# hundreds of them before its own row. This is the most the route gives.
_SEARCH_LIMIT = 5000


@dataclass(frozen=True)
class Market:
    symbol: str
    asset_class: str
    group: str = DAILY


@dataclass(frozen=True)
class Universe:
    markets: tuple[Market, ...]
    skipped: tuple[str, ...]


def shipped_markets(path: Path) -> list[Market]:
    """The markets of a list file we ship (columns `symbol,asset_class`)."""
    with path.open(encoding="utf-8", newline="") as fh:
        return [Market(row["symbol"], row["asset_class"]) for row in csv.DictReader(fh)]


def default_markets() -> list[Market]:
    return shipped_markets(Path(__file__).with_name("default_universe.csv"))


def watchlist_symbols(api: TerminalApi) -> list[str]:
    value = api.get("/api/workspace/shell").get("value")
    lists = value.get("watchlists") if isinstance(value, dict) else None
    symbols = lists.get("lse") if isinstance(lists, dict) else None
    if not isinstance(symbols, list):
        return []
    return list(dict.fromkeys(s for s in symbols if isinstance(s, str)))


def _catalogue_row(api: TerminalApi, symbol: str) -> dict | None:
    rows = api.get("/api/instruments", {"provider": "lse", "query": symbol, "limit": _SEARCH_LIMIT})
    return next((row for row in rows if row.get("symbol") == symbol), None)


def classify(api: TerminalApi, symbol: str) -> str | None:
    row = _catalogue_row(api, symbol)
    if row is None:
        return None
    return ASSET_CLASSES.get(str(row.get("category", "")).lower())


def build_universe(api: TerminalApi) -> Universe:
    markets: dict[str, Market] = {}
    skipped: list[str] = []
    for symbol in watchlist_symbols(api):
        asset_class = classify(api, symbol)
        if asset_class is not None:
            markets.setdefault(symbol, Market(symbol, asset_class))
        # classify says None for both; the second call (cached by the terminal) tells them apart.
        elif _catalogue_row(api, symbol) is not None:
            skipped.append(f"{symbol}: its class is not read on Home; left out.")
        else:
            skipped.append(f"{symbol}: not found in LSE's catalogue; left out.")
    for market in default_markets():
        markets.setdefault(market.symbol, market)
    kept = tuple(markets.values())[:MAX_MARKETS]
    cut = tuple(markets)[MAX_MARKETS:]
    if cut:
        skipped.append(
            f"Your list has more than {MAX_MARKETS} markets; {len(cut)} were left out: "
            f"{', '.join(cut[:_LISTED])}."
        )
    return Universe(kept, tuple(skipped))


def universe_table(markets: Sequence[Market], day: pd.Timestamp) -> pd.DataFrame:
    """One row at `day`: each market's class code, under the raw symbol."""
    codes = {m.symbol: float(CLASS_CODES[m.asset_class]) for m in markets}
    return pd.DataFrame([codes], index=pd.DatetimeIndex([day]))
