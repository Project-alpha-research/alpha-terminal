"""The bars library: the cleaned daily bars of many markets, on disk under our state folder.

Why it is built this way: research tools read many markets at once, and the terminal call is the
slow part, so it is made once a day and the answer is kept. Three rules hold:

1. Bars are cleaned once, by the Home cleaner (`home.bars.clean_daily_bars`).
2. A market with no bar on a day keeps NaN; nothing is forward-filled.
3. Every file is written atomically, so a reader never sees half a file.
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from alpha_terminal.engine.datastore import _write_atomically, frame_bytes
from alpha_terminal.home.bars import CleanBars, Pacer, clean_daily_bars, fetch_daily_bars
from alpha_terminal.home.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "bars"
INDEX_NAME = "index.json"
MIN_DAYS = 250
NOTE_LIMIT = 10
_FIELDS = ("open", "high", "low", "close", "volume")


class BarsStoreError(RuntimeError):
    """The library cannot be read."""


@dataclass(frozen=True)
class RefreshSummary:
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: Mapping[str, str]

    def notes(self) -> list[str]:
        lines = [
            f"Bars library: wrote {len(self.written)} markets, "
            f"{len(self.skipped)} already current, {len(self.failed)} failed."
        ]
        named = list(self.failed.items())[:NOTE_LIMIT]
        lines += [f"{symbol}: not stored ({reason})." for symbol, reason in named]
        if len(self.failed) > NOTE_LIMIT:
            lines.append(f"{len(self.failed) - NOTE_LIMIT} more markets failed.")
        return lines


@dataclass(frozen=True)
class ResearchPanel:
    """Wide frames on the union of the markets' days, one column per market."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    markets: tuple[Market, ...]
    missing: tuple[str, ...]
    short: tuple[str, ...]


def index() -> list[dict]:
    """One row per market held, sorted by symbol."""
    path = state_dir() / FOLDER / INDEX_NAME
    if not path.exists():
        return []
    damaged = BarsStoreError(
        f"The bars library index cannot be read: {path}. Run alpha-terminal scan to write it again."
    )
    try:
        document = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise damaged from error
    rows = document.get("markets") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise damaged
    return sorted(rows, key=lambda row: row["symbol"])


def refresh(
    api: TerminalApi,
    markets: Sequence[Market],
    pacer: Pacer,
    *,
    today: date,
    known: Mapping[Market, CleanBars] | None = None,
) -> RefreshSummary:
    """Store each market's bars up to the day before `today`; `known` saves a second call."""
    rows = {row["symbol"]: row for row in index()}
    # Midnight, so the answer does not depend on the hour the job runs.
    now = datetime.combine(today, time(0), UTC)
    written: list[str] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}
    try:
        for market in markets:
            symbol = market.symbol
            old = rows.get(symbol)
            if old and old["refreshed_at"] == today.isoformat() and _file(symbol).exists():
                skipped.append(symbol)
                continue
            cleaned = (known or {}).get(market)
            if cleaned is None:
                try:
                    raw = fetch_daily_bars(api, symbol, pacer)
                except TerminalApiError as error:
                    if error.status is None:
                        raise  # the terminal is gone; the next market would fail the same way
                    failed[symbol] = str(error)
                    continue
                cleaned = clean_daily_bars(raw, market.asset_class, now)
            if cleaned.frame.empty:
                failed[symbol] = "LSE sent no daily bars"
                continue
            _write_bars(symbol, cleaned.frame)
            rows[symbol] = _index_row(market, cleaned, today)
            written.append(symbol)
    finally:
        _write_index(rows)
    return RefreshSummary(tuple(written), tuple(skipped), failed)


def _file(symbol: str) -> Path:
    return state_dir() / FOLDER / f"{quote(symbol, safe='')}.csv.gz"


def _write_bars(symbol: str, frame: pd.DataFrame) -> None:
    table = frame[list(_FIELDS)].reset_index(drop=True)
    table.insert(0, "ts", (frame.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1))
    target = _file(symbol)
    _write_atomically(target.parent, target, gzip.compress(frame_bytes(table), mtime=0))


def _index_row(market: Market, cleaned: CleanBars, today: date) -> dict:
    days = cleaned.frame.index
    return {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "rows": len(days),
        "first": f"{days[0]:%Y-%m-%d}",
        "last": f"{days[-1]:%Y-%m-%d}",
        "refreshed_at": today.isoformat(),
        "findings": cleaned.findings,
    }


def _write_index(rows: Mapping[str, dict]) -> None:
    folder = state_dir() / FOLDER
    ordered = [rows[symbol] for symbol in sorted(rows)]
    payload = json.dumps({"markets": ordered}, indent=1).encode()
    _write_atomically(folder, folder / INDEX_NAME, payload)


def load_panel(
    asset_class: str | None = None,
    symbols: Sequence[str] | None = None,
    *,
    min_days: int = MIN_DAYS,
) -> ResearchPanel:
    held = {row["symbol"]: row for row in index()}
    asked = list(held) if symbols is None else list(dict.fromkeys(symbols))
    bars: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    short: list[str] = []
    for symbol in asked:
        row = held.get(symbol)
        if row is None:
            missing.append(symbol)
        elif asset_class is not None and row["asset_class"] != asset_class:
            continue
        elif row["rows"] < min_days:
            short.append(symbol)
        elif not _file(symbol).exists():
            missing.append(symbol)
        else:
            bars[symbol] = _read_bars(symbol)
    return ResearchPanel(
        **{name: _wide(bars, name) for name in _FIELDS},
        markets=tuple(Market(s, held[s]["asset_class"]) for s in bars),
        missing=tuple(missing),
        short=tuple(short),
    )


def stored_bars(symbol: str) -> pd.DataFrame:
    """One market's bars in the shape of `setup_lab.load_bars`: `ts` in seconds, a RangeIndex."""
    try:
        return pd.read_csv(_file(symbol))
    except (
        FileNotFoundError,
        gzip.BadGzipFile,
        zlib.error,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        EOFError,
    ) as error:
        raise BarsStoreError(
            f"The bars file for {symbol} cannot be read. Run alpha-terminal scan to write it again."
        ) from error


def _read_bars(symbol: str) -> pd.DataFrame:
    table = stored_bars(symbol)
    table.index = pd.to_datetime(table.pop("ts"), unit="s").rename(None)
    return table


def _wide(bars: Mapping[str, pd.DataFrame], name: str) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(index=pd.DatetimeIndex([]))
    columns = {symbol: frame[name] for symbol, frame in bars.items()}
    return pd.concat(columns, axis=1, sort=True)


def library_frame() -> pd.DataFrame | None:
    """One row for the Home status line: how many markets, at the last day held."""
    rows = index()
    if not rows:
        return None
    last = pd.Timestamp(max(row["last"] for row in rows))
    return pd.DataFrame({"markets": [float(len(rows))]}, index=pd.DatetimeIndex([last]))
