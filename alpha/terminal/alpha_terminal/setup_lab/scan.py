"""Which markets of the library's newest list show a setup now, each beside its own past.

It reads the stored bars and never the terminal, so a scan of the whole list takes seconds. The
past is worked out by the functions of `study.py`, and only for the markets the text can show. A
market that cannot be read is counted and never stops the others. The whole call is one ledger row
that counts each market as one try.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.errors import DataError, IndexingError, InvalidIndexError, SpecificationError

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.research.bars_store import BarsStoreError, listed, stored_bars
from alpha_terminal.setup_lab.controls import separate_matches
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.report import MAX_MARKETS, render_scan
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    answers,
    forward_returns,
    horizon_figures,
    record,
)

HORIZON = 5
SEED = 7  # the default of `setup_lab`, so both draw the same random dates
VOLUME_BARS = 20
ERROR_CHARS = 200
EMPTY = "The bars library is empty: run alpha-terminal scan to fill it, then ask again."
# What a rule written by hand can raise. An interrupt or an exit is not in it and stops the scan.
# The last four are pandas' own: they derive from Exception alone, so no built-in kind covers them.
RULE_ERRORS = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    ImportError,
    LookupError,
    NameError,
    RuntimeError,
    TypeError,
    ValueError,
    DataError,
    IndexingError,
    InvalidIndexError,
    SpecificationError,
)


def _error_words(symbol: str, error: Exception) -> str:
    said = " ".join(str(error).split())[:ERROR_CHARS].rstrip(".")
    kind = "" if isinstance(error, SetupLabError) else f" ({type(error).__name__})"
    return f"{symbol}: {said}{kind}."


def _match(symbol: str, df: pd.DataFrame, mask: np.ndarray, warmup: int, within: int) -> list:
    """The latest match when it is recent enough, as a list of one or none."""
    true_bars = [int(p) for p in np.flatnonzero(mask) if p >= warmup]
    if not true_bars or len(df) - 1 - true_bars[-1] > within:
        return []
    latest = true_bars[-1]
    traded = (df["close"] * df["volume"]).tail(VOLUME_BARS).mean()
    return [
        {
            "symbol": symbol,
            "ts": int(df["ts"].iloc[latest]),
            "close": float(df["close"].iloc[latest]),
            "bars_since": len(df) - 1 - latest,
            "dollar_volume": 0.0 if pd.isna(traded) else float(traded),
            # The last separate match is the present one, however long it has been true.
            "earlier": separate_matches(true_bars)[:-1],
        }
    ]


def _past(match: dict, warmup: int) -> dict | str:
    """The figures after the earlier matches, or the sentence that says why there are none."""
    df = stored_bars(match["symbol"])
    try:
        eligible = forward_returns(df, warmup, HORIZON, DEFAULT_COMMISSION_PCT)
    except SetupLabError as error:
        return str(error)
    ts = df["ts"].to_numpy(dtype=np.int64)
    seed_text = f"{match['symbol']}|{HORIZON}|{SEED}"
    return horizon_figures(ts, match["earlier"], eligible, HORIZON, seed_text)


def _read_library(held: list[dict], rule: Rule, warmup: int, within: int) -> dict:
    """Run the rule on every market; count what was read, what was skipped and why."""
    found: dict = {"markets": 0, "short": 0, "rule_errors": 0, "unreadable": 0, "bar_count": 0}
    found |= {"first_error": "", "bars_from": None, "bars_to": None, "matches": []}
    for symbol in (row["symbol"] for row in held):
        try:
            df = stored_bars(symbol)
        except BarsStoreError:
            found["unreadable"] += 1
            continue
        if len(df) <= warmup:
            found["short"] += 1
            continue
        try:
            mask = answers(df, rule)
        except RULE_ERRORS as error:
            found["rule_errors"] += 1
            found["first_error"] = found["first_error"] or _error_words(symbol, error)
            continue
        first, last = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1])
        found["markets"] += 1
        found["bar_count"] += len(df)
        found["bars_from"] = min(first, found["bars_from"] or first)
        found["bars_to"] = max(last, found["bars_to"] or last)
        found["matches"] += _match(symbol, df, mask, warmup, within)
    return found


def scan_setup(
    rule: Rule, *, warmup: int = 0, within: int = 0, name: str = "setup"
) -> SetupLabResult:
    """The markets where `rule` is True on the newest completed bar, or up to `within` bars before.

    `rule(df)` and `warmup` are those of `setup_lab`; the bars are those the nightly scan stored.
    """
    if warmup < 0 or within < 0:
        raise SetupLabError("warmup and within must be 0 or more.")
    # A market that left the list may have ended, and then it has no today.
    held = listed()
    if not held:
        return SetupLabResult(text=EMPTY, data={"markets": 0, "matches": []})
    data = _read_library(held, rule, warmup, within)
    data |= {
        "symbol": "library",
        "name": name,
        "warmup": warmup,
        "within": within,
        "horizon": HORIZON,
        "seed": SEED,
        "commission_pct": DEFAULT_COMMISSION_PCT,
        "commission_from": "default",
        "last_day": max(row["last"] for row in held),
        "notes": [],
    }
    data["matches"].sort(key=lambda m: (-m["ts"], -m["dollar_volume"], m["symbol"]))
    for match in data["matches"][:MAX_MARKETS]:
        match["past"] = _past(match, warmup)
    options = {"name": name, "within": within, "horizons": [HORIZON]}
    record("setup_scan", data, data["markets"], options, None)
    return SetupLabResult(text=render_scan(data), data=data)
