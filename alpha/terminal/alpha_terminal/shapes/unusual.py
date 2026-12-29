"""`unusual_now()`: which Home markets move least like their own past, most unusual first.

Why it is built this way: the score is the distance from a market's last bars to the closest earlier
stretch of the same market. Its size means little alone, so it is read as a percentile of the scores
the market's own earlier days had. A later day has more past to resemble, so on random prices this
percentile averages 44 and not 50 (600 random walks of 2,500 bars); the text says so. It is a
reading of shape only: unusual is neither good nor bad, and it says nothing about what follows.

`unusual_tables` has the form of a Home reading (`daily_scan.READINGS`), so the daily scan can write
its tables. Each value sits on the market's own last bar and uses only bars up to it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from alpha_terminal.home.bars import Panel
from alpha_terminal.home.universe import build_universe, default_markets
from alpha_terminal.lab import run_lab
from alpha_terminal.research.bars_store import load_panel
from alpha_terminal.research.reading import ResearchError, look_key, record, whole
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

# The table names as the owner reads them in My Data.
TITLES = {
    "alpha_unusual_pct": "Home: unusual shapes, percentile",
    "alpha_unusual_like": "Home: unusual shapes, likeness",
}
WINDOW = 20
TIMEOUT = 300.0
SHOWN = 40


def unusual_now(window: int = WINDOW, *, symbols: Sequence[str] | None = None) -> Reading:
    """Every Home market in the bars library (or `symbols`), most unusual first."""
    window, note = whole(window, "window", 5), ""
    if symbols is None:
        symbols, note = _home_symbols()
    panel = load_panel(symbols=symbols, min_days=0)
    closes = {m.symbol: panel.close[m.symbol].dropna() for m in panel.markets}
    if not closes:
        raise ResearchError("The bars library holds none of them. Run alpha-terminal scan.")
    scores = _scores(closes, window)
    rows = [{"symbol": s, "last": _seconds(closes[s])[-1], **found} for s, found in scores.items()]
    known = [r for r in rows if r.get("percentile") is not None]
    known.sort(key=lambda r: (-r["percentile"], r["likeness"], r["symbol"]))
    left_out = {r["symbol"]: r.get("reason") or "no earlier scores" for r in rows if r not in known}
    left_out |= dict.fromkeys(panel.missing, "not in the bars library")
    data = {"window": window, "rows": known, "left_out": left_out, "note": note}
    data["recorded"] = _record(closes, window)
    return Reading(_render(data), data)


def unusual_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The percentile and the likeness of each market, on the day of its own last bar."""
    closes = {s: panel.series("close", s) for s in panel.close.columns}
    scores = _scores(closes, WINDOW) if closes else {}
    tables = {}
    for name, field in (("alpha_unusual_pct", "percentile"), ("alpha_unusual_like", "likeness")):
        cells = {
            s: pd.Series({closes[s].index[-1]: scores[s].get(field)}, dtype=float) for s in closes
        }
        days = sorted({c.index[-1] for c in closes.values()})
        tables[name] = pd.DataFrame(cells, index=pd.DatetimeIndex(days), columns=list(closes))
    return tables


def _home_symbols() -> tuple[list[str], str]:
    """The Home list; without a running terminal, the list we ship, and a sentence that says so."""
    try:
        return [m.symbol for m in build_universe(TerminalApi()).markets], ""
    except TerminalApiError:
        return [m.symbol for m in default_markets()], (
            "The terminal did not answer, so your own watchlist is not in this list."
        )


def _seconds(closes: pd.Series) -> list[int]:
    return pd.DatetimeIndex(closes.index).as_unit("s").asi8.tolist()


def _scores(closes: Mapping[str, pd.Series], window: int) -> dict[str, dict]:
    markets = {
        symbol: {
            "ts": pd.DatetimeIndex(series.index).as_unit("s").asi8.astype(float),
            "close": series.to_numpy(float),
        }
        for symbol, series in closes.items()
    }
    return run_lab("novelty", {"window": window, "markets": markets}, TIMEOUT)


def _record(closes: Mapping[str, pd.Series], window: int) -> str:
    joined = pd.concat(
        [pd.DataFrame({"ts": _seconds(s), "close": s.to_numpy()}) for s in closes.values()]
    )
    facts = {
        "bars_from": int(joined["ts"].min()),
        "bars_to": int(joined["ts"].max()),
        "bar_count": len(joined),
    }
    options = {"window": window, "markets": list(closes)}
    return record("unusual", "HOME", facts, options, look_key(joined, options))


def _render(data: dict) -> str:
    rows, window = data["rows"], data["window"]
    lines = [
        f"Unusual now: the last {window} daily bars of {len(rows)} Home markets, each against its "
        "own past, most unusual first. UTC days; stock lists hold survivors only.",
        "Percentile: the share of the market's earlier days that looked less unusual. Likeness: "
        "how close the most similar earlier stretch is, no shared bars (1.00 is the same shape).",
    ]
    if data["note"]:
        lines.append(data["note"])
    lines += [
        f"{r['symbol']} {r['percentile']:.0f} (likeness {r['likeness']:.2f}, to {day(r['last'])})"
        for r in rows[:SHOWN]
    ]
    if len(rows) > SHOWN:
        lines.append(f"{len(rows) - SHOWN} less unusual markets are in .data['rows'].")
    if data["left_out"]:
        named = list(data["left_out"].items())
        lines.append(
            "Left out: "
            + "; ".join(f"{s} ({why})" for s, why in named[:5])
            + (f"; and {len(named) - 5} more" if len(named) > 5 else "")
            + "."
        )
    lines.append(
        "Unusual is not good or bad, and it does not say what follows. A later day has more past "
        "to resemble: random prices average a percentile of about 44, not 50."
    )
    lines.append(data["recorded"])
    return "\n".join(lines)
