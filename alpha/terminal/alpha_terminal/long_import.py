"""Put one name's long price history into My Data, so that a backtest can run on it.

Why it is built this way: a test runs in the terminal, on bars the terminal holds, so the bars go
through its own import route like any file of the owner. The dataset is named `SPY_LONG`, because a
My Data file named `SPY` would take the place of LSE's bars in every test on SPY. The route answers
with what it kept, and that is compared with what was sent. Prices are not compared: the terminal
rounds them on import. The caller prints the answer, so a problem is a sentence in it and no trace.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long, long_names
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "ALPHA long history"
COLUMNS = ["ts", "open", "high", "low", "close", "volume"]


def _held(rows: object, first: object, last: object) -> str:
    days = [
        f"{pd.Timestamp(ts, unit='s'):%Y-%m-%d}" if isinstance(ts, int) else "an unknown day"
        for ts in (first, last)
    ]
    return f"{rows} rows from {days[0]} to {days[1]}"


def import_long(symbol: str = "", api: TerminalApi | None = None) -> str:
    """Import `symbol` as `<symbol>_LONG` and say what it holds; with no name, list the names."""
    name = symbol.strip().upper().removesuffix("_LONG")
    if not name:
        return f"Long histories on this computer: {', '.join(long_names()) or 'none'}."
    dataset = f"{name}_LONG"
    try:
        bars = load_long(name)
        sent = (len(bars), int(bars["ts"].iloc[0]), int(bars["ts"].iloc[-1]))
        since = pd.Timestamp(sent[1], unit="s").year
        entry = (api or TerminalApi()).post(
            "/api/data/import",
            {
                "symbol": dataset,
                "name": f"{name} since {since} (files on this computer)",
                "csv_text": bars[COLUMNS].to_csv(index=False),
                "folder": FOLDER,
                "kind": "ohlcv",
            },
        )
    except (LocalDataError, TerminalApiError) as error:
        return str(error)
    lines = [bars.attrs["note"]]
    kept = (entry.get("rows"), entry.get("first_ts"), entry.get("last_ts"))
    if kept != sent:
        lines.append(
            f"The terminal kept {_held(*kept)}, but {_held(*sent)} were sent: "
            f"{dataset} is not the whole history."
        )
    lines.append(
        f"Use {dataset} in a backtest. Dividends are left out there. "
        "The names here still trade today, so names that failed are missing (survivors only)."
    )
    return "\n".join(lines)
