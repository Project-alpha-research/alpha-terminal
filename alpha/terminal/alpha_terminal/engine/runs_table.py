"""The run ledger as a numeric table in the data library, so Home can draw it.

Why it is built this way: a Home widget reads only `lse.mydata.rows`, and their importer keeps
only a wide numeric table with one row per UTC day. So a run becomes one row whose date is a key
(`RUN_EPOCH` plus the run number in days), never a time; the run number sits in column `run`, and
the widget shows that. Text becomes a code (`kind`) or a column name (`m_<market>`, 1.0 on the
run's row). The table is rewritten whole after each outside engine call, in a background thread,
because a result must never wait for the screen; a failed write is logged and never changes the
run's answer.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pandas as pd

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.home.tables import TableError, TableReceipt, write_table
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError, default_url

TABLE = "alpha_runs"
TITLE = "Research runs"
# A run number is a key, not a time: run n sits on RUN_EPOCH + n days.
RUN_EPOCH = pd.Timestamp("2000-01-01")
MAX_RUNS = 500
KIND_CODES = {
    "run": 1,
    "montecarlo": 2,
    "walkforward": 3,
    "setup_lab": 4,
    "panel": 5,
    "setup_scan": 6,
    "stress": 7,
    "when_it_works": 8,
    "setup_many": 9,
    "look": 10,
    "setup_trade": 11,
    "setup_compare": 12,
    "event_days": 13,
    "take_apart": 14,
    "eye_test": 15,
    "lookalike": 16,
    "unusual": 17,
}
TIMEFRAME_MINUTES = {"1m": 1, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}


def _num(value: object) -> float:
    """A finite number as a float; anything else (None, text, infinity) as NaN."""
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return math.nan


def _first(readings: Mapping, *keys: str) -> float:
    for key in keys:
        if readings.get(key) is not None:
            return _num(readings[key])
    return math.nan


def _recorded(text: object) -> float:
    """`YYYYMMDD.HHMM` of an ISO time, in UTC; NaN when there is none."""
    if not isinstance(text, str):
        return math.nan
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        return math.nan
    if at.tzinfo is not None:
        at = at.astimezone(UTC)
    return float(f"{at:%Y%m%d}.{at:%H%M}")


def _day(seconds: object) -> float:
    """`YYYYMMDD` of epoch seconds; NaN when there are none."""
    if seconds is None:
        return math.nan
    return float(pd.to_datetime(seconds, unit="s", utc=True).strftime("%Y%m%d"))


def _market(row: Mapping) -> tuple[str, float]:
    """The market's symbol and its timeframe in minutes (NaN when unknown)."""
    symbol, _, frame = str(row.get("market") or "").partition("|")
    return symbol or "unknown", float(TIMEFRAME_MINUTES.get(frame, math.nan))


def _values(row: Mapping) -> dict[str, float]:
    readings, costs = row.get("readings") or {}, row.get("costs") or {}
    on = costs.get("on")
    return {
        "run": float(row["run_index"]),
        "kind": float(KIND_CODES.get(row.get("kind"), math.nan)),
        "version": _num(row.get("engine_version")),
        "recorded": _recorded(row.get("recorded_at")),
        "bars_from": _day(row.get("bars_from")),
        "bars_to": _day(row.get("bars_to")),
        "bars": _num(row.get("bar_count")),
        "tf_minutes": _market(row)[1],
        "sharpe": _first(readings, "sharpeRatio", "alphaOosSharpe"),
        "dsr": _first(readings, "alphaDeflatedSharpe"),
        "trials": _first(readings, "alphaTrialCount"),
        "pbo": _first(readings, "alphaProbOverfit"),
        "perm_p": _first(readings, "alphaPermutationP"),
        "net": _first(readings, "netProfit"),
        "costs_on": math.nan if on is None else float(bool(on)),
        "cost_pct": _num(costs.get("pct")),
        "cost_total": _num(costs.get("total")),
        "lookahead": _first(readings, "alphaLookaheadFlags"),
        "earlier_sharpe": _first(readings, "alphaEarlierSharpe"),
        "recent_sharpe": _first(readings, "alphaRecentSharpe"),
        "error": 1.0 if "error" in (row.get("labels") or []) else math.nan,
    }


def runs_frame(rows: Sequence[Mapping]) -> pd.DataFrame:
    """The last `MAX_RUNS` ledger rows as the numeric table the widget reads."""
    kept = list(rows)[-MAX_RUNS:]
    frame = pd.DataFrame(
        [_values(row) for row in kept],
        index=pd.DatetimeIndex(
            [RUN_EPOCH + pd.Timedelta(days=int(row["run_index"])) for row in kept]
        ),
    )
    # One 1.0 per row, in the column of that run's market; the rest stay NaN.
    markets = pd.get_dummies([_market(row)[0] for row in kept], prefix="m", prefix_sep="_")
    ones = markets.astype(float).where(markets, math.nan)
    ones.index = frame.index
    return pd.concat([frame, ones], axis=1)


def write_runs_table(api: TerminalApi) -> TableReceipt | None:
    """Write the table; `None` when the ledger holds no run. `LedgerError` when it is unusable."""
    rows = read_rows()
    if not rows:
        return None
    return write_table(api, TABLE, runs_frame(rows), title=TITLE)


def _write_quietly() -> None:
    api = TerminalApi(default_url())
    try:
        write_runs_table(api)
    except (TerminalApiError, TableError, LedgerError) as error:
        logging.getLogger("alpha_terminal").warning(
            "The Research runs table could not be written: %s", error
        )
    finally:
        api.close()


def refresh_in_background() -> None:
    """Rewrite the table in a daemon thread, only when the launcher said where the terminal is."""
    if not os.environ.get("ALPHA_TERMINAL_URL"):
        return
    threading.Thread(target=_write_quietly, name="alpha-runs-table", daemon=True).start()
