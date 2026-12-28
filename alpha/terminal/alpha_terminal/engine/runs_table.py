"""The run ledger as a numeric table in the data library, so Home can draw it.

Why it is built this way: a Home widget reads only `lse.mydata.rows`, and their importer keeps
only a wide numeric table with one row per UTC day. So a run becomes one row whose date is a key
(`RUN_EPOCH` plus the run number in days), never a time; the run number sits in column `run`, and
the widget shows that. Text becomes a code (`kind`) or a column name (`m_<market>` and `k_<kind>`,
1.0 on the run's row). The table is rewritten whole after a recorded look, in a background thread,
because a result must never wait for the screen; a failed write is logged and never changes the
run's answer. The thread is not a daemon: a script often ends right after its look, and a daemon
would end with it before the table is sent.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pandas as pd

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.home.tables import TableError, TableReceipt, write_table
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

TABLE = "alpha_runs"
TITLE = "Research runs"
# A run number is a key, not a time: run n sits on RUN_EPOCH + n days.
RUN_EPOCH = pd.Timestamp("2000-01-01")
MAX_RUNS = 500
HUNT_KINDS = ("hunt", "hunt_look")
# Frozen: this list never grows. A kind without a code gets the column `k_<kind>`. The numbers stay
# as they are, because a Home board the owner changed keeps its old widget text, which reads them.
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
    "candle_table": 16,
}
UNIT_MINUTES = {"s": 1 / 60, "m": 1, "h": 60, "d": 1440, "w": 10080}
WAIT_SECONDS = 2.0  # looks made this close together share one write
ANSWER_SECONDS = 10.0  # a terminal that does not answer may not hold a script for longer

_waiting = threading.Lock()  # held by the one writer that has not read the ledger yet
_writing = threading.Lock()
_no_answer_at_end = threading.Event()  # set when a write got no answer after the script had ended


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


def _minutes(timeframe: str) -> float:
    """`15m` as 15 and `30s` as 0.5; NaN when it is not a number and a unit, such as `tick`."""
    found = re.fullmatch(r"(\d+)([smhdw])", timeframe)
    return int(found[1]) * UNIT_MINUTES[found[2]] if found else math.nan


def _market(row: Mapping) -> tuple[str, float]:
    """The market's symbol and its timeframe in minutes (NaN when unknown)."""
    symbol, _, frame = str(row.get("market") or "").partition("|")
    return symbol or "unknown", float(_minutes(frame))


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


def _marks(names: Sequence[str | None], prefix: str, index: pd.Index) -> pd.DataFrame:
    """One 1.0 per row, in the column of that row's name; the rest stay NaN."""
    found = pd.get_dummies(pd.Series(names, index=index, dtype=object), prefix=prefix)
    return found.astype(float).where(found, math.nan)


def _one_line_a_hunt(rows: Sequence[Mapping]) -> list[Mapping]:
    """The rows of one edge hunt as one, at the place of its newest and with all its tries.

    A hunt writes a row a step. Without this, one night of work would push the owner's own runs off
    Home.
    """
    joined: list[Mapping] = []
    lines: dict[object, dict] = {}  # the one row of each hunt
    for row in reversed(rows):
        hunt = (row.get("options") or {}).get("hunt") if row.get("kind") in HUNT_KINDS else None
        if hunt is None:
            joined.append(row)
            continue
        if hunt not in lines:
            readings = {"alphaTrialCount": 0}
            lines[hunt] = {**row, "kind": HUNT_KINDS[0], "readings": readings}
            joined.append(lines[hunt])
        lines[hunt]["readings"]["alphaTrialCount"] += int(row.get("variants") or 0)
    return joined[::-1]


def runs_frame(rows: Sequence[Mapping]) -> pd.DataFrame:
    """The last `MAX_RUNS` ledger rows, a hunt as one, as the numeric table the widget reads."""
    kept = _one_line_a_hunt(rows)[-MAX_RUNS:]
    frame = pd.DataFrame(
        [_values(row) for row in kept],
        index=pd.DatetimeIndex(
            [RUN_EPOCH + pd.Timedelta(days=int(row["run_index"])) for row in kept]
        ),
    )
    kinds = [row.get("kind") for row in kept]
    uncoded = [None if kind in KIND_CODES else kind for kind in kinds]
    markets = [_market(row)[0] for row in kept]
    return pd.concat(
        [frame, _marks(uncoded, "k", frame.index), _marks(markets, "m", frame.index)], axis=1
    )


def write_runs_table(api: TerminalApi) -> TableReceipt | None:
    """Write the table; `None` when the ledger holds no run. `LedgerError` when it is unusable."""
    rows = read_rows()
    if not rows:
        return None
    return write_table(api, TABLE, runs_frame(rows), title=TITLE)


def _write_quietly(url: str) -> None:
    api = TerminalApi(url, timeout=ANSWER_SECONDS)
    try:
        write_runs_table(api)
    except (TerminalApiError, TableError, LedgerError) as error:
        logging.getLogger("alpha_terminal").warning(
            "The Research runs table could not be written: %s", error
        )
        silent = isinstance(error, TerminalApiError) and error.status is None
        if silent and not threading.main_thread().is_alive():
            _no_answer_at_end.set()
    finally:
        api.close()


def _write_in_turn(url: str) -> None:
    with _writing:
        time.sleep(WAIT_SECONDS)
        # Before the ledger is read: a run recorded from here on starts the next writer, so the
        # last run always arrives.
        _waiting.release()
        # A second full wait for a silent terminal would hold the end of the script too long.
        if not _no_answer_at_end.is_set():
            _write_quietly(url)


def refresh_in_background() -> None:
    """Rewrite the table in a thread, only when the launcher said where the terminal is.

    At most one writer works and one waits; the waiting one reads the ledger later than this call,
    so a further call has nothing to add and returns.
    """
    url = os.environ.get("ALPHA_TERMINAL_URL")
    if not url or not _waiting.acquire(blocking=False):
        return
    threading.Thread(target=_write_in_turn, args=(url,), name="alpha-runs-table").start()
