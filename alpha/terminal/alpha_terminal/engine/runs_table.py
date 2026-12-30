"""The run ledger as a numeric table in the data library, so Home can draw it.

Why it is built this way: a Home widget reads only `lse.mydata.rows`, and their importer keeps
only a wide numeric table with one row per UTC day. So a run becomes one row whose date is a key
(`RUN_EPOCH` plus the run number in days), never a time; the run number sits in column `run`, and
the widget shows that. Text becomes a code (`kind`) or a column name (`m_<market>` and `k_<kind>`,
1.0 on the run's row). The table is rewritten whole after a recorded look, in a background thread,
because a result must never wait for the screen; a failed write is logged and never changes the
run's answer. The thread is not a daemon: a script often ends right after its look, and a daemon
would end with it before the table is sent.

`tested_ideas` gives the same runs as a text: the raw rows are more than the assistant can read.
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

from alpha_terminal.engine.clean import rows_contracts
from alpha_terminal.engine.data_flags import short_faults
from alpha_terminal.engine.kinds import kind_words, market_parts
from alpha_terminal.engine.ledger import LESS_ALL_MARKETS, LedgerError, main_sharpe, read_rows
from alpha_terminal.engine.lookahead import UNCHECKED, suspected, suspected_cuts
from alpha_terminal.engine.trials import SUSPECT
from alpha_terminal.markets.tables import TableError, TableReceipt, column_name, write_table
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import cut, fit

TABLE = "alpha_runs"
TITLE = "Research runs"
NO_COSTS = "not after costs"
# A run number is a key, not a time: run n sits on RUN_EPOCH + n days.
RUN_EPOCH = pd.Timestamp("2000-01-01")
MAX_RUNS = 500
HUNT_KINDS = ("hunt", "hunt_look")
MIX = "mix"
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


def _utc(text: object) -> datetime | None:
    """An ISO time in UTC; None when there is none."""
    if not isinstance(text, str):
        return None
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        return None
    return at if at.tzinfo is None else at.astimezone(UTC)


def _recorded(text: object) -> float:
    """`YYYYMMDD.HHMM` of an ISO time, in UTC; NaN when there is none."""
    at = _utc(text)
    return math.nan if at is None else float(f"{at:%Y%m%d}.{at:%H%M}")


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


def _numbered(rows: Sequence[Mapping]) -> dict[int, Mapping]:
    return {row["run_index"]: row for row in rows}


def _parts(row: Mapping, held: Mapping[int, Mapping]) -> list[Mapping]:
    """The runs a mix was made of, as far as the ledger holds them; none for another kind."""
    if row.get("kind") != MIX:
        return []
    options = row.get("options") or {}
    # `mix_ideas` names its runs in `runs`, and `add_to_mix` in `added` and `to`.
    named = [*(options.get("runs") or []), options.get("added"), *(options.get("to") or [])]
    return [held[run] for run in named if run in held]


def _suspected(row: Mapping, held: Mapping[int, Mapping]) -> float:
    """What the look-ahead check counted; at least 1 for a run suspected without a flagged cut.

    That is a run suspected by the price of its fills, or an older row that has the label alone. A
    mix was not checked itself: it is 1 when one of its runs is suspected, else -1 when one of them
    was not checked.
    """
    if parts := _parts(row, held):
        counts = [_suspected(part, held) for part in parts]
        if any(count > 0 for count in counts):
            return 1.0
        return float(UNCHECKED) if UNCHECKED in counts else math.nan
    readings = row.get("readings") or {}
    count = suspected_cuts(readings)
    label_alone = count is None and SUSPECT in (row.get("labels") or [])
    if suspected(readings) or label_alone:
        return float(max(1, count or 0))
    return _num(count)


def _values(row: Mapping, held: Mapping[int, Mapping]) -> dict[str, float]:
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
        "sharpe": _num(main_sharpe(row)[0]),
        "dsr": _first(readings, "alphaDeflatedSharpe"),
        "trials": _first(readings, "alphaTrialCount"),
        "pbo": _first(readings, "alphaProbOverfit"),
        "perm_p": _first(readings, "alphaPermutationP"),
        "net": _first(readings, "netProfit"),
        "costs_on": math.nan if on is None else float(bool(on)),
        "cost_pct": _num(costs.get("pct")),
        "cost_total": _num(costs.get("total")),
        "lookahead": _suspected(row, held),
        "earlier_sharpe": _first(readings, "alphaEarlierSharpe"),
        "recent_sharpe": _first(readings, "alphaRecentSharpe"),
        "error": 1.0 if "error" in (row.get("labels") or []) else math.nan,
    }


def _marks(names: Sequence[str | None], prefix: str, index: pd.Index) -> pd.DataFrame:
    """One 1.0 per row, in the column of that row's name; the rest stay NaN.

    Names that the library stores as one column share it, under the first of them: two such columns
    would make it refuse the whole table.
    """
    labels: dict[str, str] = {}
    shared = [
        None if name is None else labels.setdefault(column_name(f"{prefix}_{name}"), name)
        for name in names
    ]
    found = pd.get_dummies(pd.Series(shared, index=index, dtype=object), prefix=prefix)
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
    kept, held = _one_line_a_hunt(rows)[-MAX_RUNS:], _numbered(rows)
    frame = pd.DataFrame(
        [_values(row, held) for row in kept],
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


def _doubt(row: Mapping, held: Mapping[int, Mapping]) -> str:
    """What the look-ahead check says against the Sharpe; empty when it says nothing."""
    count = _suspected(row, held)
    if _parts(row, held):
        if count > 0:
            return "look-ahead suspected in one of its runs"
        return "one of its runs was not checked for look-ahead" if count == UNCHECKED else ""
    if SUSPECT in (row.get("labels") or []):
        return "look-ahead suspected"
    return "not checked for look-ahead" if count == UNCHECKED else ""


def _has_sharpe(row: Mapping) -> bool:
    return "error" not in (row.get("labels") or []) and not math.isnan(_num(main_sharpe(row)[0]))


def _figure(row: Mapping, held: Mapping[int, Mapping]) -> str:
    """The Sharpe of a run with its commission and its doubts, or why there is none."""
    if "error" in (row.get("labels") or []):
        return "ended with an error"
    if not _has_sharpe(row):
        return "no Sharpe"
    sharpe, name = main_sharpe(row)
    costs = row.get("costs") or {}
    paid = f"{costs['pct']:.2f}% a side" if costs.get("on") and costs.get("pct") else NO_COSTS
    readings = row.get("readings") or {}
    faults = short_faults(readings.get("alphaDataJumps"), readings.get("alphaDataGaps"))
    # The kind of the run stands beside it, and that says "Walk-forward" already.
    said = name if name == LESS_ALL_MARKETS else "Sharpe"
    return ", ".join(filter(None, [f"{said} {sharpe:.2f}", paid, _doubt(row, held), faults]))


def _tested_line(row: Mapping, held: Mapping[int, Mapping]) -> str:
    at, script = _utc(row.get("recorded_at")), row.get("script_hash")
    # A plain backtest has no name; the same rule keeps the same code.
    rule = f"rule {script[:8]}" if script else "no name"
    name = (row.get("options") or {}).get("name") or row.get("look") or rule
    return " | ".join(
        [
            str(row["run_index"]),
            f"{at:%Y-%m-%d}" if at else "no day",
            cut(name, 20),
            cut(" ".join(market_parts(row)).strip(), 14),
            kind_words(row.get("kind")),
            _figure(row, held),
        ]
    )


def _contracts(row: Mapping, held: Mapping[int, Mapping]) -> str:
    """The sentence on joined contracts when a Sharpe is shown and the run, or a run of a mix, read
    a future."""
    return rows_contracts([row, *_parts(row, held)]) if _has_sharpe(row) else ""


def tested_ideas(newest: int = 30) -> str:
    """The newest runs of the ledger, one line each, short enough for the assistant to read whole.

    A run too many for the text is left out from the old end, and the last line counts them.
    """
    try:
        rows = read_rows()
    except LedgerError as error:
        return str(error)
    if not rows:
        return "No run is recorded yet. Test an idea first, then ask again."
    held = _numbered(rows)
    lines = [
        (_tested_line(row, held), _contracts(row, held)) for row in rows[::-1][: max(newest, 0)]
    ]

    def draw(shown: Sequence[tuple[str, str]]) -> list[str]:
        contracts = next((said for _, said in shown if said), "")
        return [*(line for line, _ in shown), *([contracts] if contracts else [])]

    def left_out(count: int) -> str:
        older = count + len(rows) - len(lines)
        if not older:
            return ""
        return f"{older} older run{' is' if older == 1 else 's are'} not shown."

    head = "Run | UTC day | name or rule | market | kind | Sharpe a year and commission"
    return fit([head], lines, [], left_out=left_out, draw=draw)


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
