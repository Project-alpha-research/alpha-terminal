"""One recorded backtest run again in each scan, to see that it still gives its stored figures.

Why it is built this way: a recorded figure is only worth keeping when the same test gives it again.
A vendor that corrects old bars, or a change of our engine, shows here as a difference on one run a
night, so the whole ledger comes round in time. The run repeated longest ago is next, also when a
repeat failed, so that one broken run never holds up the others.

The repeat is inner work of the engine: no ledger row and no new try, because it chooses nothing.
Only a plain daily backtest on LSE bars with no other data can be asked for again. LSE's history
loses its oldest days, so these come from the copy the run stored, as a follow does it.

The table `alpha_repeat` holds one row of numbers, because that is all a Home widget can read. The
values are rounded here, to the first digit that shows the difference. A repeat that fails is a
sentence for the scan to print, and its row holds no answer.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime

import pandas as pd

from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.clean import prepare
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.run_store import load_script
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.files import write_whole
from alpha_terminal.follow.book import PROBLEMS, error_words
from alpha_terminal.follow.replay import kept_bars, read_bars, with_kept
from alpha_terminal.home.bars import Pacer, on_weekend
from alpha_terminal.home.tables import TableError, write_table
from alpha_terminal.paths import state_dir
from alpha_terminal.research.us_calendar import closed_weekdays, days_of
from alpha_terminal.terminal_api import TerminalApi

TABLE = "alpha_repeat"
# The reading, its words, and the fewest digits it is shown with. The code in the table is the
# place in this list, from 1; `FIGURES` in status.js holds the same words.
FIGURES = (
    ("sharpeRatio", "Sharpe", 2),
    ("netProfit", "net profit", 2),
    ("totalTrades", "trades", 0),
    ("maxDrawdownPct", "largest drawdown %", 2),
    ("profitFactor", "profit factor", 2),
)
TEST_AGAIN = "Test the idea again to have a run on the bars of today."
MOST_DIGITS = 6
ROUNDING = 1e-6  # bringing old prices to today's scale moves the last digits only


def _tested(row: Mapping, key: str) -> str:
    """The `symbol` or `timeframe` of the bars the run was tested on.

    The script's `# run:` line speaks only when the call named none: on LSE bars the terminal tests
    the chart's market and leaves that line aside. The ledger's `market` key puts the line first.
    """
    return row.get(key) or (row.get("pin") or {}).get(key) or ""


def _can_repeat(row: Mapping) -> bool:
    source = str((row.get("readings") or {}).get("alphaDataSource", ""))
    symbol = _tested(row, "symbol")
    return bool(
        row.get("kind") == "run"
        and "error" not in (row.get("labels") or [])
        and _tested(row, "timeframe") == "1d"
        and [entry["name"] for entry in row.get("data") or []] == ["candles"]
        and row.get("script_sha256")
        and symbol
        # Our own long histories are My Data files, also when a run does not say so.
        and not symbol.upper().endswith("_LONG")
        and not source.startswith("My Data file")
    )


def _take_next(rows: list[dict]) -> dict:
    """The run repeated longest ago, the oldest run first; it is written down as repeated now."""
    path = state_dir() / "repeats.json"
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = {}  # only the order of the repeats is lost
    when = found if isinstance(found, dict) else {}
    row = min(rows, key=lambda row: str(when.get(str(row["run_index"]), "")))
    # Before the run: a script that ends the whole scan is then not the next one again.
    when[str(row["run_index"])] = datetime.now(UTC).isoformat()
    write_whole(path, json.dumps(when, indent=2).encode())
    return row


def _run_again(api: TerminalApi, pacer: Pacer, row: Mapping) -> dict:
    """The readings of the same script on the same days, from the bars LSE sends today."""
    symbol, script = _tested(row, "symbol"), load_script(row["script_sha256"])
    kept = kept_bars(row["data"][0]["sha256"])
    raw = read_bars(api, symbol, pacer)
    with call("repeat"):
        bars = prepare(raw, symbol, script)
        for on_closed_day in (on_weekend, closed_weekdays):
            if not on_closed_day(days_of(kept)).any():
                # `prepare` keeps them when the terminal cannot say the market's class today.
                bars = bars[~on_closed_day(days_of(bars))]
        bars = with_kept(bars, kept, TEST_AGAIN)
        bars = bars[bars["ts"].between(row["bars_from"], row["bars_to"])].reset_index(drop=True)
        # The rate the run paid, so that a later change of the default is no change of the run.
        options = {**(row.get("options") or {}), "commission_pct": float(row["costs"]["pct"])}
        got = AlphaEngine().run(script, bars, symbol, "1d", options)
    return {**got.stats, "netProfit": got.net_profit}


def _number(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(value) else math.nan


def _difference(stored: Mapping, now: Mapping) -> dict[str, float]:
    """The first figure that is not the same, with both values rounded; empty when all are."""
    for code, (key, _, fewest) in enumerate(FIGURES, start=1):
        if key not in stored:
            continue
        old, new = _number(stored[key]), _number(now.get(key))
        if math.isnan(old) and math.isnan(new):
            continue
        if math.isclose(old, new, rel_tol=ROUNDING, abs_tol=ROUNDING):
            continue
        digits = next(
            (d for d in range(fewest, MOST_DIGITS) if round(old, d) != round(new, d)), MOST_DIGITS
        )
        return {
            "figure": code,
            "digits": digits,
            "now": round(new, digits),
            "stored": round(old, digits),
        }
    return {}


def _said(run: int, found: Mapping[str, float]) -> str:
    if found["same"]:
        return f"Repeat check: run {run} gave the same figures"
    now, stored = (
        "not defined" if math.isnan(found[key]) else f"{found[key]:.{found['digits']}f}"
        for key in ("now", "stored")
    )
    reason = "The data or the engine changed."
    if found["version"] != found["stored_version"]:
        old, new = found["stored_version"], found["version"]
        reason = f"The engine changed from version {old} to {new}."
    words = FIGURES[int(found["figure"]) - 1][1]
    return f"Repeat check: run {run} gave other figures ({words} {now}, stored {stored}). {reason}"


def repeat_oldest(api: TerminalApi, pacer: Pacer | None = None) -> list[str]:
    """Repeat one recorded backtest and write the Home row; the sentences for the scan to print."""
    try:
        rows = [row for row in read_rows() if _can_repeat(row)]
    except LedgerError:
        return []  # the runs table of the same scan has said it
    if not rows:
        return []
    try:
        row = _take_next(rows)
    except OSError as error:
        return [f"Repeat check: no run was repeated. {error_words(error)}"]
    run = row["run_index"]
    found: dict[str, float] = {"run": run}
    try:
        different = _difference(row.get("readings") or {}, _run_again(api, pacer or Pacer(), row))
    except PROBLEMS as error:
        said = [f"Repeat check: run {run} could not be repeated. {error_words(error)}"]
    else:
        versions = {"version": ENGINE_VERSION, "stored_version": row["engine_version"]}
        found |= {"same": 0 if different else 1, **versions, **different}
        said = [_said(run, found)]
    today = pd.DatetimeIndex([pd.Timestamp(datetime.now(UTC).date())])
    try:
        write_table(api, TABLE, pd.DataFrame([found], index=today), title="Home: repeat check")
    except TableError as error:
        said.append(f"Repeat check: table not written. {error}")
    return said
