"""A recorded run, opened again: its script, its bars, its stored result, and inner reruns of it.

Why it is built this way: a closer look at a run (costs, sizes, bad paths, other settings) must use
exactly what that run used. So nothing is fetched. The bars are the copy the run stored, already
cleaned and cut to its dates, and every file is checked against its hash before it is trusted. A
rerun goes through our own engine as inner work, so it writes no ledger row; the call that made the
reruns writes one row for all of them with `record_look`, which states how many tries it adds.

A look that chooses nothing adds no try. A look that shows other settings side by side adds one try
for each, because the owner may keep the best one.
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import BacktestError, Trade
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_result, load_script
from alpha_terminal.engine.runs_table import refresh_in_background
from alpha_terminal.engine.state import call
from alpha_terminal.engine.walkforward import returns_of, sharpe
from alpha_terminal.paths import state_dir

RERUN_KINDS = ("run", "montecarlo")
SURVIVORS = "Bars are UTC days; stock lists hold survivors only."
_DOUBTS = {
    "lookahead-suspected": "Look-ahead suspected in this run: the figures may use future prices.",
    "fills-outside-bar": "Some fills of this run lie outside their bar: nobody could trade them.",
}
# What their trade reader and a script on other bars can raise; the look-ahead check has this list.
_BROKEN = (BacktestError, ValueError, TypeError, KeyError, IndexError, OverflowError, SystemExit)


class RecordedError(ValueError):
    """The run cannot be looked at; the message is a plain sentence that says what to do."""


@dataclass(frozen=True)
class Reading:
    """What a call returns: `print` shows the text, `data` holds the figures behind it."""

    text: str
    data: dict

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Rerun:
    ts: np.ndarray  # the time of each bar; a script that drops rows has fewer than the run's bars
    equity: np.ndarray  # one value per bar
    returns: np.ndarray  # the return into each bar after the first
    trades: list[Trade]
    per_bar_sharpe: float | None  # None when it is not defined


@dataclass(frozen=True)
class Recorded:
    row: dict
    script: str
    bars: pd.DataFrame
    files: dict[str, str]  # side datasets the script read: name to stored copy
    result: dict  # the stored result: ts, returns, trades, capital, bars_per_year

    @property
    def run(self) -> int:
        return int(self.row["run_index"])

    @property
    def market(self) -> tuple[str, str]:
        symbol, _, frame = str(self.row.get("market") or "").partition("|")
        return symbol, frame

    @property
    def params(self) -> dict:
        return dict((self.row.get("options") or {}).get("params") or {})

    @property
    def capital(self) -> float:
        return float(self.result["capital"])

    @property
    def cost_pct(self) -> float:
        return float((self.row.get("costs") or {}).get("pct") or 0.0)

    @property
    def per_year(self) -> float:
        return float(self.result.get("bars_per_year") or self.row.get("bars_per_year") or 0.0)

    def headline(self) -> str:
        symbol, frame = self.market
        ts = self.bars["ts"]
        cost = f"commission {self.cost_pct:.2f}% a side"
        line = (
            f"Run {self.run}: {symbol} {frame}, {_day(ts.iloc[0])} to {_day(ts.iloc[-1])} "
            f"({len(ts):,} bars), {cost if self.cost_pct > 0 else 'not after costs'}."
        )
        return " ".join([line, *warnings_of(self.row)])


def warnings_of(row: Mapping) -> list[str]:
    """What a look must repeat: a doubt about the run is a doubt about everything read from it."""
    labels = row.get("labels") or []
    return [sentence for label, sentence in _DOUBTS.items() if label in labels]


def _day(ts: float) -> str:
    return datetime.fromtimestamp(int(ts), UTC).strftime("%Y-%m-%d")


def find_row(run: int) -> dict:
    """The ledger row of run `run`, of any kind."""
    try:
        rows = read_rows()
    except LedgerError as error:
        raise RecordedError(str(error)) from None
    if not rows:
        raise RecordedError("No run is recorded yet. Test an idea first, then ask again.")
    if isinstance(run, bool) or not isinstance(run, int) or not 1 <= run <= len(rows):
        raise RecordedError(f"There is no run {run}. The newest run is {len(rows)}.")
    return rows[run - 1]


def _why_not(row: Mapping) -> str:
    """Why the row cannot be run again; empty when it can."""
    number, kind = row["run_index"], row.get("kind")
    if kind == "walkforward":
        best = (row.get("readings") or {}).get("alphaBestParams") or "none"
        return (
            "This run tried many settings. Run a plain backtest with the ones you want "
            f"(best over all bars: {best}), then use that run's number."
        )
    if kind not in RERUN_KINDS:
        return (
            f"Run {number} is not a backtest, so it cannot be run again here. "
            "Use the number of a plain backtest."
        )
    if "error" in (row.get("labels") or []):
        return f"Run {number} ended with an error, so it has no result to look at."
    return ""


def sizes_used(result: Mapping) -> np.ndarray:
    """For each stored trade, the value of its position over the closed equity just before it.

    1.0 is the whole account. The closed equity is the capital plus the profit of every trade that
    had left by then, in the engine's order on one bar. The value comes from the profit in money
    and in percent, so it is nan for a trade of exactly zero profit.
    """
    trades = result["trades"]
    entered = np.array([t["entry_ts"] for t in trades])
    left = np.array([t["exit_ts"] for t in trades])
    gains = np.array([t["pnl"] or 0.0 for t in trades])
    sizes = np.full(len(trades), np.nan)
    for k, trade in enumerate(trades):
        opened = entered[k]
        gone = (left < opened) | ((left == opened) & (entered < opened))
        closed = float(result["capital"]) + float(gains[gone].sum())
        if trade["pnl"] and trade["pnl_pct"] and closed > 0:
            sizes[k] = trade["pnl"] * 100.0 / trade["pnl_pct"] / closed
    return sizes


def _copy(sha: str) -> Path:
    return state_dir() / "data" / f"{sha}.csv.gz"


def _bars(row: Mapping) -> pd.DataFrame:
    missing = RecordedError(
        f"The stored bars of run {row['run_index']} are missing or damaged. "
        "Run the test again, then use the new run's number."
    )
    entry = next((d for d in row.get("data") or [] if d.get("name") == "candles"), None)
    if entry is None:
        raise missing
    try:
        raw = gzip.decompress(_copy(entry["sha256"]).read_bytes())
    except (OSError, EOFError, zlib.error):
        raise missing from None
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise missing
    return pd.read_csv(BytesIO(raw), float_precision="round_trip")


def load_run(run: int) -> Recorded:
    """The recorded backtest `run` (or a Monte Carlo's base run) with everything it used."""
    row = find_row(run)
    if reason := _why_not(row):
        raise RecordedError(reason)
    try:
        script = load_script(row["script_sha256"])
        result = load_result(row["result_sha256"] or "")
    except RunStoreError as error:
        raise RecordedError(str(error)) from None
    side = [d for d in row["data"] if d["name"] != "candles"]
    return Recorded(
        row, script, _bars(row), {d["name"]: str(_copy(d["sha256"])) for d in side}, result
    )


def _guarded[T](work: Callable[[], T]) -> T:
    try:
        return work()
    except _BROKEN as error:
        raise RecordedError(f"The script did not finish: {error}") from None


def raw_trades(
    rec: Recorded, *, params: Mapping | None = None, bars: pd.DataFrame | None = None
) -> tuple[list[Trade], pd.DataFrame]:
    """The script's trades before the accounting, and the bars their bar numbers count.

    `qty` is nan where the script gave none. A script may drop rows from its frame, so book the
    trades on the frame returned here and never on `rec.bars`. `engine.accounting.account` writes
    sizes and profits onto the trades it is given: hand it `copy.copy` of each trade when the same
    trades are booked more than once.
    """
    from alpha_terminal.engine.runner import AlphaEngine

    frame = (rec.bars if bars is None else bars).copy()

    def work() -> tuple[list[Trade], pd.DataFrame]:
        engine = AlphaEngine()
        with call("look"):
            datasets = PythonRunner._load_datasets(rec.files)
            used = dict(rec.params if params is None else params)
            raw, _ = engine._execute(rec.script, frame, used, datasets, _DEFAULT_TIMEOUT)
            return PythonRunner._normalize(engine, raw, frame), frame.reset_index(drop=True)

    return _guarded(work)


def rerun(
    rec: Recorded,
    *,
    params: Mapping | None = None,
    bars: pd.DataFrame | None = None,
    cost_pct: float | None = None,
) -> Rerun:
    """The same script once more through our engine, as inner work: no ledger row, no new try."""
    from alpha_terminal.engine.runner import AlphaEngine

    options = {
        "params": dict(rec.params if params is None else params),
        "commission_pct": rec.cost_pct if cost_pct is None else cost_pct,
        "capital": rec.capital,
    }
    frame = (rec.bars if bars is None else bars).copy()

    def work() -> Rerun:
        # `call` first: a run inside it is an inner run, which is not cleaned again, not checked
        # for look-ahead and not recorded.
        with call("look"):
            got = AlphaEngine().run(rec.script, frame, *rec.market, options, rec.files)
        equity = np.array([e for _, e in got.equity_curve], dtype="float64")
        returns = returns_of(equity)
        varies = len(returns) > 1 and float(np.std(returns, ddof=1)) > 0
        ts = np.array([t for t, _ in got.equity_curve], dtype="int64")
        return Rerun(ts, equity, returns, got.trades, sharpe(returns) if varies else None)

    return _guarded(work)


def record_look(
    row: Mapping,
    name: str,
    settings: Mapping,
    *,
    variants: int = 0,
    sharpes: Sequence[float] = (),
) -> str:
    """Write the one ledger row of a look at the run in `row`; the answer is the line to print.

    `variants` is the number of other settings or sizes shown, and `sharpes` their defined per-bar
    Sharpes. A ledger that cannot be written never withholds the look; the line then says so.
    """
    key = json.dumps([name, row.get("look_key"), dict(settings)], sort_keys=True, default=str)
    kept = ("script_hash", "symbol", "timeframe", "market", "bars_from", "bars_to", "bar_count")
    try:
        made = append_row(
            {
                **{k: row.get(k) for k in (*kept, "bars_per_year", "data", "costs")},
                "source": "look",
                "kind": "look",
                "engine": ENGINE_NAME,
                "engine_version": ENGINE_VERSION,
                "look": name,
                "look_key": sha256(key.encode()).hexdigest(),
                "options": {"run": row["run_index"], **settings},
                "variants": variants,
                "variant_sharpes": list(sharpes),
                "readings": {},
                "labels": [v for v in row.get("labels") or [] if v != "error"],
                "error": None,
                "family": None,
            }
        )
    except LedgerError as error:
        return f"Not recorded; not in the try count. The run ledger could not be written: {error}"
    refresh_in_background()
    if not variants:
        return f"Recorded as run {made['run_index']}; it adds no try, because it chooses nothing."
    tries = "1 try" if variants == 1 else f"{variants} tries"
    return f"Recorded as run {made['run_index']}; it adds {tries} on this market."
