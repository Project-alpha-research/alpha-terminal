"""A recorded run, opened again: its script, its bars, its stored result, and inner reruns of it.

Why it is built this way: a closer look at a run (costs, sizes, bad paths, other settings) must use
exactly what that run used. So nothing is fetched. The bars are the copy the run stored, already
cleaned and cut to its dates, and every file is checked against its hash before it is trusted. A
rerun goes through our own engine as inner work, so it writes no ledger row; the call that made the
reruns writes one row for all of them with `record_look`, which states how many tries it adds.

A look that chooses nothing adds no try. A look that shows other settings side by side adds one try
for each, because the owner may keep the best one. An equal look made again adds none.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from numbers import Real

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.clean import row_contracts
from alpha_terminal.engine.data_flags import kept_faults
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.lookahead import UNCHECKED, suspected_cuts
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.repeats import run_settings_key
from alpha_terminal.engine.run_store import (
    RunStoreError,
    data_path,
    load_data,
    load_result,
    load_script,
)
from alpha_terminal.engine.script_errors import FAILURES
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import sharpe_per_bar
from alpha_terminal.engine.walkforward import returns_of
from alpha_terminal.text import Reading as Reading  # the calls that look at a run import it here
from alpha_terminal.text import day

RERUN_KINDS = ("run", "montecarlo")
SURVIVORS = "Bars are UTC days; stock lists hold survivors only."
_DOUBTS = {
    "lookahead-suspected": "Look-ahead suspected in this run: the figures may use future prices.",
    "fills-outside-bar": "Some fills of this run lie outside their bar: nobody could trade them.",
}
_NOT_CHECKED = "This run was not checked for look-ahead."


class RecordedError(ValueError):
    """The run cannot be looked at; the message is a plain sentence that says what to do."""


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
        return " ".join([self.first_line(), *said_of(self.row)])

    def first_line(self) -> str:
        symbol, frame = self.market
        ts = self.bars["ts"]
        cost = f"commission {self.cost_pct:.2f}% a side"
        return (
            f"Run {self.run}: {symbol} {frame}, {day(ts.iloc[0])} to {day(ts.iloc[-1])} "
            f"({len(ts):,} bars), {cost if self.cost_pct > 0 else 'not after costs'}."
        )


def script_doubts(row: Mapping) -> list[str]:
    """What is wrong with how the script made its trades; the bars are another matter.

    A doubt that was found says more than a check that was not made, so it stands alone.
    """
    labels = row.get("labels") or []
    found = [sentence for label, sentence in _DOUBTS.items() if label in labels]
    unchecked = suspected_cuts(row.get("readings") or {}) == UNCHECKED
    return found or ([_NOT_CHECKED] if unchecked else [])


def warnings_of(row: Mapping) -> list[str]:
    """What a look must repeat: a doubt about the run is a doubt about everything read from it."""
    faults = kept_faults(row.get("readings") or {})
    return [*script_doubts(row), *([faults] if faults else [])]


def said_of(row: Mapping) -> list[str]:
    """What stands after the first line of a look at one run, for a look that builds its own."""
    return [*warnings_of(row), *filter(None, [row_contracts(row)])]


def headlines(*recs: Recorded) -> list[str]:
    """The headline of each run, and the sentence on contracts once for all of them."""
    contracts = next(filter(None, (row_contracts(rec.row) for rec in recs)), "")
    lines = [" ".join([rec.first_line(), *warnings_of(rec.row)]) for rec in recs]
    return [*lines, contracts] if contracts else lines


def run_number(run: object) -> int:
    """The number of a run, given as 2, 2.0, "2" or a whole number from a table.

    A table holds a run number as 2.0, and the assistant often sends it as text.
    """
    if isinstance(run, str) and run.isdecimal():
        return int(run)
    if isinstance(run, Real) and not isinstance(run, bool) and run % 1 == 0:
        return int(run)
    raise RecordedError("run= takes the number of a run, such as 2.")


def find_row(run: int) -> dict:
    """The ledger row of run `run`, of any kind; `run_number` says which forms are read."""
    try:
        rows = read_rows()
    except LedgerError as error:
        raise RecordedError(str(error)) from None
    if not rows:
        raise RecordedError("No run is recorded yet. Test an idea first, then ask again.")
    number = run_number(run)
    if not 1 <= number <= len(rows):
        raise RecordedError(f"There is no run {number}. The newest run is {len(rows)}.")
    return rows[number - 1]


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

    1.0 is the whole account. The closed equity is the capital, plus the profit of every trade that
    had left by then, in the engine's order on one bar, plus the interest on idle cash earned by
    then, which `with_interest` puts on each trade. The value comes from the profit in money and in
    percent, so it is nan for a trade of exactly zero profit.
    """
    trades = result["trades"]
    entered = np.array([t["entry_ts"] for t in trades])
    left = np.array([t["exit_ts"] for t in trades])
    gains = np.array([t["pnl"] or 0.0 for t in trades])
    sizes = np.full(len(trades), np.nan)
    for k, trade in enumerate(trades):
        opened = entered[k]
        gone = (left < opened) | ((left == opened) & (entered < opened))
        closed = float(result["capital"]) + float(gains[gone].sum()) + trade.get("interest", 0.0)
        if trade["pnl"] and trade["pnl_pct"] and closed > 0:
            sizes[k] = trade["pnl"] * 100.0 / trade["pnl_pct"] / closed
    return sizes


def _bars(row: Mapping) -> pd.DataFrame:
    missing = RecordedError(
        f"The stored bars of run {row['run_index']} are missing or damaged. "
        "Run the test again, then use the new run's number."
    )
    entry = next((d for d in row.get("data") or [] if d.get("name") == "candles"), None)
    if entry is None:
        raise missing
    try:
        raw = load_data(entry["sha256"])
    except RunStoreError:
        raise missing from None
    return pd.read_csv(BytesIO(raw), float_precision="round_trip")


def _stored_trade(trade: Mapping, ts: np.ndarray) -> Trade:
    """A stored trade as the accounting takes it, on the bars with these times."""
    fields = ("entry_ts", "exit_ts", "direction", "entry_price", "exit_price", "bars_held")
    made = Trade(**{k: trade[k] for k in fields}, qty=trade["qty"] or 0.0, pnl=0.0, pnl_pct=0.0)
    entry_i, exit_i = np.searchsorted(ts, [trade["entry_ts"], trade["exit_ts"]])
    made._entry_i, made._exit_i = int(entry_i), int(exit_i)  # type: ignore[attr-defined]
    return made


def with_interest(row: Mapping, result: dict) -> dict:
    """The stored result, with the interest on idle cash earned by each entry on its trade.

    Interest belongs to no trade, and the result does not hold it by day. So the stored trades are
    booked twice at their stored sizes, with the rate and without it: the two equity lines differ
    by the interest alone. A run without such interest comes back as it is.
    """
    if not (row.get("readings") or {}).get("alphaCashInterest") or not result["ts"]:
        return result
    bars = _bars(row)
    # A script may drop bars. The result names the bars it kept, all but the first of them, and
    # none after the account was gone.
    ts, known = bars["ts"], result["ts"]
    first = ts[ts < known[0]].max()
    bars = bars[ts.isin(known) | (ts == first) | (ts > known[-1])].reset_index(drop=True)
    times = bars["ts"].to_numpy(dtype="int64")
    side_rate = float((row.get("costs") or {}).get("pct") or 0.0) / 100

    def line(frame: pd.DataFrame) -> np.ndarray:
        trades = [_stored_trade(trade, times) for trade in result["trades"]]
        booked = account(trades, frame, float(result["capital"]), side_rate)
        return np.array([equity for _, equity in booked.equity_curve])

    earned = line(bars) - line(bars.drop(columns="cash_rate"))
    at = np.searchsorted(times, [trade["entry_ts"] for trade in result["trades"]])
    trades = [
        {**trade, "interest": float(earned[k])}
        for trade, k in zip(result["trades"], at, strict=True)
    ]
    return {**result, "trades": trades}


def load_run(run: int) -> Recorded:
    """The recorded backtest `run` (or a Monte Carlo's base run) with everything it used."""
    row = find_row(run)
    if reason := _why_not(row):
        raise RecordedError(reason)
    try:
        script = load_script(row["script_sha256"])
        result = with_interest(row, load_result(row["result_sha256"] or ""))
        side = {d["name"]: d["sha256"] for d in row["data"] if d["name"] != "candles"}
        for sha in side.values():
            load_data(sha)
    except RunStoreError as error:
        raise RecordedError(str(error)) from None
    files = {name: str(data_path(sha)) for name, sha in side.items()}
    return Recorded(row, script, _bars(row), files, result)


def _guarded[T](work: Callable[[], T]) -> T:
    try:
        return work()
    except FAILURES as error:
        raise RecordedError(f"The script did not finish: {error}") from None


def raw_trades(
    rec: Recorded,
    *,
    params: Mapping | None = None,
    bars: pd.DataFrame | None = None,
    seconds: float | None = None,
) -> tuple[list[Trade], pd.DataFrame]:
    """The script's trades before the accounting, and the bars their bar numbers count.

    `qty` is nan where the script gave none. A script may drop rows from its frame, so book the
    trades on the frame returned here and never on `rec.bars`. `engine.accounting.account` writes
    sizes and profits onto the trades it is given: hand it `copy.copy` of each trade when the same
    trades are booked more than once. `seconds` stops a script that runs longer; without it the
    engine's own limit holds.
    """
    from alpha_terminal.engine.runner import AlphaEngine

    frame = (rec.bars if bars is None else bars).copy()

    def work() -> tuple[list[Trade], pd.DataFrame]:
        engine = AlphaEngine()
        with call("look"):
            datasets = PythonRunner._load_datasets(rec.files)
            used = dict(rec.params if params is None else params)
            limit = _DEFAULT_TIMEOUT if seconds is None else seconds
            raw, _ = engine._execute(rec.script, frame, used, datasets, limit)
            return PythonRunner._normalize(engine, raw, frame), frame.reset_index(drop=True)

    return _guarded(work)


def rerun(
    rec: Recorded,
    *,
    params: Mapping | None = None,
    bars: pd.DataFrame | None = None,
    cost_pct: float | None = None,
    seconds: float | None = None,
) -> Rerun:
    """The same script once more through our engine, as inner work: no ledger row, no new try.

    `seconds` stops a script that runs longer; without it the engine's own limit holds.
    """
    from alpha_terminal.engine.runner import AlphaEngine

    options = {
        "params": dict(rec.params if params is None else params),
        "commission_pct": rec.cost_pct if cost_pct is None else cost_pct,
        "capital": rec.capital,
        "timeout": seconds,
    }
    frame = (rec.bars if bars is None else bars).copy()

    def work() -> Rerun:
        # `call` first: a run inside it is an inner run, which is not cleaned again, not checked
        # for look-ahead and not recorded.
        with call("look"):
            got = AlphaEngine().run(rec.script, frame, *rec.market, options, rec.files)
        equity = np.array([e for _, e in got.equity_curve], dtype="float64")
        returns = returns_of(equity)
        ts = np.array([t for t, _ in got.equity_curve], dtype="int64")
        return Rerun(ts, equity, returns, got.trades, sharpe_per_bar(returns))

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
    look_key = sha256(key.encode()).hexdigest()
    index, problem, repeat = write_look(
        {
            **{k: row.get(k) for k in (*kept, "bars_per_year", "data", "costs")},
            "source": "look",
            "kind": "look",
            "look": name,
            "look_key": look_key,
            "settings_key": run_settings_key(name, row, **settings),
            "options": {"run": row["run_index"], **settings},
            "variants": variants,
            "variant_sharpes": list(sharpes),
            "readings": {},
            "labels": [v for v in row.get("labels") or [] if v != "error"],
            "error": None,
            "family": None,
        }
    )
    if problem:
        return problem
    if not variants:
        return repeat.before(
            f"Recorded as run {index}; it adds no try, because it chooses nothing."
        )
    tries = "1 try" if variants == 1 else f"{variants} tries"
    return repeat.counted(index, f"Recorded as run {index}; it adds {tries} on this market.")
