"""The ledger row of one outside call, and the rule that a ledger failure never stops a result.

Kept apart from the runner because it is a different job: the runner runs the script and does the
sums; this builds the row from the call's state and the answer, stores the data copies, and either
numbers the answer (`alphaRunId`) or says loudly that it was not recorded. The row of an error
call has no answer to mark, so a ledger failure there is dropped and the caller raises its
own error.

It also reads the ledger for the earlier looks at the answer's market, puts the trial readings on
the answer before the row is written (so the row keeps them), names an earlier run of the same
test, and writes their tested-run record.
The price jumps and holes of the bars, the sentence on dividends, and the one on a script that names
another market than the tested one, go on the answer at the same point, for the same reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lse_terminal.backtest.contract import (
    BacktestError,
    BacktestResult,
    parse_run_pin,
    run_pin_hash,
)

from alpha_core import DataError
from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION, checks, run_store
from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.datastore import store_frame
from alpha_terminal.engine.ledger import LedgerError, append_row, market_key, read_rows, tested_on
from alpha_terminal.engine.looks import not_recorded
from alpha_terminal.engine.repeats import repeated_trades
from alpha_terminal.engine.state import CallState, note
from alpha_terminal.engine.stats import measured_bars_per_year
from alpha_terminal.engine.tested_runs import record_tested_run
from alpha_terminal.engine.trials import look_key, repeated_run, trial_readings
from alpha_terminal.paths import state_dir

# The options that change a number; the row keeps these and no others.
ROW_OPTIONS = (
    "from",
    "to",
    "params",
    "commission_pct",
    "capital",
    "runs",
    "seed",
    "folds",
    "train",
    "metric",
    "permutations",
)
NO_RANGE_NOTE = (
    "The Sharpe range is not computed: fewer than three returns, or returns that do not vary. "
    "It is shown as not defined."
)
NOT_DAILY = "These bars are not daily, so they were not checked for price jumps and gaps."
ROW_RESULT_KEYS = ("sharpeRatio", "totalTrades", "maxDrawdownPct", "profitFactor")


def flat(answer: BacktestResult | dict) -> dict:
    """The flat readings of an answer, as the dict that holds them."""
    return answer.stats if not isinstance(answer, dict) else answer


def _row_readings(answer: BacktestResult | dict) -> dict:
    shown = flat(answer)
    keys = [k for k in shown if k.startswith("alpha")] + list(ROW_RESULT_KEYS)
    found = {k: shown[k] for k in keys if k in shown}
    if not isinstance(answer, dict):
        found["netProfit"] = answer.net_profit
    elif "netProfit" in answer:
        found["netProfit"] = answer["netProfit"]
    return {k: v for k, v in found.items() if v is None or isinstance(v, str | int | float)}


def _other_line_note(pin: Mapping | None, symbol: str, timeframe: str) -> str:
    """The sentence on a script's line that names another market or timeframe than the tested one;
    empty when it names the same."""
    line = pin or {}
    named = market_key(line.get("symbol") or symbol, line.get("timeframe") or timeframe)
    if named.upper() == market_key(symbol, timeframe).upper():
        return ""
    names = " ".join(filter(None, (line.get("symbol"), line.get("timeframe"))))
    ran = " ".join(filter(None, (symbol, timeframe)))
    return f"The script's first lines name {names}, but this test ran on {ran}."


def _row_options(options: Mapping) -> dict:
    kept = {k: options[k] for k in ROW_OPTIONS if options.get(k) is not None}
    if "capital" not in kept and options.get("initial_capital") is not None:
        kept["capital"] = options["initial_capital"]
    return kept


def _stored_data(state: CallState) -> list[dict]:
    frames = [] if state.fed_candles is None else [("candles", state.fed_candles)]
    frames += sorted(state.fed_datasets.items())
    try:
        return [store_frame(name, frame) for name, frame in frames]
    except OSError as error:
        raise LedgerError(
            f"The copy of the run's data cannot be stored in {state_dir() / 'data'}: {error}. "
            "No run is recorded until it can."
        ) from None


def _labels(state: CallState, error: BacktestError | None) -> list[str]:
    on = state.cost.get("alphaCostsOn")
    labels = ["costs-off"] if on == 0 else []
    if state.fills_flagged:
        labels.append("fills-outside-bar")
    if state.lookahead_flagged:
        labels.append("lookahead-suspected")
    return labels + (["error"] if error else [])


def _row(
    state: CallState,
    *,
    kind: str,
    script: str,
    symbol: str,
    timeframe: str,
    market: str,
    options: Mapping,
    answer: BacktestResult | dict | None,
    error: BacktestError | None,
    data: list[dict],
    key: str,
) -> dict[str, Any]:
    try:
        script_sha = run_store.store_script(script)
        keep = error is None and state.stored_result is not None
        result_sha = run_store.store_result(state.stored_result) if keep else None
    except OSError as problem:
        raise LedgerError(f"The run's script or result could not be stored ({problem})") from None
    readings: dict = {}
    if answer is not None:
        shown = flat(answer)
        shown["alphaScriptHash"] = run_pin_hash(script)
        shown["alphaDataHash"] = data[0]["sha256"][:16] if data else ""
        readings = _row_readings(answer)
    cost = state.cost
    candles = state.fed_candles
    per_year = measured_bars_per_year(candles["ts"].to_numpy()) if candles is not None else None
    return {
        "source": "engine",
        "kind": kind,
        "engine": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "script_hash": run_pin_hash(script),
        "script_sha256": script_sha,
        "result_sha256": result_sha,
        "look_key": key,
        "pin": parse_run_pin(script),
        "symbol": symbol,
        "timeframe": timeframe,
        "market": market,
        "bars_from": state.bars_from,
        "bars_to": state.bars_to,
        "bar_count": state.bar_count,
        "bars_per_year": per_year,
        "data": data,
        "options": _row_options(options),
        "trade_count": len(state.stored_result["trades"]) if keep else None,
        "costs": {
            "on": bool(cost["alphaCostsOn"]) if cost else None,
            "pct": cost.get("alphaCostPct"),
            "from": cost.get("alphaCostFrom"),
            "total": cost.get("alphaCostTotal"),
        },
        "variants": 0 if error else state.variants,
        "variant_sharpes": [] if error else state.variant_sharpes,
        "readings": readings,
        "labels": _labels(state, error),
        "error": str(error) if error else None,
        "family": None,
    }


def _sharpe_range(state: CallState) -> dict:
    """The range of the Sharpe the answer shows; None and None, with a note why, when none.

    A walk-forward shows the Sharpe of its joined test returns, so its range is read from them and
    not from the best variant, which was chosen with hindsight.
    """
    returns = state.returns if state.oos_returns is None else state.oos_returns
    candles = state.fed_candles
    per_year = measured_bars_per_year(candles["ts"].to_numpy()) if candles is not None else None
    found: tuple[float, float] | None = None
    if not per_year or len(returns) < 3:
        note(NO_RANGE_NOTE)
    elif len(returns) > checks.SHARPE_INTERVAL_MAX_BARS:
        note(
            f"The Sharpe range is not computed above {checks.SHARPE_INTERVAL_MAX_BARS:,} returns "
            "(its cost grows with the square of the length). It is shown as not defined."
        )
    else:
        try:
            found = checks.sharpe_interval(returns, per_year)
        except DataError as error:
            note(f"The Sharpe range is not computed ({error}); it is shown as not defined.")
        else:
            if found is None:
                note(NO_RANGE_NOTE)
    low, high = found or (None, None)
    return {"alphaSharpeLow": low, "alphaSharpeHigh": high}


def _add_data_flags(state: CallState, answer: BacktestResult | dict) -> None:
    """Name the price jumps and the holes of the bars the test used, or say that bars which are not
    daily were not checked."""
    # The cleaner judged the whole series, so a from/to window of a few bars around a weekend still
    # counts as daily.
    if state.fed_candles is None:
        return
    if not state.daily:
        note(NOT_DAILY)
        return
    trades = (state.stored_result or {}).get("trades", [])
    counts, sentences = data_flags(
        state.fed_candles, [(trade["entry_ts"], trade["exit_ts"]) for trade in trades]
    )
    flat(answer).update(counts)
    for sentence in sentences:
        note(sentence)


def _add_trials(
    state: CallState, answer: BacktestResult | dict, own_key: str, asked: Mapping[str, Any]
) -> None:
    """Put the trial readings on the answer, and name an earlier run of the same test.

    `asked` says what was tested, with the names of a ledger row.
    """
    result = state.stored_result or {"trades": []}
    own = {
        **asked,
        "costs": {"pct": state.cost.get("alphaCostPct")},
        "result_sha256": run_store.result_hash(result),
        "trade_count": len(result["trades"]),
        "bars_from": state.bars_from,
        "bars_to": state.bars_to,
        "variants": state.variants,
        "variant_sharpes": state.variant_sharpes,
    }
    try:
        rows = read_rows()
    except LedgerError:
        # The write that follows fails the same way and says so; the count then only misses
        # earlier looks, which its note already allows.
        rows = []
    readings = trial_readings(
        state.returns,
        state.variant_sharpes,
        state.variants,
        rows,
        asked["market"],
        own_key,
        own,
    )
    shown = flat(answer)
    shown.update(readings)
    shown.update(_sharpe_range(state))
    run, said = repeated_run(rows, own)
    if not run:
        run, said = repeated_trades(rows, own, result["trades"])
    if run:
        shown["alphaRepeatOfRun"] = run
        note(said)
    shown["alphaNotes"] = "; ".join(state.notes)


def _record_tested(
    state: CallState, answer: BacktestResult | dict, script: str, symbol: str, timeframe: str
) -> None:
    """Their stamp finds the run that tested a script by this record."""
    if not symbol or isinstance(answer, dict):
        return
    try:
        record_tested_run(
            run_pin_hash(script),
            symbol,
            timeframe or None,
            answer.stats["totalTrades"],
            answer.net_profit,
        )
    except OSError as problem:
        state.notes.append(
            f"The tested-run record could not be written: {problem}. "
            "The To strategy IDE button will not add this run's line to the script."
        )
        answer.stats["alphaNotes"] = "; ".join(state.notes)


def record(
    state: CallState,
    *,
    kind: str,
    script: str,
    symbol: str,
    timeframe: str,
    options: Mapping,
    answer: BacktestResult | dict | None,
    error: BacktestError | None,
) -> None:
    """Write the call's one row. A ledger that fails never stops the call or its result."""
    problem: LedgerError | None = None
    try:
        data = _stored_data(state)
    except LedgerError as failure:
        data, problem = [], failure
    key = look_key(run_pin_hash(script), [d["sha256"] for d in data], options)
    pin = parse_run_pin(script)
    tested, frame = tested_on({"pin": pin, "symbol": symbol, "timeframe": timeframe})
    market = market_key(tested or "UNKNOWN", frame)
    if answer is not None:
        # Before the trials: they write the notes on the answer.
        _add_data_flags(state, answer)
        if sentence := _other_line_note(pin, tested, frame):
            note(sentence)
        bars = (state.fed_candles, state.data_source)
        if sentence := dividend_note(tested, *bars) or contract_note(tested, *bars):
            note(sentence)
        asked = {
            "kind": kind,
            "script_hash": run_pin_hash(script),
            "market": market,
            "options": _row_options(options),
        }
        _add_trials(state, answer, key, asked)
    row: dict = {}
    if problem is None:
        try:
            row = append_row(
                _row(
                    state,
                    kind=kind,
                    script=script,
                    symbol=symbol,
                    timeframe=timeframe,
                    market=market,
                    options=options,
                    answer=answer,
                    error=error,
                    data=data,
                    key=key,
                )
            )
        except LedgerError as failure:
            problem = failure
    if problem is not None:
        if answer is not None:
            state.notes.insert(0, not_recorded(problem))
            shown = flat(answer)
            shown["alphaNotes"] = "; ".join(state.notes)
            shown["alphaRunId"] = 0
        return
    if answer is not None:
        flat(answer)["alphaRunId"] = row["run_index"]
        if kind == "run":
            _record_tested(state, answer, script, tested, frame)
