"""One ranking question across many markets: do the top ones beat the bottom ones next week?

The caller writes a factor, the only part that differs between questions; this module reads the
bars library, runs the maths of `panel_stats`, reruns the factor on shorter panels to flag one that
reads later days, and records the look in the run ledger like every other test. It is built as one
call that returns a short text, because the assistant reaches it through `run_python`. Every problem
it finds is a sentence on the result; nothing is withheld.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from alpha_terminal.engine import costs, state, trials
from alpha_terminal.engine.data_flags import fault_lines, panel_faults
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.marks import ranking_answers
from alpha_terminal.engine.stats import measured_bars_per_year
from alpha_terminal.engine.trials import look_key, trial_readings
from alpha_terminal.markets.universe import DAILY, SMALL
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.research import bars_store, panel_coins, panel_stats
from alpha_terminal.research.market_lists import first_list_day
from alpha_terminal.research.panel_report import WIDE, notes_of, readings_of, text_of
from alpha_terminal.research.panel_rows import error_row, ledger_rows, record_result
from alpha_terminal.research.small_stocks import second_cost_readings

COMMISSION_PCT = costs.DEFAULT_COMMISSION_PCT
CUT_FRACTIONS = (0.2, 0.9)
CUT_COUNT = 5
CHECK_SKIP_SECONDS = 20.0
_EPOCH = pd.Timestamp("1970-01-01")


class PanelTestError(RuntimeError):
    """The reading cannot be made; the message says what to change."""


def panel_test(
    factor: Callable | pd.DataFrame,
    *,
    name: str,
    horizon: int = 5,
    asset_class: str = "stock",
    panel: object = None,
    source: str | None = None,
    lookahead: tuple[int, int, int] | None = None,
) -> dict:
    """Rank by `factor` each `horizon` days and read the thirds; returns readings, text, runId and
    the faults of the bars.

    `asset_class="crypto-wide"` also ranks the coins that left Binance, and shows what they change.
    """
    started = time.monotonic()
    check_arguments(factor, name, horizon, lookahead)
    wide = asset_class == WIDE
    if panel is None:
        panel = read_panel(asset_class)
    call = call_facts(panel, factor, name, horizon, asset_class, source)
    values, first_seconds = first_run(factor, panel, blank_row(call))
    call["look_key"] = values_key(call["look_key"], values)
    call["answers"] = ranking_answers(values)

    fwd = panel_stats.forward_returns(panel.open, horizon, panel.close if wide else None)
    rows = panel_stats.rebalance_rows(values, horizon)
    table, skipped = panel_stats.period_table(values, fwd, rows)
    net = panel_stats.with_costs(table, COMMISSION_PCT)
    per_year = call["bars_per_year"] / horizon
    whole = panel_stats.summarise(net, per_year)
    earlier, recent, split = panel_stats.split_tables(net)
    first_entry = net.index[0] if len(net) else None
    parts = {
        "Earlier": panel_stats.summarise(earlier, per_year),
        "Recent": panel_stats.summarise(recent, per_year),
    }

    looked, look_note = check_lookahead(factor, panel, values, first_seconds, lookahead)
    faults = panel_faults(panel.close)
    notes = notes_of(call, whole, skipped, look_note)
    notes += fault_lines(faults, call["markets"], with_names=not wide)
    readings = readings_of(call, whole, parts, per_year, skipped, first_entry, split, looked)
    if asset_class == SMALL:
        readings.update(second_cost_readings(table, per_year))
    # Less all markets: the rise of every market is in the top third's own return, and is no skill.
    own = [] if whole["spread_sharpe"] is None else [whole["spread_sharpe"]]
    more: list[str] = []
    if wide:
        coins = panel_coins.read_coins(panel, values, fwd, rows, horizon, per_year)
        readings.update(coins.readings)
        own += coins.sharpes
        notes += coins.notes
        more = coins.lines
    readings["alphaPanelSeconds"] = round(time.monotonic() - started, 1)
    found, trial_notes = _trials(net["spread_net"].to_numpy(), own, call)
    readings.update(found)
    notes += trial_notes
    readings["alphaNotes"] = "; ".join(notes)  # the row keeps the sentences too
    run_id = _record(call, readings, own, notes)
    readings["alphaNotes"] = "; ".join(notes)  # again: a failed write adds its own note
    readings["alphaRunId"] = run_id
    text = text_of(call, readings, notes, more)
    return {"readings": readings, "text": text, "runId": run_id, "faults": faults}


def read_panel(asset_class: str) -> object:
    """The daily bars of one group of markets, from the library or, for all coins, the files."""
    if asset_class == WIDE:
        return panel_coins.wide_panel()
    return bars_store.load_panel(asset_class=asset_class)


def check_arguments(factor: object, name: str, horizon: int, lookahead: object) -> None:
    if not isinstance(name, str) or not name:
        raise PanelTestError('Give the test a name: panel_test(factor, name="...").')
    if not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise PanelTestError("The horizon must be a whole number of days from 1 to 60.")
    if lookahead is None:
        return
    counts = isinstance(lookahead, tuple | list) and len(lookahead) == 3
    if not (
        isinstance(factor, pd.DataFrame)
        and counts
        and all(isinstance(v, int) and v >= 0 for v in lookahead)
    ):
        raise PanelTestError(
            "Give lookahead only with a factor table, as three whole numbers: "
            "checked, flags, errors."
        )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def script_hash(factor: object, name: str, source: str | None) -> str:
    if isinstance(source, str) and source:
        return _sha(source.encode())
    if not isinstance(factor, pd.DataFrame):
        try:
            return _sha(inspect.getsource(factor).encode())
        except (OSError, TypeError):
            pass
    return _sha(name.encode())


def values_key(code_key: str, *rankings: pd.DataFrame) -> str:
    """The look key of a call whose factors ran: `code_key` with their values in place of the code.

    One function can make many rankings, and one ranking can be written in many ways, so only the
    values say which try it is. `rankings` are what `first_run` returned, on the panel's own days.
    """
    look = json.loads(code_key)
    hashes = []
    for values in rankings:
        # Equal numbers can differ in their bits: 0 and -0, and the kinds of a missing value.
        plain = (values + 0.0).where(values.notna(), np.nan)
        hashes.append(_sha(pd.util.hash_pandas_object(plain, index=True).to_numpy().tobytes()))
    return look_key("+".join(hashes), look["data"], look["options"])


def panel_facts(panel: object) -> dict:
    """The span of the panel's days and the hash of its closes."""
    days = panel.close.index
    seconds = ((days - _EPOCH) // pd.Timedelta(seconds=1)).to_numpy()
    per_year = measured_bars_per_year(seconds)
    if len(days) < 2 or per_year is None:
        raise PanelTestError("The panel needs at least 2 days.")
    return {
        "days": len(days),
        "bars_from": int(seconds[0]),
        "bars_to": int(seconds[-1]),
        "bars_per_year": per_year,
        "data": _sha(pd.util.hash_pandas_object(panel.close, index=True).to_numpy().tobytes()),
    }


def call_facts(
    panel: object,
    factor: object,
    name: str,
    horizon: int,
    asset_class: str,
    source: str | None,
) -> dict:
    """What the readings, the row and the text all need to know about this call.

    The factor has not run yet, so the look key is that of its code; `values_key` replaces it.
    """
    days, markets = panel.close.index, len(panel.close.columns)
    if markets < panel_stats.MIN_MARKETS:
        raise PanelTestError(
            f"The panel holds {markets} markets; a rank needs at least {panel_stats.MIN_MARKETS}."
        )
    facts = panel_facts(panel)
    script, data = script_hash(factor, name, source), facts.pop("data")
    left = 0
    if asset_class == WIDE:
        if not hasattr(panel, "coins"):
            raise PanelTestError(
                f'The asset class "{WIDE}" needs the panel of all coins: leave `panel` out, '
                "or give wide_panel() from alpha_terminal.research.crypto_wide."
            )
        left = panel_coins.count_left(panel)
    options = {"params": {"horizon": horizon}, "commission_pct": COMMISSION_PCT}
    return {
        **facts,
        "name": name,
        "horizon": horizon,
        "asset_class": asset_class,
        "market": f"PANEL:{asset_class}|1d",
        "markets": markets,
        "left": left,
        "stopped": bars_store.count_stopped(panel.close),
        "variants": panel_coins.VARIANTS if asset_class == WIDE else 1,
        "first_list_day": first_list_day(SMALL if asset_class == SMALL else DAILY),
        "first": f"{days[0]:%Y-%m-%d}",
        "last": f"{days[-1]:%Y-%m-%d}",
        "script_hash": script,
        "data_hash": data[:16],
        "look_key": look_key(script, [data], options),
    }


def _as_values(made: object, panel: object) -> pd.DataFrame:
    """The factor's answer on the panel's own days and markets; infinity is a missing value."""
    if not isinstance(made, pd.DataFrame):
        raise PanelTestError(
            "The factor must return a DataFrame with days down and symbols across; "
            f"it returned {type(made).__name__}."
        )
    values = made.reindex(index=panel.close.index, columns=panel.close.columns).astype(float)
    return values.replace([np.inf, -np.inf], np.nan)


def first_run(
    factor: object, panel: object, row: dict, whose: str = ""
) -> tuple[pd.DataFrame, float]:
    """The factor's values and its seconds; an error is a row, and a sentence that begins `whose`.

    `row` is the ledger row to write if it fails, so that each call writes one of its own kind.
    With two factors in one call the sentence must say which of them to repair.
    """
    started = time.monotonic()
    try:
        if isinstance(factor, pd.DataFrame):
            return _as_values(factor, panel), 0.0
        made = factor(panel)
        seconds = time.monotonic() - started
        return _as_values(made, panel), seconds
    except PanelTestError as error:
        sentence = f"{whose}{error}"
        _record_error(row, sentence)
        raise PanelTestError(sentence) from error
    except RULE_ERRORS as error:
        sentence = f"{whose}The factor function failed: {type(error).__name__}: {error}."
        _record_error(row, sentence)
        raise PanelTestError(sentence) from error


def part_of(panel: object, days: object, names: object = slice(None)) -> object:
    """The same panel with some of its days, and of its markets, in every frame it has."""
    part = copy.copy(panel)
    for name, frame in vars(panel).items():
        if isinstance(frame, pd.DataFrame):
            object.__setattr__(part, name, frame.loc[days, names])
    return part


def _cut_runs(factor: Callable, panel: object, values: pd.DataFrame) -> tuple[dict, str]:
    """Rerun the factor with later days removed; earlier values must not move."""
    days = panel.close.index
    found = {"checked": 0, "flags": 0, "errors": 0}
    first_flag = ""
    positions = np.unique((np.linspace(*CUT_FRACTIONS, CUT_COUNT) * len(days)).astype(int))
    for position in positions:
        cut_date = days[position]
        cut = part_of(panel, slice(None, cut_date))
        try:
            again = _as_values(factor(cut), panel)
        except RULE_ERRORS:  # PanelTestError is a RuntimeError
            found["errors"] += 1
            continue
        found["checked"] += 1
        before, after = values.loc[:cut_date].to_numpy(), again.loc[:cut_date].to_numpy()
        if not np.allclose(before, after, rtol=1e-9, atol=0.0, equal_nan=True):
            found["flags"] += 1
            first_flag = first_flag or f"{cut_date:%Y-%m-%d}"
    return found, first_flag


def check_lookahead(
    factor: object,
    panel: object,
    values: pd.DataFrame,
    first_seconds: float,
    told: tuple[int, int, int] | None = None,
) -> tuple[dict, list[str]]:
    """The three look-ahead counts and the sentences that go with them."""
    nothing = {"checked": 0, "flags": 0, "errors": 0}
    flagged = ""
    if isinstance(factor, pd.DataFrame):
        if told is None:
            return nothing, [
                "Look-ahead was not checked: the factor came as a table, not as a function."
            ]
        found = dict(zip(nothing, told, strict=True))
        if found["flags"]:
            flagged = (
                "Look-ahead suspected: the caller's check found that factor values changed "
                "when later days were removed."
            )
    elif first_seconds > CHECK_SKIP_SECONDS:
        return nothing, ["The look-ahead check was skipped: the factor took more than 20 s."]
    else:
        found, day = _cut_runs(factor, panel, values)
        if found["flags"]:
            flagged = (
                f"Look-ahead suspected: factor values up to {day} changed "
                "when later days were removed."
            )
    notes = [flagged] if flagged else []
    if found["errors"]:
        notes.append(
            f"The factor raised an error on {found['errors']} of the cut panels, "
            "so those cuts were not compared."
        )
    return found, notes


def _at_horizon(row: dict, call: dict) -> dict:
    """The row with its Sharpes brought to this call's horizon.

    A Sharpe grows with the square root of its period, so that of a 60-day period is about 7.7
    times that of a 1-day period. Side by side as stored, the length would count as spread.
    """
    horizon = (row.get("options") or {}).get("horizon")
    if row.get("market") != call["market"] or not horizon:
        return row
    scale = math.sqrt(call["horizon"] / horizon)
    return {**row, "variant_sharpes": [v * scale for v in row.get("variant_sharpes", [])]}


def _trials(returns: np.ndarray, own: list[float], call: dict) -> tuple[dict, list[str]]:
    rows = [_at_horizon(row, call) for row in ledger_rows()]
    market, key = call["market"], call["look_key"]
    if len(returns) >= 2:
        with state.call("panel") as made:
            found = trial_readings(returns, own, call["variants"], rows, market, key)
        return found, made.notes
    earlier = trials.earlier_looks(rows, market, key)[0]
    found = {
        "alphaOwnTrialCount": call["variants"]
        + trials.earlier_looks(trials.own_rows(rows), market, key)[0],
        "alphaOwnDeflatedSharpe": None,
        "alphaTrialCount": call["variants"] + earlier,
        "alphaTrialCountNote": trials.TRIAL_NOTE,
        "alphaEarlierLooks": earlier,
        "alphaDeflatedSharpe": None,
        "alphaDeflatedLuckOnly": None,
        "alphaProbSharpePositive": None,
        "alphaExpectedMaxSharpe": None,
    }
    return found, []


def blank_row(call: dict) -> dict:
    """The error row of a panel call; a result row replaces its variants, readings and labels."""
    options = {k: call[k] for k in ("name", "horizon", "asset_class")}
    paid = {"on": True, "pct": COMMISSION_PCT, "from": "default", "total": None}
    return error_row(
        call.get("kind", "panel"), call, options | {"commission_pct": COMMISSION_PCT}, paid
    )


def _record_error(row: dict, sentence: str) -> None:
    # What it answers is left out: the caller raises the factor's own error.
    write_look({**row, "error": sentence})


def _record(call: dict, readings: dict, own: list[float], notes: list[str]) -> int:
    flags = readings["alphaPanelLookaheadFlags"]
    shown = {"sharpeRatio": readings["alphaPanelSharpe"], "alphaLookaheadFlags": flags}
    row = {
        **blank_row(call),
        "variants": call["variants"],
        "variant_sharpes": own,
        "readings": readings | shown,
        "labels": [trials.SUSPECT] if flags else [],
    }
    run_id, call["repeat"] = record_result(row, notes)
    return run_id
