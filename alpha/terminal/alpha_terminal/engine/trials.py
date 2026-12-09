"""How many tries a result is part of, and its Sharpe read against that many tries.

One good-looking backtest after twenty tries on the same market is luck more often than not, and
the ledger holds every look. A result therefore counts its own variants plus every earlier look at
its market, and reads its Sharpe against the best Sharpe that many no-skill tries would show
(Bailey and López de Prado, from the carried `alpha_validation.dsr`). The count is by script and
market only, with no grouping of scripts into idea families, and each identical script, data and
options combination counts once: running the same look again is not a new try.

A look the engine labelled look-ahead suspected still counts as a try, but its Sharpe does not
set the spread of tries: a Sharpe that reads future bars is not a no-skill try.

These are readings. Nothing here refuses or withholds a result, and the carried code's yes-or-no
field is never read: only the three numbers are.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

import numpy as np

from alpha_core import DataError
from alpha_terminal.engine.state import note
from alpha_validation.dsr import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe_ratio

SUSPECT = "lookahead-suspected"
TRIAL_NOTE = "lower bound: earlier ALPHA tests are not counted yet"
# The options that change the strategy's returns. Monte Carlo draws, folds and the like do not.
LOOK_OPTIONS = ("from", "to", "params", "commission_pct", "capital")


def look_key(script_hash: str, data_hashes: Sequence[str], options: Mapping) -> str:
    """One identity per look: the same script, data and options are the same try."""
    shown = {k: options.get(k) for k in LOOK_OPTIONS if options.get(k) is not None}
    if "capital" not in shown and options.get("initial_capital") is not None:
        shown["capital"] = options["initial_capital"]  # their engine's other name for it
    # `default=str`: an option JSON cannot hold (a date) is still a stable identity by its text.
    return json.dumps(
        {"script": script_hash, "data": list(data_hashes), "options": shown},
        sort_keys=True,
        default=str,
    )


def earlier_looks(rows: list[dict], market: str, own_key: str) -> tuple[int, list[float], int]:
    """The earlier looks at this market: all their tries, the Sharpes of the clean ones, and the
    tries of the looks labelled look-ahead suspected (counted in the first, left out of the second).
    """
    seen: set[str | None] = set()
    variants = suspect = 0
    sharpes: list[float] = []
    for row in rows:
        key = row.get("look_key")
        if row.get("market") != market or "error" in row.get("labels", []):
            continue
        if key == own_key or key in seen:
            continue
        seen.add(key)
        variants += row.get("variants", 0)
        if SUSPECT in row.get("labels", []):
            suspect += row.get("variants", 0)
        else:
            sharpes.extend(row.get("variant_sharpes", []))
    return variants, sharpes, suspect


def _suspect_note(n: int) -> str:
    if n == 1:
        return (
            "1 earlier try at this market is labelled look-ahead suspected. "
            "It counts as a try; its Sharpe is left out of the spread of tries."
        )
    return (
        f"{n} earlier tries at this market are labelled look-ahead suspected. "
        "They count as tries; their Sharpes are left out of the spread of tries."
    )


def _spread_without_suspects(returns: np.ndarray, clean: list[float], suspect: int) -> tuple:
    """The readings when suspect tries count but their Sharpes do not set the spread."""
    variance = float(np.var(clean, ddof=1)) if len(clean) >= 2 else 0.0
    expected_max = expected_max_sharpe(variance, len(clean) + suspect)
    deflated = probabilistic_sharpe_ratio(returns, benchmark_sr=expected_max)
    return deflated, probabilistic_sharpe_ratio(returns), expected_max


def trial_readings(
    returns: np.ndarray,
    own_sharpes: list[float],
    variants: int,
    rows: list[dict],
    market: str,
    own_key: str,
) -> dict:
    earlier, sharpes, suspect = earlier_looks(rows, market, own_key)
    trial_sharpes = sharpes + own_sharpes
    if suspect:
        note(_suspect_note(suspect))
    try:
        if suspect:
            deflated, probable, expected_max = _spread_without_suspects(
                returns, trial_sharpes, suspect
            )
        else:
            if len(trial_sharpes) >= 2:
                found = deflated_sharpe(returns, trial_sharpes=trial_sharpes)
            else:
                found = deflated_sharpe(returns)
            deflated, probable, expected_max = found.dsr, found.psr, found.expected_max_sharpe
        if not all(math.isfinite(v) for v in (deflated, probable, expected_max)):
            # Returns equal but for rounding make the carried moments nan without raising.
            raise DataError("the returns are too nearly equal to measure their shape")
    except DataError as error:
        note(f"Deflated Sharpe is not defined for this run ({error}); it is shown as 0.")
        deflated = probable = expected_max = 0.0
    return {
        "alphaTrialCount": variants + earlier,
        "alphaTrialCountNote": TRIAL_NOTE,
        "alphaEarlierLooks": earlier,
        "alphaDeflatedSharpe": deflated,
        "alphaProbSharpePositive": probable,
        "alphaExpectedMaxSharpe": expected_max,  # per bar, not annualised
    }
