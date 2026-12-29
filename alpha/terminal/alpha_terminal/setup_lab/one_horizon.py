"""One rule read at one horizon, which `when_it_works` and `compare_setup` both start from.

It stands apart from `study.py` because neither of them needs the table of all horizons. From here
on `match_bars` holds the matches that count at this one horizon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.setup_lab.ahead import Rule
from alpha_terminal.setup_lab.controls import kept_matches
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.study import (
    complete_returns,
    forward_returns,
    match_spans,
    read_matches,
    too_few_bars,
)


@dataclass(frozen=True)
class OneHorizon:
    """One rule read at one horizon: what `when_it_works` and `compare_setup` both start from."""

    usable: tuple[Any, Any]  # the positions and returns of every bar with a complete horizon
    complete: np.ndarray  # the matches with a complete horizon
    own: np.ndarray  # what each of them returned
    facts: dict  # the part of the result's data that both share


def read_one_horizon(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int,
    horizon: int,
    commission_pct: float | None,
    seed: int,
    purpose: str,
) -> OneHorizon | str:
    """Read the setup, or say in one sentence why there is nothing to `purpose`."""
    if warmup < 0 or horizon < 1:
        raise SetupLabError("warmup must be 0 or more and horizon 1 or more.")
    if len(df) <= warmup + horizon:
        return too_few_bars(symbol, len(df), warmup, horizon)
    facts = read_matches(df, rule, symbol, warmup, warmup, commission_pct, seed)
    facts["match_bars"] = kept_matches(facts["match_bars"], facts["counted"], horizon)
    usable = forward_returns(df, warmup, horizon, facts["commission_pct"])
    if not facts["match_bars"]:
        return f"The rule matched no bar of {symbol}, so there is nothing to {purpose}."
    complete, own = complete_returns(facts["match_bars"], usable)
    if not len(complete):
        return f"No match of {symbol} has {horizon} bars after it yet."
    ts = df["ts"].to_numpy(dtype=np.int64)
    facts["notes"] += data_flags(df, match_spans(ts, facts["match_bars"], [horizon]))[1]
    if sentence := contract_note(symbol, df):
        facts["notes"].append(sentence)
    return OneHorizon(usable, complete, own, facts | {"horizon": horizon})
