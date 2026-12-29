"""What the research calls on daily bars share: figures as text, checked settings, the ledger row.

Why it is built this way: each call builds the same kind of ledger row and says how many tries it
counted, so both are here once. `write_look` writes the row, and a ledger that cannot be written
never withholds the result: the text says "Not recorded" instead.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from alpha_terminal.engine.looks import write_look


class ResearchError(ValueError):
    """The call cannot answer; the message is a plain sentence that says what to change."""


def pct(value: float | None, digits: int = 2) -> str:
    return "none" if value is None else f"{value * 100:+.{digits}f}%"


def price(value: float) -> str:
    """Six figures or every whole one, and never a power of ten: 0.0000170505, 2,762,204."""
    digits = max(0, 5 - math.floor(math.log10(value)))
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if digits else text


def whole(value: object, name: str, low: int, high: int | None = None) -> int:
    """A setting as a plain whole number; numpy's own and 20.0 count as one."""
    try:
        number = None if isinstance(value, bool) else int(value)
    except (TypeError, ValueError, OverflowError):
        number = None
    if number is None or number != value or number < low or (high is not None and number > high):
        span = f"of {low} or more" if high is None else f"from {low} to {high}"
        raise ResearchError(f"{name} must be a whole number {span}, not {value!r}.")
    return number


def bars_facts(df: pd.DataFrame) -> dict:
    return {
        "bars_from": int(df["ts"].iloc[0]),
        "bars_to": int(df["ts"].iloc[-1]),
        "bar_count": len(df),
    }


def look_key(df: pd.DataFrame, settings: dict) -> str:
    """One identity per look: the same bars and settings are the same try."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(df["ts"].to_numpy(dtype=np.int64).tobytes())
    digest.update(df["close"].to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


def record(kind: str, symbol: str, facts: dict, options: dict, key: str, **more: object) -> str:
    """Write the ledger row and say so; `variants` in `more` is how many tries the call counts, and
    `bars_note` what it says of the bars, so that the row can name a My Data file."""
    row = {
        "source": kind,
        "kind": kind,
        "symbol": symbol,
        "timeframe": "1d",
        "market": f"{symbol.upper()}|1d",
        **facts,
        "options": options,
        "costs": {},
        "variants": 0,
        "variant_sharpes": [],
        "labels": [],
        "error": None,
        "look_key": key,
        **more,
    }
    run, problem, repeat = write_look(row)
    if problem:
        return problem
    tries = row["variants"]
    if not tries:
        return repeat.before(f"Recorded as run {run}, not counted as a try.")
    counted = "1 try" if tries == 1 else f"{tries} tries"
    return repeat.counted(run, f"Recorded as run {run}, counted as {counted}.")
