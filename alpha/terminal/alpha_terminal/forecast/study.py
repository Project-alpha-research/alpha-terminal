"""`forecast(symbol, days=10)`: 30 sampled paths, their middle and 80% range, and how earlier
ranges did.

Why it is built this way: a range on a chart looks sure of itself. So the same model is also asked
on earlier days, `days` bars apart, with only the bars up to each day, and the text says how often
the real close then fell inside the range, beside a plain range made from the same bars without any
model. A range of 80% that holds near 80% of days is an honest width, not an edge.

The range is read from the paths at the (n+1)p position (numpy's "weibull"): with 30 paths the usual
position gives a range that holds only 75% of days even for a perfect model.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.forecast.report import render
from alpha_terminal.forecast.weights import hub_model, missing_sentence, weights_here
from alpha_terminal.lab import run_lab
from alpha_terminal.research.one_market import bars_until, market_bars, whole_bars
from alpha_terminal.research.reading import (
    ResearchError,
    bars_facts,
    look_key,
    record,
    whole,
)
from alpha_terminal.text import Reading
from alpha_validation.forecast_eval import rw_drift_end_returns

PATHS = 30
CONTEXT = 400  # bars the model reads; it can read 512, and the forecast days need room too
EARLIER_DAYS = 20
MIN_BARS = 60
MAX_DAYS = 60
LEVELS = (0.10, 0.50, 0.90)
PLAIN_DRAWS = 1000
# The makers do not say where the training data ends. The day their paper came out stands in for it.
TRAINED_UNTIL = int(datetime(2025, 8, 2, tzinfo=UTC).timestamp())
_GRACE = 60.0  # seconds to load the model and to finish the path that is under way


def forecast(
    symbol: str,
    days: int = 10,
    *,
    as_of: str | None = None,
    earlier: int = EARLIER_DAYS,
    seconds: int = 500,
    seed: int = 7,
    weights: str | Path | None = None,
    df: pd.DataFrame | None = None,
) -> Reading:
    """The next `days` bars of `symbol` as Kronos samples them, and its record on `earlier` days.

    `weights` is a folder with `model` and `tokenizer` inside, for another set of weights; "fake"
    is the test double, which is no model. `df` replaces the market's own bars.
    """
    days, earlier = whole(days, "days", 1, MAX_DAYS), whole(earlier, "earlier", 0)
    seconds, seed = whole(seconds, "seconds", 1), whole(seed, "seed", 0)
    model, name = _model(weights)
    bars = whole_bars(bars_until(market_bars(symbol) if df is None else df, as_of), symbol)
    if len(bars) < MIN_BARS:
        raise ResearchError(
            f"A forecast needs at least {MIN_BARS} daily bars; {symbol} has {len(bars)}."
        )
    asked = _days_asked(len(bars), days, earlier)
    payload = {
        "symbol": symbol,
        "bars": {c: bars[c].to_numpy(float) for c in bars.columns},
        "days_asked": asked,
        "days": days,
        "context": CONTEXT,
        "paths": PATHS,
        "seed": seed,
        "seconds": seconds,
        "model": model,
    }
    answer = run_lab("kronos_paths", payload, seconds + _GRACE)
    # An older fault moved no figure here, so only the bars that the model read are looked at.
    read = bars.iloc[max(0, min(answer["done"]) - CONTEXT + 1) :]
    data = {
        "symbol": symbol,
        **bars_facts(bars),
        "days": days,
        "model": name,
        "paths": PATHS,
        "context": min(CONTEXT, len(bars)),
        "bars_note": bars.attrs.get("note", ""),
        "bars_faults": data_flags(read, ())[1],
        "last_close": float(bars["close"].iloc[-1]),
        "dates": answer["dates"],
        "range": _range(answer["closes"][0]),
        "asked": len(asked) - 1,
        "skipped": len(answer["skipped"]),
        "seconds": answer["seconds"],
        "seed": seed,
    }
    data["record"] = _track_record(bars, answer["done"][1:], answer["closes"][1:], days, seed)
    data["trained_until"] = TRAINED_UNTIL if model["kind"] == "kronos" else 0
    options = {"days": days, "earlier": earlier, "seed": seed, "model": name}
    options["top_p"] = 1.0  # what the lab program uses; earlier rows were made with 0.9
    # Without `as_of` it asks about today, and that is another question on another day.
    known = {}
    if as_of is not None:
        known["settings_key"] = settings_key("forecast", market=symbol, as_of=as_of, **options)
    data["recorded"] = record(
        "forecast",
        symbol,
        bars_facts(bars),
        options,
        look_key(bars, options | {"symbol": symbol, "kind": "forecast"}),
        variants=1,
        **known,
    )
    return Reading(render(data), data)


def _model(weights: str | Path | None) -> tuple[dict, str]:
    if weights is None:
        if not weights_here():
            raise ResearchError(missing_sentence())
        return hub_model(), "Kronos-small"
    if weights == "fake":
        return {"kind": "fake"}, "the test double (random prices, not Kronos)"
    folder = Path(weights).resolve()
    parts = {name: str(folder / name) for name in ("model", "tokenizer")}
    for part in parts.values():
        if not (Path(part) / "config.json").exists():
            raise ResearchError(f"There are no weights in {part}.")
    local = {"model_revision": "local", "tokenizer_revision": "local", "cache": None}
    return {"kind": "kronos", **parts, **local}, f"Kronos code with the weights in {folder.name}"


def _days_asked(count: int, days: int, earlier: int) -> list[int]:
    """Today's bar first, then earlier bars `days` apart, the latest first.

    An earlier day needs all its next `days` closes, so the latest one is `days` bars back.
    """
    last = count - 1
    back = [last - days * step for step in range(1, earlier + 1)]
    return [last, *(at for at in back if at + 1 >= MIN_BARS)]


def _range(closes: np.ndarray) -> dict[str, list[float]]:
    low, middle, high = np.quantile(closes, LEVELS, axis=0, method="weibull")
    return {"low": low.tolist(), "middle": middle.tolist(), "high": high.tolist()}


def _plain_range(closes: np.ndarray, days: int, seed: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The 80% range of random prices with the drift and spread of the same bars, day by day."""
    returns = closes[1:] / closes[:-1] - 1
    ends = [
        rw_drift_end_returns(
            returns,
            horizon=step,
            n_samples=PLAIN_DRAWS,
            rng=np.random.default_rng([*seed, step]),
        )
        for step in range(1, days + 1)
    ]
    prices = closes[-1] * (1 + np.array(ends))
    low, high = np.quantile(prices, (LEVELS[0], LEVELS[2]), axis=1)
    return low, high


def _track_record(
    bars: pd.DataFrame, done: list[int], paths: np.ndarray, days: int, seed: int
) -> list[dict]:
    """One row for each earlier day, oldest first: which of its next closes fell inside."""
    close, ts = bars["close"].to_numpy(float), bars["ts"].to_numpy(dtype=np.int64)
    rows = []
    for at, sampled in zip(done, paths, strict=True):
        real = close[at + 1 : at + 1 + days]
        found = _range(sampled)
        low, high = np.array(found["low"]), np.array(found["high"])
        try:
            plain_low, plain_high = _plain_range(
                close[max(0, at - CONTEXT + 1) : at + 1], days, [seed, int(ts[at])]
            )
        except DataError as error:
            raise ResearchError(f"The plain range could not be worked out: {error}.") from None
        rows.append(
            {
                "ts": int(ts[at]),
                "inside": ((low <= real) & (real <= high)).tolist(),
                "plain_inside": ((plain_low <= real) & (real <= plain_high)).tolist(),
                "width": float((high[-1] - low[-1]) / close[at]),
                "plain_width": float((plain_high[-1] - plain_low[-1]) / close[at]),
            }
        )
    return sorted(rows, key=lambda row: row["ts"])
