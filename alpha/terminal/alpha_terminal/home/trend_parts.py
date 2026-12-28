"""The trend forecast of Home, taken apart: what each of its speeds says and adds.

Why it is built this way: six speeds that agree look like six reasons, but they read one price
series, so most of what they say is the same. The parts are those of `home.trend` itself, not a
copy: their mean is the number Home shows. Beside them stand two figures from the correlation of
the parts up to that day: how many separate signals they behave like, and the multiplier that would
bring the average forecast back to its usual size (Carver, Systematic Trading, 2015: one over the
square root of w'Rw, correlations below 0 counted as 0, at most 2.5). Home uses 1.0; the estimated
one is shown beside it and changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.home.trend import (
    FDM,
    FORECAST_CAP,
    FORECAST_SCALARS,
    SPEEDS,
    WARMUP_BARS,
    combined_forecast,
    ewmac_forecast,
    robust_vol,
)

MULTIPLIER_CAP = 2.5


@dataclass(frozen=True)
class Parts:
    day: pd.Timestamp
    table: pd.DataFrame  # one row a speed: gap, scale, before_cap, forecast, weight, adds
    forecast: float  # the number Home shows
    multiplier: float  # the one Home uses
    estimated: float  # the one the correlations up to this day would give
    separate: float  # the parts behave like this many separate signals
    capped_days: pd.Series  # by speed: share of days on which the cap cut the forecast


def multiplier(corr: np.ndarray, weight: np.ndarray) -> float:
    """1 for parts that say the same; more, the less they have in common."""
    near = np.clip(np.nan_to_num(corr, nan=1.0), 0.0, 1.0)
    return float(min(1 / np.sqrt(weight @ near @ weight), MULTIPLIER_CAP))


def separate(corr: np.ndarray) -> float:
    """One over the mean of all squared correlations, the diagonal included."""
    return float(1 / np.mean(np.nan_to_num(corr, nan=1.0) ** 2))


def parts(close: pd.Series) -> Parts | None:
    """The parts at the last bar of `close`; `None` with fewer than `WARMUP_BARS` bars."""
    if len(close) < WARMUP_BARS:
        return None
    risk, weight = robust_vol(close.diff()).ffill(), 1 / len(SPEEDS)
    names = [f"{fast}/{slow}" for fast, slow in SPEEDS]
    forecasts = pd.concat([ewmac_forecast(close, *speed) for speed in SPEEDS], axis=1, keys=names)
    rows = {}
    for name, (fast, slow) in zip(names, SPEEDS, strict=True):
        quick, steady = (close.ewm(span=span, min_periods=1).mean() for span in (fast, slow))
        value = float(((quick - steady) / risk).iloc[-1])
        shown = float(forecasts[name].iloc[-1])
        rows[name] = {
            "gap": value,
            "scale": FORECAST_SCALARS[(fast, slow)],
            "before_cap": value * FORECAST_SCALARS[(fast, slow)],
            "forecast": shown,
            "weight": weight,
            "adds": shown * weight * FDM,
        }
    known = forecasts.iloc[WARMUP_BARS - 1 :]
    corr = known.corr().to_numpy() if len(known) > 2 else np.ones((len(SPEEDS), len(SPEEDS)))
    return Parts(
        day=close.index[-1],
        table=pd.DataFrame.from_dict(rows, orient="index"),
        forecast=float(combined_forecast(close).iloc[-1]),
        multiplier=FDM,
        estimated=multiplier(corr, np.full(len(SPEEDS), weight)),
        separate=separate(corr),
        capped_days=(known.abs() >= FORECAST_CAP).mean(),
    )
