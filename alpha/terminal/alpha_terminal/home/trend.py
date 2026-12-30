"""The trend reading: one combined forecast per market, and the share of markets in an uptrend.

Where each formula comes from (pysystemtrade defaults; the formulas are written out here because
the build has no network and no pysystemtrade, and the tests check them against an independent
plain formula, not against pysystemtrade):
- `ewmac_forecast`: `ewmac` in `systems/provided/rules/ewmac.py`. The gap between a fast and a slow
  exponential average, divided by the market's price volatility, so a forecast means the same in
  every market.
- `robust_vol`: `robust_vol_calc` in `sysquant/estimators/vol.py`. An exponentially weighted
  standard deviation of daily price changes, with a floor at the 5 % quantile of the last 500
  readings, so a quiet spell cannot blow a forecast up.
- `FORECAST_SCALARS`: the fixed EWMAC scalars of Carver's Systematic Trading, which pysystemtrade's
  example configs use. They bring each speed to an average absolute forecast of about 10.
- `combined_forecast`: equal weights, `FDM` 1.0 (pysystemtrade's value when it is not estimated),
  capped at +-20.

Why one number: the six speeds are averaged into a single forecast, never shown as votes. A count
of speeds that agree throws away how strong each one is, and invites a rule nobody tested.

A reading is NaN while its inputs are. Each value at bar t uses only bars up to t (exponential
averages and trailing windows), so a later bar never moves an earlier value. A market's reading
sits only on its own dates: a stock has no forecast on a crypto weekend row, but it still counts in
the breadth there for a few rows (`HOLD_ROWS`), so the share does not jump every weekend.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from alpha_terminal.markets.bars import Panel
from alpha_terminal.markets.universe import CLASS_CODES

# The table names as the owner reads them in My Data.
TITLES = {
    "alpha_trend": "Home: trend",
    "alpha_trend_breadth": "Home: share of markets in uptrend",
}
SPEEDS = ((2, 8), (4, 16), (8, 32), (16, 64), (32, 128), (64, 256))
FORECAST_SCALARS = {
    (2, 8): 10.6,
    (4, 16): 7.5,
    (8, 32): 5.3,
    (16, 64): 3.75,
    (32, 128): 2.65,
    (64, 256): 1.87,
}
FORECAST_CAP = 20.0
FDM = 1.0
# The slow average of the slowest speed; before it the slowest speed has not seen its own span.
WARMUP_BARS = 256
VOL_SPAN = 35
VOL_MIN_PERIODS = 10
VOL_ABS_MIN = 1e-10
FLOOR_QUANTILE = 0.05
FLOOR_MIN_PERIODS = 100
FLOOR_DAYS = 500
# A stock's last forecast stays in the breadth over a weekend, when others have bars.
HOLD_ROWS = 4


def robust_vol(diffs: pd.Series) -> pd.Series:
    vol = diffs.ewm(adjust=True, span=VOL_SPAN, min_periods=VOL_MIN_PERIODS).std()
    vol[vol < VOL_ABS_MIN] = VOL_ABS_MIN
    floor = vol.rolling(window=FLOOR_DAYS, min_periods=FLOOR_MIN_PERIODS).quantile(FLOOR_QUANTILE)
    floor.iloc[0] = 0.0
    floor = floor.ffill()
    return pd.concat([vol, floor], axis=1).max(axis=1, skipna=False)


def ewmac_forecast(close: pd.Series, fast: int, slow: int) -> pd.Series:
    raw = close.ewm(span=fast, min_periods=1).mean() - close.ewm(span=slow, min_periods=1).mean()
    forecast = raw / robust_vol(close.diff()).ffill() * FORECAST_SCALARS[(fast, slow)]
    return forecast.clip(-FORECAST_CAP, FORECAST_CAP)


def combined_forecast(close: pd.Series) -> pd.Series:
    speeds = pd.concat([ewmac_forecast(close, fast, slow) for fast, slow in SPEEDS], axis=1)
    combined = (speeds.mean(axis=1, skipna=False) * FDM).clip(-FORECAST_CAP, FORECAST_CAP)
    combined.iloc[: WARMUP_BARS - 1] = float("nan")
    return combined


def _share_above_zero(held: pd.DataFrame) -> pd.Series:
    known = held.notna().sum(axis=1)
    share = 100 * (held > 0).sum(axis=1) / known
    return share.where(known > 0)


def trend_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    index = panel.close.index
    forecasts = pd.DataFrame(
        {
            symbol: combined_forecast(panel.series("close", symbol)).reindex(index)
            for symbol in panel.close.columns
        },
        index=index,
    )
    held = forecasts.ffill(limit=HOLD_ROWS)
    breadth = pd.DataFrame({"all": _share_above_zero(held)}, index=index)
    for asset_class in CLASS_CODES:
        members = [s for s in held.columns if panel.classes[s] == asset_class]
        if members:
            breadth[asset_class] = _share_above_zero(held[members])
    return {"alpha_trend": forecasts, "alpha_trend_breadth": breadth}
