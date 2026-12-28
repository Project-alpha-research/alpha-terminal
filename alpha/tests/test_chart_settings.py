"""A setting that a chart indicator cannot calculate with is named, in the unit the user typed.

The functions are called as the assistant calls them. `compute` refuses a value outside the menu
with its own sentence before our code runs, so a test through it would not reach ours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import chart_patterns as four
from alpha_terminal import chart_patterns_more as ten

from alpha_patterns import geometric_brownian_series


def walk(n: int = 400) -> pd.DataFrame:
    bars = geometric_brownian_series(n, start=100.0, vol_per_bar=0.02, seed=7)
    prices = {name: getattr(bars, name) for name in ("open", "high", "low", "close", "volume")}
    return pd.DataFrame({"ts": 1577836800 + 86400 * np.arange(n), **prices})


REFUSED = [
    (four.alpha_swings, "ALPHA Swings", "lookback", 0, "1 or more"),
    (four.alpha_directional_change, "ALPHA Directional Change", "sigma_pct", 500,
     "above 0 and below 100"),
    (four.alpha_directional_change, "ALPHA Directional Change", "sigma_pct", 0,
     "above 0 and below 100"),
    (four.alpha_trendlines, "ALPHA Trend Lines", "lookback", 2, "3 or more"),
    (four.alpha_fib, "ALPHA Fib Levels", "lookback", 0, "1 or more"),
    (ten.alpha_flags, "ALPHA Flags", "order", 2, "3 or more"),
    (ten.alpha_head_shoulders, "ALPHA Head and Shoulders", "lookback", 0, "1 or more"),
    (ten.alpha_head_shoulders, "ALPHA Head and Shoulders", "head_pct", 0, "above 0"),
    (ten.alpha_harmonics, "ALPHA Harmonics", "sigma_pct", 100.0, "above 0 and below 100"),
    (ten.alpha_harmonics, "ALPHA Harmonics", "max_error", 0, "above 0"),
    (ten.alpha_wedges, "ALPHA Wedges", "lookback", 0, "1 or more"),
    (ten.alpha_wedges, "ALPHA Wedges", "min_span", 3, "4 or more and 250 or less"),
    (ten.alpha_wedges, "ALPHA Wedges", "min_span", 251, "4 or more and 250 or less"),
    (ten.alpha_triple_tap, "ALPHA Triple Tap", "lookback", 0, "1 or more"),
    (ten.alpha_triple_tap, "ALPHA Triple Tap", "tolerance_pct", 0, "above 0"),
    (ten.alpha_triple_tap, "ALPHA Triple Tap", "gap_min", 0, "1 or more and 250 or less"),
    (ten.alpha_triple_tap, "ALPHA Triple Tap", "gap_min", 251, "1 or more and 250 or less"),
    (ten.alpha_support_resistance, "ALPHA Support and Resistance", "lookback", 1, "2 or more"),
    (ten.alpha_support_resistance, "ALPHA Support and Resistance", "atr_mult", 0, "above 0"),
    (ten.alpha_cmma, "ALPHA CMMA", "lookback", 1, "2 or more"),
    (ten.alpha_cmma, "ALPHA CMMA", "atr_lookback", 0, "1 or more"),
    (ten.alpha_hawkes, "ALPHA Hawkes Volatility", "kappa", 0, "above 0"),
    (ten.alpha_hawkes, "ALPHA Hawkes Volatility", "atr_lookback", 0, "1 or more"),
    (ten.alpha_volume_spread, "ALPHA Volume Spread", "norm_lookback", 2, "3 or more"),
    (ten.alpha_entropy, "ALPHA Permutation Entropy", "d", 1, "2 or more"),
    (ten.alpha_entropy, "ALPHA Permutation Entropy", "mult", 0, "1 or more"),
]  # fmt: skip


@pytest.mark.parametrize(("draw", "title", "setting", "typed", "wanted"), REFUSED)
def test_a_wrong_setting_is_named_and_the_prices_are_not_blamed(
    draw, title, setting, typed, wanted
):
    with pytest.raises(ValueError) as error:
        draw(walk(), **{setting: typed})
    assert str(error.value) == f"{title}: {setting} must be {wanted}, got {typed}."


@pytest.mark.parametrize(
    ("draw", "params"),
    [
        (four.alpha_trendlines, {"lookback": 3}),
        (four.alpha_directional_change, {"sigma_pct": 0.05}),
        (ten.alpha_head_shoulders, {"lookback": 1}),
        (ten.alpha_support_resistance, {"lookback": 5}),
        (ten.alpha_triple_tap, {"tolerance_pct": 60}),
        (ten.alpha_wedges, {"min_span": 4}),
    ],
)
def test_a_value_outside_the_menu_that_can_be_calculated_still_draws(draw, params):
    assert np.isfinite(draw(walk(), **params)).any().any()
