"""The Home "things to know" codes: cases 1 to 12 of the home-things order.

Case 13 (the scan writes `alpha_things` last) is in `test_daily_scan.py`, beside the scan tests.

The expected codes are written out by hand from the order's table, never recomputed with the same
bit arithmetic as the code, so a slip in `things.py` shows up as a difference.
"""

from __future__ import annotations

import math

import pandas as pd
from alpha_terminal.home.things import THING_SENTENCES, things_codes, things_tables
from alpha_terminal.markets.bars import Panel

DAYS = pd.bdate_range(end="2026-12-04", periods=25)


def stock_panel(
    open_last: float = 100.0, close_last: float = 100.0, symbol: str = "AAA", kind: str = "stock"
) -> Panel:
    """Bars 0 to 23: open = close = 100, high 101, low 99 (range 2 %). Bar 24 as given."""
    close = pd.DataFrame({symbol: [100.0] * 24 + [close_last]}, index=DAYS)
    open_ = pd.DataFrame({symbol: [100.0] * 24 + [open_last]}, index=DAYS)
    high = pd.DataFrame({symbol: [101.0] * 25}, index=DAYS)
    low = pd.DataFrame({symbol: [99.0] * 25}, index=DAYS)
    return Panel(open_, high, low, close, {symbol: kind})


def column(values: list[float], symbol: str = "AAA") -> pd.DataFrame:
    return pd.DataFrame({symbol: values}, index=DAYS)


def flat(last_two: tuple[float, float], symbol: str = "AAA") -> pd.DataFrame:
    """A table of 0 up to bar 22, then the two given values at bars 23 and 24."""
    return column([0.0] * 23 + list(last_two), symbol)


def code_at(codes: pd.DataFrame, bar: int, symbol: str = "AAA") -> float:
    return codes[symbol].iloc[bar]


# --- cases 1, 2: the crash flag ----------------------------------------------------------------


def test_1_the_crash_flag_turning_on_sets_both_crash_bits() -> None:
    codes = things_codes(stock_panel(), {"alpha_crash": flat((0.0, 1.0))})
    assert code_at(codes, 24) == 3
    assert code_at(codes, 23) == 0


def test_2_a_crash_flag_already_on_sets_only_the_first_bit() -> None:
    codes = things_codes(stock_panel(), {"alpha_crash": flat((1.0, 1.0))})
    assert code_at(codes, 24) == 1


# --- case 3: the volatility state --------------------------------------------------------------


def test_3_a_higher_volatility_state_sets_bit_4_and_a_lower_one_bit_8() -> None:
    up = things_codes(stock_panel(), {"alpha_vol_state": flat((2.0, 3.0))})
    assert code_at(up, 24) == 4
    down = things_codes(stock_panel(), {"alpha_vol_state": flat((3.0, 1.0))})
    assert code_at(down, 24) == 8


# --- cases 4 to 6: the gap ---------------------------------------------------------------------


def test_4_an_open_above_one_average_range_over_the_last_close_sets_bit_16() -> None:
    assert code_at(things_codes(stock_panel(open_last=102.5), {}), 24) == 16


def test_5_an_open_inside_one_average_range_sets_nothing() -> None:
    assert code_at(things_codes(stock_panel(open_last=101.5), {}), 24) == 0


def test_6_an_open_below_one_average_range_under_the_last_close_sets_bit_32() -> None:
    assert code_at(things_codes(stock_panel(open_last=97.0), {}), 24) == 32


# --- case 7: the trend flip --------------------------------------------------------------------


def test_7_a_trend_forecast_changing_sign_sets_the_bit_for_its_way() -> None:
    down = things_codes(stock_panel(), {"alpha_trend": flat((5.0, -1.0))})
    assert code_at(down, 24) == 128
    same = things_codes(stock_panel(), {"alpha_trend": flat((5.0, 3.0))})
    assert code_at(same, 24) == 0
    up = things_codes(stock_panel(), {"alpha_trend": flat((-5.0, 1.0))})
    assert code_at(up, 24) == 64


def test_12_a_forecast_from_minus_1_to_2_turns_up_and_from_3_to_minus_1_turns_down() -> None:
    up = code_at(things_codes(stock_panel(), {"alpha_trend": flat((-1.0, 2.0))}), 24)
    down = code_at(things_codes(stock_panel(), {"alpha_trend": flat((3.0, -1.0))}), 24)
    assert (int(up) & 64, int(up) & 128) == (64, 0)
    assert (int(down) & 64, int(down) & 128) == (0, 128)
    assert THING_SENTENCES[int(up)] == "{symbol}: the combined trend forecast turned up."
    assert THING_SENTENCES[int(down)] == "{symbol}: the combined trend forecast turned down."


# --- case 8: crypto has no gap -----------------------------------------------------------------


def test_8_a_crypto_market_with_the_same_bars_has_no_gap_bits() -> None:
    stock = stock_panel(open_last=102.5)
    crypto = stock_panel(open_last=102.5, symbol="BTC", kind="crypto")
    both = Panel(
        pd.concat([stock.open, crypto.open], axis=1),
        pd.concat([stock.high, crypto.high], axis=1),
        pd.concat([stock.low, crypto.low], axis=1),
        pd.concat([stock.close, crypto.close], axis=1),
        {"AAA": "stock", "BTC": "crypto"},
    )
    codes = things_codes(both, {})
    assert code_at(codes, 24, "AAA") == 16
    assert code_at(codes, 24, "BTC") == 0


def test_8_a_currency_keeps_its_gap_bits_although_it_has_sunday_bars() -> None:
    up = stock_panel(open_last=102.5, symbol="EUR/USD", kind="forex")
    down = stock_panel(open_last=97.0, symbol="EUR/USD", kind="forex")
    assert code_at(things_codes(up, {}), 24, "EUR/USD") == 16
    assert code_at(things_codes(down, {}), 24, "EUR/USD") == 32


# --- case 9: a union index with a weekend row --------------------------------------------------


def test_9_a_stock_is_nan_on_a_weekend_row_and_its_previous_bar_is_friday() -> None:
    days = pd.DatetimeIndex(
        [*pd.bdate_range(end="2026-12-04", periods=25), "2026-12-05", "2026-12-06", "2026-12-07"]
    )
    stock_open = [100.0] * 24 + [100.0, math.nan, math.nan, 102.5]
    stock_close = [100.0] * 24 + [100.0, math.nan, math.nan, 100.0]
    frame = lambda v: pd.DataFrame(  # noqa: E731
        {"AAA": v, "BTC": [100.0] * len(days)}, index=days
    )
    panel = Panel(
        frame(stock_open),
        frame([101.0] * 28),
        frame([99.0] * 28),
        frame(stock_close),
        {"AAA": "stock", "BTC": "crypto"},
    )
    # The flag is off on Friday (position 24) and on at Monday (position 27), and Monday opens
    # 2.5 % above Friday's close. Against Friday both are new (3 + 16); against the Sunday row,
    # which has no bar, neither would show.
    crash = pd.DataFrame(
        {"AAA": [0.0] * 24 + [0.0, math.nan, math.nan, 1.0], "BTC": [0.0] * 28}, index=days
    )
    codes = things_codes(panel, {"alpha_crash": crash})
    assert code_at(codes, 24) == 0
    assert math.isnan(code_at(codes, 25))
    assert math.isnan(code_at(codes, 26))
    assert code_at(codes, 27) == 19


# --- case 10: a missing table ------------------------------------------------------------------


def test_10_a_missing_crash_table_leaves_its_bits_off_without_an_error() -> None:
    codes = things_codes(stock_panel(open_last=102.5), {"alpha_vol_state": flat((2.0, 3.0))})
    assert code_at(codes, 24) == 20  # 16 gap up + 4 volatility up; no crash bits
    assert (codes["AAA"].astype(int) & 3 == 0).all()


# --- case 11: bits combine ---------------------------------------------------------------------


def test_11_bits_combine_at_one_bar() -> None:
    codes = things_codes(stock_panel(open_last=102.5), {"alpha_crash": flat((0.0, 1.0))})
    assert code_at(codes, 24) == 19


# --- case 12: no look-ahead --------------------------------------------------------------------


def test_12_changing_the_last_bar_does_not_move_earlier_codes() -> None:
    base = things_codes(
        stock_panel(),
        {
            "alpha_crash": flat((0.0, 1.0)),
            "alpha_vol_state": flat((2.0, 3.0)),
            "alpha_trend": flat((5.0, -1.0)),
        },
    )
    changed = things_codes(
        stock_panel(open_last=140.0, close_last=60.0),
        {
            "alpha_crash": flat((0.0, 0.0)),
            "alpha_vol_state": flat((2.0, 1.0)),
            "alpha_trend": flat((5.0, 5.0)),
        },
    )
    pd.testing.assert_frame_equal(base.iloc[:24], changed.iloc[:24])
    assert code_at(base, 24) != code_at(changed, 24)


def test_the_tables_hold_one_table_named_alpha_things() -> None:
    made = things_tables(stock_panel(open_last=102.5), {})
    assert list(made) == ["alpha_things"]
    assert code_at(made["alpha_things"], 24) == 16


def test_the_sentences_are_fixed_and_name_the_symbol() -> None:
    assert sorted(THING_SENTENCES) == [1, 2, 4, 8, 16, 32, 64, 128]
    assert all(s.startswith("{symbol}: ") for s in THING_SENTENCES.values())
    assert THING_SENTENCES[1] == (
        "{symbol}: crash flag on. Its 24-month return is below zero and its volatility over three "
        "months is in the top fifth of its last three years."
    )
    assert THING_SENTENCES[2] == "{symbol}: the crash flag turned on at this bar."
