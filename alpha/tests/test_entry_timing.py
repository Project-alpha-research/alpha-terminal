"""The pullback entry on bars small enough to work out by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.intraday.timing import Signal, compare, pullback


def bars_of(closes: list[float], opens: list[float]) -> pd.DataFrame:
    ts = 3600 * np.arange(len(closes))
    return pd.DataFrame({"ts": ts, "open": opens, "close": closes})


def test_pullback_waits_for_a_completed_lower_close() -> None:
    bars = bars_of([100, 101, 100.5, 102, 103], [100, 100, 101, 99, 102])
    signal = Signal(0, 86400, 100, 105, 1)
    ts, opens, closes = (bars[c].to_numpy() for c in ("ts", "open", "close"))
    # Bar 2 closes lower than bar 1; the fill is the open of bar 3, not the close of bar 2.
    assert pullback(ts, opens, closes, signal, 13) == (3 * 3600, 99.0)
    assert pullback(ts, opens, closes, signal, 2) is None
    assert pullback(ts, opens, closes, Signal(0, 3 * 3600, 100, 105, 1), 13) is None
    # A short waits for a higher close: bar 1, filled at the open of bar 2.
    assert pullback(ts, opens, closes, Signal(0, 86400, 100, 95, -1), 13) == (2 * 3600, 101.0)
    # A bar after the fill changes nothing.
    closes = np.r_[closes[:4], 1.0]
    assert pullback(ts, opens, closes, signal, 13) == (3 * 3600, 99.0)


def test_missed_signals_stay_in_the_count() -> None:
    day_s = 86400
    ts = np.concatenate([d * day_s + 3600 * np.arange(6) for d in range(4)])
    closes = np.array([100, 99.5, 100, 101, 102, 103, *range(100, 106), 100, 99, 98, 97, 96, 95])
    opens = np.array([100, 100, 99, 100, 101, 102, *range(100, 106), 100, 100, 98, 98, 97, 96])
    flat = np.full(6, 100.0)
    bars = pd.DataFrame({"ts": ts, "open": np.r_[opens, flat], "close": np.r_[closes, flat]})
    signals = [
        Signal(0, day_s, 100, 105, 1),
        Signal(day_s, 2 * day_s, 100, 110, 1),
        Signal(2 * day_s, 3 * day_s, 100, 95, 1),
        Signal(-9 * day_s, -8 * day_s, 100, 95, 1),
    ]
    found = compare(signals, bars, 13, 0.0)
    assert (found["signals"], found["covered"], found["filled"], found["missed"]) == (4, 3, 2, 1)
    # 105/99 and 95/98 are filled; the best one, 110/100, never pulled back.
    assert found["first_all"] == pytest.approx(10 / 3)
    assert found["pullback_of_filled"] == pytest.approx(1.499691, abs=1e-6)
    assert found["pullback_all"] == pytest.approx(0.999794, abs=1e-6)
    assert found["first_of_filled"] == pytest.approx(0)
    assert found["first_of_missed"] == pytest.approx(10)
    # 0.10% a side of 100 in and 105 out.
    assert compare(signals[:1], bars, 13, 0.1)["first_all"] == pytest.approx(5 - 0.205)
