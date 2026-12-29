"""What the trade filter learns from: weights by hand, folds in time order, nothing from later."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.trade_filter.table import FEATURES, features, past_folds, uniqueness


def bars(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": rng.lognormal(10, 0.3, n)}
    )  # fmt: skip


def test_weights_worked_out_by_hand() -> None:
    # Days 0-2 and 1-3 share days 1 and 2; day 6 stands alone.
    # First: (1 + 1/2 + 1/2) / 3. Second: (1/2 + 1/2 + 1) / 3.
    assert uniqueness([0, 1, 6], [2, 3, 6]) == pytest.approx([2 / 3, 2 / 3, 1.0])
    # The same trade in fifty markets is one trade.
    assert uniqueness([5] * 50, [9] * 50).sum() == pytest.approx(1.0)
    assert len(uniqueness([], [])) == 0


def test_a_fold_learns_only_from_trades_that_had_ended() -> None:
    first = np.arange(0, 1000, 10)
    last = first + 25
    folds = past_folds(first, last, parts=3, before=0.4, gap=5)
    assert [len(read) for _, read in folds] == [20, 20, 20]
    assert np.concatenate([read for _, read in folds]).tolist() == list(range(40, 100))
    learn, read = folds[0]
    # The stretch begins on day 400; day 394 is the last end allowed: entry 360 ends 385.
    assert first[read[0]] == 400 and first[learn[-1]] == 360
    for learn, read in folds:
        assert last[learn].max() < first[read].min() - 5


def test_the_columns_read_no_later_bar() -> None:
    whole, cut = features(bars()), features(bars().iloc[:300])
    known = [name for name in FEATURES if name != "random"]
    pd.testing.assert_frame_equal(whole.iloc[:300][known], cut[known])
    assert list(whole) == list(FEATURES) and whole.iloc[260:].notna().all().all()
    np.testing.assert_array_equal(whole["random"].iloc[:300], cut["random"])


def test_two_columns_by_hand() -> None:
    found = features(bars())
    close = bars()["close"].to_numpy()
    assert found["return 5"].iloc[300] == pytest.approx(np.log(close[300] / close[295]))
    assert found["over mean 50"].iloc[300] == pytest.approx(close[300] / close[251:301].mean() - 1)


def test_a_market_without_volume_keeps_its_rows() -> None:
    found = features(bars().assign(volume=0.0))
    assert (found["volume now"].iloc[19:] == 1.0).all() and found.iloc[260:].notna().all().all()
