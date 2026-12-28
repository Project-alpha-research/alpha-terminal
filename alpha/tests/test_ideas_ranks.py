"""The month tables of the ranking ideas, against hand-worked values or a plain formula."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas import ranks


def panel(closes: dict[str, np.ndarray], days: pd.DatetimeIndex) -> SimpleNamespace:
    return SimpleNamespace(close=pd.DataFrame(closes, index=days))


@pytest.fixture(autouse=True)
def _no_sector_funds(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = SimpleNamespace(close=pd.DataFrame(index=pd.DatetimeIndex([])))
    monkeypatch.setattr(ranks.bars_store, "load_panel", lambda **asked: empty)


def by_month(values: dict[str, float], days: pd.DatetimeIndex) -> np.ndarray:
    """A close that holds one value for a whole month."""
    return np.array([values.get(f"{day:%Y-%m}", 1.0) for day in days])


def test_12_1_momentum_is_eleven_months_and_skips_the_newest() -> None:
    days = pd.bdate_range("2019-01-01", "2020-03-31")
    # Held in March 2020 (t): from the close of February 2019 (t - 13) to that of January 2020.
    steps = {"2019-02": 100.0, "2019-03": 70.0, "2020-01": 150.0, "2020-02": 10.0, "2020-03": 5.0}
    got = ranks.past_return(panel({"A": by_month(steps, days)}, days), 12, 2)["A"]
    assert got["2020-03-02"] == got["2020-03-31"] == pytest.approx(0.50, abs=1e-12)
    # The six months t - 12 to t - 7 end at the close of August 2019, which is 1.
    six = ranks.past_return(panel({"A": by_month(steps, days)}, days), 12, 7)["A"]
    assert six["2020-03-02"] == pytest.approx(1 / 100 - 1, abs=1e-12)


def test_the_spread_is_that_of_the_monthly_returns() -> None:
    days = pd.bdate_range("2019-01-01", "2020-03-31")
    level, price = {}, 100.0
    for i, month in enumerate(pd.period_range("2019-01", "2020-03", freq="M")):
        price *= 1.1 if i % 2 else 1.0
        level[str(month)] = price
    got = ranks.month_spread(panel({"A": by_month(level, days)}, days), 12, 2)["A"]
    # 11 returns, 0% and 10% in turn: March 2019 is month 2, so six are 0 and five are 10%.
    assert got["2020-03-02"] == pytest.approx(np.std([0.0] * 6 + [0.1] * 5, ddof=1), abs=1e-12)


def test_smoothness_is_one_for_a_straight_path_and_small_for_a_jump() -> None:
    days = pd.bdate_range("2019-01-01", "2020-03-31")
    n = np.arange(len(days))
    jump = np.where(days < "2019-08-01", 100.0, 150.0)
    got = ranks.smoothness(
        panel({"UP": 100 * 1.001**n, "DOWN": 100 * 0.999**n, "JUMP": jump}, days)
    )
    row = got.loc["2020-03-02"]
    assert row["UP"] == row["DOWN"] == 1.0  # both went one way every day
    formed = ((days >= "2019-03-01") & (days < "2020-02-01")).sum()
    assert row["JUMP"] == pytest.approx(1 / formed, abs=1e-12)


def test_the_same_month_of_earlier_years() -> None:
    days = pd.bdate_range("2016-01-01", "2020-03-31")
    price, level = 100.0, {}
    for month in pd.period_range("2016-01", "2020-03", freq="M"):
        price *= 1.1 if month.month == 3 else 1.0
        level[str(month)] = price
    got = ranks.same_month(panel({"A": by_month(level, days)}, days))["A"]
    # 15 days after 20 February lies March, after 10 February still February.
    assert got["2020-02-20"] == pytest.approx(0.10, abs=1e-12)
    assert got["2020-02-10"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(got["2018-02-20"])  # two years are too few


def noisy(names: int, seed: int) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    days = pd.bdate_range("2015-01-01", "2019-12-31")
    moves = np.random.default_rng(seed).normal(0.0003, 0.02, (len(days), names))
    return days, {f"S{i}": 100 * np.exp(np.cumsum(moves[:, i])) for i in range(names)}


def test_residual_momentum_equals_a_plain_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    days, closes = noisy(8, 1)
    fund_days, funds = noisy(2, 2)
    held = SimpleNamespace(close=pd.DataFrame(funds, index=fund_days))
    monkeypatch.setattr(ranks.bars_store, "load_panel", lambda **asked: held)
    got = ranks.residual_momentum(panel(closes, days)).loc["2019-06-14", "S3"]

    def monthly(table: dict[str, np.ndarray]) -> pd.DataFrame:
        frame = pd.DataFrame(table, index=days)
        return frame.groupby(days.to_period("M")).last().pct_change()

    # Held in June 2019: the 36 months to April 2019, and of these the last 11 are summed.
    own = monthly(closes).loc["2016-05":"2019-04"]
    near = monthly(funds).loc["2016-05":"2019-04"]
    fund = near[near.corrwith(own["S3"]).idxmax()]
    x = np.column_stack([np.ones(36), own.mean(axis=1), fund])
    left = own["S3"] - x @ np.linalg.solve(x.T @ x, x.T @ own["S3"])
    assert got == pytest.approx(left[-11:].sum() / left[-11:].std(ddof=1), rel=1e-9)


def test_later_days_change_no_earlier_value() -> None:
    days, closes = noisy(4, 3)
    whole, cut = panel(closes, days), 1111
    part = SimpleNamespace(close=whole.close.iloc[:cut])
    for rank in (
        lambda p: ranks.past_return(p, 12, 2),
        lambda p: ranks.month_spread(p, 36, 1),
        ranks.smoothness,
        ranks.same_month,
        ranks.residual_momentum,
    ):
        before, after = rank(whole).iloc[:cut], rank(part)
        assert before.notna().any().all()
        pd.testing.assert_frame_equal(before, after, check_freq=False)
