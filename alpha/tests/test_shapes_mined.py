"""Groups of shapes: a planted one is found, random prices show nothing, later bars move nothing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.shapes.groups import begins, kmeans_pp, make_groups, nearest, silhouette_score
from alpha_terminal.shapes.mined import mine

DAY = 86400
START = 1_483_228_800  # 2017-01-01
DAYS = 1500
SPLIT = START + 1000 * DAY


def frame(close: np.ndarray) -> pd.DataFrame:
    opened = np.r_[close[:1], close[:-1]]
    return pd.DataFrame(
        {
            "ts": START + DAY * np.arange(len(close)),
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
        }
    )


def library(markets: int, *, planted: bool = False, seed: int = 3) -> dict[str, pd.DataFrame]:
    """Random walks. `planted` puts in a V of 24 bars every 90 bars, then 10% in 10 bars."""
    out = {}
    for m in range(markets):
        rng = np.random.default_rng([seed, m])
        steps = rng.normal(0, 0.01, DAYS)
        if planted:
            for at in range(30 + 7 * m, DAYS - 40, 90):
                steps[at : at + 12] = -0.03 + rng.normal(0, 0.002, 12)
                steps[at + 12 : at + 24] = 0.03 + rng.normal(0, 0.002, 12)
                steps[at + 24 : at + 34] += 0.01
        out[f"M{m:02d}"] = frame(100 * np.exp(np.cumsum(steps)))
    return out


def test_three_clear_clouds_are_three_groups() -> None:
    rng = np.random.default_rng(1)
    rows = np.concatenate([rng.normal(at, 0.1, (60, 2)) for at in (0, 5, 10)])
    found = make_groups(rows, low=2, high=6)
    assert len(found.centers) == 3
    assert sorted(np.round(found.centers[:, 0]).tolist()) == [0, 5, 10]
    assert np.bincount(nearest(rows, found.centers)).tolist() == [60, 60, 60]


def test_the_silhouette_worked_out_by_hand() -> None:
    # Two pairs, 1 apart inside, 10 between the nearest: (10.5 - 1) / 10.5 and (9.5 - 1) / 9.5.
    rows, labels = np.array([[0.0], [1.0], [10.0], [11.0]]), np.array([0, 0, 1, 1])
    assert silhouette_score(rows, labels) == pytest.approx((9.5 / 10.5 + 8.5 / 9.5) / 2)


def test_the_same_seed_gives_the_same_groups() -> None:
    rows = np.random.default_rng(2).normal(size=(200, 5))
    np.testing.assert_array_equal(kmeans_pp(rows, 6, seed=4)[0], kmeans_pp(rows, 6, seed=4)[0])


def test_a_run_of_windows_is_one_event_on_its_first_day() -> None:
    assert begins(np.array([1, 1, 0, 1, 1, 1, 2]), 1).tolist() == [0, 3]


def is_a_v(centre: np.ndarray) -> bool:
    return centre.argmin() == 2 and min(centre[0], centre[-1]) > centre[2] + 1


def test_a_planted_shape_has_its_own_group_and_its_gain_shows_in_the_unseen_years() -> None:
    found = mine(library(12, planted=True), split=SPLIT, cost=0.0)
    planted = [r for r in found.rows if is_a_v(found.groups.centers[r["group"]])]
    # A window that ends some days before the V is whole is a V too, so there can be two groups.
    clearest = max(planted, key=lambda r: r["training"]["difference"])
    for part in ("training", "unseen"):
        assert clearest[part]["matches"] > 50
        assert clearest[part]["difference"] > 0.02
        assert clearest[part]["range"][0] > 0


def test_random_prices_show_no_group() -> None:
    outside = total = 0
    for seed in range(4):
        for row in mine(library(10, seed=seed), split=SPLIT, cost=0.0).rows:
            low, high = row["unseen"]["range"]
            outside += not low <= 0 <= high
            total += 1
    assert total >= 20 and outside / total < 0.2


def test_later_bars_change_no_group_and_nothing_of_the_training_years() -> None:
    before = library(6)
    after = {k: v.copy() for k, v in before.items()}
    for bars in after.values():
        late = bars["ts"] >= SPLIT
        for name in ("open", "high", "low", "close"):
            bars.loc[late, name] *= np.random.default_rng(5).uniform(0.5, 2)
    a, b = mine(before, split=SPLIT), mine(after, split=SPLIT)
    np.testing.assert_array_equal(a.groups.centers, b.groups.centers)
    assert [r["training"] for r in a.rows] == [r["training"] for r in b.rows]


def test_a_flat_market_is_left_out_and_named() -> None:
    bars = library(6) | {"PEG": frame(np.full(DAYS, 100.0))}
    found = mine(bars, split=SPLIT)
    assert found.markets == 6 and "flat" in found.left_out["PEG"]
