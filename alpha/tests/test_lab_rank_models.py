"""The model race run for real on made-up bars, in the lab; skipped where the lab is missing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.lab import LAB_FOLDER, lab_installed, lab_python, run_lab
from alpha_terminal.rank_markets.folds import today_fold, yearly_folds
from alpha_terminal.rank_markets.reading import forward_returns, rank_correlation

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")
SHIPPED = ["linear", "lightgbm", "neural"]
LATER = ["xgboost", "catboost"]  # in the lab only after order lab-packages


def bars_of(
    days: int, markets: int, strength: float, seed: int = 3, keep: float = 0.95, fresh: float = 0.31
) -> dict[str, np.ndarray]:
    """Made-up bars. A hidden quality drives the next return and shows in today's wicks.

    `keep` is the share of the quality that lasts to the next day, `fresh` the size of what is new.
    """
    rng = np.random.default_rng(seed)
    quality = np.zeros((days, markets))
    for t in range(1, days):
        quality[t] = keep * quality[t - 1] + rng.normal(0, fresh, markets)
    steps = rng.normal(0, 0.015, (days, markets))
    steps[1:] += strength * 0.015 * quality[:-1]
    close = 50 * np.exp(np.cumsum(steps, axis=0))
    opened = np.r_[close[:1], close[:-1]] * (1 + rng.normal(0, 0.002, (days, markets)))
    return {
        "open": opened,
        "high": np.maximum(opened, close) * (1 + 0.004 * np.exp(-quality)),
        "low": np.minimum(opened, close) * (1 - 0.004 * np.exp(quality)),
        "close": close,
        "volume": rng.lognormal(12, 0.3, (days, markets)),
    }


def race(
    bars: dict[str, np.ndarray], models: list[str], seconds: float = 400, deals: int = 1
) -> list[dict]:
    days = pd.bdate_range(end="2026-12-04", periods=len(bars["close"]))
    payload = {"bars": bars, "horizon": 5, "seed": 7, "threads": 4, "deals": deals,
               "folds": yearly_folds(days, 5), "models": models, "seconds": seconds}  # fmt: skip
    return run_lab("rank_models", payload, 500)["models"]


def corr(scores: np.ndarray, bars: dict[str, np.ndarray]) -> float:
    return float(np.nanmean(rank_correlation(scores, forward_returns(bars["open"], 5))))


def test_each_model_finds_a_planted_edge_and_its_shuffled_twin_does_not() -> None:
    """The quality lasts for weeks, so one twin can look good or bad by chance: read several.

    Only `linear` and `lightgbm` get eight deals. The others get one, to keep the test short.
    """
    bars = bars_of(900, 40, strength=0.4)
    several, single = ["linear", "lightgbm"], ["neural", *LATER]
    found = [*race(bars, several, deals=8), *race(bars, single)]
    assert [one["name"] for one in found] == [*SHIPPED, *LATER]
    for one in found:
        if "missing" in one:
            assert one["name"] in LATER and "does not hold" in one["missing"]
            continue
        real, twins = corr(one["scores"], bars), [corr(twin, bars) for twin in one["shuffled"]]
        assert len(twins) == (8 if one["name"] in several else 1), one["name"]
        assert real > 0.2, one["name"]
        assert real > max(twins), one["name"]
        if one["name"] in several:
            error = np.std(twins, ddof=1) / np.sqrt(len(twins))
            assert abs(np.mean(twins)) < max(2 * error, 0.05), one["name"]
        # The quality shows in the wicks: today's own, and the highs and lows of the last days.
        most = max(one["families"], key=one["families"].get)
        assert most in ("today's bar", "place in the range"), one["name"]
        assert one["families"]["volume"] < one["families"][most] / 3, one["name"]


def test_with_nothing_to_find_no_model_finds_anything() -> None:
    bars = bars_of(900, 40, strength=0.0)
    for one in race(bars, SHIPPED):
        assert abs(corr(one["scores"], bars)) < 0.05, one["name"]


def test_the_twins_stand_at_zero_beside_a_strong_link() -> None:
    """The link changes fast, so five draws are enough to tell a lean from luck."""
    bars = bars_of(1500, 16, strength=1.0, keep=0.3, fresh=0.95)
    (one,) = race(bars, ["linear"], deals=5)
    assert corr(one["scores"], bars) > 0.25
    assert abs(np.mean([corr(twin, bars) for twin in one["shuffled"]])) < 0.03


# Each program on one panel, with its own label sets and with those of before the mean stayed in.
_BOTH_WAYS = """
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import rank_markets, rank_models
from rank_labels import handed_on, labels, rings

def before(bars, horizon, deals, seed):
    real = labels(bars["open"], horizon)
    real[~np.isfinite(bars["close"])] = np.nan
    circles = rings(real.shape[1], deals, np.random.default_rng(seed))
    return [real, *(handed_on(real, circle) for circle in circles)]

request = json.loads(sys.argv[3]) | {"bars": dict(np.load(sys.argv[2]))}
answers = {
    "markets": (rank_markets, lambda: rank_markets.main(request)),
    "models": (rank_models, lambda: rank_models.main(request)["models"][0]),
}
for name, (program, answer) in answers.items():
    new = answer()
    program.label_sets = before
    old = answer()
    assert np.isfinite(new["scores"]).any(), name
    for part in {"scores", "today", "families"} & set(new):
        np.testing.assert_equal(new[part], old[part])
    assert not np.array_equal(new["shuffled"], old["shuffled"], equal_nan=True), name
"""


def test_the_scores_of_the_real_models_are_those_of_before(tmp_path: Path) -> None:
    np.savez(tmp_path / "bars.npz", **bars_of(900, 12, strength=0.4))
    days = pd.bdate_range(end="2026-12-04", periods=900)
    request = {"horizon": 5, "seed": 7, "threads": 4, "deals": 1, "models": ["linear"],
               "folds": yearly_folds(days, 5), "today": today_fold(days, 5),
               "seconds": 400}  # fmt: skip
    subprocess.run(
        [str(lab_python()), "-c", _BOTH_WAYS, str(LAB_FOLDER), str(tmp_path / "bars.npz"),
         json.dumps(request)], check=True,
    )  # fmt: skip


def test_later_bars_move_no_earlier_score() -> None:
    bars = bars_of(900, 20, strength=0.4)
    cut = 860
    changed = {k: v.copy() for k, v in bars.items()}
    for values in changed.values():
        values[cut + 1 :] *= np.random.default_rng(9).uniform(0.5, 2, (900 - cut - 1, 20))
    for a, b in zip(race(bars, SHIPPED), race(changed, SHIPPED), strict=True):
        np.testing.assert_array_equal(a["scores"][: cut + 1], b["scores"][: cut + 1])


def test_when_the_time_is_used_up_the_rest_is_named() -> None:
    bars = bars_of(900, 20, strength=0.0)
    first, *rest = race(bars, SHIPPED, seconds=0.0)
    assert [one["missing"] for one in (first, *rest)] == ["the time was used up"] * 3
