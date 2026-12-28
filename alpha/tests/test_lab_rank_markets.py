"""The ranking program run for real: Qlib's Alpha158 and LightGBM on made-up bars.

It needs the lab (`uv sync --frozen --project alpha/workers/lab`). Where that is not installed (the
public check) these tests do not run and say so; `test_rank_markets.py` and `test_rank_labels.py`
hold everything that needs no engine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.lab import LAB_FOLDER, lab_installed, lab_python, run_lab
from alpha_terminal.rank_markets import rank_markets
from alpha_terminal.rank_markets.folds import today_fold, yearly_folds
from alpha_terminal.research import bars_store
from scipy.stats import spearmanr

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")


def bars_of(days: int, markets: int, strength: float = 0.0, seed: int = 3) -> dict[str, np.ndarray]:
    """Made-up bars. With `strength`, a hidden slow quality of each market drives its next return
    and shows in the shape of today's bar."""
    rng = np.random.default_rng(seed)
    quality = np.zeros((days, markets))
    for t in range(1, days):
        quality[t] = 0.95 * quality[t - 1] + rng.normal(0, 0.31, markets)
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


def fill_library(bars: dict[str, np.ndarray], end: str = "2026-12-04") -> None:
    count, markets = bars["close"].shape
    days = pd.bdate_range(end=end, periods=count)
    rows = {}
    for m in range(markets):
        symbol = f"S{m:02d}"
        frame = pd.DataFrame({k: v[:, m] for k, v in bars.items()}, index=days)
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "asset_class": "stock", "rows": count,
            "first": f"{days[0]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)


def features(bars: dict[str, np.ndarray], folder: Path) -> pd.DataFrame:
    np.savez(folder / "one.npz", **{k: v[:, 0] for k, v in bars.items()})
    code = (
        "import sys, numpy as np; sys.path.insert(0, sys.argv[1]);"
        "from alpha158 import alpha158, alpha158_config;"
        "np.savez(sys.argv[3], x=alpha158(dict(np.load(sys.argv[2]))), n=alpha158_config()[1])"
    )
    subprocess.run(
        [str(lab_python()), "-c", code, str(LAB_FOLDER), str(folder / "one.npz"),
         str(folder / "x.npz")], check=True,
    )  # fmt: skip
    with np.load(folder / "x.npz") as file:
        return pd.DataFrame(file["x"], columns=file["n"])


def test_the_features_are_what_their_definitions_say(tmp_path: Path) -> None:
    """Qlib's operators against plain window sums written from the definitions."""
    bars = {k: v.astype(np.float32).astype(float) for k, v in bars_of(140, 1).items()}
    got = features(bars, tmp_path)
    assert got.shape == (140, 158)
    o, h, low, c, v = (pd.Series(bars[k][:, 0]) for k in ("open", "high", "low", "close", "volume"))
    n = 20
    moved = (c / c.shift(1) - 1).abs() * v
    up, volume_up = (c - c.shift(1)).clip(lower=0), (v - v.shift(1)).clip(lower=0)
    x = np.arange(n)
    fits = c.rolling(n).apply(lambda w: np.polyfit(x, w, 1)[0], raw=True)
    left = c.rolling(n).apply(lambda w: w[-1] - np.polyval(np.polyfit(x, w, 1), n - 1), raw=True)
    expected = {
        "KMID": (c - o) / o,
        "KLOW2": (np.minimum(o, c) - low) / (h - low + 1e-12),
        "VWAP0": (h + low + c) / 3 / c,
        "ROC20": c.shift(n) / c,
        "MA20": c.rolling(n).mean() / c,
        "STD20": c.rolling(n).std() / c,
        "BETA20": fits / c,
        "RESI20": left / c,
        "MAX20": h.rolling(n).max() / c,
        "QTLU20": c.rolling(n).quantile(0.8) / c,
        "RANK20": c.rolling(n).apply(lambda w: (w <= w[-1]).mean(), raw=True),
        "RSV20": (c - low.rolling(n).min())
        / (h.rolling(n).max() - low.rolling(n).min() + 1e-12),
        "IMAX20": h.rolling(n).apply(lambda w: w.argmax() + 1, raw=True) / n,
        "IMXD20": h.rolling(n).apply(lambda w: w.argmax(), raw=True) / n
        - low.rolling(n).apply(lambda w: w.argmin(), raw=True) / n,
        "CORR20": c.rolling(n).corr(np.log(v + 1)),
        "CORD20": (c / c.shift(1)).rolling(n).corr(np.log(v / v.shift(1) + 1)),
        "CNTP20": (c > c.shift(1)).rolling(n).mean(),
        "SUMP20": up.rolling(n).sum() / ((c - c.shift(1)).abs().rolling(n).sum() + 1e-12),
        "VMA20": v.rolling(n).mean() / (v + 1e-12),
        "VSTD20": v.rolling(n).std() / (v + 1e-12),
        "WVMA20": moved.rolling(n).std() / (moved.rolling(n).mean() + 1e-12),
        "VSUMP20": volume_up.rolling(n).sum()
        / ((v - v.shift(1)).abs().rolling(n).sum() + 1e-12),
    }  # fmt: skip
    for name, value in expected.items():
        assert got[name][30:].to_numpy() == pytest.approx(value[30:].to_numpy(), abs=2e-4), name


def scored(bars: dict[str, np.ndarray], horizon: int) -> tuple[dict, list]:
    """The lab's own answer, and the splits it was asked for."""
    days = pd.bdate_range(end="2026-12-04", periods=len(bars["close"]))
    folds = yearly_folds(days, horizon)
    payload = {"bars": bars, "horizon": horizon, "seed": 7, "threads": 4, "deals": 2,
               "folds": folds, "today": today_fold(days, horizon)}  # fmt: skip
    return run_lab("rank_markets", payload, 120), folds


def test_later_bars_move_no_earlier_score() -> None:
    bars = bars_of(900, 30, strength=0.5)
    answer, folds = scored(bars, 5)
    first = answer["scores"]
    begun, cut = folds[0]["read"][0], folds[-1]["read"][0] + 60  # well inside the last year read
    changed = {k: v.copy() for k, v in bars.items()}
    swing = np.random.default_rng(9).uniform(0.5, 2, (len(first) - cut - 1, 30))
    for name in changed:
        changed[name][cut + 1 :] *= swing
    second = scored(changed, 5)[0]["scores"]
    assert np.unique(first[begun]).size > 5  # the model does tell markets apart
    np.testing.assert_array_equal(first[begun : cut + 1], second[begun : cut + 1])
    assert not np.array_equal(first[cut + 1 :], second[cut + 1 :])


def test_a_planted_edge_is_found_and_shuffled_labels_find_little() -> None:
    fill_library(bars_of(900, 40, strength=0.4))
    got = rank_markets().data
    real, dealt = got["real"]["rank_corr"]["mean"], got["shuffled"]["rank_corr"]
    assert real > 0.25
    assert max(abs(v) for v in dealt) < real / 2
    assert got["real"]["top_less_bottom"]["mean"] > max(got["shuffled"]["top_less_bottom"])


def test_each_model_answers_for_itself_and_today_comes_from_the_true_labels() -> None:
    """The hidden quality of the last day is planted, so a model of the true labels must rank by
    it, and the models of handed-on labels must not."""
    bars = bars_of(900, 40, strength=0.5)
    answer, folds = scored(bars, 5)
    # The upper wick is 0.004 x exp(-quality) of the price: read the quality back from it.
    wick = bars["high"][-1] / np.maximum(bars["open"][-1], bars["close"][-1]) - 1
    quality = -np.log(wick / 0.004)
    assert spearmanr(answer["today"], quality).statistic > 0.4
    last = slice(folds[0]["read"][0], None)
    assert answer["shuffled"].shape == (2, 900, 40)
    for one in answer["shuffled"]:
        assert np.ptp(one[last], axis=1).max() > 0  # it learned something, so it is a real model
        assert not np.array_equal(one[last], answer["scores"][last])
    assert not np.array_equal(*answer["shuffled"])
    assert [len(fit["rounds"]) for fit in answer["fits"]] == [3] * len(folds) + [1]
