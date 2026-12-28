"""Made-up markets for the tests of the edge hunt, from fixed seeds. No price of a real one.

The days are placed so that the hunt's real cut, 2022-12-31, falls after 60% of them.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import lfilter

DAYS, STOCKS = 1600, 120
START = "2019-04-29"


def slow(rng: np.random.Generator, days: int, markets: int, keeps: float = 0.98) -> np.ndarray:
    noise = rng.standard_normal((days, markets))
    return lfilter([np.sqrt(1 - keeps**2)], [1, -keeps], noise, axis=0)


def panel_of(close: np.ndarray, volume: np.ndarray, names: list[str] | None = None):
    index = pd.bdate_range(START, periods=len(close))
    names = names or [f"M{i:03d}" for i in range(close.shape[1])]
    close = pd.DataFrame(close, index=index, columns=names)
    open_ = close.shift(1).fillna(close)  # each day opens at the close before it
    return SimpleNamespace(
        open=open_,
        high=np.maximum(open_, close) * 1.004,
        low=np.minimum(open_, close) * 0.996,
        close=close,
        volume=pd.DataFrame(volume, index=index, columns=names),
        markets=tuple(SimpleNamespace(symbol=name, asset_class="stock") for name in names),
    )


def moves(rng: np.random.Generator, days: int, markets: int) -> np.ndarray:
    common = rng.standard_t(5, days) * 0.0077 + 0.0004
    beta = np.clip(rng.normal(1, 0.3, markets), 0.2, 2.5)
    size = np.exp(rng.normal(np.log(0.018), 0.25, markets))
    return common[:, None] * beta + rng.standard_t(5, (days, markets)) * size * 0.77


def no_skill(seed: int = 0, days: int = DAYS, markets: int = STOCKS):
    """Linked, rising markets in which nothing tells what comes next."""
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(np.clip(moves(rng, days, markets), -0.5, 0.5), 0))
    volume = np.exp(rng.normal(13, 1, markets) + rng.normal(0, 0.3, (days, markets)))
    return panel_of(close, volume)


def money_leads(seed: int = 0, days: int = DAYS, markets: int = STOCKS, gain: float = 0.0012):
    """More money is traded in a market before it rises: `gain` a day for one unit of it."""
    rng = np.random.default_rng(seed)
    crowd = slow(rng, days, markets)
    made = moves(rng, days, markets)
    made[1:] += gain * crowd[:-1]
    close = 50 * np.exp(np.cumsum(np.clip(made, -0.5, 0.5), 0))
    volume = np.exp(rng.normal(13, 1, markets) + 0.5 * crowd + rng.normal(0, 0.2, made.shape))
    return panel_of(close, volume)


def survivors(seed: int = 0, days: int = DAYS, markets: int = STOCKS):
    """No skill, but the list holds the names with the most money traded on the last day."""
    rng = np.random.default_rng(seed)
    pool = markets * 5
    path = np.cumsum(np.clip(moves(rng, days, pool), -0.5, 0.5), 0)
    traded = path + rng.normal(0, 1.3, pool)
    kept = np.argsort(-traded[-1])[:markets]
    close = 50 * np.exp(path[:, kept])
    money = np.exp(15 + traded[:, kept] + rng.normal(0, 0.3, (days, markets)))
    return panel_of(close, money / close)


def put_in_place(monkeypatch, folder, panel) -> None:
    """Let the hunt read `panel` as its library and work in `folder`; no program is started."""
    from alpha_terminal.hunt import ask, makers, work

    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    monkeypatch.setattr(makers.Ground, "load", lambda ground: panel)
    monkeypatch.setattr(makers.Ground, "symbols", lambda ground: list(panel.close.columns))
    monkeypatch.setattr(ask, "_start_program", lambda: None)
    monkeypatch.setattr(work, "free_memory", lambda: None)
    monkeypatch.setattr(work.os, "nice", lambda more: 10)
