"""Made-up markets for the tests of the edge hunt, from fixed seeds. No price of a real one.

The days are placed so that the hunt's real cut, 2022-12-31, falls after 60% of them.
"""

from __future__ import annotations

import hashlib
import json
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


def money_leads(
    seed: int = 0, days: int = DAYS, markets: int = STOCKS, gain: float = 0.0012, on=None
):
    """More money is traded in a market before it rises: `gain` a day for one unit of it.

    With `on`, one True or False for each day, only the days after a True one pay.
    """
    rng = np.random.default_rng(seed)
    crowd = slow(rng, days, markets)
    made = moves(rng, days, markets)
    pays = np.ones(days) if on is None else np.asarray(on, dtype=float)
    made[1:] += gain * crowd[:-1] * pays[:-1, None]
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


def put_in_place(monkeypatch, folder, panel, whole: bool = False, keep=()) -> None:
    """Let the hunt read `panel` as its library and work in `folder`; no program is started.

    Without `whole`, only the 144 ideas without a switch are made, which is enough and faster.
    """
    from alpha_terminal.hunt import ask, makers, work

    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    monkeypatch.setattr(makers.Ground, "load", lambda ground: panel)
    monkeypatch.setattr(makers.Ground, "symbols", lambda ground: list(panel.close.columns))
    monkeypatch.setattr(makers.Ground, "days", lambda ground: panel.close.index)
    monkeypatch.setattr(ask, "_start_program", lambda: None)
    monkeypatch.setattr(work, "free_memory", lambda: None)
    monkeypatch.setattr(work.os, "nice", lambda more: 10)
    # The formulas, shapes and leaders have test files of their own; those name them in `keep`.
    others = ["known formulas", "shapes", "leaders"]
    if not whole:
        monkeypatch.setattr(makers, "usable", lambda: ([], ""))
        others += [makers.PUBLISHED, makers.OUTSIDE_MAKER]
    for more in set(others) - set(keep):
        monkeypatch.delitem(makers.MAKERS, more, raising=False)


class Library:
    """A bars library that shows one more day at a time. `folder` is that of `put_in_place`."""

    def __init__(self, monkeypatch, folder, panel, hidden: int) -> None:
        from alpha_terminal.hunt import makers

        put_in_place(monkeypatch, folder, panel)
        self.panel, self.hidden = panel, hidden
        monkeypatch.setattr(makers.Ground, "load", lambda ground: self.shown())
        monkeypatch.setattr(makers, "TOSSES", 0)

    def shown(self):
        days = len(self.panel.close) - self.hidden
        frames = ("open", "high", "low", "close", "volume")
        return SimpleNamespace(**{name: getattr(self.panel, name).iloc[:days] for name in frames})

    def add_days(self, count: int = 1) -> list[str]:
        """Show more days, run the daily update, and give back what it said."""
        from alpha_terminal.follow import update_follows

        self.hidden -= count
        return update_follows(None)


def fear(days: int = DAYS, block: int = 50) -> pd.Series:
    """A made-up VIX, by day: `block` calm days near 12, then as many wild ones near 30."""
    index = pd.bdate_range(START, periods=days)
    wild = np.arange(days) // block % 2 == 1
    return pd.Series(np.where(wild, 30.0, 12.0) + np.arange(days) % 7 / 10, index=index)


def store_fear(folder, values: pd.Series) -> None:
    """The file that `context.known_on` reads, each value first usable at the close of its day."""
    known = values.index
    table = pd.DataFrame({"obs_date": (known - pd.Timedelta(days=1)).date, "value": values.values})
    table = table.assign(known_from=known.date, series_id="VIXCLS", known_until=None)
    path = folder / "main" / "context" / "fred" / "VIXCLS.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))
