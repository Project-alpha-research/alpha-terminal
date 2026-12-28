"""Two markets side by side: how far their ratio has run, whether it comes back, and who leads.

Why it is built this way: a coin closes at the end of the UTC day, and a stock closes hours before.
Set close beside close, and the coin seems to lead the stock, because the stock could not yet show
the last hours. So a lead is read from the first market's close to the other's NEXT opens: only a
move that begins when the first close is known counts. Random copies say how strong the strongest
of all looked-at lags is without any link.

The rank of the ratio on a day uses the days up to it. Whether it came back is measured afterwards;
that is an outcome and never an input. All rows are days on which both markets have a bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.setup_lab.study import generator

LAGS = (1, 2, 3, 5)
SHIFTS = 1000
APART = 20  # the smallest circular shift, and the days between two separate extremes
PAST = 252
WAIT = 60
EDGE = 0.05
COPIES = 200


def common(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The bars of both on the days that both have, with usable opens and closes."""
    good = [frame[(frame[["open", "close"]] > 0).all(axis=1)] for frame in (first, second)]
    days = good[0].index.intersection(good[1].index)
    return good[0].loc[days], good[1].loc[days]


def _links(leader: np.ndarray, follower: np.ndarray) -> np.ndarray:
    """Correlation of the leader's move into close i with the follower's open i+k to open i+k+1.

    Rows are copies of the leader, columns the lags. `leader[i]` is the move into the close of day
    i+1, and `follower[i]` the move from the open of day i to the next open.
    """
    rows, found = np.atleast_2d(leader), []
    for lag in LAGS:
        x = rows[:, : len(follower) - 1 - lag]
        y = follower[1 + lag : 1 + lag + x.shape[1]]
        x, y = x - x.mean(axis=1, keepdims=True), y - y.mean()
        with np.errstate(invalid="ignore"):  # a price that stands still has no correlation: nan
            found.append(x @ y / np.sqrt((x * x).sum(axis=1) * (y @ y)))
    return np.column_stack(found)


def leads(first: pd.DataFrame, second: pd.DataFrame, seed_text: str) -> dict:
    """Who moves first: both directions at every lag, and how rare the strongest link is.

    `rare` is the share of 1,000 random shifts in time in which any lag of any direction is at
    least as strong. A shift keeps each market's own habits and breaks the link between them.
    With no link at all, because a price stood still, the four last entries are `None`.
    """
    moves = [frame["close"].to_numpy(dtype=float) for frame in (first, second)]
    moves = [close[1:] / close[:-1] - 1 for close in moves]
    after = [frame["open"].to_numpy(dtype=float) for frame in (first, second)]
    after = [opened[1:] / opened[:-1] - 1 for opened in after]
    size = len(moves[0])
    shift = generator(seed_text).integers(APART, size - APART, SHIFTS)
    rows = (np.arange(size)[None, :] + shift[:, None]) % size
    own = np.vstack([_links(moves[0], after[1]), _links(moves[1], after[0])])
    random = np.hstack([_links(moves[0][rows], after[1]), _links(moves[1][rows], after[0])])
    both = {
        "first_leads": dict(zip(LAGS, own[0].tolist(), strict=True)),
        "second_leads": dict(zip(LAGS, own[1].tolist(), strict=True)),
    }
    if np.isnan(own).all():
        return both | dict.fromkeys(("strongest", "lag", "link", "rare"))
    side, lag = np.unravel_index(np.nanargmax(np.abs(own)), own.shape)
    more = (np.fmax.reduce(np.abs(random), axis=1) >= abs(own[side, lag])).sum()
    return both | {
        "strongest": ("first", "second")[side],
        "lag": LAGS[lag],
        "link": float(own[side, lag]),
        "rare": float((1 + more) / (1 + SHIFTS)),
    }


def ranks(level: pd.Series) -> pd.Series:
    """Where each day's ratio stands among the last 252 days, this day included: 1 is the highest.

    Equal values share the middle of their places, so a ratio that does not move is no extreme.
    """
    return level.rolling(PAST).rank(pct=True)


def came_back(level: pd.Series) -> dict:
    """What followed after the ratio was among the highest or lowest 5% of its last 252 days.

    An extreme counts once in more than 20 days. It came back when, within 60 days, the ratio
    reached the middle value of the 252 days up to the extreme. Newer ones are only counted.
    """
    value, rank = level.to_numpy(dtype=float), ranks(level).to_numpy()
    # The highest of 252 has rank 1 and the lowest 1/252, so the step makes both ends equally wide.
    out = np.flatnonzero((rank >= 1 - EDGE + 1 / PAST) | (rank <= EDGE))
    kept: list[int] = []
    for day in out.tolist():
        if not kept or day - kept[-1] > APART:
            kept.append(day)
    done = [day for day in kept if day + WAIT < len(value)]
    back = []
    for day in done:
        middle, later = np.median(value[day - PAST + 1 : day + 1]), value[day + 1 : day + WAIT + 1]
        back.append(bool(later.min() <= middle if value[day] > middle else later.max() >= middle))
    return {
        "extremes": len(done),
        "too_new": len(kept) - len(done),
        "back": float(np.mean(back)) if back else None,
    }


def came_back_by_chance(level: pd.Series, seed_text: str) -> dict:
    """The same share on 200 copies of the ratio whose days have random directions."""
    moves, rng, shares = level.diff().iloc[1:].to_numpy(dtype=float), generator(seed_text), []
    moves = moves - moves.mean()
    for _ in range(COPIES):
        copy = np.r_[0.0, np.cumsum(moves * rng.choice((-1.0, 1.0), len(moves)))]
        found = came_back(pd.Series(copy))["back"]
        if found is not None:
            shares.append(found)
    if not shares:
        return {"back": None, "low": None, "high": None}
    low, high = np.percentile(shares, [2.5, 97.5])
    return {"back": float(np.mean(shares)), "low": float(low), "high": float(high)}
