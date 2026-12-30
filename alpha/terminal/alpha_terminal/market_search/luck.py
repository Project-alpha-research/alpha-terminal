"""How good each rule of the list is on one market, and how often luck alone gives one as good.

What a rule earns is set against the usual day of the same market: a day in the trade counts for
what it paid over the mean day, less the commission. So a market that only rose shows nothing.

Days weigh less when the market was wild before them, because a wild day says less about a mean
(weighted least squares), and one day counts for at most 4 usual moves.

Luck: each day's surprise gets a random weight with mean 0 and spread 1 (the multiplier bootstrap
of Chernozhukov, Chetverikov and Kato 2013, used as in the Reality Check of White 2000). Wild times,
the calendar and the overlap of the rules stay as they are; the skill is gone. The WHOLE list
is read again on each draw and its best rule is kept, so the number holds every rule tried.
Families are put on one scale first, or a family of 8 rules would drown beside one of 300 (the
balanced tests of Westfall and Young 1993 and of Romano and Wolf).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

MOST_MOVES = 4.0  # of one day, in usual moves
FEWEST_TRADES, FEWEST_YEARLY, FEWEST_DAYS = 15, 5, 20
MOST_IN = 0.8  # a rule that is nearly always in is the market itself
DRAWS, MORE_DRAWS = 1000, 20_000
LOOK_CLOSER = 0.02  # a luck number below this is measured again with more draws
_BLOCK = 1000


class Best(NamedTuple):
    rule: int
    side: int  # 1 long, -1 short
    p: float  # how often luck gives one as good on a market like this without an edge


def next_returns(open_: pd.Series) -> np.ndarray:
    """What a bar that says "in" earns: from the next open to the open after it."""
    return (open_.shift(-2) / open_.shift(-1) - 1).to_numpy()[:-2]


def changes(on: np.ndarray) -> np.ndarray:
    """Buys and sells: 1 on each bar where a column turns. A trade still open has paid one side."""
    return np.abs(np.diff(on.astype(np.int8), axis=0, prepend=0)).astype(np.float32)


class Scores:
    """The t of every rule on some bars, after costs, and the same under luck."""

    def __init__(self, on: np.ndarray, moves: np.ndarray, cost: float) -> None:
        known = pd.Series(moves).shift(2)  # the last return that is over when the bar closes
        swings = np.sqrt((known**2).ewm(span=30, min_periods=10).mean())
        usual = swings.fillna(moves.std()).clip(lower=0.3 * moves.std()).to_numpy()
        weight = np.median(usual) / usual
        cut = np.clip(moves, -MOST_MOVES * usual, MOST_MOVES * usual)
        self.on = on.astype(np.float32)
        self.over = (weight * (cut - np.average(cut, weights=weight))).astype(np.float32)
        self.share = (weight @ self.on) / weight.sum()
        squares = self.over**2
        spread = squares @ self.on * (1 - 2 * self.share) + self.share**2 * squares.sum()
        self.spread = np.sqrt(np.maximum(spread, 1e-12))
        self.cost = cost * (weight.astype(np.float32) @ changes(on)) / self.spread

    def real(self, side: int) -> np.ndarray:
        return side * (self.over @ self.on) / self.spread - self.cost

    def luck(self, draws: int, rng: np.random.Generator, sides: tuple[int, ...]) -> np.ndarray:
        drawn = rng.standard_normal((draws, len(self.over)), dtype=np.float32) * self.over
        t = (drawn @ self.on - drawn.sum(axis=1, keepdims=True) * self.share) / self.spread
        return np.hstack([side * t - self.cost for side in sides]).astype(np.float32)


def usable(on: np.ndarray, families: np.ndarray) -> np.ndarray:
    trades = changes(on).sum(axis=0) / 2
    least = np.where(families == "months", FEWEST_YEARLY, FEWEST_TRADES)
    return (trades >= least) & (on.sum(axis=0) >= FEWEST_DAYS) & (on.mean(axis=0) <= MOST_IN)


def best_rule(
    on: np.ndarray,
    families: np.ndarray,
    moves: np.ndarray,
    *,
    cost: float,
    sides: tuple[int, ...] = (1,),
    seed: int = 0,
) -> Best | None:
    """The best rule of the list; None when none traded often enough or the price never moves."""
    keep = np.flatnonzero(usable(on, families))
    if not len(keep) or not moves.std() > 0:
        return None
    scores, rng = Scores(on[:, keep], moves, cost), np.random.default_rng(seed)
    t = np.concatenate([scores.real(side) for side in sides])
    names, family = np.unique(np.tile(families[keep], len(sides)), return_inverse=True)

    first = scores.luck(DRAWS, rng, sides)
    tops = np.column_stack([first[:, family == f].max(axis=1) for f in range(len(names))])
    middle, spread = tops.mean(axis=0)[family], tops.std(axis=0)[family]
    looks = (t - middle) / spread
    found = int(looks.argmax())

    def as_good(luck: np.ndarray) -> int:
        return int((((luck - middle) / spread).max(axis=1) >= looks[found]).sum())

    p = (1 + as_good(first)) / (1 + DRAWS)
    if p < LOOK_CLOSER:
        count = sum(as_good(scores.luck(_BLOCK, rng, sides)) for _ in range(MORE_DRAWS // _BLOCK))
        p = (1 + count) / (1 + MORE_DRAWS)
    # Luck has no skill before costs, so a real effect that is smaller than its costs could pass.
    # The rule's own t after costs must hold too: the larger of the two numbers counts.
    side, rule = divmod(found, len(keep))
    return Best(int(keep[rule]), sides[side], max(p, float(norm.sf(t[found]))))


def paid(on: np.ndarray, moves: np.ndarray, side: int, cost: float) -> dict:
    """Plain figures of one rule without weights: a day in it, a usual day, both in percent."""
    days, turns = int(on.sum()), float(changes(on[:, None]).sum())
    trades = int((np.diff(on.astype(int), prepend=0) == 1).sum())
    usual = float(moves.mean())
    if not days:
        return {"days": 0, "trades": 0, "a_day": None, "usual": 100 * side * usual, "over": None}
    a_day = side * float(moves[on].mean()) - cost * turns / days
    return {
        "days": days,
        "trades": trades,
        "a_day": 100 * a_day,
        "usual": 100 * side * usual,
        "over": 100 * (a_day - side * usual),
    }


def sharpes_of(on: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """The Sharpe a bar of each rule, for the ledger; nan for one without a trade.

    Less the usual day, as the hunt takes off its group, and before costs. The deflated Sharpe reads
    the spread of these as luck, and neither a rising market nor the cost of a busy rule is luck.
    """
    held, over = on.astype(np.float32), (moves - moves.mean()).astype(np.float32)
    mean = over @ held / len(moves)
    spread = np.sqrt(np.maximum(over**2 @ held / len(moves) - mean**2, 0))
    return np.divide(mean, spread, out=np.full(len(mean), np.nan), where=spread > 0)
