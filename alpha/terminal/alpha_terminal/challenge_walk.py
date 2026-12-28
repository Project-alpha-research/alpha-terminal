"""Trading challenges walked day by day: attempt after attempt, with every fee and every payout.

Why it is built this way: `alpha_validation.propfirm.simulate_propfirm` walks one attempt. A person
who loses one buys the next, so the money of a cycle is what all attempts cost and what the last one
paid. This walks many paths at once, one day at a time, with the same rules and the same order of
checks on a day. With one attempt it gives the same answer as the carried function (a test holds
the two together).

Balances are read at the end of each day. A firm that measures inside the day ends more accounts
than this shows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alpha_validation.propfirm import PropFirmRules

TRYING, FUNDED, OVER = 0, 1, 2


@dataclass(frozen=True)
class Walked:
    """One value for each path."""

    attempts: np.ndarray  # attempts paid for
    reached: np.ndarray  # True when an attempt reached the profit target
    paid: np.ndarray  # True when at least one payout above 0 came
    lost: np.ndarray  # accounts lost to a limit, in both phases
    unfinished: np.ndarray  # True when the last day came while an account was still open
    first_payout_day: np.ndarray  # counted from 1; nan when none came
    withdrawn: np.ndarray  # before the firm's share
    fees: np.ndarray

    def cash(self, split: float) -> np.ndarray:
        return split * self.withdrawn - self.fees


def _floor(peak: np.ndarray, rules: PropFirmRules) -> np.ndarray:
    if not rules.trailing:
        return np.full(len(peak), rules.account_size - rules.max_drawdown)
    if rules.lock_at_profit is not None:
        peak = np.minimum(peak, rules.account_size + rules.lock_at_profit)
    return peak - rules.max_drawdown


def walk(
    paths: np.ndarray, rules: PropFirmRules, *, attempts: int = 1, funded_fee: float = 0.0
) -> Walked:
    """Walk every row of `paths` (daily returns). A lost account is bought again the next day."""
    if attempts < 1:
        raise ValueError("attempts must be 1 or more")
    n = len(paths)
    start, daily = rules.account_size, rules.daily_loss_limit
    phase = np.full(n, TRYING)
    balance, peak = np.full(n, start), np.full(n, start)
    days, used = np.zeros(n, dtype=int), np.ones(n, dtype=int)
    reached, lost = np.zeros(n, dtype=bool), np.zeros(n, dtype=int)
    first = np.full(n, np.nan)
    withdrawn, fees = np.zeros(n), np.full(n, rules.eval_fee)
    for number, moves in enumerate(paths.T, start=1):
        open_ = phase != OVER
        change = np.where(open_, balance * moves, 0.0)
        balance = balance + change
        peak = np.maximum(peak, balance)
        days = days + open_
        gone = open_ & (balance <= _floor(peak, rules))
        if daily is not None:
            gone |= open_ & (change <= -daily)
        profit = balance - start
        there = (phase == TRYING) & ~gone & (days >= rules.min_trading_days)
        there &= balance >= start + rules.profit_target
        pays = (phase == FUNDED) & ~gone & (days >= rules.min_funded_days)
        pays &= profit >= rules.min_payout
        withdrawn = withdrawn + np.where(pays, profit, 0.0)
        # A flat day can meet a least payout of 0, but a payout of nothing is no payout.
        first = np.where(pays & (profit > 0) & np.isnan(first), number, first)
        reached |= there
        fees = fees + np.where(there, funded_fee, 0.0)
        lost = lost + gone
        again = gone & (used < attempts) & (number < paths.shape[1])
        used, fees = used + again, fees + np.where(again, rules.eval_fee, 0.0)
        phase = np.where(there, FUNDED, np.where(gone, np.where(again, TRYING, OVER), phase))
        fresh = there | pays | gone
        balance, peak = np.where(fresh, start, balance), np.where(fresh, start, peak)
        days = np.where(fresh, 0, days)
    paid = ~np.isnan(first)
    return Walked(used, reached, paid, lost, phase != OVER, first, withdrawn, fees)


def at_least_one(chance: float, attempts: int) -> float:
    """The chance that one of `attempts` works, only when they do not depend on each other."""
    return 1.0 - (1.0 - chance) ** attempts
