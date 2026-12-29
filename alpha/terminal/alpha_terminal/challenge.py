"""What a trading challenge would have cost or paid on average, with every lost attempt counted.

Some firms sell a test: reach a profit target without touching a loss limit, and you trade their
account for a share of the profit. `challenge(12, rules={...})` says what recorded run 12 would have
made of such an offer. Prompt that leads here: "Is this challenge worth its fee?" It is a side
question and never the goal of ALPHA.

Why it is built this way: the chance to reach the target says little, because a person who loses
buys the next attempt. So the money of the whole cycle is counted, on many paths drawn in blocks
from the run's own days, for one attempt and for several on the same paths. Such blocks mix long
good and long bad times away, so several attempts are also shown in the true order of the days. The
same paths with the run's mean day taken out show what the offer pays without any edge. The rules
are the owner's own words from the firm's page: none is guessed, because a wrong one changes
everything. The walk is in `challenge_walk.py`. The paths only hold days of a finished run, so
nothing here can look ahead, and nothing is chosen, so the one ledger row adds no try.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from alpha_terminal.challenge_walk import at_least_one, walk
from alpha_terminal.engine.recorded import SURVIVORS, RecordedError, load_run, record_look
from alpha_terminal.text import Reading, table
from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.propfirm import PropFirmRules

PATHS, SEED, MEAN_BLOCK = 5000, 7, 5.0
MOST_DAYS = 2520  # ten years; 5,000 paths of more days would fill the memory of a small computer
FEWEST_IN_ORDER = 20  # days of a run; half of fewer days is no time for an attempt
NEEDED = ("account", "target", "max_loss", "trailing", "fee")
# What stands when the owner types nothing for it.
OPTIONAL = {
    "daily_loss": None,
    "lock_at": None,
    "min_days": 0,
    "share": 0.8,
    "min_payout": 0,
    "min_funded_days": 1,
    "funded_fee": 0,
}
_ABOVE_ZERO = ("account", "target", "max_loss", "daily_loss", "lock_at")
_DAYS = ("min_days", "min_funded_days")
WORDS = (
    "The limits are read at the end of each day. A firm that measures inside the day ends more "
    "accounts than this.",
    "The mean is made by few paths; look at the median.",
    "The firm can change its rules and can refuse a payout; that is not in here.",
    "This is a price of a bet, not a reason to take it.",
)
NO_EDGE_COSTS = "Without an edge this offer costs money on average."


class RulesError(ValueError):
    """The rules or the settings cannot be used; the message is one sentence that says why."""


@dataclass(frozen=True)
class Rules:
    typed: dict  # what the owner gave, in the order of the tables above
    firm: PropFirmRules
    funded_fee: float

    @property
    def all(self) -> dict:
        return {**{key: self.typed[key] for key in NEEDED}, **OPTIONAL, **self.typed}


def _number(key: str, value: object) -> float:
    real = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not real:
        raise RulesError(f"The rule {key} must be a number; you gave {value!r}.")
    return float(value)


def _checked(key: str, value: object) -> object:
    """The value of one rule, or one sentence on why it cannot be used."""
    if key == "trailing":
        if not isinstance(value, bool):
            raise RulesError(
                "The rule trailing must be True (the loss limit rises with the account) or False; "
                f"you gave {value!r}."
            )
        return value
    if value is None and OPTIONAL.get(key, 0) is None:
        return None
    number = _number(key, value)
    if key in _ABOVE_ZERO and number <= 0:
        raise RulesError(f"The rule {key} must be above 0; you gave {value}.")
    if key == "share" and not 0 <= number <= 1:
        raise RulesError(
            "The rule share is your part of the profit from 0 to 1, such as 0.8 for 80%; "
            f"you gave {value}."
        )
    if number < 0 or (key in _DAYS and number != int(number)):
        kind = "a whole number of days, 0 or more" if key in _DAYS else "0 or more"
        raise RulesError(f"The rule {key} must be {kind}; you gave {value}.")
    return value


def read_rules(rules: Mapping | None) -> Rules:
    """The typed rules as the carried simulation takes them; nothing needed is filled in."""
    if not isinstance(rules, Mapping):
        raise RulesError(
            "Type the rules from the firm's page, such as rules={'account': ...}; needed are "
            f"{', '.join(NEEDED)}."
        )
    unknown = [str(key) for key in rules if key not in (*NEEDED, *OPTIONAL)]
    if unknown:
        raise RulesError(
            f"I do not know the rule {', '.join(unknown)}; the rules are "
            f"{', '.join([*NEEDED, *OPTIONAL])}."
        )
    missing = [key for key in NEEDED if rules.get(key) is None]
    if missing:
        raise RulesError(
            f"These rules are missing: {', '.join(missing)}; please read them on the firm's page "
            "and type them."
        )
    typed = {key: _checked(key, rules[key]) for key in (*NEEDED, *OPTIONAL) if key in rules}
    full = {**OPTIONAL, **typed}
    firm = PropFirmRules(
        account_size=float(full["account"]),
        profit_target=float(full["target"]),
        max_drawdown=float(full["max_loss"]),
        trailing=full["trailing"],
        lock_at_profit=full["lock_at"],
        daily_loss_limit=full["daily_loss"],
        min_trading_days=int(full["min_days"]),
        profit_split=float(full["share"]),
        min_payout=float(full["min_payout"]),
        min_funded_days=int(full["min_funded_days"]),
        eval_fee=float(full["fee"]),
    )
    return Rules(typed, firm, float(full["funded_fee"]))


def _settings(size: object, attempts: object, days: object) -> None:
    if not isinstance(size, Real) or isinstance(size, bool) or not 0 < size < math.inf:
        raise RulesError(f"size must be a number above 0, such as 0.5; you gave {size!r}.")
    for name, value, most in (("attempts", attempts, 1000), ("days", days, MOST_DAYS)):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= most:
            raise RulesError(
                f"{name} must be a whole number from 1 to {most:,}; you gave {value!r}."
            )


def draw(count: int, days: int, rng: np.random.Generator) -> np.ndarray:
    """Which day of the run stands on each day of each path; days that follow stay together."""
    return stationary_bootstrap_indices(
        count, mean_block=MEAN_BLOCK, n_resamples=PATHS, rng=rng, length=days
    )


def cycle(paths: np.ndarray, rules: Rules, attempts: int) -> dict:
    """The figures of a whole cycle of at most `attempts` attempts over all paths."""
    walked = walk(paths, rules.firm, attempts=attempts, funded_fee=rules.funded_fee)
    cash = walked.cash(rules.firm.profit_split)
    low, middle, high = np.percentile(cash, [5, 50, 95])
    other_fees = walked.fees - walked.attempts * rules.firm.eval_fee
    paid_out = rules.firm.profit_split * walked.withdrawn
    return {
        "reached": float(walked.reached.mean()),
        "paid": float(walked.paid.mean()),
        "first_payout_day": (
            float(np.median(walked.first_payout_day[walked.paid])) if walked.paid.any() else None
        ),
        "mean": float(cash.mean()),
        "median": float(middle),
        "low": float(low),
        "high": float(high),
        "lost_money": float((cash < 0).mean()),
        "attempts": float(walked.attempts.mean()),
        "unfinished": float(walked.unfinished.mean()),
        # With one attempt each path pays the fee once, so this fee makes the mean exactly 0.
        "even_fee": float((paid_out - other_fees).mean() / walked.attempts.mean()),
    }


def _shown(value: object) -> str:
    if value is None or isinstance(value, bool):
        return {None: "none", True: "yes", False: "no"}[value]
    return f"{value:,}"


def _rule_lines(rules: Rules) -> list[str]:
    typed = "; ".join(f"{key} {_shown(value)}" for key, value in rules.typed.items())
    lines = [f"The rules, as you typed them: {typed}."]
    if rest := [f"{key} {_shown(v)}" for key, v in OPTIONAL.items() if key not in rules.typed]:
        lines.append(f"Not given, so set here: {', '.join(rest)}.")
    if rules.typed.get("lock_at") is not None and not rules.typed["trailing"]:
        lines.append("lock_at changes nothing here, because the loss limit does not trail.")
    return lines


def _many(attempts: int) -> str:
    return "1 attempt" if attempts == 1 else f"{attempts} attempts"


def _table(columns: list[tuple[str, dict]]) -> str:
    def percent(key: str) -> list[str]:
        return [f"{found[key] * 100:.1f}%" for _, found in columns]

    def money(key: str) -> list[str]:
        # Adding 0.0 turns a rounded -0 into 0.
        return [f"{round(found[key]) + 0.0:,.0f}" for _, found in columns]

    first = [found["first_payout_day"] for _, found in columns]
    return table(
        [
            ["", *(name for name, _ in columns)],
            ["Reached the target", *percent("reached")],
            ["Got a first payout", *percent("paid")],
            ["Median day of it", *("none" if day is None else f"{day:.0f}" for day in first)],
            ["Money, mean", *money("mean")],
            ["Money, median", *money("median")],
            ["Money, 5th percentile", *money("low")],
            ["Money, 95th percentile", *money("high")],
            ["Lost money", *percent("lost_money")],
            ["Attempts paid for", *(f"{found['attempts']:.2f}" for _, found in columns)],
            ["Unfinished at the end", *percent("unfinished")],
        ]
    )


def in_true_order(returns: np.ndarray, rules: Rules, attempts: int, days: int) -> dict | None:
    """How often 1 and `attempts` attempts work from each start day; None when the run is too short.

    Each window of days that follow each other is one path. The windows are a view of the returns,
    because a copy of all of them would fill the memory.
    """
    if len(returns) < FEWEST_IN_ORDER:
        return None
    length = days if len(returns) > days else len(returns) // 2
    windows = sliding_window_view(returns, length)
    worked = {
        str(n): float(walk(windows, rules.firm, attempts=n).reached.mean()) for n in (1, attempts)
    }
    return {"days": length, "start days": len(windows), **worked}


def _order_line(order: dict | None, attempts: int, days: int, held: int) -> str:
    if order is None:
        return (
            f"The run has only {held} days, too short to show this in the true order of its days."
        )
    line = (
        f"In the true order of the run's days, from each of {order['start days']} start days, one "
        f"attempt worked in {order['1'] * 100:.1f}% and {attempts} in a row in "
        f"{order[str(attempts)] * 100:.1f}%. These start days share most of their days, so they "
        "are few separate cases."
    )
    if order["days"] != days:
        line += (
            f" The run has only {held} days, so each start day has {order['days']} days here, half "
            f"of the run, and not {days}."
        )
    return line


def _several(found: dict, attempts: int) -> tuple[float, str]:
    """The formula for attempts that do not depend on each other, beside the drawn paths."""
    one, walked = found["1"]["reached"], found[str(attempts)]["reached"]
    formula = at_least_one(one, attempts)
    return formula, (
        f"If one attempt works in {one * 100:.1f}% of cases, {attempts} would give "
        f"{formula * 100:.1f}%, but only when they do not depend on each other. On paths that keep "
        f"only about {MEAN_BLOCK:.0f} days together, {attempts} attempts gave {walked * 100:.1f}%."
    )


def _even_line(own: dict, none: dict, fee: float) -> str:
    return (
        f"The fee at which the mean of one attempt is 0: {own['even_fee']:,.0f} with this run, "
        f"{none['even_fee']:,.0f} with no edge at all. You typed {fee:,.0f}."
    )


def _answer(run: int, rules: Mapping | None, size: float, attempts: int, days: int) -> Reading:
    typed = read_rules(rules)
    _settings(size, attempts, days)
    rec = load_run(run)
    frame = rec.market[1]
    if frame != "1d":
        raise RulesError(
            f"This needs a run on daily bars, because the limits are read once a day; run {run} "
            f"has bars of {frame or 'an unknown length'}."
        )
    returns = np.asarray(rec.result["returns"], dtype=float) * size
    if len(returns) < 2:
        raise RulesError(f"Run {run} has fewer than 2 daily returns, so no path can be drawn.")
    picks = draw(len(returns), days, np.random.default_rng(SEED))
    tried = list(dict.fromkeys((1, attempts)))
    data: dict = {
        name: {str(n): cycle(moves[picks], typed, n) for n in tried}
        for name, moves in (("run", returns), ("no edge", returns - returns.mean()))
    }
    columns = [
        (f"{lead}{_many(n)}", data[name][str(n)])
        for name, lead in (("run", ""), ("no edge", "No edge: "))
        for n in tried
    ]
    lines = [
        rec.headline(),
        *_rule_lines(typed),
        f"{PATHS:,} paths over {days:,} days of trading, drawn in blocks from the days of the run, "
        f"at {'the size' if size == 1 else f'{size:g} times the size'} of the test; size=0.5 "
        "halves each day.",
        "",
        _table(columns),
        "",
        "Money is your share of the payouts less all fees. A lost account is bought again the next "
        "day. An open profit on the last day is not counted, its fee is. No edge: the same paths "
        "with the mean day of the run taken out, so with no edge at all.",
        _even_line(data["run"]["1"], data["no edge"]["1"], typed.firm.eval_fee),
    ]
    if attempts > 1:
        data["formula"], several = _several(data["run"], attempts)
        data["true order"] = in_true_order(returns, typed, attempts, days)
        lines.append(f"{several} {_order_line(data['true order'], attempts, days, len(returns))}")
    if data["no edge"]["1"]["mean"] < 0:
        lines.append(NO_EDGE_COSTS)
    settings = {**typed.all, "size": size, "attempts": attempts, "days": days}
    lines += [*WORDS, SURVIVORS, record_look(rec.row, "challenge", settings)]
    return Reading("\n".join(lines), data)


def challenge(
    run: int,
    rules: Mapping | None = None,
    *,
    size: float = 1.0,
    attempts: int = 4,
    days: int = 252,
) -> Reading:
    """What recorded run `run` would have made of an offer with these `rules`, fees and all.

    `rules` needs account, target, max_loss, trailing and fee, read on the firm's page. `size`
    multiplies each day of the run, `attempts` is how often a lost account is bought at most.
    """
    try:
        return _answer(run, rules, size, attempts, days)
    except (RulesError, RecordedError) as problem:
        return Reading(str(problem), {})
