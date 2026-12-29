"""Is it the signal, or was everything going up? One setup beside five fair comparisons.

Random dates alone cannot answer that: a rule that only buys in uptrends beats them in any market
that trended. So the same matches are also set beside dates in the same kind of market, the same
rule on shuffled histories, plain drift, the same entries sold short, and random exits. The range
of each difference draws the matches again and subtracts the comparison of the same drawn matches,
so what both share cancels out. No line chooses anything, so the whole call is one try.

The assistant uses it for a question like "Is this my signal, or was everything going up?".
"""

from __future__ import annotations

import math
from time import monotonic

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.setup_lab.ahead import cut_counts
from alpha_terminal.setup_lab.compare_report import NAMES, render_compare
from alpha_terminal.setup_lab.controls import (
    FEW_MATCHES,
    RANDOM_DRAWS,
    ROUNDING,
    TRADES,
    held_share_and_width,
    kept_matches,
    scaled,
)
from alpha_terminal.setup_lab.facts import horizon_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.one_horizon import OneHorizon, read_one_horizon
from alpha_terminal.setup_lab.states import states
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    answers,
    complete_returns,
    forward_returns,
    generator,
    horizon_figures,
    look_key,
    record,
)
from alpha_validation.bar_permutation import OHLC, permute_bars

KIND = "setup_compare"
SHUFFLES = 200
DAY_SECONDS = 86400
SAME_KIND = ["200-bar average", "volatility"]
BETTER_THAN_ANY_DATE = (
    "The setup did better than any date, but not better than other dates in the same kind of "
    "market."
)


def _beside(
    own: np.ndarray,
    compared: np.ndarray,
    left_out: int,
    rng: np.random.Generator,
    factor: float | None = None,
) -> dict:
    """The setup's mean less the comparison's, with its 95% range.

    `compared` is one number, one per match, or one row per draw with one number per match.
    `factor` is that of `held_share_and_width`, for a comparison with the whole market.
    """
    n = len(own)
    if not n:
        empty = dict.fromkeys(("setup", "mean", "diff", "range"))
        return {"n": 0, "left_out": left_out, **empty}
    compared = np.broadcast_to(compared, (RANDOM_DRAWS, n))
    gaps = own - compared
    gaps[np.abs(gaps) < ROUNDING] = 0.0
    drawn = rng.integers(0, n, (RANDOM_DRAWS, n))
    diff = gaps.mean()
    low, high = np.percentile(np.take_along_axis(gaps, drawn, axis=1).mean(axis=1), [2.5, 97.5])
    if factor is not None:
        diff, low, high = scaled([diff, low, high], diff, factor)
    return {
        "n": n,
        "left_out": left_out,
        "setup": float(own.mean()),
        "mean": float(compared.mean()),
        "diff": float(diff),
        "range": None if n < FEW_MATCHES else (float(low), float(high)),
    }


def _drift(read: OneHorizon, rng: np.random.Generator) -> dict:
    """Beside every usable bar: the question of the random dates, so trades get the same width."""
    factor = None
    if read.facts["counted"] == TRADES:
        horizon = read.facts["horizon"]
        _, factor = held_share_and_width(read.usable, read.complete, horizon, horizon)
    return _beside(read.own, read.usable[1].mean(), 0, rng, factor)


def _same_kind(read: OneHorizon, labels: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Each match beside another bar with the same labels, drawn anew in each draw."""
    positions, returns = read.usable
    known = labels.notna().all(axis=1).to_numpy()
    kinds = labels.to_numpy(dtype=object)
    kept, columns = [], []
    for i, bar in enumerate(read.complete):
        if not known[bar]:
            continue
        alike = (kinds[positions] == kinds[bar]).all(axis=1) & (positions != bar)
        if alike.any():
            kept.append(i)
            columns.append(rng.choice(returns[alike], RANDOM_DRAWS))
    compared = np.column_stack(columns) if columns else np.empty((RANDOM_DRAWS, 0))
    return _beside(read.own[kept], compared, len(read.own) - len(kept), rng)


def _mirror(df: pd.DataFrame, read: OneHorizon, borrow_pct: float) -> np.ndarray:
    """The same entries sold short: minus the price move, the same commission, the borrow cost."""
    horizon, cost = read.facts["horizon"], 2 * read.facts["commission_pct"] / 100
    days = df["ts"].to_numpy(dtype=np.int64) // DAY_SECONDS
    held = days[read.complete + horizon] - days[read.complete + 1] + 1
    return -(read.own + cost) - cost - borrow_pct / 100 * held / 365


def _random_exits(df: pd.DataFrame, read: OneHorizon, rng: np.random.Generator) -> dict:
    """Each match held for a random number of bars whose mean is the horizon."""
    horizon, cost = read.facts["horizon"], 2 * read.facts["commission_pct"] / 100
    fits = read.complete + 2 * horizon - 1 < len(df)
    bars = read.complete[fits]
    opened, close = df["open"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float)
    held = rng.integers(1, 2 * horizon, (RANDOM_DRAWS, len(bars)))
    compared = close[bars + held] / opened[bars + 1] - 1 - cost
    return _beside(read.own[fits], compared, int((~fits).sum()), rng)


def _prices(df: pd.DataFrame) -> OHLC:
    """The bars with each high and low widened to hold the open and the close."""
    opened, high, low, close = (
        df[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close")
    )
    return OHLC(
        open=opened,
        high=np.fmax.reduce([opened, high, close]),
        low=np.fmin.reduce([opened, low, close]),
        close=close,
    )


def _shuffled_copy(df: pd.DataFrame, prices: OHLC, seed: list[int]) -> pd.DataFrame:
    """The bars in another order between the same first bar and the same last close."""
    copy = permute_bars(prices, rng=np.random.default_rng(seed))
    # `permute_bars` draws the order of the bars first, so the same seed gives it again.
    order = 1 + np.random.default_rng(seed).permutation(len(df) - 1)
    return df.assign(
        open=copy.open,
        high=copy.high,
        low=copy.low,
        close=copy.close,
        volume=df["volume"].to_numpy()[np.r_[0, order]],
    )


def _shuffled(df: pd.DataFrame, rule: Rule, read: OneHorizon, seconds: float) -> dict:
    """The mean of the same rule on shuffled histories, until `seconds` are used up."""
    warmup, horizon, pct, seed = (
        read.facts[name] for name in ("warmup", "horizon", "commission_pct", "seed")
    )
    found: dict = {"asked": SHUFFLES, "seconds": seconds, "read": 0, "no_match": 0}
    found |= {"errors": {}, "problem": "", "with_match": 0, "means": []}
    found |= dict.fromkeys(("middle", "low", "high", "share"))
    try:
        prices = _prices(df)
    except DataError as error:
        return found | {"problem": str(error)}
    started = monotonic()
    for i in range(SHUFFLES):
        if monotonic() - started >= seconds:
            break
        found["read"] += 1
        copy = _shuffled_copy(df, prices, [seed, i])
        try:
            mask = answers(copy, rule)
        except RULE_ERRORS as error:
            found["errors"][i + 1] = f"{type(error).__name__}: {error}"
            continue
        true_bars = [int(p) for p in np.flatnonzero(mask) if p >= warmup]
        # In the way of the real rule, or the copies would answer another question.
        matches = kept_matches(true_bars, read.facts["counted"], horizon)
        usable = forward_returns(copy, warmup, horizon, pct)
        own = complete_returns(matches, usable)[1]
        if len(own):
            found["means"].append(float(own.mean()))
        else:
            found["no_match"] += 1
    if found["means"]:
        means = np.array(found["means"])
        low, middle, high = (float(v) for v in np.percentile(means, [5, 50, 95]))
        # The same bars added in another order differ in the last digits; that is as good.
        share = float((means >= read.own.mean() - ROUNDING).mean())
        found |= {"middle": middle, "low": low, "high": high, "share": share}
        found["with_match"] = len(means)
    return found


def _facts(data: dict) -> list[str]:
    """The plain facts: which comparisons the setup cannot be told apart from."""

    def holds_0(row: dict) -> bool:
        return row["range"] is not None and row["range"][0] <= 0 <= row["range"][1]

    lines = data["lines"]
    facts = horizon_facts(data) + [
        f"cannot be told apart from {NAMES[name]}" for name, row in lines.items() if holds_0(row)
    ]
    random_range = data["horizons"][data["horizon"]]["range"]
    if holds_0(lines["same_kind"]) and random_range is not None and random_range[0] > 0:
        facts.append(BETTER_THAN_ANY_DATE)
    return facts


def compare_setup(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int = 0,
    horizon: int = 20,
    commission_pct: float | None = None,
    borrow_pct: float = 1.0,
    seed: int = 7,
    seconds: float = 300,
) -> SetupLabResult:
    """One setup beside random dates and five fair comparisons.

    For the question "Is this my signal, or was everything going up?". `df`, `rule` and `warmup`
    are those of `setup_lab`; `horizon` is the number of bars held and `borrow_pct` the yearly cost
    of selling short. Give `run_python` a timeout of 600: the shuffled histories stop by themselves
    after `seconds`, and the answer then says how many were read.
    """
    if not (math.isfinite(borrow_pct) and borrow_pct >= 0):
        raise SetupLabError("borrow_pct must be a number of 0 or more.")
    if seed < 0:
        raise SetupLabError("seed must be a whole number of 0 or more.")
    read = read_one_horizon(
        df,
        rule,
        symbol=symbol,
        warmup=warmup,
        horizon=horizon,
        commission_pct=commission_pct,
        seed=seed,
        purpose="compare",
    )
    if isinstance(read, str):
        # No return was looked at, so there is no try to record.
        return SetupLabResult(text=read, data={"symbol": symbol, "lines": {}, "match_bars": []})
    ts = df["ts"].to_numpy(dtype=np.int64)
    question = f"{symbol}|{horizon}|{seed}"
    # One generator a line, so a change in one line never moves the draws of another.
    rngs = {name: generator(f"{question}|{name}") for name in NAMES}
    labels = states(df)[SAME_KIND]
    kept = read.facts["match_bars"]
    data: dict = {
        **read.facts,
        "borrow_pct": float(borrow_pct),
        "usable": len(read.usable[1]),
        "match_labels": labels.iloc[read.complete].to_numpy(dtype=object).tolist(),
        # The random dates are those of `setup_lab` for the same question.
        "horizons": {
            horizon: horizon_figures(
                ts, kept, read.usable, horizon, question, read.facts["counted"]
            )
        },
        "lines": {
            "same_kind": _same_kind(read, labels, rngs["same_kind"]),
            "drift": _drift(read, rngs["drift"]),
            "mirror": _beside(read.own, _mirror(df, read, borrow_pct), 0, rngs["mirror"]),
            "random_exits": _random_exits(df, read, rngs["random_exits"]),
        },
        "shuffled": _shuffled(df, rule, read, seconds),
    }
    data["facts"] = _facts(data)
    settings = [KIND, symbol, kept, warmup, horizon, data["commission_pct"]]
    key = look_key(df, [*settings, data["borrow_pct"], seed])
    options = {"horizons": [horizon], "borrow_pct": data["borrow_pct"]}
    record(KIND, data, 1, options, key, lookahead=cut_counts(data["lookahead"]))
    return SetupLabResult(text=render_compare(data), data=data)
