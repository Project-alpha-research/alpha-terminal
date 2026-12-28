"""One account split between several ideas in four ways, with equal parts always beside the others.

Why it is built this way: a clever split must be worked out from past returns, and that estimate is
often worse than none. So `mix_book` books the same ideas four times on the same days, and each of
the three estimated ways is read as a difference to equal parts, with a range. The returns are those
the runs stored, joined on their common days by `together`, so no script is run again. A person can
keep the row they like most, so the call counts as four tries.

Ask the assistant: "How should I split my account between my ideas?"
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine import state, trials
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.paired import sharpe_difference
from alpha_terminal.engine.stats import YEAR_SECONDS, curve_figures, measured_bars_per_year
from alpha_terminal.engine.walkforward import sharpe
from alpha_terminal.ideas.mix_book import MIN_DAYS, PAST_DAYS, WAYS, mix
from alpha_terminal.ideas.mix_report import text_of
from alpha_terminal.ideas.saved import SavedIdeaError
from alpha_terminal.ideas.together import Joined, joined_returns, said_lines
from alpha_terminal.ideas.together_figures import STILL
from alpha_terminal.journal import JournalError
from alpha_terminal.research.correlations import STOCKS, read_closes
from alpha_terminal.research.market_links import weather
from alpha_terminal.setup_lab.study import record
from alpha_terminal.text import Reading

KIND = "mix"
SYMBOL = "MIX"


def mix_ideas(
    names: Sequence[str] | None = None,
    *,
    runs: Sequence[int] | None = None,
    paper: bool = False,
    commission_pct: float | None = None,
) -> Reading:
    """Split one account between the saved ideas, `runs`, or the paper days of followed ideas.

    `commission_pct` is paid a side on the money moved between ideas; the costs of each idea are in
    its own returns already.
    """
    if names is not None and runs is not None:
        return _one_sentence("Choose the ideas by their names or by their runs, not by both.", [])
    try:
        found = joined_returns(names, runs, paper)
    except (SavedIdeaError, JournalError) as error:
        return _one_sentence(str(error), [])
    if found.too_few:
        return _one_sentence(found.too_few, found.left_out)
    with state.call(KIND) as made:
        pct, source = cost_pct({"commission_pct": commission_pct})
    if mix(found.returns, "equal", pct / 100) is None:
        need = (
            f"These ideas share {len(found.returns)} days, and no month begins after the first "
            f"{MIN_DAYS} of them, so there is no account to read."
        )
        return _one_sentence(need, found.left_out)
    data = _facts(found, (pct, source), paper)
    data |= _read(found.returns, pct / 100, data["look_key"])
    data["notes"] = [*made.notes, *data["notes"]]
    data |= _tries(data["look_key"])
    record(
        KIND,
        data,
        len(WAYS),
        {"runs": [idea.run for idea in found.ideas], "paper": paper},
        data["look_key"],
        readings={"sharpeRatio": data["rows"]["equal"]["sharpe"]},
        variant_sharpes=data["per_bar"],
    )
    return Reading(text_of(data), data)


def _one_sentence(need: str, left_out: list[str]) -> Reading:
    text = " ".join([need, *said_lines(left_out)]).replace("\n", " ")
    return Reading(text, {"left_out": left_out})


def _facts(found: Joined, cost: tuple[float, str], paper: bool) -> dict:
    """What `study.record` reads, with a look key that does not depend on the order of the ideas."""
    ideas, days = found.ideas, found.returns
    order = sorted(range(len(ideas)), key=lambda i: (ideas[i].run, ideas[i].name))
    seconds = days.index.as_unit("s").asi8
    digest = hashlib.sha256(json.dumps([[ideas[i].run for i in order], cost[0]]).encode())
    digest.update(seconds.tobytes())
    digest.update(days.iloc[:, order].to_numpy(dtype=np.float64).tobytes())
    return {
        "symbol": SYMBOL,
        "bars_from": int(seconds[0]),
        "bars_to": int(seconds[-1]),
        "bar_count": len(days),
        "commission_pct": cost[0],
        "commission_from": cost[1],
        "warmup": MIN_DAYS,
        "seed": 0,
        "look_key": digest.hexdigest(),
        "ideas": ideas,
        "left_out": found.left_out,
        "days": days,
        "paper": paper,
    }


def _read(days: pd.DataFrame, rate: float, look_key: str) -> dict:
    """The four accounts and each idea alone, all from the first day that money was split on."""
    made = {way: mix(days, way, rate) for way in WAYS}
    accounts = {way: one.returns for way, one in made.items()}
    first = accounts["equal"].index[0]
    before = days.index[days.index.get_loc(first) - 1]
    # By place: two ideas may have the same name.
    singles = {i: days.iloc[:, i][first:] for i in range(days.shape[1])}
    seconds = accounts["equal"].index.as_unit("s").asi8
    start = int(before.timestamp())
    per_year = measured_bars_per_year(np.r_[start, seconds]) or 0.0
    years = (seconds[-1] - start) / YEAR_SECONDS
    rows = {way: _figures(start, one) for way, one in accounts.items()}
    for way, one in made.items():
        rows[way]["moved"] = one.cost / years * 100
    return {
        "accounts": accounts,
        "first": f"{first:%Y-%m-%d}",
        "per_year": per_year,
        "rows": rows,
        "singles": {i: _figures(start, one) for i, one in singles.items()},
        "per_bar": [sharpe(one.to_numpy()) for one in accounts.values() if one.std() > STILL],
        "beside_equal": {
            way: sharpe_difference(
                accounts["equal"], accounts[way], per_year, f"mix:{look_key}:{way}"
            )
            for way in WAYS
            if way != "equal"
        },
        "weights": {way: one.weights for way, one in made.items()},
        "still": [i for i in singles if made["calm"].weights.iloc[-1, i] == 0],
        **_by_weather({**accounts, **singles}, per_year),
    }


def _figures(start: int, returns: pd.Series) -> dict:
    """Return a year, Sharpe and worst fall of an account that begins with 1 at `start`.

    The Sharpe is None when the returns do not vary.
    """
    worth = np.r_[1.0, np.cumprod(1 + returns.to_numpy())]
    stamps = np.r_[start, returns.index.as_unit("s").asi8]
    curve = [[float(t), float(w)] for t, w in zip(stamps, worth, strict=True)]
    with state.call(KIND):
        growth, found, fall = curve_figures(curve, 1.0, float(worth[-1]))
    return {"return": growth, "sharpe": found if returns.std() > STILL else None, "fall": fall}


def _by_weather(series: dict, per_year: float) -> dict:
    """The mean return a year on calm and on falling days; no figures without SPY's bars."""
    closes, _, said = read_closes([STOCKS])
    if STOCKS not in closes:
        return {"notes": said, "fell": None, "weather": {}}
    fell = weather(closes[STOCKS], series["equal"].index).dropna()
    falling = fell.index[fell.astype(bool)]
    calm = fell.index[~fell.astype(bool)]

    def mean(returns: pd.Series, days: pd.DatetimeIndex) -> float:
        return float(returns.loc[days].mean()) * per_year * 100 if len(days) else math.nan

    return {
        "notes": said,
        "fell": fell,
        "calm_days": len(calm),
        "falling_days": len(falling),
        "weather": {
            key: {"calm": mean(one, calm), "falling": mean(one, falling)}
            for key, one in series.items()
        },
    }


def _tries(look_key: str) -> dict:
    """The tries on mixes so far, with the four of this call."""
    try:
        earlier = trials.earlier_looks(read_rows(), f"{SYMBOL}|1d", look_key)[0]
    except LedgerError:
        earlier = 0  # the write that follows fails the same way and says so
    return {"tries": earlier + len(WAYS), "past_days": PAST_DAYS}
