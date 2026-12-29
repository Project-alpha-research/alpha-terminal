"""One account split between several ideas in four ways, with equal parts always beside the others.

Why it is built this way: a clever split must be worked out from past returns, and that estimate is
often worse than none. So `mix_book` books the same ideas four times on the same days, and each of
the three estimated ways is read as a difference to equal parts, with a range. The returns are those
the runs stored, joined on their common days by `together`, so no script is run again. A person can
keep the row they like most, so the call counts as four tries.

`add_to_mix` reads one more idea beside those already held: an idea can be good alone and bring
nothing. It books the account twice, without the idea and with it, on the same days. Only the
account with it is new, so that call is one try.

Ask the assistant: "How should I split my account between my ideas?" or "Does run 18 help what I
already have?"
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from alpha_terminal.engine import state, trials
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.paired import sharpe_difference
from alpha_terminal.engine.stats import YEAR_SECONDS, curve_figures, measured_bars_per_year
from alpha_terminal.engine.walkforward import sharpe
from alpha_terminal.ideas.added import left_over
from alpha_terminal.ideas.bets import STILL, separate_bets
from alpha_terminal.ideas.mix_add import nothing_left, text_with
from alpha_terminal.ideas.mix_book import MIN_DAYS, PAST_DAYS, WAYS, Mix, mix
from alpha_terminal.ideas.mix_report import text_of
from alpha_terminal.ideas.saved import SavedIdeaError, load_ideas, saved_idea
from alpha_terminal.ideas.together import NO_TEST, Joined, joined_returns, said_lines
from alpha_terminal.journal import JournalError
from alpha_terminal.research.correlations import STOCKS, read_closes
from alpha_terminal.research.market_links import weather
from alpha_terminal.setup_lab.study import record
from alpha_terminal.text import Reading, cut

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
        return _one_sentence(_no_account(found.returns), found.left_out)
    data = _facts(found, (pct, source), paper) | {"past_days": PAST_DAYS}
    data |= _read(found.returns, pct / 100, data["look_key"])
    data["notes"] = [*made.notes, *data["notes"]]
    data |= _tries(data["look_key"], len(WAYS))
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


def add_to_mix(
    run: int | str,
    *,
    to: int | str | Sequence[int | str] | None = None,
    way: str = "equal",
    commission_pct: float | None = None,
) -> Reading:
    """What the idea `run` (a run number or a saved name) brings to the ideas `to`.

    Without `to` these are all other saved ideas. `way` is one of the four of `mix_ideas`, and
    `commission_pct` is paid as there.
    """
    if way not in WAYS:
        return _one_sentence(f"way must be one of these: {', '.join(WAYS)}.", [])
    try:
        found = _new_beside_old(run, to)
    except SavedIdeaError as error:
        return _one_sentence(str(error), [])
    if found.too_few:
        return _one_sentence(found.too_few, found.left_out)
    with state.call(KIND) as made:
        pct, source = cost_pct({"commission_pct": commission_pct})
    days = found.returns
    without, with_it = (mix(table, way, pct / 100) for table in (days.iloc[:, :-1], days))
    if without is None or with_it is None:
        return _one_sentence(_no_account(days), found.left_out)
    *old, new = [idea.run for idea in found.ideas]
    data = _facts(found, (pct, source), False, ("add", new, way))
    data |= {"way": way, "past_days": PAST_DAYS}
    data |= _read_added(days, {"without it": without, "with it": with_it}, data["look_key"])
    data["notes"] = [*made.notes, *data["notes"]]
    data |= _tries(data["look_key"], 1)
    returns = with_it.returns
    record(
        KIND,
        data,
        1,
        {"added": new, "to": old, "way": way},
        data["look_key"],
        readings={"sharpeRatio": data["rows"]["with it"]["sharpe"]},
        variant_sharpes=[sharpe(returns.to_numpy())] if returns.std() > STILL else [],
    )
    return Reading(text_with(data), data)


def _new_beside_old(run: int | str, to: int | str | Sequence[int | str] | None) -> Joined:
    """The old ideas and, last, the new one, on the days they share."""
    new = _name_and_run(run)
    if new is None:
        raise SavedIdeaError(
            f"No idea is saved as {cut(run, 30)}. Send a run number or the name of a saved idea."
        )
    if new[1] is None:
        raise SavedIdeaError(
            f'"{new[0]}" has no test yet. Test it and save the run under the same name first.'
        )
    said = []
    if to is None:
        held = [(idea["name"], idea["run"]) for idea in load_ideas()]
    else:
        asked = [to] if isinstance(to, int | str) else to
        pairs = {one: _name_and_run(one) for one in asked}
        said = [
            f"Left out: {cut(one, 30)}: no idea is saved as this."
            for one, pair in pairs.items()
            if pair is None
        ]
        # A run that is named twice is one idea.
        held = list({pair[1] or pair[0]: pair for pair in pairs.values() if pair}.values())
    said += [f"Left out: {cut(name, 30)}: {NO_TEST}" for name, held_run in held if held_run is None]
    held = [pair for pair in held if pair[1] is not None]
    old = [pair for pair in held if pair[1] != new[1]]
    if len(old) < len(held):
        said.insert(
            0, f"Run {new[1]} is already one of these ideas, so it was taken out of them first."
        )
    if not old:
        need = "There is no other idea to set it beside. Save an idea, or send runs with to=."
        return Joined([], said, pd.DataFrame(), need)
    return _joined([*old, new], said)


def _name_and_run(asked: int | str) -> tuple[str, int | None] | None:
    """The run is None for a saved idea that has no test yet."""
    if not isinstance(asked, str):
        return f"run {asked}", asked
    idea = saved_idea(asked)
    return (idea["name"], idea["run"]) if idea else None


def _joined(pairs: Sequence[tuple[str, int]], said: list[str]) -> Joined:
    """These ideas, each under its own name and in this order; the last one is the new one."""
    found = joined_returns(runs=[run for _, run in pairs])
    by_run = {idea.run: idea for idea in found.ideas}
    kept = [(name, run) for name, run in pairs if run in by_run]
    ideas = [replace(by_run[run], name=name) for name, run in kept]
    left_out, count = [*said, *found.left_out], len(found.returns)
    if pairs[-1][1] not in by_run:
        return Joined(ideas, left_out, pd.DataFrame(), "The new idea has no returns to read.")
    if len(ideas) < 2:
        return Joined(ideas, left_out, pd.DataFrame(), found.too_few)
    if count < MIN_DAYS:
        need = f"{nothing_left(count or '0 or 1')} Choose ideas over the same years with to=."
        return Joined(ideas, left_out, found.returns, need)
    returns = found.returns[[f"run {run}" for _, run in kept]]
    return Joined(ideas, left_out, returns.set_axis([name for name, _ in kept], axis=1))


def _no_account(days: pd.DataFrame) -> str:
    return (
        f"These ideas share {len(days)} days, and no month begins after the first {MIN_DAYS} of "
        "them, so there is no account to read."
    )


def _one_sentence(need: str, left_out: list[str]) -> Reading:
    text = " ".join([need, *said_lines(left_out)]).replace("\n", " ")
    return Reading(text, {"left_out": left_out})


def _facts(
    found: Joined, cost: tuple[float, str], paper: bool, asked: Sequence[object] = ()
) -> dict:
    """What `study.record` reads, with a look key that does not depend on the order of the ideas.

    `asked` is what else makes this look another one.
    """
    ideas, days = found.ideas, found.returns
    # A followed idea of the edge hunt has no run; those come last, by name.
    order = sorted(
        range(len(ideas)), key=lambda i: (ideas[i].run is None, ideas[i].run or 0, ideas[i].name)
    )
    seconds = days.index.as_unit("s").asi8
    digest = hashlib.sha256(json.dumps([[ideas[i].run for i in order], cost[0], *asked]).encode())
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
    data = _accounts(days, made)
    accounts, per_year = data["accounts"], data["per_year"]
    # By place: two ideas may have the same name.
    singles = {i: days.iloc[:, i][accounts["equal"].index[0] :] for i in range(days.shape[1])}
    return {
        **data,
        "singles": {i: _figures(data["start"], one) for i, one in singles.items()},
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


def _accounts(days: pd.DataFrame, made: Mapping[str, Mix]) -> dict:
    """The figures of accounts that begin on the same day, after the cost of moving money."""
    accounts = {name: one.returns for name, one in made.items()}
    index = next(iter(accounts.values())).index
    start = int(days.index[days.index.get_loc(index[0]) - 1].timestamp())
    seconds = index.as_unit("s").asi8
    years = (seconds[-1] - start) / YEAR_SECONDS
    return {
        "accounts": accounts,
        "first": f"{index[0]:%Y-%m-%d}",
        "start": start,
        "per_year": measured_bars_per_year(np.r_[start, seconds]) or 0.0,
        "rows": {
            name: {**_figures(start, one.returns), "moved": one.cost / years * 100}
            for name, one in made.items()
        },
    }


def _read_added(days: pd.DataFrame, made: Mapping[str, Mix], look_key: str) -> dict:
    """What the last idea of `days` brings: by itself, to the account and to the separate bets."""
    data = _accounts(days, made)
    per_year = measured_bars_per_year(days.index.as_unit("s").asi8) or 0.0
    seed, table = f"add-to-mix:{look_key}", days.to_numpy().T
    alone, beside = (one.weights.iloc[-1].to_numpy() for one in made.values())
    return {
        **data,
        "own": left_over(days.iloc[:, -1], days.iloc[:, :-1], per_year, seed),
        "beside": sharpe_difference(*data["accounts"].values(), data["per_year"], seed),
        "bets": (separate_bets(table[:-1]), separate_bets(table)),
        "weights": made["with it"].weights,
        "each_less": bool((beside[:-1] < alone).all()),
        **_by_weather(data["accounts"], data["per_year"]),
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
    fell = weather(closes[STOCKS], next(iter(series.values())).index).dropna()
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


def _tries(look_key: str, own: int) -> dict:
    """The tries on mixes so far, with the `own` ones of this call."""
    try:
        earlier = trials.earlier_looks(read_rows(), f"{SYMBOL}|1d", look_key)[0]
    except LedgerError:
        earlier = 0  # the write that follows fails the same way and says so
    return {"own_tries": own, "tries": earlier + own}
