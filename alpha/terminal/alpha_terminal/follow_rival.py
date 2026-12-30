"""Two questions about a followed idea: would a pause have helped, and does a newer version do more?

`print(pause_and_rival("Turn of the month on SPY"))` draws a second line on paper that leaves out
days after a fall (`engine/pause.py`), and sets a challenger (`follow(name, challenger=18)`) beside
the idea on the days both have.

Why it is built this way: both answers come from days that did not exist when the idea was tested,
and nothing acts on them. A follow is short, so the same pause is also drawn over the test's own
days before the start. Each return stands beside the faults of its bars: those of the paper days as
the scan noted them, those of the test from its ledger row. The two versions share most of their
good and bad days, so their Sharpe ratios are compared on the same days drawn again together
(`engine/paired.py`), with a range. No order is sent, nothing here imports the code that talks to a
broker, and no ledger row is written: idea and challenger were chosen before these days came.

Prompts that use it: "Would a pause after a 10% fall have helped?" and "Follow run 18 beside my idea
and tell me which one does better."
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contracts_note, dividend_note
from alpha_terminal.engine.loss_parts import midnight
from alpha_terminal.engine.paired import MIN_DAYS, sharpe_difference
from alpha_terminal.engine.pause import pause_line
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    find_row,
    load_run,
    warnings_of,
)
from alpha_terminal.engine.run_series import returns_by_bar, side_by_bar
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.stats import measured_bars_per_year, sharpe_per_bar
from alpha_terminal.follow.book import (
    FINISHED_ONLY,
    GONE,
    HUNT,
    active,
    bar_faults,
    challenger_of,
    cost_words,
    journal,
    paper_days,
    tested_as,
)
from alpha_terminal.follow.replay import kept_bars
from alpha_terminal.ideas.saved import SETUP_LAB
from alpha_terminal.journal import JournalError
from alpha_terminal.text import Reading, cut, day, fit, table

NAME_CHARS = 60


@dataclass(frozen=True)
class Line:
    """The days of one account: the return into each, and whether a position was carried into it."""

    returns: pd.Series
    held: np.ndarray


def _deepest_fall(returns: np.ndarray) -> float:
    worth = np.cumprod(1 + returns)
    return float((1 - worth / np.maximum(np.maximum.accumulate(worth), 1.0)).max(initial=0.0))


def _total(returns: np.ndarray) -> float:
    return float(np.prod(1 + returns) - 1)


def _sharpe(returns: np.ndarray, per_year: float | None) -> str:
    per_bar = sharpe_per_bar(returns)
    if per_bar is None or not per_year:
        return "not defined"
    return f"{per_bar * math.sqrt(per_year):.2f}"


def _paper_returns(rows: Sequence[Mapping], follow_id: str) -> pd.Series:
    """What the paper account made on each day, by epoch seconds."""
    made = paper_days(rows, follow_id).returns
    return pd.Series(list(made.values()), index=[midnight(on) for on in made], dtype="float64")


# --- the pause -----------------------------------------------------------------------------------


def _followed_line(rows: Sequence[Mapping], follow_id: str) -> Line:
    positions = [seen.position for seen in paper_days(rows, follow_id).seen.values()]
    # The first day is counted as not held: what was carried into it was not a paper position.
    held = [False, *(position not in ("none", GONE.position) for position in positions[:-1])]
    returns = _paper_returns(rows, follow_id)
    return Line(returns, np.array(held[: len(positions)], dtype=bool))


def _tested(plan: Mapping) -> Recorded:
    """The test with its bars and trades; a Setup Lab idea has those of the rerun at its start."""
    if plan["kind"] != SETUP_LAB:
        return load_run(plan["run"])
    result = load_result(plan["result_sha256"] or "")
    return Recorded({}, plan["script"], kept_bars(plan["bars_sha256"]), {}, result)


def _tested_line(plan: Mapping) -> Line | None:
    """The test's own days up to the start day; None when what it stored is missing."""
    try:
        rec = _tested(plan)
    except (RunStoreError, RecordedError):
        return None
    returns = returns_by_bar(rec)
    # A side is held from its bar into the next, so it is carried into the next bar.
    held = side_by_bar(rec).shift(1, fill_value=0).reindex(returns.index, fill_value=0) != 0
    before = returns.index <= midnight(plan["start"])
    return Line(returns[before], held[before].to_numpy()) if before.any() else None


def _pause_rows(name: str, line: Line, fall: float, back: float, rate: float) -> tuple[list, bool]:
    """The two rows of the table, and whether the day after the last one would be left out."""
    returns = line.returns.to_numpy()
    made = pause_line(returns, line.held, fall=fall / 100, back=back / 100, rate=rate)
    # One more day that does nothing: the closes so far decide about it.
    nothing = pause_line(
        np.r_[returns, 0.0], np.r_[line.held, False], fall=fall / 100, back=back / 100, rate=rate
    )
    rows = [
        [f"{name}, as it is", f"{_total(returns):+.1%}", f"{_deepest_fall(returns):.1%}", "", ""],
        [
            f"{name}, with the pause",
            f"{_total(made.returns):+.1%}",
            f"{_deepest_fall(made.returns):.1%}",
            str(made.pauses),
            str(int(made.out.sum())),
        ],
    ]
    return rows, bool(nothing.out[-1])


def _span(line: Line) -> str:
    days = line.returns.index
    return f"{len(days)} days, {day(days[0])} to {day(days[-1])}"


def _changed_words(rows: Sequence[Mapping], follow_id: str) -> str:
    """How the days count that read differently later; empty when there is none."""
    changed = {r["day"] for r in rows if r["type"] == "changed" and r["follow"] == follow_id}
    if not changed:
        return ""
    days = "1 day reads" if len(changed) == 1 else f"{len(changed)} days read"
    how = paper_days(rows, follow_id).how_counted(changed)
    return f"{days} differently later. {how}"


def _faults(rows: Sequence[Mapping], plan: Mapping, who: str) -> list[str]:
    """The faults of the bars since the start of one follow, with the name of whose they are."""
    found = bar_faults(rows, plan["follow"])
    return [f"{who}, since its start: {' '.join(found)}"] if found else []


def _test_doubts(plan: Mapping) -> list[str]:
    """What was wrong with the run the follow began with, as its ledger row holds it."""
    try:
        return warnings_of(find_row(plan["run"]))
    except RecordedError:
        return []


def _pause_text(
    rows: Sequence[Mapping], plan: Mapping, fall: float, back: float
) -> tuple[str, bool]:
    """The part on the pause, and whether it shows a return."""
    rate = float(plan["options"]["commission_pct"]) / 100
    seen = _followed_line(rows, plan["follow"])
    shown = [["", "Return", "Deepest fall", "Pauses", "Days left out"]]
    said = [
        f"The pause: out from the day after a close {fall:g}% below the highest one, back in from "
        f"the day after the account that always runs is within {back:g}% of its high."
    ]
    now = ""
    if len(seen.returns):
        made, paused = _pause_rows("Follow", seen, fall, back, rate)
        shown += made
        said.append(f"Follow: {_span(seen)}.")
        if plan.get("hides_open"):
            said.append(FINISHED_ONLY)
        said += _faults(rows, plan, "The idea")
        now = f"The line with the pause is {'paused' if paused else 'not paused'} now."
    else:
        said.append("Follow: no paper day yet.")
    if changed := _changed_words(rows, plan["follow"]):
        said.append(changed)
    tested = _tested_line(plan)
    if plan.get("kind") == HUNT:
        said.append("Test before the start: the edge hunt stores no positions, so it has no line.")
    elif tested is None:
        said.append("Test before the start: its stored days are missing.")
    else:
        shown += _pause_rows("Test", tested, fall, back, rate)[0]
        said += [f"Test before the start: {_span(tested)}.", *_test_doubts(plan)]
    warning = (
        f"A pause also misses the recovery. {fall:g}% and {back:g}% are settings you can change; "
        "trying several and keeping the best one fits the past."
    )
    has_returns = len(shown) > 1
    drawn = [table(shown)] if has_returns else []
    text = "\n".join([" ".join(said), *drawn, " ".join(filter(None, [now, warning]))])
    return text, has_returns


# --- the challenger ------------------------------------------------------------------------------


def _count(rows: Sequence[Mapping], plan: Mapping) -> int:
    """How many versions were followed beside the idea; one that is started again is no new one."""
    began = [row for row in rows if row["type"] == "start" and row.get("beside") == plan["idea"]]
    return len({(row["idea"], row["script"]) for row in began})


def _range_line(found: Mapping | None, days: int) -> str:
    if days < MIN_DAYS:
        return f"Too few common days for a range: {days} of {MIN_DAYS}."
    if found is None:
        return "One of the two does not vary on these days, so there is no range."
    low, high = found["low"], found["high"]
    if low <= 0 <= high:
        tells = "These days cannot tell the two apart."
    else:
        side, higher = ("above", "challenger") if low > 0 else ("below", "idea")
        tells = f"The whole range is {side} 0: on these days the {higher} had the higher Sharpe."
    return (
        f"The challenger's Sharpe less the idea's is {found['difference']:+.2f}, with a 95% range "
        f"from {low:+.2f} to {high:+.2f}. {tells}"
    )


def _side_by_side(rows: Sequence[Mapping], plan: Mapping, rival: Mapping) -> tuple[list[str], dict]:
    """Both on the days they have in common since the challenger began, and the figures."""
    follows = {"idea": plan["follow"], "rival": rival["follow"]}
    pair = {name: _paper_returns(rows, follow_id) for name, follow_id in follows.items()}
    both = pd.concat(pair, axis=1, join="inner").sort_index()
    both = both[both.index > midnight(rival["start"])]
    if both.empty:
        return ["There is no common day yet."], {"common_days": 0, "difference": None}
    per_year = measured_bars_per_year(both.index.to_numpy())
    found = None
    if per_year is not None:
        seed = f"{plan['idea']}|{rival['run']}"
        found = sharpe_difference(both["idea"], both["rival"], per_year, seed)
    shown = [[f"{len(both)} common days", "Paper return", "Sharpe", "Deepest fall"]]
    for name, key in (("Idea", "idea"), (f"Run {rival['run']}", "rival")):
        own = both[key].to_numpy()
        figures = [f"{_total(own):+.1%}", _sharpe(own, per_year), f"{_deepest_fall(own):.1%}"]
        shown.append([name, *figures])
    lines = [table(shown), _range_line(found, len(both))]
    return lines, {"common_days": len(both), "difference": found}


def _rival_text(rows: Sequence[Mapping], plan: Mapping, rival: Mapping | None) -> tuple[str, dict]:
    count = _count(rows, plan)
    were = "1 challenger was" if count == 1 else f"{count} challengers were"
    always = ["Nothing changes by itself. The followed idea stays the followed idea."]
    if count:
        always.append(
            f"{were} followed beside this idea so far. The best of several looks better than it is."
        )
    if rival is None:
        none = 'No challenger is followed beside it. Ask: "Follow run 18 beside my idea."'
        return "\n".join([none, *always]), {}
    market = rival["symbol"]
    lines = [
        f"Challenger: run {rival['run']}, {market} 1d, "
        f"{cost_words(rival['options']['commission_pct'])}, beside it since {rival['start']}."
    ]
    if market != plan["symbol"]:
        lines.append(
            f"The two are on two markets ({plan['symbol']} and {market}): only common days count."
        )
    if changed := _changed_words(rows, rival["follow"]):
        lines.append(f"Challenger: {changed}")
    if rival.get("hides_open"):
        lines.append(f"Challenger: {FINISHED_ONLY}")
    compared, data = _side_by_side(rows, plan, rival)
    lines += compared
    if data["common_days"]:
        lines += _faults(rows, rival, "Challenger")
    last = [row for row in rows if row["follow"] == rival["follow"]][-1]
    if last["type"] == "error":
        lines.append(f"Its last error, on {last['at'][:10]}: {cut(last['error'], 150)}")
    return "\n".join([*lines, *always]), data


# --- the call ------------------------------------------------------------------------------------


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _wrong_settings(fall: object, back: object) -> str:
    if not _number(fall) or not 0 < fall < 100:
        return "fall must be a number above 0 and under 100: the percent below the highest close."
    if not _number(back) or not 0 <= back < fall:
        return "back must be a number from 0 up to, and not equal to, fall."
    return ""


def _unknown(name: str, plans: Sequence[Mapping]) -> str:
    if not plans:
        return "No idea is followed yet. Save an idea, then follow it."
    names = ", ".join(f'"{cut(plan["name"], NAME_CHARS)}"' for plan in plans[:10])
    return f'"{cut(name, NAME_CHARS)}" is not followed. Followed ideas: {names}.'


def pause_and_rival(name: str, *, fall: float = 10, back: float = 5) -> Reading:
    """The followed idea with and without a pause after a fall, and beside its challenger."""
    if wrong := _wrong_settings(fall, back):
        return Reading(wrong, {})
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return Reading(str(error), {})
    plans, wanted = active(rows), " ".join(name.split())
    plan = next((plan for plan in plans if plan["name"] == wanted), None)
    if plan is None:
        return Reading("\n".join([_unknown(name, plans), *problems]), {})
    head = (
        f"{cut(plan['name'], NAME_CHARS)}: {plan['symbol']} 1d, {tested_as(plan)}, followed since "
        f"{plan['start']}, {cost_words(plan['options']['commission_pct'])}. "
        "Paper only: no order is sent."
    )
    rival = challenger_of(rows, plan)
    beside, data = _rival_text(rows, plan, rival)
    markets = [one["symbol"] for one in (plan, rival) if one is not None]
    dividends = next(filter(None, (dividend_note(market, None) for market in markets)), "")
    pause, has_returns = _pause_text(rows, plan, fall, back)
    figures = [plan["symbol"]] if has_returns else []
    figures += [rival["symbol"]] if data.get("common_days") else []
    foot = " ".join(filter(None, [SURVIVORS, dividends, contracts_note(figures)]))
    text = fit(
        [head],
        problems,
        ["", pause, "", beside, "", foot],
        left_out=lambda n: f"Lines of the journal with a problem, not shown: {n}." if n else "",
    )
    return Reading(text, data)
