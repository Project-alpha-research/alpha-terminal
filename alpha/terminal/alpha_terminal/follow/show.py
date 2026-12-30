"""What `followed()` prints: each idea's days on paper beside what its own backtest did.

A few new days say little, so the backtest's own range for a period of the same length stands beside
the paper return: blocks of its per-bar returns drawn again, as the Monte Carlo does. It is a
reading: the return may lie inside or outside the range, and no word here says what that means.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from alpha_terminal.engine.clean import contracts_note
from alpha_terminal.engine.montecarlo import mean_block
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.walkforward import sharpe
from alpha_terminal.follow.book import (
    FINISHED_ONLY,
    HUNT,
    active,
    bar_faults,
    challenger_of,
    changed_days,
    cost_words,
    journal,
    newest_seen,
    paper_days,
    tested_as,
)
from alpha_terminal.journal import JournalError
from alpha_terminal.own_trades.beside import plan_from_start
from alpha_terminal.own_trades.plan import written_plans
from alpha_validation.bootstrap import stationary_bootstrap_indices

FEW_DAYS = 20
PATHS = 2000
SEED = 42
LAST_LINE = f"Paper only: no order is sent. {SURVIVORS}"


def usual_range(returns: Sequence[float], days: int) -> tuple[float, float] | None:
    """The 5th and 95th percentile of the return over `days` bars; None for too short a history."""
    history = np.asarray(returns, dtype="float64")
    if len(history) < 2:
        return None
    rows = stationary_bootstrap_indices(
        len(history),
        mean_block=mean_block(len(history)),
        n_resamples=PATHS,
        rng=np.random.default_rng(SEED),
        length=days,
    )
    low, high = np.percentile(np.prod(1 + history[rows], axis=1) - 1, [5, 95])
    return float(low), float(high)


def _pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def _days(count: int) -> str:
    return f"{count} day{'' if count == 1 else 's'}"


def _late(days: Sequence[str]) -> list[str]:
    """The sentence on the days whose bar came after that of a later day."""
    if not days:
        return []
    if len(days) == 1:
        return [
            f"1 day came late, {days[0]}. It and the days after it count as they read when it "
            "came, so no move is missing or counted twice."
        ]
    return [
        f"{len(days)} days came late, the newest {days[-1]}. They and the days after them count as "
        "they read when they came, so no move is missing or counted twice."
    ]


def _gone(days: Sequence[str]) -> list[str]:
    """The sentence on the days whose bar the source took away."""
    if not days:
        return []
    if len(days) == 1:
        return [f"1 day has no bar any more, {days[0]}. The days after it hold its move."]
    return [
        f"{len(days)} days have no bar any more, the newest {days[-1]}. The days after them hold "
        "their moves."
    ]


def _beside(plan: Mapping, returns: list[float]) -> list[str]:
    """The Sharpe so far and the backtest's own range; both need the stored result."""
    hunted = plan.get("kind") == HUNT
    if hunted and not plan["result_sha256"]:
        return ["There is no range beside it: the idea had no second look when it was picked."]
    whose = "Its second look's own range" if hunted else "Backtest's own range"
    try:
        result = load_result(plan["result_sha256"] or "")
    except RunStoreError as error:
        return [f"Sharpe and the backtest's own range: not computed. {error}"]
    yearly = sharpe(np.array(returns)) * math.sqrt(result.get("bars_per_year") or 0)
    lines = [f"Sharpe so far {f'{yearly:.2f} a year' if yearly else 'not defined'}."]
    found = usual_range(result["returns"], len(returns))
    if found is None:
        return [*lines, f"{whose}: not computed; it has fewer than two returns."]
    low, high = found
    return [
        *lines,
        f"{whose} for {_days(len(returns))}: {_pct(low)} to {_pct(high)} (5th to 95th percentile).",
    ]


def _figures(rows: Sequence[Mapping], plan: Mapping) -> list[str]:
    paper = paper_days(rows, plan["follow"])
    returns = list(paper.returns.values())
    if not returns:
        return ["No completed day yet since the start."]
    paid = plan["options"]["commission_pct"] > 0
    few = ": too few days to tell" if len(returns) < FEW_DAYS else ""
    made = math.prod(1 + ret for ret in returns) - 1
    group = ""
    if plan.get("kind") == HUNT:
        from alpha_terminal.hunt.paper import less_group

        group = ", beside the same money in its whole group"
        if less := less_group(plan):
            group = f", {less} its whole group earned"
    hides = plan.get("hides_open")
    finished = f" {FINISHED_ONLY}" if hides else ""
    lines = [
        f"{_days(len(returns))} followed{few}.",
        f"Paper return {_pct(made)} {'after costs' if paid else '(not after costs)'}{group}."
        f"{finished}",
        *bar_faults(rows, plan["follow"]),
        *_late(paper.late),
        *_gone(paper.gone),
        *_beside(plan, returns),
    ]
    if hides:
        # "none" would be false: the journal cannot see a trade before the script writes it.
        late = "Position now: not known. The script writes a trade only after it ended."
        return [*lines, late]
    day, seen = list(newest_seen(rows, plan["follow"]).items())[-1]
    lines.append(f"Position now: {seen.position} (after the close of {day}).")
    return lines


def _read_differently(mine: Sequence[Mapping], plan: Mapping) -> list[str]:
    """The sentences on the days that read differently later, and on how they count."""
    paper = paper_days(mine, plan["follow"])
    # A day that a late or lost bar explains has its own sentence in `_figures`.
    unexplained = [row for row in mine if row.get("day") not in paper.reread]
    lines = []
    for reason, days in changed_days(unexplained, plan):
        lines.append(
            f"{_days(len(days))} read differently later, the newest {days[-1]}: {reason}. "
            f"{paper.how_counted(days)}"
        )
    return lines


def _block(rows: Sequence[Mapping], plan: Mapping, noted: Sequence[Mapping]) -> str:
    mine = [row for row in rows if row["follow"] == plan["follow"]]
    hold = f", each match held for {plan['hold']} bars" if plan["hold"] else ""
    where = f"{plan['symbol']} daily bars, {tested_as(plan)}"
    if plan.get("kind") == HUNT:
        from alpha_terminal.hunt.grounds import GROUNDS

        where = f"{tested_as(plan)}, {len(plan['markets'])} {GROUNDS[plan['symbol']].words}"
        hold = f", each purchase held for {plan['hold']} days"
    lines = [
        f"{plan['name']}: {where}, "
        f"{cost_words(plan['options']['commission_pct'])}{hold}. Followed since {plan['start']}.",
        *_figures(rows, plan),
    ]
    end = next((row for row in mine if row["type"] == "end"), None)
    lines += plan_from_start(noted, plan, end)
    lines += _read_differently(mine, plan)
    last = mine[-1]
    if last["type"] == "error":
        lines.append(f"Last error, on {last['at'][:10]}: {last['error']}")
    if last["type"] == "end":
        lines.append(f"Ended on {last['at'][:10]}.")
    elif beside := challenger_of(rows, plan):
        lines.append(f"Beside it since {beside['start']}: run {beside['run']}.")
    return "\n".join(lines)


def _last_line(rows: Sequence[Mapping], plans: Sequence[Mapping]) -> str:
    # The symbol of a find of the edge hunt is a class, so it never reads as a future.
    shown = (plan["symbol"] for plan in plans if paper_days(rows, plan["follow"]).seen)
    return " ".join(filter(None, [LAST_LINE, contracts_note(shown)]))


def followed() -> str:
    """Each followed idea with its days on paper, and what is wrong with the journal, to print."""
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return str(error)
    starts = {row["follow"]: row for row in rows if row["type"] == "start"}
    if any(row["follow"] not in starts for row in rows):
        problems.append(
            "The line that starts a follow is not usable, so that idea gets no new days. "
            "Follow it again to start a new one."
        )
    if not starts:
        return "\n".join([*problems, "No idea is followed yet."])
    try:
        noted, broken = written_plans()
    except JournalError as error:
        noted, broken = [], str(error)
    if broken:
        problems.append(broken)
    now = {row["follow"] for row in active(rows)}
    ideas = [plan for plan in starts.values() if not plan.get("beside")]
    order = sorted(ideas, key=lambda plan: plan["follow"] not in now)
    return "\n\n".join(
        [
            *(["\n".join(problems)] if problems else []),
            *(_block(rows, p, noted) for p in order),
            _last_line(rows, order),
        ]
    )
