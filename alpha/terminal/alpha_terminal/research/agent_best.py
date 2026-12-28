"""The best few factors of the newest research job, beside what luck alone gives.

Why it is built this way: after many tries the best one looks good by luck. So the order comes from
the earlier part of the history alone, the recent part stands beside it and chooses nothing, and
the first one is set beside the largest value that as many factors with nothing in them show. A
factor that may have looked ahead stands apart, but it was a try and counts as one.

The daily brief names a finished job once: `told.json` holds the job and the day of that page, so a
second scan of the same day writes the same page. Reading files measures nothing: no ledger row.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from pathlib import Path

import pandas as pd

from alpha_terminal.notebook import safe_text
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import AgentError, read_json
from alpha_terminal.research.agent_report import fixed_words
from alpha_terminal.text import cut, fit
from alpha_validation.dsr import expected_max_sharpe

THEME_CHARS = 120
NAME_CHARS = 60
# What a missing or damaged file of a job raises when it is read.
DAMAGED = (OSError, ValueError, KeyError, TypeError, AttributeError)
CALL_BEST = "The best few, with the luck of so many tries: agent.best()."
UNSEEN = (
    "RD-Agent read both parts of each factor before it made the next one. So neither part is fully "
    "unseen; only days after the job are."
)
APART = "Look-ahead suspected, so not in the list above:"


def _factors(job: Path) -> tuple[list[dict], int]:
    """Every factor with a reading, each once, with its first round; and how many have none."""
    round_of: dict[str, int] = {}
    for path in sorted((job / "rounds").glob("*.json")):
        entry = read_json(path)
        for key in entry["factors"]:
            round_of.setdefault(key, entry["round"])
    readings = [
        {**read_json(path), "round": round_of.get(path.parent.name)}
        for path in sorted((job / "factors").glob("*/reading.json"))
    ]
    found = [reading for reading in readings if "readings" in reading]
    return found, len(readings) - len(found)


def _flagged(factor: Mapping) -> bool:
    return bool(factor["readings"].get("alphaPanelLookaheadFlags"))


def _earlier(factor: Mapping) -> float | None:
    values = factor["readings"]
    # Without a period the panel test writes 0, which is no reading of 0.
    return values.get("alphaPanelEarlierIcMean") if values.get("alphaPanelEarlierPeriods") else None


def _recent(factor: Mapping) -> float | None:
    values = factor["readings"]
    known = values.get("alphaPanelRecentPeriods", 1)
    return values.get("alphaPanelRecentIcMean") if known else None


def _ranked(factors: Sequence[dict]) -> list[dict]:
    """By the earlier part alone, the highest first; one without it is last."""

    def place(factor: Mapping) -> tuple:
        earlier = _earlier(factor)
        return (earlier is None, -(earlier or 0.0), factor["round"] or math.inf, factor["name"])

    return sorted(factors, key=place)


def _line(factor: Mapping) -> str:
    def figure(value: float | None) -> str:
        return "not defined" if value is None else f"{value:+.3f}"

    values = factor["readings"]
    where = f"round {factor['round']}" if factor["round"] else "this round"
    # Without a period the panel test writes 0 here too.
    known = values.get("alphaPanelPeriods", 1)
    ahead = values.get("alphaPanelTopMinusAllPerYearPct") if known else None
    line = (
        f"{cut(factor['name'], NAME_CHARS)}, {where}: earlier {figure(_earlier(factor))}, "
        f"recent {figure(_recent(factor))}; "
        f"{'not defined' if ahead is None else f'{ahead:+.1f}% a year'}"
    )
    if factor.get("lookaheadUnsure") or values.get("alphaPanelLookaheadErrors"):
        line += "; look-ahead could not be ruled out"
    if not factor["runId"]:
        line += "; NOT RECORDED, not counted as a try"
    return line


def _t_of(factor: Mapping) -> float | None:
    """The earlier mean over its standard error, with the spread of the whole time."""
    values, mean = factor["readings"], _earlier(factor)
    spread = values.get("alphaPanelIcStd")
    if mean is None or not spread:
        return None
    return mean / (spread / math.sqrt(values["alphaPanelEarlierPeriods"]))


def _luck(ranked: Sequence[dict], tried: int) -> str:
    """How far the first one is from 0, and how far the best of as many empty ones is."""
    said = [f"Best of {_count(tried, 'factor')}."]
    if ranked:
        t = _t_of(ranked[0])
        said.append(
            f"t of the first one's earlier part: {'not defined' if t is None else f'{t:.2f}'}."
        )
    if tried > 1:
        luck = expected_max_sharpe(1.0, tried)
        said += [
            f"{tried} factors with nothing in them show {luck:.2f} at best, on average.",
            "Factors that are alike count as fewer; then luck gives less.",
        ]
    if ranked:
        said += [
            "t is the earlier figure divided by the error that chance alone gives it.",
            "The spread is that of the whole time.",
        ]
    return " ".join(said)


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _head(job: Path) -> str:
    facts = read_json(job / "job.json")
    state = read_json(job / "state.json", {"state": "running"})["state"]
    now = "It is still running; these are its factors so far."
    return (
        f"Research agent (RD-Agent) on '{cut(facts['theme'], THEME_CHARS)}'. "
        f"{now if state == 'running' else f'It is {state}.'}"
    )


def best(count: int = 5) -> str:
    """The `count` factors of the newest job with the highest rank correlation in earlier years.

    Example prompt: "What did the research agent find last night?"
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise AgentError("count must be a whole number of 1 or more.")
    job = files.latest_job()
    if job is None:
        return "The research agent has not run yet."
    factors, without = _factors(job)
    if not factors:
        return f"{_head(job)} No factor has a reading yet."
    ranked = _ranked([factor for factor in factors if not _flagged(factor)])
    apart = _ranked([factor for factor in factors if _flagged(factor)])
    end = [_luck(ranked, len(factors)), UNSEEN]
    if without:
        end.append(f"{_count(without, 'factor')} gave no values and {_is(without)} not counted.")
    end += [fixed_words(job), "All factors, the newest first: agent.status()."]
    return _fitted(_head(job), ranked, apart, count, end)


def _is(number: int) -> str:
    return "is" if number == 1 else "are"


def _fitted(
    head: str, ranked: Sequence[dict], apart: Sequence[dict], count: int, end: Sequence[str]
) -> str:
    """The text with as many of the asked lines as fit; what is left out is counted in words."""

    def draw(shown: Sequence[dict]) -> list[str]:
        upper = [factor for factor in shown if not _flagged(factor)]
        lower = [factor for factor in shown if _flagged(factor)]
        lines = []
        if ranked:
            lines.append(
                "By the rank correlation with the next return in the earlier part; the recent part "
                "beside it chose nothing. Last: top third less all markets, after costs."
            )
        lines += [f"{n}. {_line(factor)}" for n, factor in enumerate(upper, start=1)]
        lines += _left(len(ranked) - len(upper))
        if apart:
            lines += [APART, *(f"- {_line(factor)}" for factor in lower)]
            lines += _left(len(apart) - len(lower), "of these ")
        return lines

    # Lines are taken from the end, so the two lists take turns and neither is lost.
    turns = zip_longest(ranked[:count], apart[:count])
    asked = [factor for turn in turns for factor in turn if factor is not None]
    return fit([head], asked, end, left_out=lambda _number: "", draw=draw)


def _left(number: int, of: str = "") -> list[str]:
    return [f"{number} more {of}{_is(number)} not shown."] if number else []


# --- the daily brief ---


def brief_part(day: pd.Timestamp) -> tuple[list[str], list[str]]:
    """The lines for the brief of `day` and the notes of the scan; a failure is a note.

    One line when the newest job is finished and no earlier brief has named it, else none.
    """
    try:
        return _new_lines(day), []
    except DAMAGED as error:
        return [], [f"Research agent: not in the brief. {error}"]


def told(day: pd.Timestamp) -> list[str]:
    """Remember what the brief of `day` named; called after the page is written, so none is lost."""
    try:
        if _new_lines(day):
            files.write_json(
                _told_file(), {"job": files.latest_job().name, "day": f"{day:%Y-%m-%d}"}
            )
        return []
    except DAMAGED as error:
        return [f"Research agent: a later brief may name the same job again. {error}"]


def _told_file() -> Path:
    return files.root() / "told.json"


def _new_lines(day: pd.Timestamp) -> list[str]:
    job = files.latest_job()
    if job is None or read_json(job / "state.json", {}).get("state") != "finished":
        return []
    before = read_json(_told_file(), {})
    if before.get("job") == job.name and before["day"] != f"{day:%Y-%m-%d}":
        return []
    theme = cut(read_json(job / "job.json")["theme"], THEME_CHARS)
    # Two dollar signs would make the Notebook read the words between them as a formula.
    return [
        safe_text(
            f"Research agent: {_count(len(_factors(job)[0]), 'factor')} on '{theme}'. "
            "Ask: what did the research agent find?"
        )
    ]
