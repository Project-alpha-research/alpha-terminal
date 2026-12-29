"""What a research job found, in words: a short text for the assistant and a full page on disk.

The short text stays under 3,000 characters, because `run_python` shows no more. It lists the
newest factors first and says how many it leaves out; it never picks by result, so a poor reading
cannot disappear. The page `report.md` in the job's folder holds every reading whole.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import read_json, run_id
from alpha_terminal.research.agent_markets import coin_words
from alpha_terminal.research.agent_paper import report_line
from alpha_terminal.research.panel_coins import VARIANTS
from alpha_terminal.research.panel_report import WIDE

LIMIT = 2830  # `agent.status` adds two sentences of its own
CODE_LINES = 40
UNFINISHED = "Round not finished"


def _fixed(about: list[str], tries: str) -> str:
    first = (
        "Panel readings, not tests of a tradable strategy: no order fills were simulated. "
        "Commission 0.10% a side."
    )
    return " ".join([first, *about, f"Each recorded factor counted as {tries}."])


FIXED = _fixed(["Stock lists hold survivors only."], "one try")


def fixed_words(job: Path) -> str:
    """What holds for every reading of the job; a job on all coins speaks of its coins."""
    if read_json(job / "job.json")["asset_class"] != WIDE:
        return FIXED
    return _fixed(coin_words(job), f"{VARIANTS} tries")


def _money(job: Path, runs: int) -> str:
    counts = files.spent()
    own = [counts["runs"].get(run_id(job, run), {}) for run in range(1, runs + 1)]
    calls, usd = (sum(entry.get(name, 0) for entry in own) for name in ("calls", "usd"))
    month = counts["months"].get(f"{datetime.now(UTC):%Y-%m}", {}).get("usd", 0.0)
    return (
        f"Model calls: {calls}, {usd:.2f} USD (at most {files.RUN_CALLS} calls and "
        f"{files.RUN_USD:.0f} USD a run). This month, all jobs: {month:.2f} of "
        f"{files.MONTH_USD:.0f} USD."
    )


def tested(job: Path) -> tuple[list[dict], list[dict]]:
    """The finished rounds, and every factor of the job once, both the oldest first.

    A factor has the number of its first round. The worker writes a round's file after RD-Agent's
    feedback, so a job that ends in between leaves a reading in no round: it is last, with None.
    An idea without code has no folder; it is named with what its round said of it.
    """
    # The rounds first: a round that ends between the two reads then hides no factor.
    rounds = [read_json(path) for path in sorted((job / "rounds").glob("*.json"))]
    waiting = {
        path.parent.name: {**read_json(path), "folder": path.parent}
        for path in sorted((job / "factors").glob("*/reading.json"))
    }
    factors = []
    for entry in rounds:
        found = [waiting.pop(key) for key in entry["factors"] if key in waiting]
        if not entry["factors"]:
            found = [{"name": name, "error": entry["observations"]} for name in entry["names"]]
        factors += [{**factor, "round": entry["round"]} for factor in found]
    return rounds, factors + [{**factor, "round": None} for factor in waiting.values()]


def _factor_line(number: int | None, reading: dict) -> str:
    where = f"Round {number}" if number else UNFINISHED
    if "readings" not in reading:
        return f"{where}, {reading['name']}: no reading. {reading['error'][:160]}"
    value = reading["readings"].get
    line = f"{where}, {reading['name']}: "
    if value("alphaPanelPeriods", 1):
        # A gain too large for a number comes as None.
        year = value("alphaPanelTopMinusAllPerYearPct", 0.0)
        yearly = "no yearly figure" if year is None else f"{year:+.1f}% a year after costs"
        line += (
            f"rank correlation {value('alphaPanelIcMean', 0.0):+.3f} (earlier "
            f"{value('alphaPanelEarlierIcMean', 0.0):+.3f}, recent "
            f"{value('alphaPanelRecentIcMean', 0.0):+.3f}); top third minus all markets {yearly}."
        )
    else:
        # Its figures are all 0.0 then, which would read like a measured zero.
        line += "no usable days."
    if value("alphaPanelLookaheadFlags", 0):
        line += " Look-ahead suspected."
    elif reading.get("lookaheadUnsure") or value("alphaPanelLookaheadErrors", 0):
        line += " Look-ahead could not be ruled out."
    if not reading["runId"]:
        line += " Not recorded; not counted as a try."
    return line


def _state_line(job: Path, facts: dict, state: dict) -> str:
    where = f"run {state['run']} of {facts['runs']}"
    if state["state"] == "running":
        return f"It is running, {where}, started {facts['created'][:16]} UTC."
    return f"It is {state['state']}, {where}. {state['reason']}"


def short_text(job: Path) -> str:
    facts = read_json(job / "job.json")
    state = read_json(job / "state.json", {"state": "running", "run": 1, "reason": ""})
    rounds, factors = tested(job)
    lines = [
        f"Research agent (RD-Agent) on '{facts['theme'][:200]}'. {_state_line(job, facts, state)}",
        *filter(None, [report_line(job)]),
        _money(job, state["run"]),
    ]
    if facts.get("markets"):
        lines.append(
            f"Panel: {facts['markets']} {facts['asset_class']} markets, {facts['first']} to "
            f"{facts['last']}, held {facts['horizon']} days."
        )
    made = [_factor_line(factor["round"], factor) for factor in reversed(factors)]
    lines.append(f"Rounds done: {len(rounds)}. Factors tried: {len(made)}. Newest first:")
    last = f"{fixed_words(job)}\nEvery reading in full: {job / 'report.md'}"
    room = LIMIT - len("\n".join([*lines, last])) - 80
    shown = 0
    for line in made:
        if len(line) + 1 > room:
            break
        room -= len(line) + 1
        lines.append(line)
        shown += 1
    if shown < len(made):
        lines.append(f"{len(made) - shown} older factors are not shown here; the page has them.")
    return "\n".join([*lines, last])


def _code(reading: dict) -> list[str]:
    """The start of the factor's own code, where its formula is."""
    if "folder" not in reading:
        return []
    path = reading["folder"] / "factor.py"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if not lines:
        return []
    cut_off = len(lines) > CODE_LINES
    said = f"The first {CODE_LINES} of its {len(lines)} lines of code:" if cut_off else "Its code:"
    # Four waves: the code may hold a fence of three marks itself.
    return [said, "\n".join(["~~~~python", *lines[:CODE_LINES], "~~~~"])]


def _whole(factors: list[dict]) -> list[str]:
    parts = []
    for factor in factors:
        parts += [
            f"### {factor['name']}",
            factor.get("text") or f"No reading. {factor['error']}",
            *_code(factor),
        ]
    return parts


def write_report(job: Path) -> None:
    """The full page: each round's idea, each reading whole with its code, what RD-Agent said."""
    parts = ["# Research agent report", short_text(job)]
    rounds, factors = tested(job)
    for entry in rounds:
        number = entry["round"]
        parts += [f"## Round {number}", entry["hypothesis"], f"Why: {entry['why']}"]
        parts += _whole([factor for factor in factors if factor["round"] == number])
        parts += [
            f"The same code as in round {factor['round']}: {factor['name']}."
            for factor in factors
            if "folder" in factor
            and factor["folder"].name in entry["factors"]
            and factor["round"] != number
        ]
        kept = "yes" if entry["built_on"] else "no"
        parts += [
            f"RD-Agent builds on this round: {kept} (its own search choice).",
            f"RD-Agent's next idea: {entry['next_idea'] or 'none'}",
        ]
    if late := [factor for factor in factors if factor["round"] is None]:
        parts += [f"## {UNFINISHED}", *_whole(late)]
    files.write_text(job / "report.md", "\n\n".join(parts) + "\n")
