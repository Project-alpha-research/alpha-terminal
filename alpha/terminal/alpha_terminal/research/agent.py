"""Give RD-Agent a theme and let it look for factors by itself: start, status, best, stop.

The assistant calls these through `run_python`, which ends after minutes, and a job takes hours. So
`start` only writes the job and starts the supervisor (`agent_supervisor`), a program of its own
that goes on when the terminal restarts. Each function returns a short text to quote.

    from alpha_terminal.research import agent
    print(agent.start("calm stocks that recover after a sharp fall"))
    print(agent.status())
    print(agent.best())
    print(agent.stop())

A paper can give the first round: `agent.start(theme, paper="~/Downloads/paper.pdf")`. Its text goes
to the model provider, so the first call only asks for the owner's yes to that file.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import filelock

from alpha_terminal.research import agent_files as files
from alpha_terminal.research import agent_handover, agent_paper
from alpha_terminal.research.agent_best import CALL_BEST, best
from alpha_terminal.research.agent_files import AgentError, read_json
from alpha_terminal.research.agent_markets import check_class
from alpha_terminal.research.agent_parts import parts
from alpha_terminal.research.agent_report import short_text, write_report

MOST_RUNS = 10  # the owner's answer of 2026-12-09: up to 10 runs in a row on one theme

__all__ = ["AgentError", "best", "parts", "resume", "start", "status", "stop"]


def start(
    theme: str,
    *,
    asset_class: str = "stock",
    horizon: int = 5,
    runs: int = MOST_RUNS,
    rounds: int | None = None,
    lessons: bool = False,
    handover: bool = True,
    paper: str | Path | None = None,
    paper_yes: str | None = None,
) -> str:
    """Start a job, or go on with the last one when it asked the same and is not finished.

    `asset_class` is one of the bars library, or "crypto-wide": the coins with those that left.
    `runs` is the count of budgets (60 calls, 10 USD each) in a row. `rounds` ends the job after
    that many ideas in all; left out, the job ends when its runs are used.

    A new job is told first what is known (`agent_handover`). `lessons=True` adds the owner's own
    notes, which then go to the model provider: only after his yes. `handover=False` tells nothing.

    `paper` is a .pdf or .txt file whose signals make the first round. Without `paper_yes`, the code
    that the first call prints, nothing starts and nothing is sent. A code starts one job only.
    """
    if not isinstance(theme, str) or not theme.strip():
        raise AgentError('Give a theme in words: agent.start("calm stocks after a sharp fall").')
    if not isinstance(runs, int) or not 1 <= runs <= MOST_RUNS:
        raise AgentError(f"runs must be a whole number from 1 to {MOST_RUNS}.")
    if not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise AgentError("The horizon must be a whole number of days from 1 to 60.")
    if rounds is not None and (not isinstance(rounds, int) or rounds < 1):
        raise AgentError("rounds must be a whole number of 1 or more, or left out.")
    for name, value in (("lessons", lessons), ("handover", handover)):
        if not isinstance(value, bool):  # a word such as "no" must never count as a yes
            raise AgentError(f"{name} must be True or False.")
    if paper is None and paper_yes is not None:
        raise AgentError("paper_yes belongs to a paper: give paper= with the file too.")
    check_class(asset_class)
    files.worker_python()
    files.route()
    asked = {
        "theme": theme.strip(),
        "asset_class": asset_class,
        "horizon": horizon,
        "runs": runs,
        "rounds": rounds,
        "paper": None,
    }
    given = None if paper is None else agent_paper.read_paper(paper)
    if given:
        asked["paper"] = given.sha256
        if not _said_yes(given, paper_yes, asked):
            return agent_paper.ask(given)
    # Two calls at the same moment would start two jobs, and `stop` would find only one of them.
    with filelock.FileLock(files.root() / "start.lock"):
        # Asked again, because another call may have used the code while this one waited.
        if given and not _said_yes(given, paper_yes, asked):
            return agent_paper.ask(given)
        return _start(asked, lessons, handover, given)


def _said_yes(paper: agent_paper.Paper, code: object, asked: dict) -> bool:
    job = files.latest_job()
    return agent_paper.is_yes(paper, code, job if job and _can_go_on(job, asked) else None)


def _start(asked: dict, lessons: bool, handover: bool, paper: agent_paper.Paper | None) -> str:
    job = files.latest_job()
    if job and files.is_supervised(job):
        now = read_json(job / "job.json")["theme"]
        raise AgentError(f"A job is running on '{now}'. Stop it first: agent.stop().")
    if job and _can_go_on(job, asked):
        (job / "stop").unlink(missing_ok=True)
        _launch(job)
        return (
            f"Going on with the last job on this theme. {agent_handover.KEEPS}\n{short_text(job)}"
        )
    said, texts, facts = "Nothing was handed over, as you asked.", {}, dict(asked)
    if handover:
        # Made before the job exists: a job that stands alone would be started by `resume`.
        given = agent_handover.handover(asked["theme"], asked["asset_class"], lessons)
        said = agent_handover.said_of(given)
        if given.text:
            texts[agent_handover.FILE] = given.text
    if paper:
        texts[agent_paper.FILE] = paper.text
        facts["paper_file"] = agent_paper.facts_of(paper)
    job = files.new_job(facts, texts)
    if paper:
        said += (
            f"\n{agent_paper.report_line(job)} After a stop, this job goes on only when the same "
            "theme is started with the same paper."
        )
    _launch(job)
    return (
        f"Started. RD-Agent works on '{asked['theme'][:200]}' by itself: up to {asked['runs']} "
        f"runs in a row, each at most {files.RUN_CALLS} model calls and {files.RUN_USD:.0f} USD, "
        f"{files.MONTH_USD:.0f} USD a month for all. It takes hours. Ask agent.status() at any "
        "time; it also starts the job again if the Mac ended it.\n"
        f"{said}"
    )


def status() -> str:
    job = files.latest_job()
    if job is None:
        return "The research agent has not run yet."
    again = resume()
    write_report(job)
    return "\n".join(filter(None, [again, short_text(job), CALL_BEST]))


def stop() -> str:
    """Stop within seconds. The last finished step is kept, so the same theme can go on later."""
    job = files.latest_job()
    if job is None:
        return "The research agent has not run yet."
    if not files.is_supervised(job):
        if _state(job) == "running":  # it died, and nobody shall start it again
            files.write_json(
                job / "state.json",
                {"run": 1, **read_json(job / "state.json", {})}
                | {"state": "stopped", "reason": "You stopped it."},
            )
        return f"It was not running.\n{short_text(job)}"
    (job / "stop").touch()
    for _ in range(150):
        if not files.is_supervised(job):
            return short_text(job)
        time.sleep(0.2)
    return "It was asked to stop and is still ending its last step. Ask agent.status()."


def resume() -> str:
    """Start the supervisor again when it died with work left; otherwise do nothing."""
    job = files.latest_job()
    if job is None or _state(job) != "running" or files.is_supervised(job):
        return ""
    _launch(job)
    return "The job had been cut off. It goes on now from its last finished step."


def _state(job: Path) -> str:
    return read_json(job / "state.json", {"state": "running"})["state"]


def _can_go_on(job: Path, asked: dict) -> bool:
    facts = read_json(job / "job.json")
    return _state(job) != "finished" and all(facts.get(name) == asked[name] for name in asked)


def _launch(job: Path) -> None:
    """Start the supervisor in a session of its own and as nobody's child.

    A signal to the terminal's group does not reach it then. And the Mac's update job waits while
    the terminal has a child at work, so a job that the terminal itself started again would hold
    every update back for hours. The shell gives it away: Python cannot fork safely on macOS.
    """
    state = job / "state.json"
    before = state.stat().st_mtime_ns if state.exists() else 0
    with (job / "supervisor.log").open("ab") as log:
        supervisor = [sys.executable, "-m", "alpha_terminal.research.agent_supervisor", str(job)]
        subprocess.run(
            ["/bin/sh", "-c", '"$@" &', "sh", *supervisor],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            check=False,
        )
    for _ in range(100):  # until it has written its first state, so that a second call sees it
        if state.exists() and state.stat().st_mtime_ns != before:
            return
        time.sleep(0.1)


if __name__ == "__main__":
    print(resume() or "Nothing to start again.")
