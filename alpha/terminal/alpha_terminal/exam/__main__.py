"""The three commands of the exam (see the package)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.exam.cases import CASES, REAL
from alpha_terminal.exam.evidence import Evidence, evidence
from alpha_terminal.exam.points import Point
from alpha_terminal.exam.world import ExamError, make, reopen
from alpha_terminal.follow.book import active, journal
from alpha_terminal.ideas.saved import SavedIdeaError, saved_idea
from alpha_terminal.journal import JournalError
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.words import market_parts
from alpha_terminal.reports.write import INDEX, ReportError, _load

PORT = 7790
RUN = "uv run --project alpha"  # how every command of ours starts, in the folder of the product
SHOWN = 1500  # characters of an answer beside a "no"


def questions(folder: Path) -> str:
    url, home = f"http://127.0.0.1:{PORT}", folder.resolve()
    start = (
        f'LSE_TERMINAL_CONFIG_DIR="{home}/config" ALPHA_TERMINAL_STATE_DIR="{home}/state" '
        f'BRUE_CONNECT_HOME="{home}/brue" {RUN} alpha-terminal --no-browser --port {PORT}'
    )
    return "\n".join(
        [
            "Give each command in the folder of the product.",
            "1. Start the made-up terminal, and leave it running:",
            f"   {start}",
            f"2. {RUN} alpha-terminal seed-rules --url {url}",
            f"3. Open {url} and choose Claude. For each question: a new chat, the sentence as it "
            "stands, and wait for the end of the answer.",
            *(f"   - {case.prompt}" for case in CASES),
            f'4. {RUN} python -m alpha_terminal.exam read "{home}"',
            "5. Stop the made-up terminal and delete its folder.",
        ]
    )


def marks(points: tuple[Point, ...], seen: Evidence) -> list[tuple[bool, str]]:
    return [(point.holds(seen), point.asks) for point in points]


def report() -> tuple[str, bool]:
    """Every question with its points, and whether each point of each question is a yes."""
    lines, whole = [], True
    for case in CASES:
        seen = evidence(case.prompt, case.market)
        if seen is None:
            lines.append(f"{case.id}: not asked yet.")
            whole = False
            continue
        found = marks(case.points, seen)
        lines += [case.id, *(f"  {'yes' if ok else 'no '}  {asks}" for ok, asks in found)]
        if not all(ok for ok, _ in found):
            whole = False
            lines.append(f"  The answer: {seen.answer[:SHOWN]}")
    return "\n".join(lines), whole


def real(name: str) -> tuple[str, bool]:
    """What the records of this terminal hold on the real case, a poor result included."""
    idea = saved_idea(name)
    if idea is None:
        sentences = "\n".join(f"- {text.format(name=name)}" for text in REAL)
        return f"No idea named {name} is saved. The sentences of the real case:\n{sentences}", False
    rows = [row for row in read_rows() if market_parts(row)[0] == idea["symbol"]]
    run = next((row for row in rows if row["run_index"] == idea["run"]), {})
    readings = run.get("readings") or {}
    followed = active(journal().read()[0])
    found = [
        (bool(readings), f"Run {idea['run']} is recorded with its readings."),
        (readings.get("alphaHoldReturnPerYearPct") is not None, "Holding stands beside it."),
        (readings.get("alphaRandomReturnPerYearPct") is not None, "Random dates stand beside it."),
        (bool((run.get("costs") or {}).get("on")), "It is after costs."),
        (
            any(
                row.get("kind") == "walkforward"
                and not row.get("error")
                and row.get("script_hash") == run.get("script_hash")
                for row in rows
            ),
            "A walk-forward of the same script on the same market is recorded.",
        ),
        (idea["id"] in _load(state_dir() / INDEX), "The idea has a page in the Notebook."),
        (any(plan["idea"] == idea["id"] for plan in followed), "The idea is followed on paper."),
    ]
    return "\n".join(f"{'yes' if ok else 'no '}  {asks}" for ok, asks in found), all(
        ok for ok, _ in found
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m alpha_terminal.exam")
    parser.add_argument("what", choices=("prepare", "read", "real"))
    parser.add_argument("name", help="the exam's folder; for real, the name of the saved idea")
    asked = parser.parse_args(argv)
    try:
        if asked.what == "prepare":
            make(Path(asked.name))
            print(questions(Path(asked.name)))
            return 0
        if asked.what == "read":
            reopen(Path(asked.name))
        text, whole = report() if asked.what == "read" else real(asked.name)
    except (ExamError, LedgerError, SavedIdeaError, JournalError, ReportError) as error:
        print(error, file=sys.stderr)
        return 1
    print(text)
    return 0 if whole else 1


if __name__ == "__main__":
    raise SystemExit(main())
