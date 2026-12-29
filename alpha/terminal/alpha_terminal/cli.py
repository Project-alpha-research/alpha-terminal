"""`alpha-terminal`: start their terminal with our defaults, or put the Home board on it.

Why it is built this way: it takes the same three options as their `lset`, so a habit carries
over. A broken checkout prints one plain sentence and returns 1, because the user can act on a
sentence and not on a traceback. A weak result never stops the start: when the honest engine is
off or a plug-in failed, the start log says so loudly and the terminal serves anyway.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import signal
import sys
import threading
import webbrowser
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lse_terminal.cli import _enable_user_packages

from alpha_terminal.ai_rules import RulesError, seed_rules
from alpha_terminal.daily_scan import ScanError, scan
from alpha_terminal.engine.ledger import LedgerError
from alpha_terminal.engine.runs_table import write_runs_table
from alpha_terminal.home.board import BoardError
from alpha_terminal.home.seed import SeedError, seed_home
from alpha_terminal.home.tables import TableError, write_table
from alpha_terminal.home.template import seed_layout
from alpha_terminal.ideas.library import LibraryError
from alpha_terminal.ideas.shelf_add import ShelfError, add_shelf, check_shelf
from alpha_terminal.ideas.workspace_pages import seed_library
from alpha_terminal.launcher import EngineState, build_app
from alpha_terminal.reports.write import ReportError, write_reports
from alpha_terminal.research import agent
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.research.universe import UNIVERSE_NOTE
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError, default_url

COUNTED = ("written", "updated", "unchanged")


def _seed_home(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        print(seed_home(api, force=args.force).message)
        for note in seed_layout(api):
            print(note)
    except (TerminalApiError, SeedError, BoardError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    return 0


def _seed_rules(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        print(seed_rules(api).message)
    except (TerminalApiError, RulesError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    return 0


def _seed_library(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        print(seed_library(api, args.tier, refresh=args.refresh))
    except (TerminalApiError, LibraryError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    return 0


def _add_shelf(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        print(add_shelf(api, Path(args.folder).expanduser(), refresh=args.refresh))
    except (TerminalApiError, ShelfError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    status = _check_shelf()
    print(
        "The pages are in your workspace. LSE's own assistant runs on LSE's servers; "
        "if you choose it, it can read them there."
    )
    return status


def _check_shelf() -> int:
    lines, clean = check_shelf()
    print("\n".join(lines))
    return 0 if clean else 1


def _scan(args: argparse.Namespace) -> int:
    # The script of a followed idea may use a library the user installed from the ML tab.
    _enable_user_packages(sys)
    api = TerminalApi(args.url)
    try:
        report = scan(api, brief=not args.no_brief, library=True, notify=args.notify)
        # Read back, because the brief has a second page when the owner wrote on the first.
        page = api.get(f"/api/notebooks/{report.brief_id}") if report.brief_id else None
    except (TerminalApiError, TableError, SeedError, BoardError, ScanError, BarsStoreError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    print(report.seed.message)
    print(f"Read {report.markets} markets.")
    for table in report.tables.values():
        print(
            f"Wrote {table.name}: {table.rows} rows, {len(table.columns)} columns, "
            f"last UTC day {table.last}."
        )
    if report.library is not None:
        print(report.library.notes()[0])
        print(report.library.reads())
        print(UNIVERSE_NOTE)
    for sentence in [*report.skipped, *report.unwritten]:
        print(sentence)
    if page is not None:
        print(f"Wrote the daily brief: {page['name']}.")
    return 0


def _runs_table(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        receipt = write_runs_table(api)
    except (TerminalApiError, TableError, LedgerError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    if receipt is None:
        print("No research runs in the ledger yet.")
    else:
        print(f"Research runs table: {receipt.rows} runs written.")
    return 0


def _report(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        receipts = write_reports(api, idea=args.idea)
    except (TerminalApiError, ReportError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    if not receipts:
        print("No runs in the ledger yet.")
        return 0
    count = {action: sum(r.action == action for r in receipts) for action in COUNTED}
    print(
        f"Report pages: {count['written']} new, {count['updated']} updated, "
        f"{count['unchanged']} unchanged. Open Notebooks › ALPHA reports."
    )
    return 0


def _hunt_step(args: argparse.Namespace) -> int:
    from alpha_terminal.hunt.store import StoreError
    from alpha_terminal.hunt.work import step, steps

    try:
        for said in steps() if args.all else [step()]:
            print(said, flush=True)
    except StoreError as err:
        print(err, file=sys.stderr)
        return 1
    return 0


def _say_engine_state(state: EngineState) -> None:
    """Print the engine line, or the warnings, before the server starts."""
    # The message is empty only when all is well, so the two kinds of line never both appear.
    if not state.message:
        from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION

        print(f"Honest engine: {ENGINE_NAME}, version {ENGINE_VERSION}.")
    lines = [f"WARNING: {state.message}"] if state.message else []
    lines += [f"WARNING: plug-in failed to load: {text}" for text in state.errors]
    log = logging.getLogger("alpha_terminal")
    for line in lines:
        print(line, file=sys.stderr)
        log.warning(line)


def _write_engine_row(app: FastAPI, state: EngineState) -> None:
    """Leave the engine state in the data library, which is all a Home widget can read."""
    from alpha_terminal.engine import ENGINE_VERSION

    today = pd.Timestamp(dt.datetime.now(dt.UTC).date())
    frame = pd.DataFrame(
        {
            "engine_ours": [1.0 if state.ours else 0.0],
            "engine_version": [float(ENGINE_VERSION if state.ours else 0)],
            "plugin_errors": [float(len(state.errors))],
        },
        index=pd.DatetimeIndex([today]),
    )
    # Without this the client re-raises a file-system error from inside their import route, and a
    # read-only data folder would stop the start; as a 500 it becomes the one warning line.
    client = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)
    api = TerminalApi(client=client)
    try:
        write_table(api, "alpha_engine", frame, title="Honest engine")
    except (TableError, TerminalApiError) as err:
        print(f"WARNING: the Home status table could not be written: {err}", file=sys.stderr)
    finally:
        api.close()


def let_children_hang_up() -> None:
    """Under `nohup`, let the programs we start end when their window closes; we still do not.

    A child takes over an ignored signal, but not a handler. The program of a closed terminal tab
    would go on, and their server waits for it on its one event loop, so nothing answers any more.
    """
    if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN:
        signal.signal(signal.SIGHUP, lambda _signal, _frame: None)


COMMANDS = {
    "seed-home": _seed_home,
    "seed-rules": _seed_rules,
    "seed-library": _seed_library,
    "add-shelf": _add_shelf,
    "check-shelf": lambda _args: _check_shelf(),
    "scan": _scan,
    "runs-table": _runs_table,
    "report": _report,
    "hunt-step": _hunt_step,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="alpha-terminal", description="ALPHA Terminal: LSE Terminal with our defaults."
    )
    # Loopback by default: the server carries the user's keys, so going wider is a choice.
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7787)
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    commands = ap.add_subparsers(dest="command")
    seed = commands.add_parser("seed-home", help="put the Home board on the running terminal")
    seed.add_argument("--url", default=default_url(), help="where the terminal answers")
    seed.add_argument("--force", action="store_true", help="replace a Home board you changed")
    rules = commands.add_parser("seed-rules", help="put ALPHA's research rules into USER.md")
    rules.add_argument("--url", default=default_url(), help="where the terminal answers")
    library = commands.add_parser(
        "seed-library", help="write the published ideas as workspace pages"
    )
    library.add_argument("--url", default=default_url(), help="where the terminal answers")
    library.add_argument(
        "--refresh", action="store_true", help="rewrite all pages, also those you changed"
    )
    library.add_argument(
        "--tier",
        choices=("checked", "all"),
        default="checked",
        help="all: the imported ones too",
    )
    shelf = commands.add_parser("add-shelf", help="put your private pages on your own shelf")
    shelf.add_argument("folder", help="the folder with creators, studies and ideas")
    shelf.add_argument("--url", default=default_url(), help="where the terminal answers")
    shelf.add_argument(
        "--refresh", action="store_true", help="rewrite all pages, also those you changed"
    )
    commands.add_parser("check-shelf", help="look for your shelf's sentences in this folder")
    scan_cmd = commands.add_parser("scan", help="read the markets and write the Home tables")
    scan_cmd.add_argument("--url", default=default_url(), help="where the terminal answers")
    scan_cmd.add_argument(
        "--no-brief",
        action="store_true",
        help="write neither the day's page, nor its file for the phone, "
        "nor the page that explains a report",
    )
    scan_cmd.add_argument(
        "--notify", action="store_true", help="show one Mac notification for what is new"
    )
    runs = commands.add_parser("runs-table", help="write the Research runs table for Home")
    runs.add_argument("--url", default=default_url(), help="where the terminal answers")
    report = commands.add_parser("report", help="write one Notebook page per tested idea")
    report.add_argument("--idea", help="write only this idea, for example script-1a2b3c4d")
    report.add_argument("--url", default=default_url(), help="where the terminal answers")
    hunt = commands.add_parser("hunt-step", help="do one step of the edge hunt")
    hunt.add_argument("--all", action="store_true", help="go on until the hunt has nothing to do")
    args = ap.parse_args(argv)
    if args.command:
        try:
            return COMMANDS[args.command](args)
        except OSError as err:
            print(
                f"ALPHA could not read or write a file: {err}. "
                "Check the free disk space, then run the command again.",
                file=sys.stderr,
            )
            return 1

    let_children_hang_up()
    # The runs table is written from a thread of this process, which must reach this terminal.
    if not os.environ.get("ALPHA_TERMINAL_URL"):
        os.environ["ALPHA_TERMINAL_URL"] = f"http://{args.host}:{args.port}"
    # Libraries the user installed from the ML tab live outside the environment.
    _enable_user_packages(sys)
    try:
        app = build_app()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1

    state = app.state.alpha_engine
    _say_engine_state(state)
    _write_engine_row(app, state)

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"ALPHA Terminal -> {url}")
    # A research job outlives the terminal; one that a restart of the Mac cut off goes on here.
    try:
        said = agent.resume()
    except (OSError, ValueError) as err:  # a full disk or a damaged job file
        said = ""
        print(f"WARNING: the research agent could not go on: {err}", file=sys.stderr)
    if said:
        print(f"Research agent: {said}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0
