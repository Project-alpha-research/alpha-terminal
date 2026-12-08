"""`alpha-terminal`: start their terminal with our defaults, or put the Home board on it.

Why it is built this way: it takes the same three options as their `lset`, so a habit carries
over. A failed start prints one plain sentence and returns 1, because the user can act on a
sentence and not on a traceback.
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

import uvicorn
from lse_terminal.cli import _enable_user_packages

from alpha_terminal.home.board import BoardError
from alpha_terminal.home.scan import ScanError, scan
from alpha_terminal.home.seed import SeedError, seed_home
from alpha_terminal.home.tables import TableError
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError, default_url


def _seed_home(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        print(seed_home(api, force=args.force).message)
    except (TerminalApiError, SeedError, BoardError) as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        api.close()
    return 0


def _scan(args: argparse.Namespace) -> int:
    api = TerminalApi(args.url)
    try:
        report = scan(api)
    except (TerminalApiError, TableError, SeedError, BoardError, ScanError) as err:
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
    for sentence in [*report.skipped, *report.unwritten]:
        print(sentence)
    return 0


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
    scan_cmd = commands.add_parser("scan", help="read the markets and write the Home tables")
    scan_cmd.add_argument("--url", default=default_url(), help="where the terminal answers")
    args = ap.parse_args(argv)
    if args.command == "seed-home":
        return _seed_home(args)
    if args.command == "scan":
        return _scan(args)

    # Libraries the user installed from the ML tab live outside the environment.
    _enable_user_packages(sys)
    try:
        app = build_app()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"ALPHA Terminal -> {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0
