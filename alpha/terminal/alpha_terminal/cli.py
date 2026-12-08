"""`alpha-terminal`: start their terminal with our defaults.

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

from alpha_terminal.launcher import build_app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="alpha-terminal", description="ALPHA Terminal: LSE Terminal with our defaults."
    )
    # Loopback by default: the server carries the user's keys, so going wider is a choice.
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7787)
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = ap.parse_args(argv)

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
