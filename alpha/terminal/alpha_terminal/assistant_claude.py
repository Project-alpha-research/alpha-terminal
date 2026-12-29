"""The page knows that Claude is signed in, and carries our three scripts.

Why it is built this way: their status reads `~/.claude/.credentials.json`, but on macOS Claude
Code keeps its sign-in in the Keychain, so a signed-in owner is shown "Sign in" and the page stays
on LSE's own assistant, which never reaches ALPHA's engine or ledger. We may not edit their files,
so a front route asks `claude auth status` itself when their answer says signed out, and their
`index.html` is sent with three script tags more: `assistant.js` and `ui.js` run before their
`app.js`, the first to change the assistant it starts with, and `after.js` runs after it and wraps
functions that exist only then. We never open a credentials file or the Keychain, and never log what
the program prints: it holds an email address.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.responses import Response

AUTH_LIMIT_S = 8.0
AUTH_KEPT_S = 15.0
STATUS_PATH = "/api/ai/status"
_BEFORE, _AFTER = ("assistant.js", "ui.js"), "after.js"
_UI_FOLDER = Path(__file__).resolve().parents[2] / "widgets" / "ui"
_TAGS = "".join(f'<script src="/api/alpha/{name}"></script>\n' for name in _BEFORE).encode()
_AFTER_TAG = f'\n<script src="/api/alpha/{_AFTER}"></script>'.encode()
_MARKER = b'<script src="./app.js"></script>'

log = logging.getLogger(__name__)


def add_script(page: bytes) -> bytes:
    """Their page with our scripts directly around theirs; as given when theirs is not there."""
    return page.replace(_MARKER, _TAGS + _MARKER + _AFTER_TAG, 1)


def _logged_in(limit: float) -> bool | None:
    """What `claude auth status` says, or None when it does not say."""
    program = shutil.which("claude")
    if program is None:
        return None
    try:
        done = subprocess.run(
            [program, "auth", "status"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=limit,
            check=True,
        )
        answer = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    found = answer.get("loggedIn") if isinstance(answer, dict) else None
    return found if isinstance(found, bool) else None


class _Status:
    """Their status answer, with Claude's sign-in asked of Claude when theirs says signed out."""

    def __init__(self, theirs: APIRoute, limit: float) -> None:
        self._theirs = theirs.endpoint
        self._limit = limit
        self._lock = threading.Lock()
        self._kept: tuple[float, bool | None] | None = None

    def _found(self) -> bool | None:
        # One lock: the page and our script ask at the same moment, and one start is enough.
        with self._lock:
            if self._kept is None or time.monotonic() - self._kept[0] >= AUTH_KEPT_S:
                found = _logged_in(self._limit)
                self._kept = (time.monotonic(), found)
            return self._kept[1]

    def __call__(self) -> dict:
        answer = self._theirs()
        claude = answer.get("meta", {}).get("claude", {})
        if claude.get("installed") is True and claude.get("authed") is False:
            found = self._found()
            if found is not None:
                claude["authed"] = found
        return answer


def _script_route(name: str) -> APIRoute:
    def script() -> Response:
        return Response((_UI_FOLDER / name).read_bytes(), media_type="text/javascript")

    return APIRoute(f"/api/alpha/{name}", script, methods=["GET"])


def front_routes(app: FastAPI, limit: float = AUTH_LIMIT_S) -> list[APIRoute]:
    """Our status route and the routes of our three scripts, to put at the front of the router."""
    theirs = next(
        (
            r
            for r in app.routes
            if isinstance(r, APIRoute) and r.path == STATUS_PATH and "GET" in r.methods
        ),
        None,
    )
    if theirs is None:
        raise RuntimeError(
            f"ALPHA Terminal did not start: their app has no GET route {STATUS_PATH}, "
            "so the page cannot be told that Claude is signed in."
        )
    return [
        APIRoute(STATUS_PATH, _Status(theirs, limit), methods=["GET"]),
        *(_script_route(name) for name in (*_BEFORE, _AFTER)),
    ]
