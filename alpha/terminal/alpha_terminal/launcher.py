"""Build their app with our defaults: no silent fallback, no vendor update feed, our start view.

Why it is built this way: their `create_app()` already holds everything the terminal needs, and we
may not edit it. So we take the app it returns and put three routes in front of its own. Their
static mount matches every path and their own update route would answer first, so our routes are
moved to the front of the router instead of appended. No middleware is added: their local-only
guard wraps the whole router and already covers ours.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import lse_terminal
from fastapi import FastAPI
from lse_terminal.engine import server
from starlette.datastructures import QueryParams
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route
from starlette.types import Receive, Scope, Send

import alpha_terminal

DEFAULT_HOME_VIEW = "workspace/sub-ws-dash"


class _Root:
    """`GET /`: send a bare visit to the home view, give everything else to their page."""

    def __init__(self, ui_app, home_view: str) -> None:
        self._ui_app = ui_app
        self._location = f"/?view={quote(home_view, safe='/')}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        query = QueryParams(scope.get("query_string", b""))
        if "view" in query or "win" in query:
            await self._ui_app(scope, receive, send)
            return
        await RedirectResponse(self._location, status_code=307)(scope, receive, send)


def _read_upstream_base() -> str:
    path = Path(__file__).resolve().parents[2] / "UPSTREAM_BASE"
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        raise RuntimeError(
            f"ALPHA Terminal did not start: the file {path} is missing. "
            "Run it from a checkout installed with `uv sync --project alpha`."
        ) from None


def _ui_app(app: FastAPI):
    for route in app.routes:
        if isinstance(route, Mount) and route.name == "ui":
            return route.app
    raise RuntimeError(
        "ALPHA Terminal did not start: their app has no page mount named ui, "
        "so the start view cannot be set."
    )


def build_app() -> FastAPI:
    app = server.create_app()
    errors = app.state.registry.plugin_errors
    if errors:
        raise RuntimeError(
            "ALPHA Terminal did not start: a plug-in failed to load. " + "; ".join(errors)
        )
    upstream_base = _read_upstream_base()
    home_view = os.environ.get("ALPHA_TERMINAL_HOME_VIEW") or DEFAULT_HOME_VIEW
    root = Route("/", endpoint=_Root(_ui_app(app), home_view), methods=["GET"])

    def health() -> dict[str, str]:
        return {"alpha_terminal": alpha_terminal.__version__, "upstream_base": upstream_base}

    # Their route asks the vendor's release feed; ours has the same four keys and no network.
    def update_status() -> dict[str, object]:
        return {"current": lse_terminal.__version__, "latest": "", "update": False, "download": ""}

    routes = app.router.routes
    before = len(routes)
    app.add_api_route("/api/alpha/health", health, methods=["GET"])
    app.add_api_route("/api/update/status", update_status, methods=["GET"])
    added = routes[before:]
    del routes[before:]
    routes[0:0] = [*added, root]
    return app
