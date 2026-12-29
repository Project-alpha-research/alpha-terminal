"""Build their app with our defaults: no silent fallback, no vendor update feed, our start view.

Why it is built this way: their `create_app()` already holds everything the terminal needs, and we
may not edit it. So we take the app it returns and put our routes in front of its own. Their
static mount matches every path and their own update route would answer first, so our routes are
moved to the front of the router instead of appended. No middleware is added: their local-only
guard wraps the whole router and already covers ours.

A failed plug-in or a missing engine never stops the start: the owner's rule is that a problem is
made plain, not turned into a refusal. `engine_state` is the one place that says whether our engine
is the one running, and the log, the health answer and the Home table all read it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import lse_terminal
from fastapi import FastAPI
from fastapi.routing import APIRoute
from lse_terminal.engine import server
from starlette.datastructures import QueryParams
from starlette.responses import RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.types import Receive, Scope, Send

import alpha_terminal
from alpha_terminal import (
    alpha_panel,
    assistant_claude,
    ml_lab,
    ml_timeframe,
    python_at_once,
    quant_own_tables,
    screener_quick,
)
from alpha_terminal.assistant_claude import add_script
from alpha_terminal.assistant_data import front_routes

DEFAULT_HOME_VIEW = "workspace/sub-ws-dash"

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineState:
    ours: bool
    found: str
    errors: tuple[str, ...]
    message: str


def engine_state(app: FastAPI) -> EngineState:
    registry = app.state.registry
    engine = registry.engine("python")
    found = f"{type(engine).__module__}.{type(engine).__qualname__}"
    # Imported here so that importing this module stays light. If our engine cannot even be
    # imported (say, after an upstream rename), it cannot be the one running: say so, don't stop.
    try:
        from alpha_terminal.engine.runner import AlphaEngine
    except ImportError:
        ours = False
    else:
        ours = isinstance(engine, AlphaEngine)
    errors = tuple(registry.plugin_errors)
    reasons = []
    if not ours:
        reasons.append(f"LSE's own engine is active (found {found})")
    if errors:
        reasons.append(f"{len(errors)} plug-in(s) failed to load")
    message = ""
    if reasons:
        message = (
            f"Honest engine is OFF: {'; '.join(reasons)}. "
            "The numbers on the backtest screen are LSE's own, not ALPHA's. "
            'Run "uv sync --project alpha", then start again.'
        )
    return EngineState(ours=ours, found=found, errors=errors, message=message)


class _Root:
    """`GET /`: send a bare visit to the home view, give everything else their page and our script.

    The page goes without their file's ETag: a browser that kept the page without our script would
    otherwise be told it is unchanged.
    """

    def __init__(self, ui_app, home_view: str) -> None:
        self._index = Path(ui_app.directory) / "index.html"
        self._location = f"/?view={quote(home_view, safe='/')}"
        self._warned = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        query = QueryParams(scope.get("query_string", b""))
        if "view" in query or "win" in query:
            await self._page()(scope, receive, send)
            return
        await RedirectResponse(self._location, status_code=307)(scope, receive, send)

    def _page(self) -> Response:
        theirs = self._index.read_bytes()
        page = add_script(theirs)
        if page == theirs and not self._warned:
            self._warned = True
            log.warning(
                "Their page no longer loads ./app.js the way ALPHA knows, so ALPHA's page scripts "
                "are not in it: there is no ALPHA panel, the assistant is not set to Claude and "
                "shows no warning, and RUN does not warn of future prices or name the costs."
            )
        return Response(page, media_type="text/html", headers={"Cache-Control": "no-cache"})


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


def _eye_routes(app: FastAPI) -> list[APIRoute]:
    # Imported here for the reason in `engine_state`: Setup Lab loads our engine, and an engine that
    # cannot be imported costs this one page and never the start.
    try:
        from alpha_terminal.setup_lab.eye_page import front_routes as eye_routes
    except ImportError as error:
        log.warning("The page of the eye test is off, because its code did not load: %s", error)
        return []
    return eye_routes(app)


def build_app() -> FastAPI:
    app = server.create_app()
    app.state.alpha_engine = state = engine_state(app)
    upstream_base = _read_upstream_base()
    home_view = os.environ.get("ALPHA_TERMINAL_HOME_VIEW") or DEFAULT_HOME_VIEW
    fronts = [
        *front_routes(app),
        *python_at_once.front_routes(app),
        *assistant_claude.front_routes(app),
        *alpha_panel.front_routes(app),
        *screener_quick.front_routes(app),
        *quant_own_tables.front_routes(app),
        *ml_timeframe.front_routes(app),
        *ml_lab.front_routes(app),
        *_eye_routes(app),
    ]
    root = Route("/", endpoint=_Root(_ui_app(app), home_view), methods=["GET"])

    def health() -> dict[str, object]:
        from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION

        return {
            "alpha_terminal": alpha_terminal.__version__,
            "upstream_base": upstream_base,
            "engine_ours": state.ours,
            "engine": ENGINE_NAME if state.ours else f"LSE's own ({state.found})",
            "engine_version": ENGINE_VERSION if state.ours else 0,
            "engine_message": state.message,
            "plugin_errors": list(state.errors),
        }

    def story(story_id: str) -> Response:
        # Imported here for the reason in `engine_state`: the story loads our engine.
        from alpha_terminal.ideas.story_print import story_page

        return story_page(story_id)

    # Their route asks the vendor's release feed; ours has the same four keys and no network.
    def update_status() -> dict[str, object]:
        return {"current": lse_terminal.__version__, "latest": "", "update": False, "download": ""}

    routes = app.router.routes
    before = len(routes)
    app.add_api_route("/api/alpha/health", health, methods=["GET"])
    app.add_api_route("/api/alpha/story/{story_id}", story, methods=["GET"], response_model=None)
    app.add_api_route("/api/update/status", update_status, methods=["GET"])
    added = routes[before:]
    del routes[before:]
    routes[0:0] = [*added, root, *fronts]
    return app
