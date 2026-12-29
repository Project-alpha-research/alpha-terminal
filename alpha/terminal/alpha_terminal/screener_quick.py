"""Their screener answer, sent without a second walk through all of its values.

Why it is built this way: Home asks for the whole screener every minute, about 36 MB. Their route
returns plain data that came from JSON, and FastAPI looks at every value of it again before it
writes it, which was 0.7 s of 1.0 s. A returned `Response` skips that walk. Their function still
does the work, so its checks and its errors stay theirs. No copy is kept: the snapshot changes
about every minute, and a copy would hold those 36 MB once more.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

SCREENER_PATH = "/api/screener"


def front_routes(app: FastAPI) -> list[APIRoute]:
    """Our screener route, to put at the front of the router."""
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == SCREENER_PATH and "GET" in route.methods:
            theirs = route.endpoint
            break
    else:
        raise RuntimeError(
            f"ALPHA Terminal did not start: their app has no GET route {SCREENER_PATH}, "
            "so the screener cannot be sent the quick way."
        )

    # Not `async`: their function waits for the network, so it must run in a worker thread.
    def screener(provider: str = "lse") -> JSONResponse:
        return JSONResponse(theirs(provider=provider))

    return [APIRoute(SCREENER_PATH, screener, methods=["GET"])]
