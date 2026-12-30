"""Quant Models offers the owner's data, without the tables that ALPHA writes.

Why it is built this way: their page chooses the table with the most columns for its first fit, and
that was our list of tests, which is no market data. Their function still makes the answer, and we
only leave our tables out of its list. A table of the owner in our folder stays: it has a name of
its own. The route that fits is not touched, so a script that names one of our tables still gets it.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.routing import APIRoute

from alpha_terminal.markets.tables import TABLE_FOLDER

FIT_INFO_PATH = "/api/quant/fit-info"


def front_routes(app: FastAPI) -> list[APIRoute]:
    """Our route for the data that a model can be fitted on, to put at the front of the router."""
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == FIT_INFO_PATH and "GET" in route.methods:
            theirs = route.endpoint
            break
    else:
        raise RuntimeError(
            f"ALPHA Terminal did not start: their app has no GET route {FIT_INFO_PATH}, "
            "so ALPHA's own tables cannot be left out of Quant Models."
        )

    # Not `async`: their function reads files, so it must run in a worker thread.
    def fit_info() -> dict:
        answer = theirs()
        kept = [
            entry
            for entry in answer["datasets"]
            if entry["folder"] != TABLE_FOLDER or not entry["symbol"].startswith("alpha_")
        ]
        return {**answer, "datasets": kept}

    return [APIRoute(FIT_INFO_PATH, fit_info, methods=["GET"])]
