"""A machine-learning script starts with the timeframe of its data file, not with one hour.

Why it is built this way: their page asks for the script of a model with a dataset and no
timeframe, and their route then writes `1h` into it. A daily file cannot serve hours, so the first
run of each model stopped with an error. We may not edit their page or their route, so a front
route of ours adds the timeframe of the dataset and hands the request to theirs, which makes the
answer. A request that names a timeframe, or a dataset nobody knows, goes on as it came.

The lists are read at each request: the owner imports and builds datasets while the terminal runs.
"""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi import FastAPI
from fastapi.routing import APIRoute
from lse_terminal.ml import blueprint
from lse_terminal.providers import userdata
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import QueryParams
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

BLUEPRINT_PATH = "/api/ml/blueprint"


def _timeframe_of(dataset: str) -> str | None:
    """None when the dataset is not known, or is no price file. A built one wins, as in a run."""
    built = {entry["name"]: entry for entry in blueprint.list_datasets()}
    try:
        entry = built.get(dataset) or userdata.load_manifest().get(dataset, {})
    except OSError:
        return None  # their own route says what is wrong when the script reads the file
    return entry.get("timeframe")


class _Front:
    def __init__(self, theirs: APIRoute) -> None:
        self._theirs = theirs

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        query = QueryParams(scope["query_string"])
        if query.get("dataset") and "timeframe" not in query:
            timeframe = await run_in_threadpool(_timeframe_of, query["dataset"])
            if timeframe:
                asked = [*query.multi_items(), ("timeframe", timeframe)]
                scope = {**scope, "query_string": urlencode(asked).encode()}
        # Their route is called by hand, so the scope is the one their own match would give.
        _, child = self._theirs.matches(scope)
        await self._theirs.handle({**scope, **child}, receive, send)


def front_routes(app: FastAPI) -> list[Route]:
    """Our route for the script of a model, to put at the front of the router."""
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == BLUEPRINT_PATH and "GET" in route.methods:
            return [Route(BLUEPRINT_PATH, endpoint=_Front(route), methods=["GET"])]
    raise RuntimeError(
        f"ALPHA Terminal did not start: their app has no GET route {BLUEPRINT_PATH}, "
        "so a machine-learning script cannot take the timeframe of its data file."
    )
