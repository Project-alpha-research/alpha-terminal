"""A test on a market that is not in My Data runs on LSE market data.

Why it is built this way: their three test tools send `provider: "userdata"` when no chart is open,
and the assistant's tool schema has no `provider` field, so a market the owner never imported fails
with "no imported dataset". We may not edit their tools, so each of their three test routes gets a
front route of ours. It reads the body, lets `choose_provider` decide, and hands the request to
their own route with the body it decided on. Their route, their checks and their answer stay as
they are; no middleware is added, because their local-only guard already wraps the whole router.

The manifest is read at each request: the owner imports data while the terminal runs.
`options["alpha_data_source"]` is only carried here; their route passes `options` to the engine
unchanged, and the engine can print it in its notes. A test that stays in My Data is labelled the
same way, because the sample files there carry market names and end months before today.
It also carries the market to the engine (`alpha_symbol`, `alpha_timeframe`), because their
contract gives a walk-forward or Monte Carlo no symbol and the try count is kept by market.
"""

from __future__ import annotations

import json
from collections.abc import Collection

from fastapi import FastAPI
from fastapi.routing import APIRoute
from lse_terminal.providers import userdata
from starlette.concurrency import run_in_threadpool
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

KEPT = (
    "My Data file '{symbol}', a local file and not LSE market data "
    "(ask for LSE market data to test on newer bars)"
)
_MARKET_CHARS = 40
TEST_PATHS = ("/api/backtest", "/api/backtest/montecarlo", "/api/backtest/walkforward")


def choose_provider(body: dict, datasets: Collection[str]) -> dict:
    """Move a `userdata` test on a symbol outside My Data to `lse`; label one that stays in it.

    Any other body is as given. The given body is never changed in place.
    """
    symbol = body.get("symbol")
    options = body.get("options", {})
    if (
        body.get("provider") != "userdata"
        or not isinstance(symbol, str)
        or not symbol
        or not isinstance(options, dict)  # their route says what is wrong with it
    ):
        return body
    if symbol in datasets:
        label = KEPT.format(symbol=symbol)
        return {**body, "options": {**options, "alpha_data_source": label}}
    note = f"LSE market data (My Data has no dataset named '{symbol}')"
    return {**body, "provider": "lse", "options": {**options, "alpha_data_source": note}}


def carry_market(body: dict) -> dict:
    """Copy the body's symbol and timeframe into `options`, where the engine can read them.

    The body is returned itself when `options` is not a dict or there is nothing to carry.
    """
    options = body.get("options", {})
    if not isinstance(options, dict):
        return body  # their route says what is wrong with it
    carried = {
        f"alpha_{name}": value[:_MARKET_CHARS]
        for name in ("symbol", "timeframe")
        if isinstance(value := body.get(name), str) and value
    }
    return {**body, "options": {**options, **carried}} if carried else body


async def _read_body(receive: Receive) -> bytes:
    chunks = []
    while True:
        message = await receive()
        if message["type"] != "http.request":
            break
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _decide(raw: bytes) -> bytes:
    """The body to hand on: new only when moved, labelled or given a market, else as it came."""
    try:
        body = json.loads(raw)
        datasets = userdata.load_manifest().keys()
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return raw
    if not isinstance(body, dict):
        return raw
    chosen = carry_market(choose_provider(body, datasets))
    return raw if chosen is body else json.dumps(chosen).encode()


class _Front:
    def __init__(self, theirs: APIRoute) -> None:
        self._theirs = theirs

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body = await run_in_threadpool(_decide, await _read_body(receive))
        # Their route is called by hand, so the scope is the one their own match would give.
        _, child = self._theirs.matches(scope)
        headers = [(k, v) for k, v in scope["headers"] if k != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        scope = {**scope, **child, "headers": headers}
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self._theirs.handle(scope, replay, send)


def front_routes(app: FastAPI) -> list[Route]:
    """One front route for each of their test routes, to put at the front of the router."""
    fronts = []
    for path in TEST_PATHS:
        theirs = next(
            (
                r
                for r in app.routes
                if isinstance(r, APIRoute) and r.path == path and "POST" in r.methods
            ),
            None,
        )
        if theirs is None:
            raise RuntimeError(
                f"ALPHA Terminal did not start: their app has no POST route {path}, "
                "so a test on a market outside My Data cannot be moved to LSE market data."
            )
        fronts.append(Route(path, endpoint=_Front(theirs), methods=["POST"]))
    return fronts
