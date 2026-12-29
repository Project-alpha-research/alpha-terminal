"""The page of the eye test: one pair of charts after another, and the route that keeps a pick.

Why it is built this way: the page is one HTML document of ours, so nothing of their page is
touched. It gets only the pictures of the pairs still to answer, and neither the page nor an answer
says what was right, because a hint after one pair would teach the owner during the test. A reload
asks for the page again, so it goes on by itself where the owner stopped.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict
from starlette.responses import HTMLResponse

from alpha_terminal.alpha_panel import write_guards
from alpha_terminal.setup_lab.eye import PATH, answered, open_pairs, read_key, store_answer
from alpha_terminal.setup_lab.load import SetupLabError

PAGE_FILE = Path(__file__).with_name("eye_page.html")
_NOT_FOUND = "There is no eye test with this address. Ask the assistant for a new one."


class Answer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    pair: int
    side: Literal["L", "R"]


def _sentence(status: int, said: str) -> HTMLResponse:
    """A page with one sentence, because the owner reads this address; it has the test's style."""
    head = PAGE_FILE.read_text(encoding="utf-8").partition("</style>")[0]
    return HTMLResponse(f"{head}</style>\n<p>{escape(said)}</p>\n</html>\n", status)


def _page(test_id: str) -> HTMLResponse:
    try:
        key = read_key(test_id)
        if key is None:
            return _sentence(404, _NOT_FOUND)
        test = {"of": len(key["pairs"]), "pairs": open_pairs(test_id, key)}
    except SetupLabError as error:
        return _sentence(500, str(error))
    # "<" is written as an escape, so that no text in the data can end the script element.
    held = json.dumps(test).replace("<", "\\u003c")
    return HTMLResponse(PAGE_FILE.read_text(encoding="utf-8").replace("__TEST__", held))


def _answer(test_id: str, body: Answer) -> dict:
    try:
        key = store_answer(test_id, body.pair, body.side)
    except SetupLabError as error:
        raise HTTPException(500, str(error)) from error
    if key is None:
        raise HTTPException(404, _NOT_FOUND)
    of = len(key["pairs"])
    if not 1 <= body.pair <= of:
        raise HTTPException(422, f"The pair must be a number from 1 to {of}.")
    if key.get("stopped"):
        raise HTTPException(410, "This test was ended. Ask the assistant for your score.")
    return {"answered": answered(key), "of": of}


def front_routes(app: FastAPI) -> list[APIRoute]:
    """The two routes of the eye test, to put at the front of the router."""
    guards = write_guards(app)
    return [
        APIRoute(f"{PATH}/{{test_id}}", _page, methods=["GET"]),
        APIRoute(f"{PATH}/{{test_id}}/answer", _answer, methods=["POST"], dependencies=guards),
    ]
