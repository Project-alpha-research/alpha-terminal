"""Two `run_python` calls at the same moment each run their own code and get their own answer.

Why it is built this way: their server writes the code of every call into one file,
`_agent_run.py`, and then starts a program that reads it. A second call wrote over the file before
the first program had read it, so one script ran twice and the other not at all. We may not edit
their server, so both doors to `run_python` get a front route of ours. It lets one call at a time
from the writing of the file to its reading, and hands each call to their own route.

Python reads a whole script before it runs the first line. So one line of ours stands before the
code: it writes an empty marker file, and the marker gives the turn to the next call while this one
runs on. A script that never gets to that line (a syntax error, a card that was refused) gives the
turn free when its call ends.

The line also keeps the script's own text in memory. Python opens the file again to show the lines
of an error, and by then the file may hold the code of another call.

Not covered: a process that the script starts with `multiprocessing` reads the file again, later.
"""

from __future__ import annotations

import ast
import asyncio
import json
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.routing import APIRoute
from lse_terminal.engine import config
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from alpha_terminal.assistant_data import hand_on, their_post_route

BUSY = "Another script is just starting. Send this call again."
WAIT_S = 10.0  # an open card keeps the turn until the owner answers, so nobody waits for its end
_POLL_S = 0.02
_TOOL = "run_python"

# Only in the script itself: a process it starts reads the file again, and must not free a turn.
_LINE = (
    '__name__ == "__main__" and [(lambda kept: kept.cache.__setitem__(__file__, '
    '(0, None, kept.getlines(__file__), __file__)))(__import__("linecache")), '
    'open({marker!r}, "w").close()]'
)


def _is_docstring(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def mark(code: str, marker: Path) -> str:
    """The code with our line before its first own statement; as given when Python cannot read it.

    A docstring and the `from __future__` lines must stay first, so our line goes behind them.
    """
    text = code.replace("\r\n", "\n").replace("\r", "\n")  # as Python itself reads the line ends
    bare = text.removeprefix("\ufeff")
    try:
        found = ast.parse(bare).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return code
    if not found:
        return code
    first = 1 if _is_docstring(found[0]) else 0
    while (
        first < len(found)
        and isinstance(node := found[first], ast.ImportFrom)
        and node.module == "__future__"
    ):
        first += 1
    lines = bare.split("\n")
    line = _LINE.format(marker=str(marker))
    if first:
        last = found[first - 1]
        raw = lines[last.end_lineno - 1].encode()  # Python counts the column in bytes
        head, tail = raw[: last.end_col_offset].decode(), raw[last.end_col_offset :].decode()
        lines[last.end_lineno - 1] = f"{head}; {line}{tail}"
    else:
        decorators = getattr(found[0], "decorator_list", [])
        lines.insert(min(node.lineno for node in (found[0], *decorators)) - 1, line)
    return text[: len(text) - len(bare)] + "\n".join(lines)


def _workspace_text(name: str) -> str:
    """The text of a workspace file, or nothing: then their route reads it and names the problem."""
    folder = (config.config_dir() / "workspace").resolve()
    try:
        path = (folder / name.replace("\\", "/").lstrip("/")).resolve()
        return path.read_text() if path.is_relative_to(folder) else ""
    except (OSError, ValueError):
        return ""


def _marked(args: dict, marker: Path) -> dict:
    """The arguments to hand on: the same call, with our line in its code."""
    code = str(args.get("code") or "")
    name = str(args.get("file") or "").strip()
    if name and not code:
        code = _workspace_text(name)
    marked = mark(code, marker)
    if marked == code:
        return args
    # The card shows `file`, else `script`, else `code`; their run_python itself reads no `script`.
    shown = {} if args.get("file") or args.get("script") else {"script": code}
    return {**args, **shown, "code": marked}


class _Turns:
    """One call at a time from the writing of the file to its reading, for both doors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    async def _take(self) -> bool:
        # Asked again and again, not waited for in a thread: their route needs the same threads.
        end = time.monotonic() + WAIT_S
        while not self._lock.acquire(blocking=False):
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(_POLL_S)
        return True

    async def _free_when_read(self, marker: Path) -> None:
        while not marker.exists():
            await asyncio.sleep(_POLL_S)
        self._lock.release()

    async def run(self, args: dict, call: Callable[[dict], Awaitable[None]]) -> bool:
        """Make the call with its code marked. False when no turn came: then nothing was called."""
        if not await self._take():
            return False
        freeing = None
        try:
            with tempfile.TemporaryDirectory(
                prefix="alpha-python-", ignore_cleanup_errors=True
            ) as folder:
                marker = Path(folder) / "read"
                args = await run_in_threadpool(_marked, args, marker)
                freeing = asyncio.create_task(self._free_when_read(marker))
                await call(args)
        finally:
            # `cancel` is False when the task has ended, and then it gave the turn free itself.
            if freeing is None or freeing.cancel():
                self._lock.release()
        return True


class _ToolRun:
    """The door of the chats: one call in the body."""

    def __init__(self, theirs: APIRoute, turns: _Turns) -> None:
        self._theirs, self._turns = theirs, turns

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        raw = await Request(scope, receive).body()
        body = _read(raw)
        if (
            not isinstance(body, dict)
            or body.get("name") != _TOOL
            or not isinstance(body.get("args"), dict)
        ):
            await hand_on(self._theirs, scope, receive, send, raw)
            return

        async def call(args: dict) -> None:
            new = json.dumps({**body, "args": args}).encode()
            await hand_on(self._theirs, scope, receive, send, new)

        if not await self._turns.run(body["args"], call):
            # Not an error status: their bridge shows the assistant only the number of one.
            await PlainTextResponse(BUSY)(scope, receive, send)


class _Mcp:
    """The door of every other program: one message in the body, or a list of them."""

    def __init__(self, theirs: APIRoute, turns: _Turns) -> None:
        self._theirs, self._turns = theirs, turns

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        raw = await Request(scope, receive).body()
        body = _read(raw)
        if isinstance(body, list) and any(_runs_python(message) for message in body):
            await self._each(body, scope, receive, send)
        elif _runs_python(body):
            await self._one(body, scope, receive, send)
        else:
            await hand_on(self._theirs, scope, receive, send, raw)

    async def _one(self, message: dict, scope: Scope, receive: Receive, send: Send) -> None:
        if not _runs_python(message):
            await hand_on(self._theirs, scope, receive, send, json.dumps(message).encode())
            return
        params = message["params"]

        async def call(args: dict) -> None:
            new = json.dumps({**message, "params": {**params, "arguments": args}}).encode()
            await hand_on(self._theirs, scope, receive, send, new)

        if not await self._turns.run(params["arguments"], call):
            result = {"content": [{"type": "text", "text": BUSY}], "isError": True}
            answer = {"jsonrpc": "2.0", "id": message["id"], "result": result}
            await JSONResponse(answer)(scope, receive, send)

    async def _each(self, messages: list, scope: Scope, receive: Receive, send: Send) -> None:
        """Hand on one message after the other, as their route does, and join the answers.

        Each `run_python` in the list needs a turn of its own, so the list cannot go as a whole.
        """
        answers = []
        for message in messages:
            if not isinstance(message, dict):
                continue  # their route leaves these out too
            sent: list[Message] = []

            async def keep(part: Message, sent: list[Message] = sent) -> None:
                sent.append(part)

            await self._one(message, scope, receive, keep)
            status = sent[0]["status"]
            if status == 202:
                continue  # a notification has no answer
            if status != 200:  # their route refused the request itself, so it refuses all of it
                for part in sent:
                    await send(part)
                return
            answers.append(b"".join(part.get("body", b"") for part in sent[1:]))
        whole = b"[" + b",".join(answers) + b"]"
        await Response(whole, media_type="application/json")(scope, receive, send)


def _read(raw: bytes) -> object:
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None  # their route says what is wrong with it


def _runs_python(message: object) -> bool:
    """Whether their route would run a script for this message."""
    if not isinstance(message, dict) or message.get("id") is None:
        return False
    params = message.get("params")
    return (
        message.get("method") == "tools/call"
        and isinstance(params, dict)
        and params.get("name") == _TOOL
        and isinstance(params.get("arguments"), dict)
    )


def front_routes(app: FastAPI) -> list[Route]:
    """Our front for each of the two doors to `run_python`, to put at the front of the router."""
    turns = _Turns()
    so = "two scripts of the assistant at the same moment would get each other's answer"
    return [
        Route(path, endpoint=front(their_post_route(app, path, so), turns), methods=["POST"])
        for path, front in (("/mcp", _Mcp), ("/api/ai/tool-run", _ToolRun))
    ]
