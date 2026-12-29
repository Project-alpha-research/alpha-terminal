"""Two `run_python` calls at the same moment each run their own code and get their own answer.

Every case asks the built app through a client that sends from several threads, because the fault
lives between calls that are answered at the same time; no local port is needed. Their own app, with
no front of ours, stands beside it where an answer must be the same as theirs.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pytest
from alpha_terminal import python_at_once
from alpha_terminal.launcher import build_app
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from lse_terminal.engine import server

pytestmark = pytest.mark.usefixtures("state")

WORDS = ("one", "two", "three")

Ask = Callable[..., dict]


class Local:
    """An app and the ways to ask it, from any thread."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.client = TestClient(app, base_url="http://127.0.0.1")

    def post(self, path: str, body: object) -> tuple[int, bytes]:
        answer = self.client.post(path, json=body)
        return answer.status_code, answer.content

    def mcp(self, **arguments: object) -> dict:
        """The answer of run_python through /mcp, or its error text under `failed`."""
        status, body = self.post("/mcp", call(1, **arguments))
        assert status == 200, body
        return read(json.loads(body))

    def channel(self, token: str = "chat", **about: object) -> dict:
        """Open a chat channel as their chat socket does, so /api/ai/tool-run takes its calls."""
        endpoint = next(
            r.endpoint
            for r in self.app.routes
            if isinstance(r, APIRoute) and r.path == "/api/ai/tool-run"
        )
        names = endpoint.__code__.co_freevars
        channels = endpoint.__closure__[names.index("approve_channels")].cell_contents
        channels[token] = {"pending": {}, "state": {"autonomy": "full"}, "agent": "claude", **about}
        return channels[token]

    def tool_run(self, token: str = "chat", **arguments: object) -> dict:
        body = {"token": token, "name": "run_python", "args": arguments}
        status, answer = self.post("/api/ai/tool-run", body)
        assert status == 200, answer
        return json.loads(answer)


def call(number: object, **arguments: object) -> dict:
    params = {"name": "run_python", "arguments": arguments}
    return {"jsonrpc": "2.0", "id": number, "method": "tools/call", "params": params}


def read(reply: dict) -> dict:
    text = reply["result"]["content"][0]["text"]
    return {"failed": text} if reply["result"].get("isError") else json.loads(text)


@pytest.fixture
def ours(monkeypatch: pytest.MonkeyPatch) -> Local:
    # A busy test computer may start a program slowly; the cases about the wait set their own.
    monkeypatch.setattr(python_at_once, "WAIT_S", 60.0)
    return Local(build_app())


@pytest.fixture
def theirs() -> Local:
    return Local(server.create_app())


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    folder = tmp_path / "config" / "workspace"
    folder.mkdir(parents=True)
    return folder


def until(true: Callable[[], object], seconds: float = 30) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.02)


def rounds(ask: Ask, folder: Path) -> None:
    """Ten rounds of three calls at once: each script runs once and gets its own text."""
    with ThreadPoolExecutor(3) as pool:
        for number in range(10):
            files = [folder / f"{number}-{word}.txt" for word in WORDS]
            codes = [
                f"import time\ntime.sleep(0.1)\nopen({str(file)!r}, 'a').write('ran\\n')\n"
                f"print({word!r})"
                for file, word in zip(files, WORDS, strict=True)
            ]
            answers = list(pool.map(lambda code: ask(code=code), codes))
            assert [answer.get("stdout") for answer in answers] == [f"{word}\n" for word in WORDS]
            assert [file.read_text() for file in files] == ["ran\n"] * 3


def test_three_calls_at_once_through_mcp_each_get_their_own_answer(
    ours: Local, tmp_path: Path
) -> None:
    rounds(ours.mcp, tmp_path)


def test_three_calls_at_once_from_a_chat_each_get_their_own_answer(
    ours: Local, tmp_path: Path
) -> None:
    ours.channel()
    rounds(ours.tool_run, tmp_path)


def test_a_long_call_does_not_hold_up_a_short_one(ours: Local) -> None:
    with ThreadPoolExecutor(1) as pool:
        long = pool.submit(ours.mcp, code="import time\ntime.sleep(5)\nprint('long')")
        time.sleep(0.5)
        assert ours.mcp(code="print('short')")["stdout"] == "short\n"
        assert not long.done()
        assert long.result()["stdout"] == "long\n"


SCRIPTS = {
    "docstring": '"""What it does."""\nprint(__doc__)',
    "long docstring": '"""What\nit does."""  # why\nprint(__doc__)',
    "docstring in brackets": '("What it " "does.")\nprint(__doc__)',
    "docstring on the line of the code": '"""Größe"""; print(__doc__)',
    "future": "from __future__ import annotations\nx: Missing = 1\nprint(__annotations__)",
    "docstring and future": '"""D."""\nfrom __future__ import (\n    annotations,\n)\n'
    "x: Missing = 1\nprint(__doc__, x)",
    "decorator first": "# why\n@(lambda f: print(f.__name__))\ndef f(): ...",
    "Windows line ends": "print('a')\r\nif True:\r\n    print('b')\r\n",
    "byte order mark": "\ufeffprint('a')",
    "names": "print([name for name in dir() if not name.startswith('__')])",
    "error in line 1": "1 / 0",
    "error later": "def f():\n    return 1 / 0\n\nprint('before')\nf()",
    "syntax error": "print('never')\nprint(",
    "return outside a function": "print('never')\nreturn 1",
    "exit": "import sys\nsys.exit(3)",
    "comment only": "# nothing",
    "empty": "",
    "blank": " \n",
}


def without_lines(answer: dict) -> dict:
    return {name: re.sub(r"line \d+", "line N", str(text)) for name, text in answer.items()}


@pytest.mark.parametrize("kind", SCRIPTS)
def test_every_kind_of_script_is_answered_as_by_their_route(
    ours: Local, theirs: Local, kind: str
) -> None:
    answer = ours.mcp(code=SCRIPTS[kind])
    assert without_lines(answer) == without_lines(theirs.mcp(code=SCRIPTS[kind]))
    assert ours.mcp(code="print('next')")["stdout"] == "next\n"


def test_an_error_shows_the_lines_of_its_own_script(ours: Local, tmp_path: Path) -> None:
    go = tmp_path / "go"
    code = (
        "import pathlib, time\n"
        f"while not pathlib.Path({str(go)!r}).exists():\n    time.sleep(0.02)\n"
        "raise ValueError('mine')  # the line of the first script"
    )
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(ours.mcp, code=code)
        time.sleep(0.5)
        assert ours.mcp(code="\n".join(["x = 'of another'"] * 9))["exit_code"] == 0
        go.touch()
        error = first.result()["stderr"]
    assert "# the line of the first script" in error
    assert "of another" not in error


def test_two_files_at_once_each_get_their_own_answer(ours: Local, workspace: Path) -> None:
    (workspace / "sub").mkdir()
    (workspace / "a.py").write_text("print('file a')")
    (workspace / "sub" / "b.py").write_text("print('file b')")
    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            answers = list(pool.map(lambda name: ours.mcp(file=name), ("a.py", "sub/b.py")))
            assert [answer["stdout"] for answer in answers] == ["file a\n", "file b\n"]


@pytest.mark.parametrize("name", ["missing.py", "../outside.py", "sub"])
def test_a_file_that_cannot_be_read_gets_their_error(
    ours: Local, theirs: Local, workspace: Path, name: str
) -> None:
    (workspace.parent / "outside.py").write_text("print('outside')")
    (workspace / "sub").mkdir()
    answer = ours.mcp(file=name)
    assert answer == theirs.mcp(file=name)
    assert answer["failed"].startswith("tool failed: ")
    assert ours.mcp(code="print('next')")["stdout"] == "next\n"


def ask(number: object, method: str, **params: object) -> dict:
    return {"jsonrpc": "2.0", "id": number, "method": method, "params": params}


TOOL = ask(5, "tools/call", name="read_workspace_file", arguments={"path": "a.py"})
NOTE = {"jsonrpc": "2.0", "method": "notifications/initialized"}
BODIES = {
    "tools/list": ask(1, "tools/list"),
    "ping": ask("ä", "ping"),
    "unknown method": ask(1, "nothing"),
    "another tool": TOOL,
    "another tool that fails": ask(5, "tools/call", name="read_workspace_file", arguments={}),
    "a notification": NOTE,
    "a list": [ask(1, "ping"), NOTE, TOOL],
    "a list with a script": [
        ask("ä", "ping"), NOTE, 7, [], call(2, code="print('ä')"), TOOL, call(3, code="print(3)")
    ],
    "a script nobody waits for": call(None, code="print(1)"),
    "no arguments": ask(1, "tools/call", name="run_python"),
    "wrong arguments": ask(1, "tools/call", name="run_python", arguments=[1]),
    "wrong params": {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]},
    "no object": 7,
}  # fmt: skip


@pytest.mark.parametrize("kind", BODIES)
def test_everything_else_is_answered_byte_by_byte_as_by_their_route(
    ours: Local, theirs: Local, workspace: Path, kind: str
) -> None:
    (workspace / "a.py").write_text("print('file a')")
    answers = [local.client.post("/mcp", json=BODIES[kind]) for local in (ours, theirs)]
    status, body, headers = [(a.status_code, a.content, a.headers) for a in answers][0]
    assert (status, body, headers) == (
        answers[1].status_code,
        answers[1].content,
        answers[1].headers,
    )


@pytest.mark.parametrize("path", ["/mcp", "/api/ai/tool-run"])
def test_a_body_that_is_not_json_and_a_strange_page_get_their_answer(
    ours: Local, theirs: Local, path: str
) -> None:
    script = [call(1, code="print(1)")]
    for ask_it in (
        lambda local: local.client.post(path, content=b"not json"),
        lambda local: local.client.post(path, json=script, headers={"Origin": "http://evil.test"}),
        lambda local: local.client.post(
            path, json=script, headers={"Origin": "http://127.0.0.1:9999"}
        ),
    ):
        mine, other = ask_it(ours), ask_it(theirs)
        assert mine.status_code >= 400
        assert (mine.status_code, mine.content) == (other.status_code, other.content)


def test_another_tool_and_an_unknown_chat_get_their_answer(
    ours: Local, theirs: Local, workspace: Path
) -> None:
    (workspace / "a.py").write_text("print('file a')")
    for local in (ours, theirs):
        local.channel()
    for body in (
        {"token": "chat", "name": "read_workspace_file", "args": {"path": "a.py"}},
        {"token": "chat", "name": "run_python", "args": {}},
        {"token": "chat", "name": "run_python", "args": None},
        {"token": "nobody", "name": "run_python", "args": {"code": "print(1)"}},
    ):
        assert ours.post("/api/ai/tool-run", body) == theirs.post("/api/ai/tool-run", body)


def test_two_lists_at_once_each_get_their_own_answers(ours: Local) -> None:
    def send(names: tuple[str, str]) -> list[str]:
        body = [call(name, code=f"print({name!r})") for name in names]
        return [read(reply)["stdout"] for reply in json.loads(ours.post("/mcp", body)[1])]

    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            assert list(pool.map(send, (("a", "b"), ("c", "d")))) == [
                ["a\n", "b\n"],
                ["c\n", "d\n"],
            ]


class Card:
    """The owner's side of a Codex chat: the card stays open until the test answers it."""

    def __init__(self, local: Local, monkeypatch: pytest.MonkeyPatch) -> None:
        self.shown: list[str] = []
        self.answer: str | None = None
        self._channel = local.channel(emit=self._emit, state={"autonomy": "ask"}, agent="codex")

        def own_server(request: urllib.request.Request, timeout: float) -> BytesIO:
            headers = dict(request.header_items())
            return BytesIO(
                local.client.post(request.selector, content=request.data, headers=headers).content
            )

        # Their route asks its own address for the card, and no port is open here.
        monkeypatch.setattr(urllib.request, "urlopen", own_server)

    async def _emit(self, event: dict) -> None:
        self.shown.append(event["detail"])
        while self.answer is None:
            await asyncio.sleep(0.02)
        self._channel["pending"][event["pid"]].set_result((self.answer, False))


def test_the_card_shows_the_code_of_the_assistant(
    ours: Local, theirs: Local, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "a.py").write_text("print('file a')")
    shown = []
    for local in (ours, theirs):
        card = Card(local, monkeypatch)
        card.answer = "allow"
        assert local.tool_run(code="print('code')")["stdout"] == "code\n"
        assert local.tool_run(file="a.py")["stdout"] == "file a\n"
        shown.append(card.shown)
    assert shown[0] == shown[1]
    assert "print('code')" in shown[0][0]
    assert "a.py" in shown[0][1]


def test_an_open_card_holds_nobody_up_for_long(
    ours: Local, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(python_at_once, "WAIT_S", 0.5)
    card = Card(ours, monkeypatch)
    ours.channel("other")
    body = {"token": "chat", "name": "run_python", "args": {"code": "print('refused')"}}
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(ours.post, "/api/ai/tool-run", body)
        until(lambda: card.shown)
        assert ours.mcp(code="print('b')") == {"failed": python_at_once.BUSY}
        assert ours.post("/api/ai/tool-run", {**body, "token": "other"}) == (
            200,
            b"Another script is just starting. Send this call again.",
        )
        card.answer = "deny"
        status, answer = waiting.result()
    assert status == 403 and b"declined" in answer
    assert ours.mcp(code="print('next')")["stdout"] == "next\n"


def test_nobody_waits_longer_than_ten_seconds() -> None:
    assert python_at_once.WAIT_S <= 10


def test_the_marker_files_are_gone_after_the_call(
    ours: Local, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    seen = f"import os; print(len(os.listdir({str(folder)!r})))"
    assert ours.mcp(code=seen)["stdout"] == "1\n"
    ours.mcp(code="print(")
    assert list(folder.iterdir()) == []
