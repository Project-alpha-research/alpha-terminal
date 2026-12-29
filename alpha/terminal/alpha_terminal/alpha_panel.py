"""What the ALPHA panel shows, starts and keeps: the tools, the status, two jobs, one setting.

Why it is built this way: the terminal is the owner's only interface, so the list of what ALPHA can
do is a folder with one small file for each tool, and a test proves that every entry leads to real
code. One file each, because features built side by side all changed the end of one long list, and
each clash cost a build and a review. The assistant reads the same list (`tool_lines`), so it knows
what the panel knows. The jobs themselves belong to the program named by `ALPHA_OPS`, outside this
repository: we only start it with one of two fixed words, never through a shell, and we read the
status file it keeps. How a job ended is known only for one started here, and only until the
terminal restarts. Exit code 0 does not say that the work was done (a scan that finds another one
running ends so too), so the panel shows what the job itself printed. That goes to a file and not
through a pipe, because the job goes on when the terminal restarts.
Who may use a route of ours that writes is decided in one place, `write_guards`, with their own rule
for a request from the terminal's window, taken from their app and not copied, so that it changes
when theirs does.
The contact for the SEC goes in but never comes out: an answer says only whether one is stored.
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from collections import deque
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Literal, get_args

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from alpha_terminal import owner_settings
from alpha_terminal.paths import state_dir
from alpha_terminal.text import alike, fit

TOOLS = Path(__file__).parent / "tools"
Group = Literal[
    "Find an idea", "Test it", "Can I trust it?", "Trade plan", "Follow it", "Learn", "System"
]
GROUPS = get_args(Group)
ACTIONS = ("scan", "backup")
PROMPT_LIMIT = 200
SAID_LINES, SAID_WIDTH = 3, 200  # what the panel shows of the output of a job
_LINES_LIMIT = 15_000  # characters of tool lines; as JSON they stay under the 20,000 below
SETTINGS = "/api/alpha/owner-settings"
NOT_SET_UP = "System status is not set up here."
NO_HUNT = (
    'There is no page of the edge hunt yet. Ask the assistant: "Hunt for edges in stocks. Use '
    'alpha_terminal.hunt and quote the answer word for word."'
)
_PAGE = "page:"
_WINDOW_RULE = "own_origin_only"


class ToolsError(RuntimeError):
    """The list of tools holds a mistake; the message names it."""


class Tool(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    group: Group
    name: str
    what: str
    prompt: str
    call: str
    way: str | None = None  # how to reach it, when the import of `call` is not for the assistant
    place: int = 100_000  # within its group; a new tool needs none and stands at the end, by id

    @field_validator("id", "name", "what", "call", "way")
    @classmethod
    def _filled(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @model_validator(mode="after")
    def _one_way_to_use_it(self) -> Tool:
        if self.call.startswith(_PAGE) == bool(self.prompt):
            raise ValueError("a function needs a prompt, and a page has none")
        if len(self.prompt) >= PROMPT_LIMIT:
            raise ValueError(f"the prompt must be under {PROMPT_LIMIT} characters")
        return self


def load_tools(folder: Path = TOOLS) -> list[Tool]:
    """The entries by group, then `place`, then id. The name of a file is the id of its tool."""
    tools = []
    for path in sorted(folder.glob("*.toml")):
        try:
            entry = tomllib.loads(path.read_text(encoding="utf-8"))
            tools.append(Tool.model_validate({**entry, "id": path.stem}))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as error:
            raise ToolsError(f"The tool {path} cannot be read: {error}") from error
    if not tools:
        raise ToolsError(f"There are no tools in {folder}.")
    return sorted(tools, key=lambda tool: (GROUPS.index(tool.group), tool.place, tool.id))


def assistant_tools() -> list[Tool]:
    """The entries the assistant can call by itself: a page and the group System are the owner's."""
    return [t for t in load_tools() if not t.call.startswith(_PAGE) and t.group != "System"]


def tools_by_group() -> dict[str, list[Tool]]:
    """What the assistant can call, under the names of the groups, in the order of the panel."""
    groups: dict[str, list[Tool]] = {}
    for tool in assistant_tools():
        groups.setdefault(tool.group, []).append(tool)
    return groups


def tool_lines(group: str = "") -> str:
    """The names by group; with a `group`, one line for each of its tools.

    A word that is no group gives the tools that hold it in their id or name; of the group System
    only the names, so that nobody says that ALPHA cannot do what the owner finds in the panel.

    A line says what the tool does and how to reach it: its `way`, or else the import.

    The whole list does not come at once: their `run_python` gives back only the last 20,000
    characters, and a cut list would hide the first tools without a word.

    The group System is the owner's, so the names leave it out; asked for by name it is printed,
    because a session outside the terminal has no panel to find its calls in.
    """
    asked = group.strip()
    found = [
        tool
        for tool in load_tools()
        if tool.group.casefold() == asked.casefold() and not tool.call.startswith(_PAGE)
    ]
    if not found:
        if asked and (holding := _holding(asked)):
            return holding
        groups = tools_by_group()
        head = [f"There is no group named {asked}."] if asked else []
        names = [f"{name}: {'; '.join(t.name for t in tools)}." for name, tools in groups.items()]
        how = 'print(tool_lines("Test it")) says what each tool of one group does and its way in.'
        return "\n".join([*head, *names, how])
    return "\n".join(_line(tool) for tool in found)


def _line(tool: Tool) -> str:
    module, _, name = tool.call.partition(":")
    # A method is reached through its class.
    way = tool.way or f"from {module} import {name.partition('.')[0]}"
    return f"{tool.group} | {tool.name} | {tool.what} | {way}"


def _holding(asked: str) -> str:
    """The lines of the tools that hold the word `asked`, or nothing when there are none."""
    word = alike(asked)
    if not word:
        return ""

    def holds(tool: Tool) -> bool:
        return word in alike(tool.id) or word in alike(tool.name)

    lines = [_line(tool) for tool in assistant_tools() if holds(tool)]
    owners = "; ".join(t.name for t in load_tools() if t.group == "System" and holds(t))
    if not lines and not owners:
        return ""
    system = f"In the group System, which the owner uses from the ALPHA panel: {owners}."
    return fit(
        [f"There is no group named {asked}. These tools have the word in their id or name:"],
        lines,
        [system] if owners else [],
        left_out=lambda n: f"{n} more tools have it; use a longer word." if n else "",
        limit=_LINES_LIMIT,
    )


def _tools() -> list[dict]:
    try:
        return [tool.model_dump(exclude={"place", "way"}) for tool in load_tools()]
    except ToolsError as error:
        raise HTTPException(500, str(error)) from error


def system_status() -> dict:
    """The status file as it is; the texts of the hunt read it here too."""
    named = os.environ.get("ALPHA_SYSTEM_STATUS")
    if not named:
        raise HTTPException(404, NOT_SET_UP)
    damaged = HTTPException(500, f"The system status file {named} cannot be read.")
    try:
        status = json.loads(Path(named).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(404, NOT_SET_UP) from None
    except (OSError, ValueError) as error:
        raise damaged from error
    if not isinstance(status, dict):
        raise damaged
    return status


async def _json_body(request: Request) -> dict:
    """The body as an object; anything else is empty, and each route says what it wanted."""
    try:
        body = json.loads(await request.body())
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _settings() -> dict:
    return {"sec_contact": owner_settings.has_sec_contact()}


async def _save_settings(request: Request) -> dict:
    text = (await _json_body(request)).get("sec_contact")
    if not isinstance(text, str):
        raise HTTPException(400, 'Send {"sec_contact": "<text>"}; an empty text removes it.')
    try:
        # Off the event loop: the save waits for a file lock.
        await run_in_threadpool(owner_settings.save_sec_contact, text)
    except owner_settings.OwnerSettingError as error:
        raise HTTPException(400, str(error)) from None
    except OSError as error:
        raise HTTPException(500, f"The contact was not stored: {error.strerror}.") from None
    return _settings()


def _hunt_page() -> HTMLResponse:
    """The page as it was written last, or how far the first step is."""
    try:
        return HTMLResponse((state_dir() / "hunt" / "page.html").read_bytes())
    except FileNotFoundError:
        # Imported here: the terminal starts without the hunt.
        from alpha_terminal.hunt.page import not_yet

        said = escape(not_yet() or NO_HUNT, quote=False)
        return HTMLResponse(
            f'<!doctype html><meta charset="utf-8"><title>Edge hunt</title><p>{said}</p>'
        )
    except OSError as error:
        raise HTTPException(500, f"The page of the hunt cannot be read: {error}.") from error


def _output(action: str) -> Path:
    return state_dir() / f"system-{action}.txt"


def _said(action: str) -> list[str]:
    """The last lines a job printed; a file that cannot be read says so in their place."""
    path = _output(action)
    try:
        with path.open(encoding="utf-8", errors="replace") as printed:
            filled = (line.strip() for line in printed)
            last = deque((line for line in filled if line), maxlen=SAID_LINES)
    except OSError as error:
        last = [f"{path.name} cannot be read: {error.strerror}."]
    return [line[:SAID_WIDTH] for line in last]


class _Runs:
    """Starts a job, one run of each at a time. It runs on the server's one event loop, with no
    wait between the look and the start, so two clicks cannot both start it."""

    def __init__(self) -> None:
        self._started: dict[str, subprocess.Popen] = {}

    async def __call__(self, request: Request) -> dict:
        action = (await _json_body(request)).get("action")
        if action not in ACTIONS:
            raise HTTPException(400, 'The action must be "scan" or "backup".')
        program = os.environ.get("ALPHA_OPS")
        if not program:
            raise HTTPException(503, "Scan and backup are not set up here.")
        running = self._started.get(action)
        if running is not None and running.poll() is None:
            raise HTTPException(409, f"A {action} is already running.")
        path = _output(action)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Removed and not emptied: a run from before a restart may still print into the old one.
            path.unlink(missing_ok=True)
            output = path.open("wb")
        except OSError as error:
            raise HTTPException(
                503,
                f"The {action} could not be started: {path} cannot be written ({error.strerror}).",
            ) from error
        # The output of the last run is gone, so nothing is said of that run any more.
        self._started.pop(action, None)
        try:
            # A session of its own is a process group of its own, which a stop of the terminal
            # does not reach.
            with output:
                self._started[action] = subprocess.Popen(
                    [program, action],
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as error:
            raise HTTPException(
                503,
                f"The {action} could not be started: {program} does not run ({error.strerror}).",
            ) from error
        return {"started": action}

    def system(self) -> dict:
        """The status file, and for each job started here how its last run goes or ended,
        with the last lines it printed."""
        status, started = system_status(), {}
        for action in ACTIONS:
            run = self._started.get(action)
            if run is not None:
                code = run.poll()
                state = "running" if code is None else "failed" if code else "ended"
                started[action] = {"state": state, "lines": _said(action)}
        return {**status, "started": started} if started else status


def _their_window_rule(app: FastAPI) -> Callable:
    for route in app.routes:
        if isinstance(route, APIRoute):
            for needed in route.dependencies:
                if getattr(needed.dependency, "__name__", "") == _WINDOW_RULE:
                    return needed.dependency
    raise RuntimeError(
        f"ALPHA Terminal did not start: their app has no route guarded by {_WINDOW_RULE}, "
        "so another page could use the routes of ALPHA that write."
    )


def _not_hosted() -> None:
    # Their rule lets every request through on a hosted page, because their routes refuse those
    # before they ask it. So do we.
    if os.environ.get("LSE_TERMINAL_HOSTED") == "1":
        raise HTTPException(403, "This is not available in the hosted terminal.")


def write_guards(app: FastAPI) -> list:
    """The `dependencies` of every route of ours that is not a plain read."""
    return [Depends(_not_hosted), Depends(_their_window_rule(app))]


def front_routes(app: FastAPI) -> list[APIRoute]:
    """The routes of the panel, to put at the front of the router."""
    runs, guards = _Runs(), write_guards(app)
    return [
        APIRoute("/api/alpha/tools", _tools, methods=["GET"]),
        APIRoute("/api/alpha/system", runs.system, methods=["GET"]),
        APIRoute("/api/alpha/hunt", _hunt_page, methods=["GET"], response_class=HTMLResponse),
        APIRoute("/api/alpha/system/run", runs, methods=["POST"], dependencies=guards),
        APIRoute(SETTINGS, _settings, methods=["GET"]),
        APIRoute(SETTINGS, _save_settings, methods=["POST"], dependencies=guards),
    ]
