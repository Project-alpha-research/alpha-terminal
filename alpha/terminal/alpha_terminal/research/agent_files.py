"""Where the research agent keeps a job, and the small rules for reading and writing it.

A job is one folder of plain files, because three programs share it (the terminal, the supervisor
and RD-Agent's worker) and each of them can be killed at any moment. One writer per file:
`job.json` is what was asked and what the bars hold, `state.json` belongs to the supervisor,
`stop` is a request to it. The supervisor holds a lock for as long as it lives, so "is it running?"
never depends on a process number that another program may have now.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import filelock

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.paths import state_dir

RUN_CALLS, RUN_USD, MONTH_USD = 60, 10.0, 50.0
ROUTE_EXAMPLE = (
    '{"model": "<OpenRouter model name>", "price_in": <USD per million input tokens>, '
    '"price_out": <USD per million output tokens>, "key_file": "<file with '
    'ALPHA_GATEWAY_API_KEY and ALPHA_GATEWAY_API_BASE>"}'
)


class AgentError(RuntimeError):
    """The research agent cannot do what was asked; the message says what to do."""


def root() -> Path:
    return state_dir() / "research-agent"


def worker_folder() -> Path:
    """RD-Agent's own project: its code and its Python 3.11 environment."""
    return Path(__file__).resolve().parents[3] / "workers" / "rdagent"


def worker_python() -> Path:
    python = worker_folder() / ".venv" / "bin" / "python"
    if not python.exists():
        raise AgentError(
            f"The RD-Agent environment is not installed. Run: uv sync --project {worker_folder()}"
        )
    return python


def write_text(path: Path, text: str) -> None:
    _write_atomically(path.parent, path, text.encode())


def write_json(path: Path, value: object) -> None:
    write_text(path, json.dumps(value, indent=1))


def read_json(path: Path, default: object = None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def route() -> dict:
    path = root() / "route.json"
    found = read_json(path)
    if found is None:
        raise AgentError(f"No model is set. Write {path} with: {ROUTE_EXAMPLE}")
    for name in ("model", "price_in", "price_out", "key_file"):
        if not found.get(name):
            raise AgentError(f"{path} has no {name}. It needs: {ROUTE_EXAMPLE}")
    return found


def latest_job() -> Path | None:
    jobs = sorted(path.parent for path in (root() / "jobs").glob("*/job.json"))
    return jobs[-1] if jobs else None


def new_job(request: dict, texts: Mapping[str, str] | None = None) -> Path:
    """The folder of a new job, with the texts the worker reads.

    `job.json` comes last: a folder without it is no job yet, so a kill in between leaves none that
    would run without its texts.
    """
    now = datetime.now(UTC)
    folder = root() / "jobs" / f"{now:%Y%m%d-%H%M%S-%f}"
    for name, text in (texts or {}).items():
        write_text(folder / name, text)
    write_json(folder / "job.json", {**request, "created": now.isoformat(timespec="seconds")})
    return folder


@contextmanager
def supervisor_lock(job: Path, wait: float = 0):
    """Held by the supervisor for its whole life; filelock.Timeout when another one has it."""
    with filelock.FileLock(job / "supervisor.lock", timeout=wait):
        yield


def is_supervised(job: Path) -> bool:
    try:
        with supervisor_lock(job):
            return False
    except filelock.Timeout:
        return True


def run_id(job: Path, run: int) -> str:
    return f"{job.name}-r{run:02d}"


def spent() -> dict:
    """The gateway's own count, read only: {"runs": {id: {calls, usd}}, "months": {...}}."""
    return read_json(root() / "model-gateway" / "budget.json", {"runs": {}, "months": {}})


def tail(path: Path, size: int = 4000) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - size))
            return stream.read().decode(errors="replace")
    except FileNotFoundError:
        return ""
