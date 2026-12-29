"""The Machine Learning tab uses the libraries of the lab, and a run with an empty figure ends.

Why it is built this way: their INSTALL calls pip, which our environment does not have, and an
update would take away what it installs. The lab holds every library the models need. So a few names
of theirs are replaced: the ones that start a script (see `ml_start.py`) and the ones that say what
is installed. The lab's folder is only looked at here and never put on the terminal's own path. The
folder is looked up at each call, so a lab installed while the terminal runs is found at once, and
without a lab each answer is theirs.

Their results may hold NaN, which no browser reads as JSON: the page then waited for ever. Each
number that is not finite leaves as `None`, "no number".
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from lse_terminal.ml import blueprint, env, runner
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

from alpha_terminal import ml_start
from alpha_terminal.lab import lab_python, plain_env

INSTALL_PATH = "/api/ml/install"
NO_LAB = (
    "ALPHA takes these libraries from its lab, which is not installed on this computer. "
    'Ask the assistant: "Install ALPHA\'s lab." It is a download of several GB.'
)
_REPLACED = ("python_argv", "dep_installed", "dep_status", "gpu_info", "packages_dir_str")
# Kept at the import, so a second `build_app` in one process does not wrap our own functions.
_THEIRS = {name: getattr(env, name, None) for name in _REPLACED}
_GPU: dict[str, dict[str, Any]] = {}

log = logging.getLogger(__name__)


def _site() -> str | None:
    """The lab's libraries. A lab of another Python version counts as none: they would not load."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    folder = lab_python().parents[1] / "lib" / version / "site-packages"
    return str(folder) if folder.is_dir() else None


def _python_argv(script: str | Path, *args: str) -> list[str]:
    site = _site()
    if site is None:
        return _THEIRS["python_argv"](script, *args)
    return ml_start.argv(site, script, *args)


def _dep_installed(import_name: str) -> bool:
    if _THEIRS["dep_installed"](import_name):
        return True
    site = _site()
    return site is not None and PathFinder.find_spec(import_name, [site]) is not None


def _dep_status(models: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    status = _THEIRS["dep_status"](models)
    site = _site()
    for name, entry in status.items():
        # Theirs says "unknown" for a library that is there but has no record in our environment.
        if site and entry["installed"] and entry["version"] == "unknown":
            for record in metadata.distributions(name=name, path=[site]):
                entry["version"] = record.version
    return status


def _gpu_info(refresh: bool = False) -> dict[str, Any]:
    if _THEIRS["dep_installed"]("torch") or not _dep_installed("torch"):
        return _THEIRS["gpu_info"](refresh=refresh)
    python = str(lab_python())
    if refresh or python not in _GPU:
        _GPU[python] = _ask_lab(python)
    return _GPU[python]


def _packages_dir_str() -> str:
    theirs, site = _THEIRS["packages_dir_str"](), _site()
    return theirs if site is None else f"{theirs} and ALPHA's lab ({site})"


def _ask_lab(python: str) -> dict[str, Any]:
    try:
        done = subprocess.run(
            [python, "-c", env._TORCH_PROBE],
            capture_output=True,
            text=True,
            timeout=60,
            env=plain_env(),
        )
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as error:
        return {"torch": "unknown", "cuda": False, "error": str(error)[:200]}


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _clean_results(jobs: runner.MLJobManager) -> None:
    wait_lines, saved_results = jobs.wait_lines, jobs.saved_results

    def wait_then_clean(
        job: runner.MLJob, *args: Any, **kwargs: Any
    ) -> tuple[list[str], int, bool]:
        lines, cursor, finished = wait_lines(job, *args, **kwargs)
        if finished:
            job.results = _finite(job.results)
        return lines, cursor, finished

    jobs.wait_lines = wait_then_clean
    jobs.saved_results = lambda job_id: _finite(saved_results(job_id))


async def _install(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_json({"type": "error", "message": NO_LAB})
    await websocket.close()


def front_routes(app: FastAPI) -> list[WebSocketRoute]:
    """Put our functions in the place of theirs; the route of INSTALL goes in front of the router.

    It is all or nothing: with half of the names, the page could offer a model that cannot run.
    """
    jobs = getattr(app.state, "ml_jobs", None)
    needed = [
        *((env, f"lse_terminal.ml.env.{name}") for name in (*_REPLACED, "_TORCH_PROBE")),
        (runner, "lse_terminal.ml.runner.python_argv"),
        (blueprint, "lse_terminal.ml.blueprint.python_argv"),
        (jobs, "app.state.ml_jobs.wait_lines"),
        (jobs, "app.state.ml_jobs.saved_results"),
    ]
    gone = [name for owner, name in needed if not hasattr(owner, name.rpartition(".")[2])]
    if gone:
        log.warning(
            "The Machine Learning tab works as LSE wrote it, without the libraries of ALPHA's lab: "
            "their code no longer has %s.",
            ", ".join(gone),
        )
        return []
    env.python_argv = runner.python_argv = blueprint.python_argv = _python_argv
    env.dep_installed, env.dep_status, env.gpu_info = _dep_installed, _dep_status, _gpu_info
    env.packages_dir_str = _packages_dir_str
    _clean_results(jobs)
    return [WebSocketRoute(INSTALL_PATH, _install)]
