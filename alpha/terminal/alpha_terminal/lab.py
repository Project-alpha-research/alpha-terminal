"""The door to the lab: the heavy engines, in an environment of their own (`alpha/workers/lab`).

Why it is built this way: STUMPY, Kronos, Qlib and Nautilus need about 2 GB of libraries that the
terminal must never load. So the terminal starts the lab's own Python on one program, sends JSON in
and reads JSON out, and the engine's memory is free again when the program ends. An array inside
the payload or the answer travels as a file in a temporary folder. The program runs in a process
group of its own, so a time limit stops the engine and everything it started. It gets no key: only a
few plain environment names are passed on.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

LAB_FOLDER = Path(__file__).resolve().parents[2] / "workers" / "lab"
# What an engine needs to find its own files; a key in our environment never reaches it.
_PASSED_ON = ("HOME", "PATH", "TMPDIR", "LANG", "USER")
_ARRAY = "__array__"
_SHOWN = 300


class LabError(RuntimeError):
    """The lab gave no answer; the message is one plain sentence that says what to do."""


def lab_python() -> Path:
    return LAB_FOLDER / ".venv" / "bin" / "python"


def lab_installed() -> bool:
    return lab_python().exists()


def install_command() -> str:
    return f"uv sync --frozen --project {LAB_FOLDER}"


def plain_env() -> dict[str, str]:
    """The environment a program of the lab starts with: no key is in it."""
    return {k: os.environ[k] for k in _PASSED_ON if k in os.environ}


def run_lab(program: str, payload: dict, timeout: float) -> dict:
    """Run `alpha/workers/lab/<program>.py` on `payload` for at most `timeout` seconds."""
    script = LAB_FOLDER / f"{program}.py"
    if not script.is_file():
        raise LabError(f"The lab has no program named {program}.")
    if not lab_installed():
        raise LabError(
            f"The lab is not installed on this computer, so {program} cannot run. "
            f"Install it once with: {install_command()}"
        )
    with tempfile.TemporaryDirectory(prefix="alpha-lab-") as name:
        folder = Path(name)
        text = json.dumps(_pack(payload, folder, "in"))
        env = plain_env() | {"ALPHA_LAB_FOLDER": name, "ALPHA_LAB_PARENT": str(os.getpid())}
        out, log, code = _talk([str(lab_python()), str(script)], text, env, folder, timeout)
        try:
            answer = json.loads(out)
        except ValueError:
            raise LabError(_why(program, log, code)) from None
        if "error" in answer:
            raise LabError(answer["error"])
        return _unpack(answer["answer"], folder)


def _talk(
    argv: list[str], text: str, env: dict[str, str], folder: Path, timeout: float
) -> tuple[str, str, int]:
    """Run it to the end or to the limit; nothing it started is left running."""
    log = folder / "log.txt"
    with log.open("wb") as errors:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=env,
            cwd=folder,
            start_new_session=True,
        )
        try:
            out, _ = process.communicate(text, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise LabError(
                f"The lab program {Path(argv[1]).stem} was stopped after {timeout:g} seconds, its "
                "time limit. Ask for less, or allow more time."
            ) from None
        finally:
            _stop_group(process)
    return out, log.read_text(errors="replace"), process.returncode


def _stop_group(process: subprocess.Popen) -> None:
    # The group may be gone already; macOS answers "not permitted" for one that just ended.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _why(program: str, log: str, code: int) -> str:
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    if code < 0:
        why = f"it was stopped by signal {-code}; the computer may be short of memory"
    else:
        why = lines[-1][:_SHOWN] if lines else "it gave no answer"
    return f"The lab program {program} did not finish: {why}."


def _pack(value: Any, folder: Path, name: str) -> Any:
    """The value as plain JSON, each array saved under a name made from where it sits."""
    if isinstance(value, np.ndarray):
        np.save(folder / f"{name}.npy", value, allow_pickle=False)
        return {_ARRAY: f"{name}.npy"}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _pack(v, folder, f"{name}-{i}") for i, (k, v) in enumerate(value.items())}
    if isinstance(value, list | tuple):
        return [_pack(v, folder, f"{name}-{i}") for i, v in enumerate(value)]
    return value


def _unpack(value: Any, folder: Path) -> Any:
    if isinstance(value, dict):
        if set(value) == {_ARRAY}:
            return np.load(folder / value[_ARRAY], allow_pickle=False)
        return {k: _unpack(v, folder) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(v, folder) for v in value]
    return value
