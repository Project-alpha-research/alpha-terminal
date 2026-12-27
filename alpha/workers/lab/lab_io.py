"""The lab's side of the door: read the question, run the program, send the answer back.

Why it is built this way: every lab program is one function from a dictionary to a dictionary, and
`serve` does the rest, so a program holds only its engine. Engines print to the screen as they like;
that text goes to the log and never into the answer. When the terminal's process is gone (the
assistant's own time limit ends it without a word to us), the program removes its temporary folder
and ends itself, so no memory is held and no file is left. `alpha_terminal.lab` is the other side
and uses the same two array rules.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_ARRAY = "__array__"
_LOOK_EVERY = 1.0  # seconds


class ProgramError(Exception):
    """The program cannot answer; the message is one plain sentence for the user."""


def serve(main: Callable[[dict], dict]) -> None:
    parent = int(os.environ["ALPHA_LAB_PARENT"])
    folder = Path(os.environ["ALPHA_LAB_FOLDER"])
    threading.Thread(target=_end_with, args=(parent, folder), daemon=True).start()
    with os.fdopen(os.dup(1), "w") as answer_to:
        os.dup2(2, 1)
        payload = _unpack(json.load(sys.stdin), folder)
        try:
            answer = {"answer": _pack(main(payload), folder, "out")}
        except ProgramError as error:
            answer = {"error": str(error)}
        json.dump(answer, answer_to)


def _end_with(parent: int, folder: Path) -> None:
    while os.getppid() == parent:
        time.sleep(_LOOK_EVERY)
    shutil.rmtree(folder, ignore_errors=True)  # its owner, who would have done it, is gone
    os.killpg(os.getpgid(0), signal.SIGKILL)


def _pack(value: Any, folder: Path, name: str) -> Any:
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
