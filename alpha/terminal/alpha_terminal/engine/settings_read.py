"""Which settings a script reads: its own `params`, wrapped so that each numeric read is noted.

Why it is built this way: a script takes a setting it does not know without a word, and its text
cannot say what it reads, because a name can be built while it runs. So one line put into the script
wraps `params`, and the run itself tells. The harder look, the grid of versions and the walk-forward
all ask this, so the recorder lives here once.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real

from alpha_terminal.text import cut

_RECORDER_LINE = (
    "from alpha_terminal.engine.settings_read import _Recorder; params = _Recorder(params)"
)
_SEEN: ContextVar[dict] = ContextVar("alpha_settings_read")


class _Recorder(dict):
    """The script's `params`, noting each numeric setting it reads and the value it got."""

    def __init__(self, params: Mapping) -> None:
        super().__init__(params)
        # Taken now: a thread the script starts does not inherit the context variable.
        self._seen = _SEEN.get()

    def _note(self, name: object, value: object) -> object:
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            self._seen.setdefault(name, value)
        return value

    def get(self, name: object, default: object = None) -> object:
        return self._note(name, super().get(name, default))

    def __getitem__(self, name: object) -> object:
        return self._note(name, super().__getitem__(name))


def recording(script: str) -> str:
    """The script with its `params` wrapped, after a `from __future__` import when it has one."""
    lines = script.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    imports = [node for node in ast.parse(script).body if isinstance(node, ast.ImportFrom)]
    at = max((node.end_lineno for node in imports if node.module == "__future__"), default=0)
    return "\n".join([*lines[:at], _RECORDER_LINE, *lines[at:]])


@contextmanager
def settings_seen() -> Iterator[dict]:
    """The settings that a `recording` script reads inside the block, each with the value it got."""
    seen: dict = {}
    token = _SEEN.set(seen)
    try:
        yield seen
    finally:
        _SEEN.reset(token)


def name_list(names: Iterable[object]) -> str:
    return ", ".join(cut(name, 24) for name in names)


def reads_line(names: Iterable[object]) -> str:
    shown = name_list(names)
    return f"It reads: {shown}." if shown else "It reads no settings."
