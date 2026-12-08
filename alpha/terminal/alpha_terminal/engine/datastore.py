"""Content-addressed copies of the data frames the engine fed to a script.

The old pipeline froze and hashed its data. Here the engine keeps one gzip copy of each frame under
the hash of its CSV bytes, so a changed history shows as a changed hash in the run's ledger row and
the same history is stored once. The CSV has a fixed form (no index, `\\n`, 17 significant digits)
and the gzip header has no time, so the same frame gives the same bytes on every machine.
"""

from __future__ import annotations

import gzip
import os
import tempfile
from collections.abc import Iterator, Mapping
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from lse_terminal.backtest.runner import PythonRunner

from alpha_terminal.engine.state import current
from alpha_terminal.paths import state_dir


def frame_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()


def store_frame(name: str, df: pd.DataFrame) -> dict:
    data = frame_bytes(df)
    digest = sha256(data).hexdigest()
    folder = state_dir() / "data"
    target = folder / f"{digest}.csv.gz"
    if not target.exists():
        _write_atomically(folder, target, gzip.compress(data, mtime=0))
    has_ts = len(df) > 0 and "ts" in df.columns
    return {
        "name": name,
        "sha256": digest,
        "rows": len(df),
        "first_ts": _whole_number(df["ts"].iloc[0]) if has_ts else None,
        "last_ts": _whole_number(df["ts"].iloc[-1]) if has_ts else None,
    }


def _whole_number(value: object) -> int | None:
    # A side file's `ts` is whatever its author wrote (dates as text, a gap); the row says `None`
    # for that rather than lose the run.
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    return int(value) if float(value).is_integer() else None


def _write_atomically(folder: Path, target: Path, payload: bytes) -> None:
    # A temporary file in the same folder, then a rename: a reader never sees half a copy.
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".copy-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class RecordedDatasets(Mapping):
    """Their side-dataset map, which also notes each frame the script reads.

    Their map loads a file on first access, so only the frames a script really read are recorded.
    """

    def __init__(self, inner: Mapping):
        self._inner = inner
        # Taken now, not at each read: a script may read from a thread of its own, and a new
        # thread does not inherit the call's context variable.
        self._state = current()

    def __getitem__(self, name: str) -> pd.DataFrame:
        frame = self._inner[name]
        # A copy of the first read: the script gets the frame itself and may change it, and the
        # row must hash what it was given.
        # Only the first read copies: a script that reads in a loop must not pay a copy per bar.
        if name not in self._state.fed_datasets:
            self._state.fed_datasets[name] = frame.copy()
        return frame

    def __iter__(self) -> Iterator[str]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def fresh(self) -> Mapping:
        """A map for one rerun: the files read again, so an edit in place stays in that rerun.

        Their map caches each frame and hands out that same object, so a script that edits one in
        place would hand its edit to every later run. Reading the files again gives the frames as
        the first run first read them, and, being their plain map, records nothing in the call: the
        ledger row describes what the script was given, not what a check made.
        """
        return PythonRunner._load_datasets(getattr(self._inner, "_files", {}))
