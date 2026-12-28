"""Market data files that are on this computer: where they are, and one checked way to read one.

Why it is built this way: the owner's older files (long price history, macro series, crypto) are
beside the terminal's own folder and never in this repository. They are read only: nothing here
writes or downloads. A file that is missing or changed gives one sentence and never a trace.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd
from lse_terminal.engine import config


class LocalDataError(RuntimeError):
    """A data file cannot be used; the message is a plain sentence."""


class MissingFileError(LocalDataError):
    """The file is not there. A caller that knows what the file holds can say that instead."""


def data_dir() -> Path:
    """`ALPHA_DATA_DIR` when it is set, else the folder `data` beside the terminal's folder."""
    override = os.environ.get("ALPHA_DATA_DIR")
    return Path(override).expanduser() if override else config.config_dir().parent / "data"


def read_table(relative: str, *, checked: bool = False) -> pd.DataFrame:
    """One parquet file under `data_dir()`.

    With `checked`, the file's own `.json` neighbour must hold its SHA-256 under `sha256`.
    A name can hold a symbol that somebody typed, so a path that leaves the folder is not opened.
    """
    folder = data_dir()
    path = folder / relative
    try:
        # Both are resolved, so a data folder that is itself a link still works.
        if not Path(os.path.realpath(path)).is_relative_to(os.path.realpath(folder)):
            raise LocalDataError(
                f"The data file {relative} is outside the data folder {folder}, "
                "so it is not opened."
            )
        raw = path.read_bytes()
        told = json.loads(path.with_suffix(".json").read_bytes())["sha256"] if checked else None
    except FileNotFoundError as error:
        raise MissingFileError(f"This computer has no file {error.filename}.") from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LocalDataError(f"The data file {path} cannot be read: {error}.") from None
    if told is not None and hashlib.sha256(raw).hexdigest() != told:
        raise LocalDataError(
            f"The data file {path} changed since it was stored, so it is not used."
        )
    try:
        return pd.read_parquet(io.BytesIO(raw))
    except (OSError, ValueError) as error:  # pyarrow's own errors are kinds of these two
        raise LocalDataError(f"The data file {path} cannot be read: {error}.") from None
