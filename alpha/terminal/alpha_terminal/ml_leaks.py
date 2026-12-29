"""Does a script of the Machine Learning tab let test data leak into its training?

Each script was read once, and `ml_leaks.toml` holds the answer beside the SHA-256 of the file that
was read. The hash is compared on every call, because an upstream release can change a script
without telling us, and an answer about an older file says nothing about the new one. Every script
takes its data from `utils.py`, so a change there makes all the answers old.

A script can be free of leaks and still print a wrong number. Its entry then has a `beware`, and the
label ends with it, because the assistant quotes the label beside the number.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Mapping
from pathlib import Path

from lse_terminal.ml.catalog import MODELS
from lse_terminal.ml.runner import SCRIPTS_DIR

from alpha_terminal.text import alike, cut, near_names

_RECORD = Path(__file__).with_suffix(".toml")
_NOT_CHECKED = "not checked for leaks"
_ANSWERS = {
    "leak": "leak found: ",
    "no_leak": "no leak found: ",
    "no_test_score": "no test score: this script has no separate test part, "
    "so its numbers say nothing about new data. ",
}


def _same(path: Path, sha256: str) -> bool:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == sha256
    except FileNotFoundError:
        return False


def _names(model: Mapping) -> tuple[str, ...]:
    file = Path(model["script"])
    return model["key"], model["name"], file.name, file.stem


def _unknown(name: str) -> str:
    near = near_names(name, {known: model["name"] for model in MODELS for known in _names(model)})
    more = f"Near names: {', '.join(near)}." if near else "leak_table() lists them all."
    return f'There is no Machine Learning script named "{cut(name, 80)}". {more}'


def leak_label(name: str, scripts: Path = SCRIPTS_DIR) -> str:
    """The label of one script, by its catalogue key, its shown name or its file name."""
    record = tomllib.loads(_RECORD.read_text(encoding="utf-8"))
    for model in MODELS:
        if alike(name) in map(alike, _names(model)):
            break
    else:
        return _unknown(name)
    entry = record["scripts"].get(model["key"])
    if (
        entry is None
        or not _same(scripts / model["script"], entry["sha256"])
        or not _same(scripts / "utils.py", record["utils_sha256"])
    ):
        return _NOT_CHECKED
    beware = f" Beware: {entry['beware']}" if "beware" in entry else ""
    return _ANSWERS[entry["result"]] + entry["reason"] + beware


def leak_table() -> None:
    """Print the label of every script in the catalogue, one line each."""
    for model in MODELS:
        print(f"{model['key']} ({model['name']}): {leak_label(model['key'])}")
