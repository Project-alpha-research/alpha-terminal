"""Does a script of the Machine Learning tab let test data leak into its training?

Each script was read once, and `ml_leaks.toml` holds the answer beside the SHA-256 of the file that
was read. The hash is compared on every call, because an upstream release can change a script
without telling us, and an answer about an older file says nothing about the new one. Every script
takes its data from `utils.py`, so a change there makes all the answers old.
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

from lse_terminal.ml.catalog import MODELS
from lse_terminal.ml.runner import SCRIPTS_DIR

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


def leak_label(name: str, scripts: Path = SCRIPTS_DIR) -> str:
    """The label of one script, by its catalogue key, its shown name or its file name."""
    record = tomllib.loads(_RECORD.read_text(encoding="utf-8"))
    for model in MODELS:
        file = Path(model["script"])
        if name in (model["key"], model["name"], file.name, file.stem):
            break
    else:
        return _NOT_CHECKED
    entry = record["scripts"].get(model["key"])
    if (
        entry is None
        or not _same(scripts / model["script"], entry["sha256"])
        or not _same(scripts / "utils.py", record["utils_sha256"])
    ):
        return _NOT_CHECKED
    return _ANSWERS[entry["result"]] + entry["reason"]


def leak_table() -> None:
    """Print the label of every script in the catalogue, one line each."""
    for model in MODELS:
        print(f"{model['key']} ({model['name']}): {leak_label(model['key'])}")
