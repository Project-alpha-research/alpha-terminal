"""The lab holds the packages of the model race, the learning agent and the second booking of a
small account; the terminal holds none.

It reads the project files only, so it runs where the lab is not installed. The older versions stand
here as text: a new package must not move an engine whose results are already recorded.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ALPHA = Path(__file__).resolve().parents[1]
LAB = ALPHA / "workers" / "lab"
ADDED = ["xgboost", "catboost", "stable-baselines3", "gymnasium", "vectorbt"]
BEFORE = {
    "torch": "2.16.0",
    "lightgbm": "4.6.0",
    "scikit-learn": "1.10.0",
    "pyqlib": "0.9.7",
    "nautilus-trader": "1.231.0",
    "numpy": "2.5.5",
    "pandas": "3.1.2",
    "scipy": "1.18.1",
}


def locked(folder: Path, name: str) -> list[str]:
    """Every version of one package in the lock of `folder`."""
    lock = tomllib.loads((folder / "uv.lock").read_text(encoding="utf-8"))
    return [one["version"] for one in lock["package"] if one["name"] == name]


@pytest.mark.parametrize("name", ADDED)
def test_the_lab_names_the_package_and_locks_one_version(name: str) -> None:
    project = tomllib.loads((LAB / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert name in [re.split(r"[^\w.-]", line)[0] for line in project["dependencies"]]
    assert len(locked(LAB, name)) == 1


@pytest.mark.parametrize(("name", "version"), BEFORE.items())
def test_a_package_that_was_in_the_lab_before_keeps_its_version(name: str, version: str) -> None:
    assert locked(LAB, name) == [version]


@pytest.mark.parametrize("name", ADDED)
def test_the_terminal_does_not_hold_the_package(name: str) -> None:
    assert locked(ALPHA, name) == []
