"""Our package installs beside theirs, and its names cannot clash with their folders."""

from __future__ import annotations

import tomllib
from pathlib import Path

ALPHA = Path(__file__).resolve().parents[1]


def test_both_packages_import_from_one_environment() -> None:
    import alpha_terminal
    import lse_terminal

    assert alpha_terminal.__version__
    assert Path(lse_terminal.__file__).resolve().is_relative_to(ALPHA.parent)


def test_our_import_packages_are_named_alpha_underscore() -> None:
    """Their editable install puts the repository root on sys.path (measured 2026-12-07), so a
    package named like a root folder (`alpha`, `tests`, `tools`) would clash with that folder."""
    project = tomllib.loads((ALPHA / "pyproject.toml").read_text())
    packages = project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    names = [Path(p).name for p in packages]
    assert names and all(name.startswith("alpha_") for name in names)
    taken = {p.name for p in ALPHA.parent.iterdir() if p.is_dir()}
    assert not taken & set(names)
