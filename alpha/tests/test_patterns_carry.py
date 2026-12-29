"""ALPHA's chart-pattern package arrives unchanged; the base install has no matrix profile.

`alpha_patterns` (swings, trend lines, the neurotrader888 ports) is carried byte for byte from
Project-ALPHA, with 35 of its test files under `tests/patterns`. These cases prove the carry is
installed, imports, and keeps its heavy parts out of the default install.

The extra `lookalike` (stumpy, numba, llvmlite) is not installed: only `lookalike.py` needs it, and
only inside two functions, so every other module runs without it. The lock holds the extra; a plain
sync leaves it off. The 35 test files are the ones that need only numpy, scipy, alpha_core,
alpha_validation and alpha_patterns. The two that need stumpy are not carried: `test_unusual.py`
tests the score through the lab program.
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import pkgutil
import tomllib
from pathlib import Path

import numpy as np

import alpha_patterns

ALPHA = Path(__file__).resolve().parents[1]
SOURCE = Path(alpha_patterns.__file__).resolve().parent
HEAVY = {"stumpy", "numba", "llvmlite", "polars"}
MODULES = sorted(info.name for info in pkgutil.iter_modules(alpha_patterns.__path__))


def _bars() -> alpha_patterns.OHLCV:
    high = np.array([10, 11, 15, 12, 11, 12, 13, 18, 14, 13, 12, 13, 14], dtype=float)
    ts = 1577836800.0 + 86400.0 * np.arange(len(high))
    return alpha_patterns.OHLCV(
        ts=ts, open=high - 1, high=high, low=high - 2, close=high - 1, volume=np.full(13, 1000.0)
    )


def _imports(tree: ast.AST, *, top_level_only: bool) -> set[str]:
    nodes = tree.body if top_level_only else ast.walk(tree)  # type: ignore[attr-defined]
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def _trees() -> dict[str, ast.AST]:
    return {p.name: ast.parse(p.read_text(encoding="utf-8")) for p in SOURCE.glob("*.py")}


def _swings(bars: alpha_patterns.OHLCV, kind: str) -> list[tuple[int, int, float]]:
    found = alpha_patterns.find_swings(bars, lookback=2, kind=kind)
    return [(s.index, s.confirmed_index, s.price) for s in found]


def test_thirty_submodules_and_each_imports() -> None:
    assert len(MODULES) == 30
    assert {"_kde", "lookalike"} <= set(MODULES)
    for name in MODULES:
        importlib.import_module(f"alpha_patterns.{name}")


def test_no_module_imports_a_heavy_package_at_module_level() -> None:
    for name, tree in _trees().items():
        assert not _imports(tree, top_level_only=True) & HEAVY, name


def test_only_lookalike_imports_stumpy() -> None:
    users = {
        name for name, tree in _trees().items() if "stumpy" in _imports(tree, top_level_only=False)
    }
    assert users == {"lookalike.py"}


def test_installed_as_a_workspace_member() -> None:
    assert importlib.metadata.version("alpha-patterns") == "1.0.0"
    assert alpha_patterns.__version__ == "1.0.0"


def test_package_pyproject_keeps_the_matrix_profile_packages_in_an_extra() -> None:
    project = tomllib.loads((ALPHA / "packages/alpha-patterns/pyproject.toml").read_text())[
        "project"
    ]
    assert project["dependencies"] == ["alpha-core", "numpy>=2.4.6", "scipy>=1.17.1"]
    assert project["optional-dependencies"] == {
        "lookalike": ["stumpy==1.14.1", "numba==0.68.1", "llvmlite==0.50.0"]
    }


def test_terminal_pyproject_lists_the_member_and_its_ruff_settings() -> None:
    config = tomllib.loads((ALPHA / "pyproject.toml").read_text())
    assert "packages/alpha-patterns" in config["tool"]["uv"]["workspace"]["members"]
    assert "alpha-patterns" in config["project"]["dependencies"]
    assert "tests/patterns" in config["tool"]["ruff"]["extend-exclude"]
    assert "alpha_patterns" in config["tool"]["ruff"]["lint"]["isort"]["known-first-party"]


def test_the_carried_tests_and_fixtures_are_all_there() -> None:
    folder = ALPHA / "tests/patterns"
    assert len(list((folder / "unit").glob("test_*.py"))) == 31
    assert len(list((folder / "bias_guards").glob("test_*.py"))) == 4
    assert len(list((folder / "fixtures/neurotrader").glob("*.json"))) == 14


def test_find_swings_on_the_thirteen_bar_series() -> None:
    bars = _bars()
    assert _swings(bars, "high") == [(2, 4, 15.0), (7, 9, 18.0)]
    assert _swings(bars, "low") == [(4, 6, 9.0), (10, 12, 10.0)]


def test_a_swing_needs_its_later_bars_and_no_earlier_swing_moves() -> None:
    past = _bars().slice(0, 11)
    assert _swings(past, "high") == [(2, 4, 15.0), (7, 9, 18.0)]
    assert _swings(past, "low") == [(4, 6, 9.0)]
