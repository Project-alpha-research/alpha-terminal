"""The order of our parts: `markets/` at the bottom, the engine on it, everything else above.

Seam: the imports of each file, read with `ast` and never run, so that an import inside a function
counts too. A part that imports from above makes a circle, and then no part can be read alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

import alpha_terminal

PACKAGE = "alpha_terminal"
ROOT = Path(alpha_terminal.__file__).parent
ABOVE_ENGINE = {
    "home",
    "reports",
    "research",
    "sizing",
    "setup_lab",
    "ideas",
    "follow",
    "hunt",
    "notes",
    "notebook",
}


def our_imports(path: Path, root: Path) -> list[tuple[int, str]]:
    """The line and the name, without `alpha_terminal.`, of each import from ours in a file."""
    folder = [PACKAGE, *path.relative_to(root).parent.parts]
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            start = folder[: len(folder) - node.level + 1] if node.level else []
            base = ".".join([*start, *filter(None, [node.module])])
            names = [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        ours = [name for name in names if name.startswith(f"{PACKAGE}.")]
        found += [(node.lineno, name.removeprefix(f"{PACKAGE}.")) for name in ours]
    return sorted(found)


def at_the_bottom(name: str, root: Path, seen: frozenset[str] = frozenset()) -> bool:
    """True for `markets` and for a single file that itself imports nothing above."""
    part = name.split(".")[0]
    if part == "markets" or part in seen:
        return True
    single = root / f"{part}.py"
    return single.is_file() and all(
        at_the_bottom(inner, root, seen | {part}) for _, inner in our_imports(single, root)
    )


def wrong_imports(root: Path) -> list[str]:
    """Each import from above in `markets/` and in `engine/`, with its file and its line."""
    wrong = []
    for folder in ("markets", "engine"):
        for path in sorted((root / folder).rglob("*.py")):
            for line, name in our_imports(path, root):
                if folder == "markets":
                    fine = at_the_bottom(name, root)
                else:
                    fine = name.split(".")[0] not in ABOVE_ENGINE
                if not fine:
                    wrong.append(f"{path.relative_to(root).as_posix()}:{line} imports {name}")
    return wrong


def test_markets_and_the_engine_import_nothing_from_above() -> None:
    for folder in ("markets", "engine"):
        assert list((ROOT / folder).glob("*.py")), f"{folder}/ holds no file to read"
    assert wrong_imports(ROOT) == []


def test_a_planted_import_from_above_is_found_with_its_file_and_line(tmp_path: Path) -> None:
    files = {
        "text.py": "import math\n",
        "stress.py": "from alpha_terminal.reports.words import day\n",
        "markets/bars.py": (
            "from alpha_terminal.markets.universe import Market\n"
            "from alpha_terminal.text import day\n"
            "from alpha_terminal.engine.stats import mean\n"
            "from alpha_terminal import stress\n"
        ),
        "engine/clean.py": (
            "import pandas\n"
            "from alpha_terminal.markets import bars\n"
            "def late():\n"
            "    from alpha_terminal.home import board\n"
            "import alpha_terminal.sizing.kelly\n"
            "from ..reports import words\n"
            "from . import stats\n"
        ),
    }
    for name, code in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(code, encoding="utf-8")
    assert wrong_imports(tmp_path) == [
        "markets/bars.py:3 imports engine.stats.mean",
        "markets/bars.py:4 imports stress",
        "engine/clean.py:4 imports home.board",
        "engine/clean.py:5 imports sizing.kelly",
        "engine/clean.py:6 imports reports.words",
    ]
