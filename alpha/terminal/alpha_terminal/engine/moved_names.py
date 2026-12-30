"""Runs scripts and idea code that were stored before a module of ours moved.

The ledger, the saved ideas, the follows, the hunt and the owner's shelf hold code word for word,
and most of it is known by its text or the hash of it. That holds for the records of our library
too: the hunt and the ledger know them by their code. So a stored text is never rewritten and no
file stays at an old place: the old names are read as the new ones only while the code runs. A
script runs through `ScriptRunner`; the hunt (`hunt/published.py`) and the ideas with code
(`ideas/run.py`) call `with_new_names` themselves. Whoever moves a module that stored code may
import adds one line to `MOVED`.

The names are changed in the parsed script and not in its text, because a text in quotes must stay
as it is and an error must name the line of the stored script.
"""

from __future__ import annotations

import ast

import pandas as pd
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT, PythonRunner

# Old name to new name. A module keeps its own last name; only its folder changes.
MOVED = {
    "alpha_terminal.home.bars": "alpha_terminal.markets.bars",
    "alpha_terminal.home.tables": "alpha_terminal.markets.tables",
    "alpha_terminal.home.universe": "alpha_terminal.markets.universe",
    "alpha_terminal.research.us_calendar": "alpha_terminal.markets.us_calendar",
    "alpha_terminal.sizing.fees": "alpha_terminal.engine.fees",
}


class _NewNames(ast.NodeTransformer):
    def visit_Import(self, node: ast.Import) -> ast.Import:
        for alias in node.names:
            alias.name = MOVED.get(alias.name, alias.name)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom | list[ast.ImportFrom]:
        if node.module in MOVED:
            node.module = MOVED[node.module]
            return node
        if not any(f"{node.module}.{alias.name}" in MOVED for alias in node.names):
            return node
        # One line may name a module that moved beside one that stayed.
        lines = []
        for alias in node.names:
            name = f"{node.module}.{alias.name}"
            folder = MOVED.get(name, name).rpartition(".")[0]
            lines.append(ast.copy_location(ast.ImportFrom(folder, [alias], node.level), node))
        return lines

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        # After `import alpha_terminal.home.bars` a script writes the whole name at each use.
        new = MOVED.get(ast.unparse(node))
        if new and isinstance(node.value, ast.Attribute):
            node.value.attr = new.split(".")[1]
            return node
        self.generic_visit(node)
        return node


def with_new_names(script: str) -> str | ast.Module:
    """The script, parsed and with the new names when it may hold an old one."""
    if "alpha_terminal" not in script:
        return script
    try:
        return _NewNames().visit(ast.parse(script))
    except SyntaxError:
        return script  # their runner says what is wrong with it


class ScriptRunner(PythonRunner):
    """Runs a script as their runner does, and also one that holds the old name of a module."""

    def _execute(
        self,
        script: str,
        df: pd.DataFrame,
        params: dict,
        datasets: dict,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> tuple[list, dict]:
        # Their `_execute` hands the script to `compile` alone, which takes a parsed one as well.
        return super()._execute(with_new_names(script), df, params, datasets, timeout)
