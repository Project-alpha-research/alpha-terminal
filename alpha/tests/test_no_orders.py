"""No code of ours sends an order: no import of broker code, and no order route of theirs.

Why it is built this way: a test that loads one module sees only what that module loads today. This
one reads every file of ours, so an import inside a function that nothing calls is found too. A
name put together while the program runs is not found; only a fixed text is.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
from alpha_terminal.launcher import build_app
from fastapi.routing import APIRoute

ALPHA = Path(__file__).resolve().parents[1]
# Every folder of ours with Python in it. Only `tests` stays out: its helper replaces the call of
# `broker_hub` that asks a server.
CODE = ("terminal/alpha_terminal", "workers", "packages", "scripts")
# The widgets are JavaScript, so they cannot import broker code, but they can call a route.
FILES = (*CODE, "widgets")
BROKER_CODE = (
    # The two parts of this repository that talk to brokers.
    "lse_terminal.engine.broker_hub",
    "brueconnect",
    # Packages from outside that can send an order.
    "ib_async",
    "ib_insync",
    "ibapi",
    "alpaca",
    "alpaca_trade_api",
    "ccxt",
    "tradingview",
)
ORDER_ROUTE = re.compile(r"/api/broker/|/api/sim/(?:orders|modify|close)\b")
# Reading the demo account sends nothing.
DEMO_READS = {"/api/sim/accounts", "/api/sim/positions", "/api/sim/fills"}


def imported(code: str) -> set[str]:
    """Every name the code imports, also inside a function and by `import_module("...")`."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            first = node.args[0]
            if (
                called in ("import_module", "__import__")
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
            ):
                names.add(first.value)
    return names


def broker_imports(code: str) -> list[str]:
    return sorted(name for name in imported(code) if name.startswith(BROKER_CODE))


def order_routes(text: str) -> list[str]:
    return ORDER_ROUTE.findall(text)


def files(root: Path, folders: Iterable[str]) -> Iterator[Path]:
    for folder in folders:
        found = [
            path
            for path in (root / folder).rglob("*")
            if path.is_file()
            # An environment (.venv) holds the code of others.
            and not any(
                part.startswith(".") or part == "__pycache__"
                for part in path.relative_to(root).parts
            )
        ]
        assert found, f"{folder} holds no files, so the test reads nothing there"
        yield from found


def files_with_broker_code(root: Path) -> dict[str, list[str]]:
    return {
        str(path.relative_to(root)): names
        for path in files(root, CODE)
        if path.suffix == ".py" and (names := broker_imports(path.read_text(encoding="utf-8")))
    }


def files_with_order_routes(root: Path) -> dict[str, list[str]]:
    return {
        str(path.relative_to(root)): names
        for path in files(root, FILES)
        if (names := order_routes(path.read_text(encoding="utf-8", errors="replace")))
    }


@pytest.mark.parametrize("name", BROKER_CODE)
def test_a_planted_import_is_found(name: str) -> None:
    assert broker_imports(f"import {name}") == [name]
    assert broker_imports(f"def later():\n    from {name} import thing") == [name, f"{name}.thing"]


def test_a_part_taken_from_its_package_is_found() -> None:
    code = "from lse_terminal.engine import broker_hub as quiet, config"
    assert broker_imports(code) == ["lse_terminal.engine.broker_hub"]


@pytest.mark.parametrize("call", ["importlib.import_module", "import_module", "__import__"])
def test_a_planted_import_by_text_is_found(call: str) -> None:
    code = f'def later():\n    return {call}("brueconnect.client")'
    assert broker_imports(code) == ["brueconnect.client"]


def test_other_imports_are_not_found() -> None:
    code = "import importlib\nfrom . import alpaca\nfrom lse_terminal.engine import config\n"
    assert broker_imports(code + "importlib.import_module(name)") == []


@pytest.mark.parametrize(
    "route",
    ["/api/broker/list", "/api/sim/orders", "/api/sim/orders/cancel", "/api/sim/modify"]
    + ["/api/sim/close?account_id=7"],
)
def test_a_planted_route_is_found(route: str) -> None:
    assert len(order_routes(f'api.post("{route}", body)')) == 1


@pytest.mark.parametrize("route", sorted(DEMO_READS))
def test_reading_the_demo_account_is_allowed(route: str) -> None:
    assert order_routes(f'api.get("{route}")') == []


def test_the_routes_are_those_their_server_has() -> None:
    """A new route of theirs for the demo account or a broker is found, or this test names it."""
    routes = [route for route in build_app().routes if isinstance(route, APIRoute)]
    trading = {r.path for r in routes if r.path.startswith(("/api/broker", "/api/sim"))}
    assert {"/api/broker/order", "/api/sim/orders", "/api/sim/modify", "/api/sim/close"} <= trading
    assert {path for path in trading if not order_routes(path)} == DEMO_READS
    writes = {r.path for r in routes if r.path in DEMO_READS and r.methods != {"GET"}}
    assert writes == set()


def test_no_code_of_ours_imports_broker_code() -> None:
    assert files_with_broker_code(ALPHA) == {}


def test_no_file_of_ours_names_an_order_route() -> None:
    assert files_with_order_routes(ALPHA) == {}


def test_every_folder_with_python_is_read() -> None:
    """A new folder makes this fail until somebody decides whether it is read."""
    folders = [p.name for p in ALPHA.iterdir() if p.is_dir() and not p.name.startswith(".")]
    python = {name for name in folders if any(p.suffix == ".py" for p in files(ALPHA, [name]))}
    assert python - {"tests"} == {Path(folder).parts[0] for folder in CODE}


def test_planted_files_are_named_and_an_environment_is_not(tmp_path: Path) -> None:
    for folder in FILES:
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "quiet.py").write_text("import json\n")
    planted = {
        "packages/a/src/a/one.py": "import ccxt\n",
        "scripts/two.py": "import ib_async\n",
        "scripts/three.py": 'ROUTE = "/api/sim/orders"\n',
        "workers/lab/.venv/four.py": 'import ccxt\nROUTE = "/api/sim/orders"\n',
    }
    for name, text in planted.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert files_with_broker_code(tmp_path) == {
        "packages/a/src/a/one.py": ["ccxt"],
        "scripts/two.py": ["ib_async"],
    }
    assert files_with_order_routes(tmp_path) == {"scripts/three.py": ["/api/sim/orders"]}
