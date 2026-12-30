"""Quant Models lists the owner's data and not the tables that ALPHA writes, over HTTP."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.tables import TABLE_FOLDER
from fastapi.testclient import TestClient
from lse_terminal.engine import server
from lse_terminal.providers import userdata

PATH = "/api/quant/fit-info"


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture
def apps() -> tuple[TestClient, TestClient]:
    """Their app and ours."""
    theirs, ours = (
        TestClient(app, base_url="http://127.0.0.1") for app in (server.create_app(), build_app())
    )
    return theirs, ours


def prices(days: int) -> str:
    times = pd.date_range("2020-01-01", periods=days)
    lines = [f"{t:%Y-%m-%d},100,102,98,{100 + i % 2},1000" for i, t in enumerate(times)]
    return "\n".join(["time,open,high,low,close,volume", *lines])


def table(columns: int) -> str:
    times = pd.date_range("2020-01-01", periods=60)
    head = ",".join(["time", *(f"c{n}" for n in range(columns))])
    rows = [
        ",".join([f"{t:%Y-%m-%d}", *(str((i * (n + 3)) % 17) for n in range(columns))])
        for i, t in enumerate(times)
    ]
    return "\n".join([head, *rows])


def fill() -> None:
    userdata.import_csv("RIVER", prices(300))
    userdata.import_csv("STONE", prices(250))
    userdata.import_csv("ALPHABET", prices(100))
    userdata.import_csv("RATES", table(3))
    userdata.import_csv("alpha_runs", table(47), folder=TABLE_FOLDER)
    userdata.import_csv("alpha_vol_pct", table(5), folder=TABLE_FOLDER)
    userdata.import_csv("MYLIST", table(2), folder=TABLE_FOLDER)


def test_the_list_holds_the_data_of_the_owner_and_the_rest_is_theirs(apps) -> None:
    fill()
    theirs, ours = (client.get(PATH).json() for client in apps)
    names = {entry["symbol"] for entry in ours["datasets"]}
    assert names == {"ALPHABET", "MYLIST", "RATES", "RIVER", "STONE"}
    assert [d for d in theirs["datasets"] if d["symbol"] in names] == ours["datasets"]
    assert {**theirs, "datasets": None} == {**ours, "datasets": None}
    # The rule of their page for the first choice: the widest table that is no price file.
    wide = [d for d in ours["datasets"] if d["kind"] == "series" and len(d["columns"]) >= 3]
    assert max(wide, key=lambda d: len(d["columns"]))["symbol"] == "RATES"


def test_a_fit_that_names_one_of_our_tables_still_gets_it(apps) -> None:
    fill()
    asked = {"model": "pca", "datasets": ["alpha_vol_pct"]}
    theirs, ours = (client.post("/api/quant/fit", json=asked) for client in apps)
    assert ours.status_code == 200
    assert ours.json()["ok"] is True, ours.text
    assert ours.json() == theirs.json()


def test_the_start_fails_plainly_when_their_route_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    app = server.create_app()
    app.router.routes[:] = [r for r in app.routes if getattr(r, "path", None) != PATH]
    monkeypatch.setattr(server, "create_app", lambda: app)
    with pytest.raises(RuntimeError, match="did not start: their app has no GET route /api/quant"):
        build_app()
