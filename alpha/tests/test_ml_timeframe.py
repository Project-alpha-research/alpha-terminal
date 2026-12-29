"""The script of a machine-learning model names the timeframe of its dataset, over HTTP."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient
from lse_terminal.engine import server
from lse_terminal.ml import blueprint
from lse_terminal.providers import userdata

PATH = "/api/ml/blueprint"


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture()
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


def csv(freq: str) -> str:
    times = pd.date_range("2020-01-01", periods=250, freq=freq)
    lines = [f"{t:%Y-%m-%d %H:%M:%S},100,102,98,{100 + i % 2},1000" for i, t in enumerate(times)]
    return "\n".join(["time,open,high,low,close,volume", *lines])


def script(client: TestClient, **query: str) -> str:
    answer = client.get(PATH, params={"model": "kalman", **query})
    assert answer.status_code == 200, answer.text
    return answer.json()["code"]


def test_the_script_takes_the_timeframe_of_the_file(client: TestClient) -> None:
    userdata.import_csv("RIVER & CO", csv("D"))
    userdata.import_csv("HOURS", csv("h"))
    daily = script(client, dataset="RIVER & CO")
    assert "dataset='RIVER & CO'" in daily
    assert "timeframe='1d'" in daily
    assert "timeframe='1h'" in script(client, dataset="HOURS")
    blueprint.build_dataset("built", "RIVER & CO", timeframe="1d")
    assert "timeframe='1d'" in script(client, dataset="built")


def test_a_request_that_names_a_timeframe_keeps_it(client: TestClient) -> None:
    userdata.import_csv("RIVER", csv("D"))
    assert "timeframe='4h'" in script(client, dataset="RIVER", timeframe="4h")
    assert "bars=300," in script(client, dataset="RIVER", bars="300")


def test_every_other_request_gets_their_own_answer(client: TestClient) -> None:
    userdata.import_csv("NUMBERS", "time,rate\n2020-01-01,1\n2020-01-02,2\n2020-01-03,3\n")
    theirs = TestClient(server.create_app(), base_url="http://127.0.0.1")
    for query in (
        {"model": "no_such_model", "dataset": "RIVER"},
        {"model": "kalman", "dataset": "UNKNOWN"},
        {"model": "kalman", "dataset": "NUMBERS"},  # a table, so it has no timeframe
        {"model": "kalman"},
        {},
    ):
        ours, own = (c.get(PATH, params=query) for c in (client, theirs))
        assert (ours.status_code, ours.json()) == (own.status_code, own.json())
    assert client.get(PATH, params={"model": "no_such_model"}).status_code == 404


def test_the_start_fails_in_plain_words_when_their_route_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create = server.create_app

    def without():
        app = create()
        app.router.routes[:] = [r for r in app.routes if getattr(r, "path", "") != PATH]
        return app

    monkeypatch.setattr(server, "create_app", without)
    with pytest.raises(RuntimeError, match=f"did not start: their app has no GET route {PATH}"):
        build_app()
