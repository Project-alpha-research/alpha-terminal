"""The chart template ALPHA Classic, put through the real app in process."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.home.board import board_hash
from alpha_terminal.home.template import (
    LAYOUT_DATA,
    RECORD_FILE,
    TEMPLATE_ID,
    TEMPLATE_NAME,
    seed_layout,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

PATH = "/api/workspace/layouts"
MINE = [
    {"id": "1", "name": "Mine é", "layout_data": {"symbol": "SPY", "shell": {"indicators": []}}},
    {"id": "2", "name": "Other", "extra": [1, 2.5, None]},
]


@pytest.fixture()
def http() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


class Counting(TerminalApi):
    """The real app; `puts` holds every body that is written, `during` runs before a write."""

    def __init__(self, http: TestClient) -> None:
        super().__init__(client=http)
        self.puts: list[object] = []
        self.during = lambda: None

    def put(self, path: str, body: object, *, window: str | None = None):
        self.puts.append(body)
        self.during()
        return super().put(path, body, window=window)


@pytest.fixture()
def api(http: TestClient) -> Counting:
    return Counting(http)


@pytest.fixture()
def state(tmp_path: Path) -> Path:
    return tmp_path / "state"


def store(http: TestClient, rows: object) -> None:
    assert http.put(PATH, json=rows).status_code == 200


def stored(http: TestClient) -> object:
    return http.get(PATH).json()["value"]


def test_an_empty_list_gets_the_row(api: Counting, http: TestClient, state: Path) -> None:
    assert stored(http) is None
    assert seed_layout(api, state) == []
    (row,) = stored(http)
    assert (row["id"], row["name"]) == (TEMPLATE_ID, TEMPLATE_NAME)
    assert row["layout_data"] == LAYOUT_DATA
    assert not {"symbol", "timeframe", "chart_settings"} & set(row["layout_data"])
    assert "provider" not in row["layout_data"]["shell"]
    assert row["created_at"] == row["updated_at"]
    record = json.loads((state / RECORD_FILE).read_text())
    assert record["layout_hash"] == board_hash(LAYOUT_DATA)


def test_the_owners_templates_stay_byte_for_byte(
    api: Counting, http: TestClient, state: Path
) -> None:
    store(http, MINE)
    seed_layout(api, state)
    rows = stored(http)
    assert len(rows) == 3
    assert json.dumps(rows[:2]) == json.dumps(MINE)
    seed_layout(api, state)
    assert stored(http) == rows
    assert len(api.puts) == 1


@pytest.mark.parametrize("name", [None, "My own name"], ids=["deleted", "renamed"])
def test_a_row_the_owner_deleted_or_renamed_is_left(
    api: Counting, http: TestClient, state: Path, name: str | None
) -> None:
    store(http, MINE)
    seed_layout(api, state)
    kept = [*MINE, *([{**stored(http)[-1], "name": name}] if name else [])]
    store(http, kept)
    assert seed_layout(api, state) == []
    assert stored(http) == kept
    assert len(api.puts) == 1


def test_a_template_saved_in_between_is_not_lost(
    api: Counting, http: TestClient, state: Path
) -> None:
    store(http, MINE[:1])
    api.during = lambda: store(http, MINE)
    seed_layout(api, state)
    assert {row["id"] for row in stored(http)} == {"1", "2", TEMPLATE_ID}


def test_a_lost_record_does_not_add_a_second_row(
    api: Counting, http: TestClient, state: Path
) -> None:
    seed_layout(api, state)
    (state / RECORD_FILE).write_text("not json")
    seed_layout(api, state)
    assert len(stored(http)) == 1
    assert json.loads((state / RECORD_FILE).read_text())["layout_hash"]


def test_a_list_of_another_kind_is_left_and_named(
    api: Counting, http: TestClient, state: Path
) -> None:
    store(http, {"rows": 1})
    (note,) = seed_layout(api, state)
    assert "ALPHA Classic: not added" in note
    assert stored(http) == {"rows": 1}
    assert not (state / RECORD_FILE).exists()


def refusing(http: TestClient) -> TerminalApi:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == PATH:
            return httpx.Response(507, json={"detail": "the disk is full"})
        real = http.request(request.method, request.url.raw_path.decode(), content=request.content)
        return httpx.Response(real.status_code, content=real.content, headers=real.headers)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


def test_a_write_that_fails_is_one_line_and_is_tried_again(
    api: Counting, http: TestClient, state: Path
) -> None:
    (note,) = seed_layout(refusing(http), state)
    assert note.startswith("Chart template ALPHA Classic: not added. ")
    assert "the disk is full" in note
    assert not (state / RECORD_FILE).exists()
    assert seed_layout(api, state) == []
    assert len(stored(http)) == 1


def test_seed_home_adds_the_template_too(
    api: Counting, http: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: api)
    monkeypatch.setattr(api, "close", lambda: None)
    assert main(["seed-home"]) == 0
    assert [row["id"] for row in stored(http)] == [TEMPLATE_ID]


def test_their_terminal_knows_each_indicator_and_each_setting(http: TestClient) -> None:
    listed = {spec["name"]: spec["params"] for spec in http.get("/api/indicators").json()}
    for item in LAYOUT_DATA["shell"]["indicators"]:
        assert set(item["params"]) <= set(listed[item["name"]])


def test_their_page_still_reads_a_template_the_way_ours_is_written() -> None:
    static = Path(cli.__file__).parents[3] / "lse_terminal" / "ui" / "static"
    script = (static / "app.js").read_text(encoding="utf-8")
    for line in (
        "const provider = sh.provider || state.provider;",
        "if (d.timeframe) state.timeframe = d.timeframe;",
        "if (d.symbol) state.symbol = d.symbol;",
        "if (d.chart_settings && window.LSEChart) {",
    ):
        assert line in script
