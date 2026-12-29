"""`alpha-terminal seed-home`, tested over HTTP against the real terminal app in process."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
import uvicorn
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.home import board as board_module
from alpha_terminal.home.board import board_hash, build_board
from alpha_terminal.home.seed import RECORD_FILE, SeedError, seed_home
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

PATH = "/api/workspace/dashboards"
B1 = {
    "id": "b1",
    "name": "Mine",
    "widgets": [
        {"id": "w1", "title": "Price", "code": "ui.text('x')", "w": 6, "h": 6, "every": 60}
    ],
}


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue-connect"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    monkeypatch.delenv("ALPHA_TERMINAL_STATE_DIR", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture()
def http() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture()
def puts(http: TestClient, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Every body that `TerminalApi.put` sends, so a test can count the writes."""
    sent: list[object] = []
    real = TerminalApi.put

    def counting(self, path, body, **kwargs):
        sent.append(body)
        return real(self, path, body, **kwargs)

    monkeypatch.setattr(TerminalApi, "put", counting)
    return sent


@pytest.fixture()
def api(http: TestClient) -> TerminalApi:
    return TerminalApi(client=http)


@pytest.fixture()
def state(tmp_path: Path) -> Path:
    return tmp_path / "state"


def doc_with(*boards: dict, current: str | None = None, **more: object) -> dict:
    return {"version": 1, "current": current or boards[0]["id"], "boards": list(boards), **more}


def store(http: TestClient, value: object, window: str | None = None) -> None:
    # `content=` and not `json=`: httpx sends no body at all for `json=None`, and we need a `null`.
    headers = {"Content-Type": "application/json", **({"X-LSE-Window": window} if window else {})}
    assert http.put(PATH, content=json.dumps(value), headers=headers).status_code == 200


def stored(http: TestClient) -> object:
    return http.get(PATH).json()["value"]


def record_hash(state: Path) -> str:
    return json.loads((state / RECORD_FILE).read_text())["board_hash"]


def retitled(monkeypatch: pytest.MonkeyPatch, title: str = "Shipped later") -> dict:
    new = build_board()
    new["widgets"][0]["title"] = title
    monkeypatch.setattr("alpha_terminal.home.seed.build_board", lambda: new)
    return new


def test_an_empty_workspace_gets_the_board_and_a_record(
    api: TerminalApi, http: TestClient, state: Path
) -> None:
    result = seed_home(api, state)
    assert result.action == "created"
    assert stored(http) == {"version": 1, "current": "alpha-home", "boards": [build_board()]}
    assert record_hash(state) == board_hash(build_board())


def test_the_owners_boards_and_keys_stay(api: TerminalApi, http: TestClient, state: Path) -> None:
    store(http, doc_with(B1, note=7))
    result = seed_home(api, state)
    assert result.action == "added"
    value = stored(http)
    assert value["boards"] == [B1, build_board()]
    assert value["current"] == "alpha-home"
    assert value["note"] == 7


def test_a_second_run_writes_nothing(api: TerminalApi, state: Path, puts: list[object]) -> None:
    seed_home(api, state)
    puts.clear()
    result = seed_home(api, state)
    assert result.action == "unchanged"
    assert puts == []


def test_our_board_we_wrote_is_replaced_in_place(
    api: TerminalApi, http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store(http, doc_with(B1))
    seed_home(api, state)
    retitled(monkeypatch)
    result = seed_home(api, state)
    assert result.action == "replaced"
    boards = stored(http)["boards"]
    assert boards[1]["widgets"][0]["title"] == "Shipped later"
    assert boards[0] == B1


def edited_by_the_owner(api: TerminalApi, http: TestClient, state: Path) -> None:
    store(http, doc_with(B1))
    seed_home(api, state)
    value = stored(http)
    value["boards"][1]["name"] = "My home"
    store(http, value)


def test_a_board_the_owner_changed_is_left_and_said_so(
    api: TerminalApi, http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edited_by_the_owner(api, http, state)
    before = record_hash(state)
    retitled(monkeypatch)
    result = seed_home(api, state)
    assert result.action == "kept-edited"
    assert "--force" in result.message
    assert stored(http)["boards"][1]["name"] == "My home"
    assert record_hash(state) == before


def breadth_height(http: TestClient) -> int:
    (home,) = [board for board in stored(http)["boards"] if board["id"] == "alpha-home"]
    (breadth,) = [widget for widget in home["widgets"] if widget["id"] == "alpha-home-breadth"]
    return breadth["h"]


@pytest.mark.parametrize(("changed", "height"), [(False, 7), (True, 6)])
def test_market_breadth_grows_only_on_a_home_the_owner_left_as_it_was(
    api: TerminalApi, http: TestClient, state: Path, changed: bool, height: int
) -> None:
    old = build_board()
    next(w for w in old["widgets"] if w["id"] == "alpha-home-breadth")["h"] = 6
    with pytest.MonkeyPatch.context() as before:  # the board as it was shipped
        before.setattr("alpha_terminal.home.seed.build_board", lambda: old)
        seed_home(api, state)
    if changed:
        value = stored(http)
        value["boards"][0]["name"] = "My home"
        store(http, value)
    seed_home(api, state)
    assert breadth_height(http) == height


def test_force_replaces_a_board_the_owner_changed(
    api: TerminalApi, http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edited_by_the_owner(api, http, state)
    retitled(monkeypatch)
    result = seed_home(api, state, force=True)
    assert result.action == "replaced"
    assert stored(http)["boards"][1]["name"] == "Home"


def test_without_a_record_the_shipped_board_counts_as_ours(
    api: TerminalApi, http: TestClient, state: Path
) -> None:
    store(http, doc_with(B1, build_board()))
    assert seed_home(api, state).action == "unchanged"
    assert record_hash(state) == board_hash(build_board())


def test_without_a_record_a_different_board_counts_as_the_owners(
    api: TerminalApi, http: TestClient, state: Path
) -> None:
    other = build_board()
    other["widgets"][0]["title"] = "Another title"
    store(http, doc_with(B1, other))
    assert seed_home(api, state).action == "kept-edited"
    assert not (state / RECORD_FILE).exists()


def test_forty_boards_is_a_plain_error_and_no_write(
    api: TerminalApi, http: TestClient, state: Path, puts: list[object]
) -> None:
    store(http, doc_with(*({**B1, "id": f"b{i}"} for i in range(40))))
    puts.clear()
    with pytest.raises(SeedError) as err:
        seed_home(api, state)
    assert "40 boards" in str(err.value)
    assert puts == []


@pytest.mark.parametrize("junk", [None, "junk"])
def test_a_workspace_without_a_document_gets_a_new_one(
    api: TerminalApi, http: TestClient, state: Path, junk: object
) -> None:
    store(http, junk)
    assert seed_home(api, state).action == "created"
    assert stored(http)["boards"] == [build_board()]


def test_a_save_another_window_made_in_between_is_not_lost(
    api: TerminalApi, http: TestClient, state: Path
) -> None:
    store(http, doc_with(B1))
    assert http.get(PATH, headers={"X-LSE-Window": "w1"}).status_code == 200
    seed_home(api, state)
    two_widgets = {
        **B1,
        "widgets": [*B1["widgets"], {**B1["widgets"][0], "id": "w2", "title": "Second"}],
    }
    store(http, doc_with(two_widgets), window="w1")
    boards = {b["id"]: b for b in stored(http)["boards"]}
    assert [w["id"] for w in boards["b1"]["widgets"]] == ["w1", "w2"]
    assert boards["alpha-home"] == build_board()


@pytest.fixture()
def in_process(http: TestClient, monkeypatch: pytest.MonkeyPatch, state: Path) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(state))
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: TerminalApi(client=http))


def test_the_command_puts_the_board_on_the_terminal(
    in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["seed-home"]) == 0
    assert "Home board" in capsys.readouterr().out


def test_the_command_says_plainly_when_the_terminal_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(down), base_url="http://127.0.0.1")
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(state))
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: TerminalApi(client=client))
    assert main(["seed-home"]) == 1
    err = capsys.readouterr().err
    assert "does not answer" in err
    assert "Traceback" not in err


def test_the_command_reports_a_board_that_cannot_be_built(
    in_process: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(board_module, "WIDGETS_DIR", tmp_path / "none")
    assert main(["seed-home"]) == 1
    err = capsys.readouterr().err
    assert "home.json" in err
    assert "Traceback" not in err


def test_serving_is_unchanged_by_the_new_command(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    assert main(["--no-browser"]) == 0
    assert len(calls) == 1
