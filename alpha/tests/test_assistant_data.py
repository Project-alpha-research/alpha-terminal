"""A test on a market that is not in My Data runs on LSE market data, through the launcher's routes.

Two seams: `choose_provider` as a pure function, and HTTP through the built app. The `lse`
provider is replaced by one that records what it was asked, so no case touches the network.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.assistant_data import carry_market, choose_provider
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import follow
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.page import idea_document
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.engine import server
from lse_terminal.providers import userdata
from starlette.requests import ClientDisconnect

KEPT_NOTE = (
    "My Data file 'SPY', a local file and not LSE market data "
    "(ask for LSE market data to test on newer bars)"
)
NOTE = "LSE market data (My Data has no dataset named 'SPY')"
ONE_TRADE = 'trades = [{"entry_i": 2, "exit_i": 5}]'
WALK = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
CSV = "time,open,high,low,close,volume\n" + "".join(
    f"2020-01-{day:02d},{100 + day},{102 + day},{98 + day},{101 + day},1000\n"
    for day in range(1, 11)
)


class Recorder:
    name = "lse"

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars
        self.asked: list[tuple[str, str]] = []

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        self.asked.append((symbol, timeframe))
        return self.bars


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture()
def lse(f10) -> Recorder:
    # Sixty bars: a walk-forward needs room for its folds.
    first = f10()
    shifted = [first.assign(ts=first["ts"] + 10 * 86400 * part) for part in range(6)]
    bars = pd.concat(shifted)
    return Recorder(bars.reset_index(drop=True))


@pytest.fixture()
def client(lse: Recorder) -> TestClient:
    app = build_app()
    app.state.registry.register(lse)
    return TestClient(app, base_url="http://127.0.0.1")


def body(**changes) -> dict:
    return {
        "provider": "userdata",
        "symbol": "SPY",
        "timeframe": "1d",
        "script": ONE_TRADE,
        **changes,
    }


# --- choose_provider -------------------------------------------------------------------------


def test_a_symbol_missing_from_my_data_moves_to_lse_and_leaves_the_input_alone() -> None:
    given = {"provider": "userdata", "symbol": "SPY"}
    before = copy.deepcopy(given)
    chosen = choose_provider(given, set())
    assert chosen["provider"] == "lse"
    assert chosen["options"]["alpha_data_source"] == NOTE
    assert chosen["symbol"] == "SPY"
    assert given == before


def test_the_other_options_are_kept() -> None:
    chosen = choose_provider(
        {"provider": "userdata", "symbol": "SPY", "options": {"from": "2020-01-01"}}, set()
    )
    assert chosen["options"] == {"from": "2020-01-01", "alpha_data_source": NOTE}


def test_a_symbol_in_my_data_stays_there_and_is_labelled() -> None:
    given = {"provider": "userdata", "symbol": "SPY"}
    before = copy.deepcopy(given)
    chosen = choose_provider(given, {"SPY"})
    assert (chosen["provider"], chosen["symbol"]) == ("userdata", "SPY")
    assert chosen["options"]["alpha_data_source"] == KEPT_NOTE
    assert given == before


def test_a_label_keeps_the_other_options_and_a_bad_options_body_is_left_alone() -> None:
    given = {"provider": "userdata", "symbol": "SPY", "options": {"from": "2020-01-01"}}
    assert choose_provider(given, {"SPY"})["options"] == {
        "from": "2020-01-01",
        "alpha_data_source": KEPT_NOTE,
    }
    bad = {"provider": "userdata", "symbol": "SPY", "options": "not a dict"}
    assert choose_provider(bad, {"SPY"}) == bad


@pytest.mark.parametrize(
    "given",
    [
        {"provider": "lse", "symbol": "SPY"},
        {"symbol": "SPY"},
        {"provider": "userdata", "symbol": ""},
        {"provider": "userdata", "symbol": 7},
        {"provider": "userdata"},
        {"provider": "userdata", "symbol": "SPY", "options": "not a dict"},
    ],
)
def test_every_other_body_is_handed_on_unchanged(given: dict) -> None:
    assert choose_provider(given, set()) == given


# --- over HTTP -------------------------------------------------------------------------------


def test_a_backtest_on_a_market_not_in_my_data_runs_on_lse(
    client: TestClient, lse: Recorder
) -> None:
    res = client.post("/api/backtest", json=body())
    assert res.status_code == 200, res.text
    assert lse.asked == [("SPY", "1d")]
    assert res.json()["stats"]["alphaEngine"] == "ALPHA honest"


def test_a_backtest_on_a_dataset_in_my_data_stays_in_my_data(
    client: TestClient, lse: Recorder
) -> None:
    userdata.import_csv("SPY", CSV)
    res = client.post("/api/backtest", json=body())
    assert res.status_code == 200, res.text
    assert lse.asked == []
    stats = res.json()["stats"]
    assert stats["alphaDataSource"].startswith("My Data file 'SPY'")
    assert "Data: My Data file 'SPY'" in stats["alphaNotes"]


def test_the_page_of_a_run_on_a_my_data_file_holds_no_code_words(
    client: TestClient, lse: Recorder
) -> None:
    userdata.import_csv("SPY", CSV)
    assert client.post("/api/backtest", json=body()).status_code == 200
    (row,) = read_rows()
    blocks = idea_document("Idea", [row])
    shown = "\n".join(block["text"] for block in blocks if block["type"] == "text")
    code = ("followed()", "alpha_terminal", "commission_pct", "provider", "engine v")
    assert [word for word in code if word in shown] == []
    assert KEPT_NOTE in shown
    assert "costs 0.10% a side, the default." in shown
    # A follow knows the file by the first words of that note.
    said = save_idea("Mine", run=1, api=TerminalApi(client=client))
    assert said.startswith('Saved "Mine"')
    assert follow("Mine", api=TerminalApi(client=client)) == (
        "This run is on a My Data file, which gets no new bars. "
        "Test the idea on LSE market data (provider lse), save that run, then follow it."
    )


def test_the_dataset_imported_while_the_terminal_runs_is_seen(
    client: TestClient, lse: Recorder
) -> None:
    assert client.post("/api/backtest", json=body()).status_code == 200
    userdata.import_csv("SPY", CSV)
    assert client.post("/api/backtest", json=body()).status_code == 200
    assert lse.asked == [("SPY", "1d")]


@pytest.mark.parametrize(
    ("path", "extra"),
    [
        ("/api/backtest/montecarlo", {"runs": 20}),
        ("/api/backtest/walkforward", {"script": WALK, "params": {"k": "1,2"}, "folds": 2}),
    ],
)
def test_monte_carlo_and_walk_forward_run_on_lse_too(
    client: TestClient, lse: Recorder, path: str, extra: dict
) -> None:
    res = client.post(path, json=body(**extra))
    assert res.status_code == 200, res.text
    assert lse.asked == [("SPY", "1d")]


def test_the_note_reaches_the_engine_in_the_options(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []
    engine = server.Registry.engine

    def spy(self, name):
        found = engine(self, name)
        run = found.run

        def recording(script, candles, symbol, timeframe, options=None, **kwargs):
            seen.append(dict(options or {}))
            return run(script, candles, symbol, timeframe, options=options, **kwargs)

        found.run = recording
        return found

    monkeypatch.setattr(server.Registry, "engine", spy)
    assert (
        client.post("/api/backtest", json=body(options={"from": "2020-01-01"})).status_code == 200
    )
    assert seen == [
        {
            "from": "2020-01-01",
            "alpha_data_source": NOTE,
            "alpha_symbol": "SPY",
            "alpha_timeframe": "1d",
        }
    ]


def outcome(client: TestClient, content: bytes) -> tuple:
    # Their route raises on bytes that are not UTF-8; whatever it does, the front route must do too.
    try:
        res = client.post("/api/backtest", content=content)
    except UnicodeDecodeError as error:
        return ("raised", type(error).__name__)
    return (res.status_code, res.text)


@pytest.mark.parametrize("content", [b"not json", b"[1, 2]", b"\xff\xfe"])
def test_a_body_that_is_not_a_json_object_gets_their_own_answer(
    client: TestClient, content: bytes
) -> None:
    theirs = TestClient(server.create_app(), base_url="http://127.0.0.1")
    assert outcome(client, content) == outcome(theirs, content)
    assert outcome(theirs, content)[0] != 200


def call_by_hand(client: TestClient, messages: list[dict]) -> list[dict]:
    """Post to /api/backtest with exactly these ASGI messages; what the app sent back."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/backtest",
        "raw_path": b"/api/backtest",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 80),
    }
    waiting = iter(messages)
    sent: list[dict] = []

    async def receive() -> dict:
        return next(waiting, {"type": "http.disconnect"})

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(client.app(scope, receive, send))
    return sent


def test_a_browser_that_goes_away_in_the_middle_runs_no_test(
    client: TestClient, lse: Recorder
) -> None:
    whole = json.dumps(body()).encode()
    rows = read_rows()
    with pytest.raises(ClientDisconnect):
        call_by_hand(
            client,
            [
                {"type": "http.request", "body": whole, "more_body": True},
                {"type": "http.disconnect"},
            ],
        )
    assert lse.asked == []
    assert read_rows() == rows


def test_a_body_in_three_parts_gets_the_answer_of_the_whole_body(
    client: TestClient, lse: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = json.dumps(body()).encode()
    parts = [whole[:20], whole[20:50], whole[50:]]
    messages = [
        {"type": "http.request", "body": part, "more_body": part is not parts[-1]} for part in parts
    ]
    in_one = call_by_hand(client, [{"type": "http.request", "body": whole, "more_body": False}])
    # The answer counts the tries in the ledger, so the second call gets an empty ledger too.
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "second"))
    in_three = call_by_hand(client, messages)
    assert in_one[0]["status"] == 200
    assert in_three == in_one
    assert lse.asked == [("SPY", "1d")] * 2


def test_their_guard_covers_the_front_route(client: TestClient, lse: Recorder) -> None:
    res = client.post("/api/backtest", json=body(), headers={"Host": "evil.example"})
    assert res.status_code == 403
    assert lse.asked == []


def test_a_foreign_origin_is_refused_as_their_route_refuses_it(
    client: TestClient, lse: Recorder
) -> None:
    headers = {"Origin": "http://evil.example"}
    theirs = TestClient(server.create_app(), base_url="http://127.0.0.1")
    base = theirs.post("/api/backtest", json=body(), headers=headers)
    ours = client.post("/api/backtest", json=body(), headers=headers)
    assert base.status_code == 403
    assert (ours.status_code, ours.text) == (base.status_code, base.text)
    assert lse.asked == []


def test_a_moved_route_of_theirs_stops_the_build_with_a_plain_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_app = server.create_app

    def without_backtest():
        app = create_app()
        app.router.routes[:] = [r for r in app.routes if getattr(r, "path", "") != "/api/backtest"]
        return app

    monkeypatch.setattr(server, "create_app", without_backtest)
    with pytest.raises(RuntimeError, match="/api/backtest"):
        build_app()


# --- carry_market: their contract gives a sweep no symbol -------------------------------------


def test_the_market_is_carried_in_the_options_and_the_input_is_left_alone() -> None:  # 1
    given = {"symbol": "SPY", "timeframe": "1d", "options": {"from": "2020-01-01"}}
    before = copy.deepcopy(given)
    carried = carry_market(given)
    assert carried["options"] == {
        "from": "2020-01-01",
        "alpha_symbol": "SPY",
        "alpha_timeframe": "1d",
    }
    assert given == before


def test_a_body_with_no_options_gets_them() -> None:  # 2
    assert carry_market({"symbol": "SPY"})["options"] == {"alpha_symbol": "SPY"}


@pytest.mark.parametrize(
    "given",
    [
        {"symbol": "SPY", "options": "not a dict"},
        {"symbol": 7, "timeframe": ""},
        {"script": "x"},
    ],
)
def test_a_body_with_nothing_to_carry_is_returned_itself(given: dict) -> None:  # 3
    assert carry_market(given) is given


def test_a_long_market_is_cut_at_forty_characters() -> None:  # 4
    carried = carry_market({"symbol": "s" * 60, "timeframe": "t" * 60})["options"]
    assert carried == {"alpha_symbol": "s" * 40, "alpha_timeframe": "t" * 40}


@pytest.mark.parametrize(
    ("path", "extra"),
    [
        ("/api/backtest/walkforward", {"script": WALK, "params": {"k": "1,2"}, "folds": 2}),
        ("/api/backtest/montecarlo", {"runs": 20}),
    ],
)
def test_a_sweep_on_a_market_outside_my_data_is_recorded_for_that_market(
    client: TestClient, path: str, extra: dict
) -> None:  # 10, 11
    res = client.post(path, json=body(symbol="QQQ", **extra))
    assert res.status_code == 200, res.text
    newest = read_rows()[-1]
    assert (newest["kind"], newest["market"]) == (path.rsplit("/", 1)[1], "QQQ|1d")
