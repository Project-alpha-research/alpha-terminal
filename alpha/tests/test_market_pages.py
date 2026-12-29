"""One research page a market, and the note on a test that was made before.

The pages are read back through the terminal's own notebook routes; the runs go through the app.
"""

from __future__ import annotations

import gzip
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.daily_scan import scan
from alpha_terminal.engine.datastore import frame_bytes
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.home import universe as universe_module
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.ideas.memory import lessons, note_lesson, queue
from alpha_terminal.launcher import build_app
from alpha_terminal.reports import market_pages
from alpha_terminal.reports.market_pages import write_market_pages
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.reports.write import ReportError
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

SCRIPT = """hold = int(params.get("hold", 5))
trades = [{"entry_i": i, "exit_i": i + hold} for i in range(20, len(df) - hold, 25)]"""
NOW = datetime(2026, 12, 8, 0, 30, tzinfo=UTC)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture
def client(walk400: pd.DataFrame) -> TestClient:
    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
            return walk400.copy()

    app = build_app()
    app.state.registry.register(Bars())
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def run(symbol: str = "GLD", *, times: int = 1, **more) -> None:
    for _ in range(times):
        row = {
            "source": "engine",
            "kind": "run",
            "script_hash": "ab12cd34ee",
            "market": f"{symbol}|1d",
            "costs": {"on": True, "pct": 0.1},
            "variants": 1,
            "readings": {"sharpeRatio": 0.42},
            "labels": [],
        }
        append_row({**row, **more})


def pages(api: TerminalApi) -> dict[str, dict]:
    found = [api.get(f"/api/notebooks/{p['id']}") for p in api.get("/api/notebooks")]
    return {page["name"]: page for page in found if page["folder"] == "ALPHA research"}


def text_of(page: dict) -> str:
    return "\n".join(block.get("text", "") for block in page["blocks"])


class Sent:
    """Counts what is sent to the Notebook."""

    def __init__(self, api: TerminalApi, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        for name in ("put", "post"):
            monkeypatch.setattr(api, name, self._counted(getattr(api, name)))

    def _counted(self, send: Callable) -> Callable:
        def counted(*args, **kwargs):  # type: ignore[no-untyped-def]
            self.count += 1
            return send(*args, **kwargs)

        return counted


# --- the pages -----------------------------------------------------------------------------------


def test_each_market_has_a_page_and_only_what_changed_is_sent(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    run("GLD")
    run("SPY", readings={"sharpeRatio": 1.77})
    run("LIBRARY", kind="setup_scan")
    run("PANEL:stock", kind="panel")
    note_lesson("Costs eat the gain", runs=[1])
    queue("Gold breakouts", "set aside", "too few trades", "GLD")
    before = ledger_path().read_bytes()
    done = write_market_pages(api)
    assert (done.names, done.notes) == (("Research: SPY", "Research: GLD"), ())
    first = pages(api)
    assert set(first) == {"Research: GLD", "Research: SPY"}
    shown = text_of(first["Research: GLD"])
    for text in (
        "Last run",
        "Tries on GLD 1d: 1.",
        "Costs eat the gain",
        "too few trades",
        "Next step",
        "Bars are UTC days; stock lists hold survivors only.",
    ):
        assert text in shown
    assert "1.77" not in shown
    assert not [word for word in FORBIDDEN_WORDS if f" {word}" in shown.casefold()]

    sent = Sent(api, monkeypatch)
    write_market_pages(api)
    assert sent.count == 0
    run("SPY")
    write_market_pages(api)
    assert sent.count == 1
    again = pages(api)
    assert again["Research: GLD"] == first["Research: GLD"]
    assert again["Research: SPY"]["blocks"] != first["Research: SPY"]["blocks"]
    assert ledger_path().read_bytes().startswith(before)


def test_an_edited_page_stays_and_a_new_one_is_made(api: TerminalApi) -> None:
    run()
    write_market_pages(api)
    page = pages(api)["Research: GLD"]
    page["blocks"].append({**page["blocks"][0], "id": "mine", "text": "My own words"})
    api.put(f"/api/notebooks/{page['id']}", page)
    edited = pages(api)["Research: GLD"]
    run()
    write_market_pages(api)
    found = pages(api)
    assert set(found) == {"Research: GLD", "Research: GLD (page 2)"}
    assert found["Research: GLD"] == edited
    assert "run 2" in text_of(found["Research: GLD (page 2)"])


def test_the_run_table_holds_the_newest_hundred(api: TerminalApi) -> None:
    run(times=127)
    run(readings={"alphaOosSharpe": -0.3}, kind="walkforward", variants=8)
    run(readings={}, labels=["error"], error="it stopped", variants=0)
    run(costs={"on": False, "pct": 0.0})
    write_market_pages(api)
    blocks = pages(api)["Research: GLD"]["blocks"]
    table = next(b["text"] for b in blocks if b.get("mono")).split("\n")
    day = str(read_rows()[-1]["recorded_at"])[:10]
    assert table[0].split() == ["Run", "Day", "Kind", "Sharpe", "Commission", "Tries"]
    assert len(table) == 101
    assert table[1].split() == ["130", day, "Backtest", "0.42", "none", "1"]
    assert table[2].split() == ["129", day, "Backtest", "error", "0.10%", "0"]
    assert table[3].split() == ["128", day, "Walk-forward", "-0.30", "0.10%", "8"]
    shown = text_of(pages(api)["Research: GLD"])
    assert "30 older runs are not shown." in shown
    # The table adds up to more than the count of tries above it, so the page says why.
    assert "The same test made again is no new try in the count above." in " ".join(shown.split())


def test_a_page_leaves_no_idea_out(api: TerminalApi) -> None:
    for number in range(12):
        run(script_hash=f"{number:08d}ff")
        note_lesson(f"Lesson text {number}", runs=[number + 1])
    write_market_pages(api)
    shown = text_of(pages(api)["Research: GLD"])
    assert all(f"script-{n:08d}" in shown and f"Lesson text {n} " in shown for n in range(12))
    assert "not shown" not in shown


def test_new_bars_alone_change_no_page(
    client: TestClient, api: TerminalApi, state: Path, walk400: pd.DataFrame
) -> None:
    backtest(client)
    note_lesson("Costs eat the gain", runs=[1])
    (state / "bars").mkdir()
    held = state / "bars" / "GLD.csv.gz"
    held.write_bytes(gzip.compress(frame_bytes(walk400)))
    write_market_pages(api)
    first = pages(api)
    assert "State: holds as noted." in " ".join(text_of(first["Research: GLD"]).split())
    more = walk400.tail(1).assign(ts=walk400.ts.iloc[-1] + 86400)
    held.write_bytes(gzip.compress(frame_bytes(pd.concat([walk400, more]))))
    assert "1 new bar since" in lessons()
    write_market_pages(api)
    assert pages(api) == first


def test_a_damaged_shelf_page_is_a_note_and_the_pages_are_written(
    api: TerminalApi, state: Path
) -> None:
    (state / "shelf" / "studies").mkdir(parents=True)
    (state / "shelf" / "studies" / "bad.toml").write_text("id = ")
    run()
    done = write_market_pages(api)
    assert set(pages(api)) == {"Research: GLD"}
    (note,) = done.notes
    assert note.startswith("Research pages: ") and "studies/bad.toml" in note
    assert "Research: GLD" in str(done) and note in str(done)


def test_no_run_gives_no_page(api: TerminalApi) -> None:
    done = write_market_pages(api)
    assert (done.names, done.notes, pages(api)) == ((), (), {})
    assert str(done) == "No market has a run yet, so there is no research page."


# --- the scan ------------------------------------------------------------------------------------


@pytest.fixture
def scanned(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Callable[[], object]:
    """The daily scan of one market, on bars that need no source."""
    monkeypatch.setattr(universe_module, "default_markets", lambda: [Market("AAA", "stock")])
    days = pd.bdate_range(end="2026-12-07", periods=320)
    candles = [[day.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for day in days]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/candles":
            return httpx.Response(200, json={"candles": candles})
        kept = {k: v for k, v in request.headers.items() if k not in ("host", "content-length")}
        real = client.request(
            request.method, request.url.raw_path.decode(), content=request.content, headers=kept
        )
        return httpx.Response(real.status_code, content=real.content, headers=real.headers)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    return lambda: scan(TerminalApi(client=http), now=NOW, pacer=pacer)


def test_the_scan_writes_the_pages(scanned: Callable, api: TerminalApi) -> None:
    run("GLD")
    run("SPY")
    assert not [note for note in scanned().unwritten if "Research pages" in note]
    first = pages(api)
    assert set(first) == {"Research: GLD", "Research: SPY"}
    scanned()
    assert pages(api) == first


@pytest.mark.parametrize(
    "error",
    [
        ReportError("The index is damaged."),
        TerminalApiError("no answer"),
        OSError("disk full"),
        KeyError("odd"),
    ],
    ids=["report", "terminal", "disk", "row"],
)
def test_a_page_that_cannot_be_written_is_one_note_and_the_scan_ends_as_usual(
    scanned: Callable, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    run("GLD")
    run("SPY")

    def broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise error

    monkeypatch.setattr(market_pages, "write_changed_page", broken)
    report = scanned()
    (note,) = [note for note in report.unwritten if "Research pages" in note]
    assert note.startswith("Research pages: 0 of 2 written. ")
    assert report.brief_id


@pytest.mark.parametrize("broken", ["read_research", "_by_market"])
def test_records_of_an_odd_shape_never_stop_the_scan(
    scanned: Callable, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    run("GLD")

    def odd(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AttributeError("a list is no name")

    monkeypatch.setattr(market_pages, broken, odd)
    report = scanned()
    notes = [note for note in report.unwritten if "Research pages" in note]
    assert notes == ["Research pages: not written. a list is no name"]
    assert report.brief_id


def test_a_damaged_ledger_is_said_once(scanned: Callable) -> None:
    run()
    ledger_path().write_text("no row\n")
    assert sum("is damaged" in note for note in scanned().unwritten) == 1
    assert scan_module.write_market_pages is write_market_pages


# --- a repeated test -----------------------------------------------------------------------------


def backtest(client: TestClient, symbol: str = "GLD", script: str = SCRIPT, **options) -> dict:
    body = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": script}
    answer = client.post("/api/backtest", json={**body, "options": options})
    return answer.json()


def notes_of(answer: dict) -> str:
    return answer["stats"]["alphaNotes"]


SAID = "The same script, settings and market were tested before: run "


def test_the_same_test_again_names_the_newest_earlier_run(client: TestClient) -> None:
    first, second = backtest(client), backtest(client)
    assert SAID not in notes_of(first)
    day = str(read_rows()[0]["recorded_at"])[:10]
    # 400 bars from 2010-01-01.
    assert f"{SAID}1 on {day}, on bars to 2011-02-04." in notes_of(second)
    assert f"{SAID}2 on" in notes_of(backtest(client, commission_pct=0.10))
    assert SAID in read_rows()[1]["readings"]["alphaNotes"]


def test_the_note_changes_no_figure(client: TestClient) -> None:
    first, second = backtest(client), backtest(client)
    own = {"alphaRunId", "alphaNotes"}
    assert {k: v for k, v in first["stats"].items() if k not in own} == {
        k: v for k, v in second["stats"].items() if k not in own
    }


@pytest.mark.parametrize(
    "other",
    [
        {"params": {"hold": 7}},
        {"commission_pct": 0.2},
        {"from": "2010-06-01"},
        {"capital": 5000},
        {"symbol": "SPY"},
        {"script": SCRIPT + "\n# another script"},
    ],
    ids=lambda other: next(iter(other)),
)
def test_another_setting_or_market_gives_no_note(client: TestClient, other: dict) -> None:
    backtest(client)
    assert SAID not in notes_of(backtest(client, **other))
    assert SAID in notes_of(backtest(client, **other))


def test_a_run_with_an_error_is_no_earlier_test(client: TestClient) -> None:
    script = 'if len(df) < 1000: raise ValueError("odd")\ntrades = []'
    backtest(client, script=script)
    row = read_rows()[0]
    assert row["error"] and "error" in row["labels"]
    ledger = {k: v for k, v in row.items() if k not in ("schema", "run_index", "recorded_at")}
    backtest(client)
    good = read_rows()[1]
    same = {k: good[k] for k in ("script_hash", "market", "kind", "costs")}
    append_row({**ledger, **same})
    append_row({**ledger, **same, "kind": "montecarlo", "labels": [], "error": None})
    # Not run 3, which ended with an error, and not run 4, which is another kind of test.
    assert f"{SAID}2 on" in notes_of(backtest(client))


def test_a_walk_forward_has_the_note_once(client: TestClient) -> None:
    body = {
        "provider": "lse",
        "symbol": "GLD",
        "timeframe": "1d",
        "script": SCRIPT,
        "params": {"hold": "3,5,7"},
        "folds": 3,
    }
    for grid in ("3,5,7", "3,5,7", "3,5"):
        body["params"]["hold"] = grid
        answer = client.post("/api/backtest/walkforward", json=body)
        assert answer.status_code == 200, answer.text
    assert [row["kind"] for row in read_rows()] == ["walkforward"] * 3
    notes = [row["readings"]["alphaNotes"] for row in read_rows()]
    assert [note.count(SAID) for note in notes] == [0, 1, 0]


def test_the_panel_lists_the_call() -> None:
    calls = {tool.call for tool in load_tools()}
    assert "alpha_terminal.reports.market_pages:write_market_pages" in calls
