"""`alpha-terminal scan`, tested over HTTP against a fake terminal in front of the real app.

The fake answers `/api/candles` from a dict of symbol to rows (LSE needs a key, and a test never
holds one) and hands every other call to the real terminal app in process, so the seed, import and
rows answers are the real ones.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.cli import main
from alpha_terminal.daily_scan import ScanError, last_completed_day, scan
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.follow import follow, followed, unfollow
from alpha_terminal.home import notify
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets import universe as universe_module
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.notes import my_call, my_score, notes, write
from alpha_terminal.research import agent_files, bars_store
from alpha_terminal.shapes import unusual
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

NOW = datetime(2026, 12, 8, 0, 30, tzinfo=UTC)
MON = 1796601600  # 2026-12-07 00:00 UTC
BOARDS = "/api/workspace/dashboards"
Rows = list[list[float]]


@pytest.fixture()
def http() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


def weekday_rows(count: int = 320) -> Rows:
    """Clean completed bars: weekdays, the last one Monday 2026-12-07."""
    days = sessions("2020-01-01", "2026-12-07")[-count:]
    return [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


def with_duplicate(rows: Rows) -> Rows:
    return [*rows, [*rows[-1][:4], 10.5, 1.0]]


Answer = Rows | int | Exception


def terminal(
    http: TestClient,
    candles: Callable[[str], Answer] | dict[str, Answer],
    paths: list[str] | None = None,
) -> tuple[TerminalApi, list[str]]:
    """A terminal that answers candles itself and everything else through the real app.

    `paths`, when given, collects the path of every request, to show what was not asked.
    """
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if paths is not None:
            paths.append(request.url.path)
        if request.url.path != "/api/candles":
            real = http.request(
                request.method,
                request.url.raw_path.decode(),
                content=request.content,
                headers={
                    k: v for k, v in request.headers.items() if k not in ("host", "content-length")
                },
            )
            return httpx.Response(real.status_code, content=real.content, headers=real.headers)
        symbol = request.url.params["symbol"]
        asked.append(symbol)
        answer = candles(symbol) if callable(candles) else candles[symbol]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, json={"detail": "no bars"})
        return httpx.Response(200, json={"candles": answer})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=client), asked


class Quiet:
    """A clock that stands still and a sleep that does not sleep."""

    def pacer(self) -> Pacer:
        return Pacer(clock=lambda: 0.0, sleep=lambda _s: None)


@pytest.fixture(autouse=True)
def no_real_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command makes its own pacer, and the library's 200 markets would wait for minutes."""
    monkeypatch.setattr(scan_module, "Pacer", Quiet().pacer)


def three_markets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        universe_module,
        "default_markets",
        lambda: [Market("AAA", "stock"), Market("BBB", "stock"), Market("CCC", "stock")],
    )


def test_the_last_completed_day_is_the_utc_day_before() -> None:
    assert last_completed_day(NOW) == pd.Timestamp("2026-12-07")
    assert last_completed_day(datetime(2026, 12, 8, 23, 59, tzinfo=UTC)) == pd.Timestamp(
        "2026-12-07"
    )
    with pytest.raises(ValueError, match="time zone"):
        last_completed_day(datetime(2026, 12, 8, 0, 30))


def test_a_scan_writes_the_markets_table(http: TestClient, state: Path) -> None:
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert report.seed.action == "created"
    assert report.markets == 40
    receipt = report.tables["alpha_universe"]
    assert (receipt.rows, len(receipt.columns), receipt.last.isoformat()) == (
        1,
        40,
        "2026-12-07",
    )
    row = api.get("/api/data/alpha_universe/rows")["rows"][0]
    assert row["btc_usd"] == 3.0
    assert row["spy"] == 2.0


def test_a_second_scan_changes_nothing(http: TestClient, state: Path) -> None:
    api, _ = terminal(http, lambda _s: weekday_rows())
    scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    again = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert again.seed.action == "unchanged"
    assert api.get("/api/data/alpha_universe/rows")["nrows"] == 1


def forty_boards(http: TestClient) -> dict:
    """Store the most boards the dashboard keeps, the Home board not among them."""
    boards = [{"id": f"b{n}", "name": f"Mine {n}", "widgets": []} for n in range(40)]
    http.put(BOARDS, json={"version": 1, "current": "b0", "boards": boards})
    stored = http.get(BOARDS).json()["value"]
    assert len(stored["boards"]) == 40
    return stored


def test_a_scan_without_room_for_the_home_board_does_all_the_rest(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    before = forty_boards(http)
    idea = {"id": "saved-1", "name": "Up", "symbol": "AAA", "run": 1, "kind": "setup_lab"}
    idea |= {"code": "def rule(df):\n    return df.close > 0", "why": "", "timeframe": "1d"}
    state.mkdir()
    (state / "saved-ideas.json").write_text(
        json.dumps([idea | {"saved_at": "2026-11-01T00:00:00+00:00"}])
    )
    sent: list[str] = []
    monkeypatch.setattr(notify, "_send", lambda text: sent.append(text) or "")
    api, _ = terminal(http, lambda _s: weekday_rows())
    for _ in range(2):
        report = scan(api, now=NOW, state=state, pacer=Quiet().pacer(), library=True, notify=True)
        assert report.seed is None
        (said,) = [note for note in report.unwritten if "40 boards" in note]
        assert said.startswith("You have 40 boards, the most the dashboard keeps.")
        assert "alpha_universe" in report.tables
        (row,) = api.get("/api/data/alpha_matches/rows")["rows"]
        assert row["matches"] == 1
        assert http.get(BOARDS).json()["value"] == before
        assert sent == ["Up matches on AAA."]


def test_a_scan_writes_the_research_runs_table_but_does_not_report_it_as_a_reading(
    http: TestClient, state: Path, f10
) -> None:
    AlphaEngine().run("trades = []", f10(), "T", "1d")
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert api.get("/api/data/alpha_runs/rows")["nrows"] == 1
    assert "alpha_runs" not in report.tables
    assert not [text for text in report.unwritten if "ledger" in text]


def test_a_scan_with_a_damaged_ledger_says_so_and_still_writes_the_other_tables(
    http: TestClient, state: Path
) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert "alpha_universe" in report.tables
    (sentence,) = [text for text in report.unwritten if "ledger" in text]
    assert "is damaged at line 1" in sentence


def test_a_scan_adds_the_new_day_of_a_followed_idea_and_goes_on_when_another_breaks(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    rows = weekday_rows()
    names = ["ts", "open", "high", "low", "close", "volume"]
    frame = pd.DataFrame(rows[:-1], columns=names).astype({"ts": "int64"})
    before, _ = terminal(http, lambda _s: rows[:-1])
    for name, script in (("Breaks", "assert len(df) < 321; trades = []"), ("Works", "trades = []")):
        made = AlphaEngine().run(script, frame, "AAA", "1d")
        save_idea(name, run=made.stats["alphaRunId"], api=before)
        assert "is followed on paper after 2026-12-04" in follow(name, api=before)
    api, _ = terminal(http, lambda _s: rows)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert 'Follow of "Works": 1 new day written.' in report.unwritten
    (broken,) = [text for text in report.unwritten if '"Breaks"' in text]
    assert "AssertionError" in broken
    assert report.brief_id  # the scan went on to its last step
    assert "1 day followed" in followed()


def test_a_scan_scores_the_open_calls_from_the_library_it_has_just_filled(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    rows = [*weekday_rows()[:-1], [MON, 10.0, 11.0, 9.0, 11.0, 1.0]]
    api, asked = terminal(http, lambda s: 502 if s == "GONE" else rows)
    monkeypatch.setattr(write, "TerminalApi", lambda **_options: api)
    monkeypatch.setattr(api, "close", lambda: None)
    monkeypatch.setattr(clean, "clock", lambda: datetime(2026, 12, 4, 21, tzinfo=UTC))
    for symbol in ("AAA", "GONE"):
        my_call(f"{symbol} higher in 1 day", chance=60)
    asked.clear()
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer(), library=True)
    assert asked.count("AAA") == 1  # the score reads the library, not the terminal again
    assert "1 call scored, 1 open; 1 of 1 were right" in str(my_score())
    (sentence,) = [text for text in report.unwritten if "Notes on GONE" in text]
    assert "stay open" in sentence
    assert report.brief_id  # the scan went on to its last step


def test_a_follow_of_the_edge_hunt_waits_for_the_new_library(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It reads the bars library: before the scan has filled it, the new day is not there."""
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows())
    calls: list[tuple[bool, bool]] = []

    def update(_api: TerminalApi, _pacer: Pacer, hunt: bool) -> list[str]:
        calls.append((hunt, bool(bars_store.index())))
        return ["Said by both.", f"Follows, hunt {hunt}."]

    monkeypatch.setattr(scan_module, "update_follows", update)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer(), library=True)
    assert calls == [(False, False), (True, True)]
    assert {"Follows, hunt False.", "Follows, hunt True."} <= set(report.unwritten)
    assert report.unwritten.count("Said by both.") == 1


def test_a_scan_writes_the_followed_ideas_and_repeats_one_run_without_a_ledger_row(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    rows = weekday_rows()
    names = ["ts", "open", "high", "low", "close", "volume"]
    frame = pd.DataFrame(rows[:-1], columns=names).astype({"ts": "int64"})
    before, _ = terminal(http, lambda _s: rows[:-1])
    made = AlphaEngine().run("trades = []", frame, "AAA", "1d")
    save_idea("Gap fade", run=made.stats["alphaRunId"], api=before)
    follow("Gap fade", api=before)
    ledger = ledger_path().read_bytes()
    api, _ = terminal(http, lambda _s: rows)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    (row,) = api.get("/api/data/alpha_follows/rows")["rows"]
    assert (row["following"], row["n_1_gap_fade"], row["last"]) == (1, 1, 20261207)
    assert "Repeat check: run 1 gave the same figures" in report.unwritten
    assert api.get("/api/data/alpha_repeat/rows")["rows"][0]["same"] == 1
    assert not {"alpha_follows", "alpha_repeat"} & set(report.tables)
    assert ledger_path().read_bytes() == ledger
    unfollow("Gap fade")
    scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    (row,) = api.get("/api/data/alpha_follows/rows")["rows"]
    assert row["following"] == 0
    assert "n_1_gap_fade" not in row


@pytest.fixture()
def in_process(http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api, _ = terminal(http, lambda _s: weekday_rows())
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: api)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(scan_module, "datetime", Frozen)


def test_the_command_prints_what_it_read_and_wrote(
    in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["scan"]) == 0
    out = capsys.readouterr().out
    assert "Read 40 markets." in out
    assert "Wrote alpha_universe: 1 rows, 40 columns, last UTC day 2026-12-07." in out


def test_the_command_prints_why_the_home_board_was_not_added(
    http: TestClient, in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    forty_boards(http)
    assert main(["scan"]) == 0
    assert "You have 40 boards, the most the dashboard keeps." in capsys.readouterr().out


def test_the_seed_command_still_ends_with_the_error_when_there_is_no_room(
    http: TestClient, in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    forty_boards(http)
    assert main(["seed-home"]) == 1
    assert "You have 40 boards, the most the dashboard keeps." in capsys.readouterr().err


def test_the_command_says_plainly_when_the_terminal_does_not_answer(
    state: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(down), base_url="http://127.0.0.1")
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: TerminalApi(client=client))
    assert main(["scan"]) == 1
    err = capsys.readouterr().err
    assert "does not answer" in err
    assert "Traceback" not in err


def test_a_scan_writes_a_data_check_and_skips_a_market_lse_has_no_bars_for(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(
        http, {"AAA": weekday_rows(), "BBB": with_duplicate(weekday_rows()), "CCC": 404}
    )
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    check = report.tables["alpha_data_check"]
    assert (check.rows, check.columns, check.last.isoformat()) == (1, ("aaa", "bbb"), "2026-12-07")
    row = api.get("/api/data/alpha_data_check/rows")["rows"][0]
    assert (row["aaa"], row["bbb"]) == (0.0, 1.0)
    assert len(report.skipped) == 1
    assert report.skipped[0].startswith("CCC: LSE gave no daily bars (")
    assert report.skipped[0].endswith("); left out.")
    assert report.findings == {"BBB": 1}


def test_a_scan_counts_the_bars_of_a_market_that_has_too_few(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market("ANT", "stock"), Market("BEE", "stock")]
    )
    bars = {"ANT": weekday_rows(120), "BEE": weekday_rows(400)}
    api, _ = terminal(http, bars)

    def lines(brief_id: str | None) -> list[str]:
        return [block["text"] for block in api.get(f"/api/notebooks/{brief_id}")["blocks"]]

    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    (row,) = api.get("/api/data/alpha_short_history/rows")["rows"]
    assert (row["time"][:10], row["ant"], row["needed"]) == ("2026-12-07", 120.0, 300.0)
    assert set(row) == {"time", "ant", "needed"}
    assert "ANT: needs 300 bars, has 120." in lines(report.brief_id)
    phone = (state / "briefs" / "brief-2026-12-07.html").read_text(encoding="utf-8")
    assert "<p>ANT: needs 300 bars, has 120.</p>" in phone

    bars["ANT"] = weekday_rows(300)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    (row,) = api.get("/api/data/alpha_short_history/rows")["rows"]
    assert set(row) == {"time", "needed"}
    assert not [line for line in lines(report.brief_id) if line.startswith("ANT: needs")]


def test_a_scan_adds_the_chart_template_and_goes_on_when_it_cannot(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows())
    api_put = api.put

    def refuse(path: str, body: object, *, window: str | None = None) -> object:
        if path == "/api/workspace/layouts":
            raise TerminalApiError("The disk is full.", 507)
        return api_put(path, body, window=window)

    monkeypatch.setattr(api, "put", refuse)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    (note,) = [text for text in report.unwritten if "template" in text]
    assert note == "Chart template ALPHA Classic: not added. The disk is full."
    assert "alpha_things" in report.tables

    monkeypatch.setattr(api, "put", api_put)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert not [text for text in report.unwritten if "template" in text]
    (row,) = api.get("/api/workspace/layouts")["value"]
    assert row["name"] == "ALPHA Classic"


def test_a_scan_writes_the_last_500_rows_of_a_reading_table(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    probe = pd.DataFrame({"x": range(600)}, index=pd.date_range("2025-01-01", periods=600))
    monkeypatch.setattr(scan_module, "READINGS", [lambda _panel, _done: {"alpha_probe": probe}])
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    receipt = report.tables["alpha_probe"]
    assert receipt.rows == 500
    assert receipt.first == probe.index[-500].date()
    assert receipt.last == probe.index[-1].date()


def test_a_reading_gets_the_full_tables_of_the_readings_before_it(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    first = pd.DataFrame({"x": range(600)}, index=pd.date_range("2025-01-01", periods=600))
    seen: dict[str, int] = {}

    def second(panel, done):
        seen["rows"] = len(done["alpha_first"])
        seen["markets"] = len(panel.close.columns)
        return {}

    monkeypatch.setattr(scan_module, "READINGS", [lambda _p, _d: {"alpha_first": first}, second])
    api, _ = terminal(http, lambda _s: weekday_rows())
    scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert seen == {"rows": 600, "markets": 3}


def test_a_scan_with_no_bars_for_any_market_says_so(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: 502)
    with pytest.raises(ScanError) as error:
        scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert str(error.value).startswith("LSE gave no daily bars for any market")


def test_a_scan_stops_when_the_terminal_stops_answering(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    down = httpx.ConnectError("refused", request=httpx.Request("GET", "http://127.0.0.1"))
    api, asked = terminal(http, lambda _s: down)
    with pytest.raises(TerminalApiError) as error:
        scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert error.value.status is None
    assert asked == ["AAA"]


SLOW_ANSWER = httpx.ReadTimeout("slow")
SLOW_SENTENCE = (
    "The terminal is running but did not answer /api/candles in time. Try again in a minute."
)


def test_a_slow_market_is_left_out_with_a_note_and_the_next_one_is_read(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, asked = terminal(http, {"AAA": weekday_rows(), "BBB": SLOW_ANSWER, "CCC": weekday_rows()})
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert asked == ["AAA", "BBB", "CCC"]
    assert report.tables["alpha_data_check"].columns == ("aaa", "ccc")
    (note,) = report.skipped
    assert note.startswith("BBB: ")
    assert SLOW_SENTENCE in note


def test_the_third_slow_market_in_a_row_ends_the_scan(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["S0", "S1", "S2", "S3"]
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in names]
    )
    api, asked = terminal(http, lambda _s: SLOW_ANSWER)
    with pytest.raises(TerminalApiError) as error:
        scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert str(error.value) == SLOW_SENTENCE
    assert asked == ["S0", "S1", "S2"]


@pytest.mark.parametrize("between", [weekday_rows(), 502], ids=["bars", "a refusal"])
def test_an_answer_in_time_starts_the_count_of_slow_markets_again(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch, between: Answer
) -> None:
    answers: dict[str, Answer] = {f"S{n}": SLOW_ANSWER for n in range(5)}
    answers |= {"S2": between, "S5": weekday_rows()}
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in answers]
    )
    api, asked = terminal(http, answers)
    scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert asked == list(answers)


def test_a_scan_writes_the_trend_tables_after_the_data_check(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    names = list(report.tables)
    assert names.index("alpha_trend") > names.index("alpha_data_check")
    assert names.index("alpha_trend_breadth") > names.index("alpha_trend")
    assert report.tables["alpha_trend"].columns == ("aaa", "bbb", "ccc")
    assert report.tables["alpha_trend_breadth"].columns == ("all", "stock")
    assert api.get("/api/data/alpha_trend/rows")["nrows"] == 320


def moving_rows(drift: float, count: int = 640) -> Rows:
    """Completed weekday bars that rise by `drift` a day and swing 1 % each way."""
    days = sessions("2020-01-01", "2026-12-07")[-count:]
    closes = [100 * math.exp(drift * t + 0.01 * (-1) ** t) for t in range(count)]
    return [
        [d.timestamp(), c, c * 1.001, c * 0.999, c, 1.0] for d, c in zip(days, closes, strict=True)
    ]


def made_up_lab(_program: str, payload: dict, _timeout: float) -> dict:
    return {s: {"percentile": 70.0, "likeness": 0.9, "score": 1.0} for s in payload["markets"]}


def test_a_scan_writes_the_momentum_tables_after_the_trend_tables(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(unusual, "run_lab", made_up_lab)
    drifts = {"S0": 0.0005, "S1": 0.001, "S2": 0.0015, "S3": 0.002}
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in drifts]
    )
    api, _ = terminal(http, lambda s: moving_rows(drifts[s]))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    names = list(report.tables)
    assert names.index("alpha_mom_rank") > names.index("alpha_trend_breadth")
    assert names.index("alpha_rev_rank") > names.index("alpha_mom_rank")
    assert names.index("alpha_crash") > names.index("alpha_rev_rank")
    assert report.tables["alpha_mom_rank"].columns == ("s0", "s1", "s2", "s3")
    assert report.unwritten == []
    last = api.get("/api/data/alpha_mom_rank/rows")["rows"][-1]
    assert [last[c] for c in ("s0", "s1", "s2", "s3")] == pytest.approx([0, 100 / 3, 200 / 3, 100])


def test_a_scan_gives_each_table_of_its_readings_a_title(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(unusual, "run_lab", made_up_lab)
    # SPY among them, because the small charts draw only a fixed list.
    drifts = {"SPY": 0.0005, "S1": 0.001, "S2": 0.0015, "S3": 0.002}
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in drifts]
    )
    api, _ = terminal(http, lambda s: moving_rows(drifts[s]))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    titles = {entry["symbol"]: entry["name"] for entry in api.get("/api/data")}
    assert "alpha_small_charts" in report.tables
    raw = [name for name in report.tables if titles[name] in ("", name)]
    assert (report.unwritten, raw) == ([], [])
    assert titles["alpha_mom_rank"] == "Home: momentum rank"
    assert titles["alpha_vol_state"] == "Home: volatility state"


def test_a_scan_with_too_little_history_says_which_readings_it_did_not_write(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert "alpha_trend" in report.tables
    assert not {"alpha_mom_rank", "alpha_rev_rank", "alpha_crash"} & set(report.tables)
    assert [sentence.split(":")[0] for sentence in report.unwritten] == [
        "alpha_mom_rank",
        "alpha_rev_rank",
        "alpha_crash",
        "Unusual shapes",
    ]
    assert "not written" in report.unwritten[0]


def test_a_scan_writes_the_volatility_tables_after_the_momentum_tables(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drifts = {"S0": 0.0005, "S1": 0.001, "S2": 0.0015, "S3": 0.002}
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in drifts]
    )
    api, _ = terminal(http, lambda s: moving_rows(drifts[s]))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    names = list(report.tables)
    assert names.index("alpha_vol_ann") > names.index("alpha_crash")
    assert names.index("alpha_vol_pct") > names.index("alpha_vol_ann")
    assert names.index("alpha_vol_state") > names.index("alpha_vol_pct")
    assert report.tables["alpha_vol_pct"].columns == ("s0", "s1", "s2", "s3")
    last = api.get("/api/data/alpha_vol_state/rows")["rows"][-1]
    assert all(last[c] in (1, 2, 3, 4) for c in ("s0", "s1", "s2", "s3"))


def test_a_scan_writes_the_unusual_tables_from_the_answer_of_the_lab(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    monkeypatch.setattr(unusual, "run_lab", made_up_lab)
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert not [note for note in report.unwritten if note.startswith("Unusual shapes")]
    for name, value in (("alpha_unusual_pct", 70.0), ("alpha_unusual_like", 0.9)):
        (row,) = api.get(f"/api/data/{name}/rows")["rows"]
        assert row["time"].startswith("2026-12-07")
        assert [row[c] for c in ("aaa", "bbb", "ccc")] == [value] * 3


def test_a_scan_without_the_lab_says_so_once_and_writes_the_other_tables(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert {"alpha_trend", "alpha_things"} <= set(report.tables)
    assert not {"alpha_unusual_pct", "alpha_unusual_like"} & set(report.tables)
    assert [note for note in report.unwritten if note.startswith("Unusual shapes")] == [
        "Unusual shapes: tables not written. The lab is not used in this test."
    ]


def test_a_scan_writes_the_things_table_last(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drifts = {"S0": 0.0005, "S1": 0.001, "S2": 0.0015, "S3": 0.002}
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market(s, "stock") for s in drifts]
    )
    api, _ = terminal(http, lambda s: moving_rows(drifts[s]))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert list(report.tables)[-1] == "alpha_things"
    assert scan_module.READINGS[-1].__name__ == "things_tables"
    last = api.get("/api/data/alpha_things/rows")["rows"][-1]
    assert all(last[c] is not None for c in ("s0", "s1", "s2", "s3"))


def test_a_scan_writes_the_daily_brief_after_the_tables(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    pages = [p for p in api.get("/api/notebooks") if p["folder"] != "Learn"]
    assert [(p["id"], p["name"], p["folder"]) for p in pages] == [
        (report.brief_id, "Home brief 2026-12-07", "ALPHA briefs")
    ]


def test_a_scan_can_leave_the_brief_out(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    paths: list[str] = []
    api, _ = terminal(http, lambda _s: weekday_rows(320), paths)
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer(), brief=False)
    assert report.brief_id is None
    assert paths
    assert not [p for p in paths if p.startswith("/api/notebooks")]


def test_a_scan_writes_the_brief_as_a_file_for_the_phone_too(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    long_line = "A saved setup with a long sentence " * 5 + "ends here."
    monkeypatch.setattr(scan_module, "tomorrow_lines", lambda *_a, **_k: [long_line])
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    scan(api, now=NOW, state=state, pacer=Quiet().pacer(), brief=False)
    assert not (state / "briefs").exists()
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    page = (state / "briefs" / "brief-2026-12-07.html").read_text(encoding="utf-8")
    texts = brief_texts(api, report.brief_id)
    assert len(texts) > 5
    assert long_line in texts
    for text in texts:
        assert f">{html.escape(text)}<" in page
    assert not ledger_path().exists()


def test_a_brief_file_that_cannot_be_written_is_a_note(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    state.mkdir()
    (state / "briefs").write_text("a file where the folder should be")
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert report.brief_id
    assert [n for n in report.unwritten if n.startswith("Brief for the phone: ")]


def test_no_brief_asks_the_terminal_nothing_about_notebooks(
    http: TestClient,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths: list[str] = []
    api, _ = terminal(http, lambda _s: weekday_rows(), paths)
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: api)
    assert main(["scan", "--no-brief"]) == 0
    assert paths
    assert not [p for p in paths if p.startswith("/api/notebooks")]
    assert "daily brief" not in capsys.readouterr().out


def test_the_command_says_which_brief_it_wrote(
    in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["scan"]) == 0
    assert "Wrote the daily brief: Home brief 2026-12-07." in capsys.readouterr().out


def test_a_damaged_report_index_leaves_the_brief_out_with_one_note(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    (state / "reports").mkdir(parents=True)
    (state / "reports" / "index.json").write_text("{not json")
    api, _ = terminal(http, lambda _s: weekday_rows(320))
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert "alpha_trend" in report.tables
    assert report.brief_id is None
    # The cards, the guide and six lessons, and no brief.
    assert [page["folder"] for page in api.get("/api/notebooks")] == ["Learn"] * 8
    said = [note for note in report.unwritten if note.startswith("Daily brief: not written. ")]
    assert len(said) == 1
    assert "index.json cannot be used" in said[0]
    assert (state / "briefs" / "brief-2026-12-07.html").is_file()  # it does not need the index


def test_the_command_names_the_second_page_when_the_owner_wrote_on_the_first(
    in_process: None,
    http: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The command closes its client, so each run gets its own to the same terminal.
    rows = weekday_rows()
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: terminal(http, lambda _s: rows)[0])
    assert main(["scan"]) == 0
    api = TerminalApi(client=http)
    (page,) = [p for p in api.get("/api/notebooks") if p["folder"] != "Learn"]
    api.put(f"/api/notebooks/{page['id']}", {"name": page["name"], "blocks": []})
    capsys.readouterr()
    assert main(["scan"]) == 0
    assert "Wrote the daily brief: Home brief 2026-12-07 (page 2)." in capsys.readouterr().out


class Calendar:
    """The `lse` provider for the calendar alone; the fake terminal answers the bars."""

    name = "lse"

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def configured(self) -> bool:
        return True

    def economic_calendar(self, **_asked: object) -> list[dict]:
        return self.rows


def brief_texts(api: TerminalApi, page: str | None) -> list[str]:
    return [block["text"] for block in api.get(f"/api/notebooks/{page}")["blocks"]]


def test_two_scans_keep_the_consensus_and_say_what_came(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    calendar = Calendar()
    http.app.state.registry.register(calendar)
    release = {"id": "r1", "event": "CPI YoY", "datetime": "2026-12-08T13:30:00Z"}
    calendar.rows = [{**release, "consensus": "3.1%", "previous": "3.0%", "actual": None}]
    api, _ = terminal(http, lambda _s: weekday_rows())
    monkeypatch.setattr(clean, "clock", lambda: NOW)
    first = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert "Tue 2026-12-08 13:30 UTC, CPI YoY: consensus 3.1%, previous 3.0%." in brief_texts(
        api, first.brief_id
    )
    kept = (state / "notes" / "journal.jsonl").read_bytes()
    # A second app, because their route keeps a calendar answer for a minute.
    later = TestClient(build_app(), base_url="http://127.0.0.1")
    later.app.state.registry.register(calendar)
    calendar.rows = [{**release, "consensus": "3.0%", "previous": "3.0%", "actual": "3.3%"}]
    api, _ = terminal(later, lambda _s: weekday_rows())
    day_after = NOW + timedelta(days=1)
    monkeypatch.setattr(clean, "clock", lambda: day_after)
    second = scan(api, now=day_after, state=state, pacer=Quiet().pacer())
    assert "CPI YoY: expected 3.1%, came 3.3%, above." in brief_texts(api, second.brief_id)
    assert (state / "notes" / "journal.jsonl").read_bytes() == kept
    assert notes().startswith("The chain is whole")
    assert not ledger_path().exists()


def test_when_the_part_tomorrow_raises_the_brief_is_written_without_it(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)

    def broken(*_args: object, **_more: object) -> list[str]:
        raise ValueError("no such day")

    monkeypatch.setattr(scan_module, "tomorrow_lines", broken)
    api, _ = terminal(http, lambda _s: weekday_rows())
    report = scan(api, now=NOW, state=state, pacer=Quiet().pacer())
    assert "Next trading day" not in " ".join(brief_texts(api, report.brief_id))
    assert (
        "Daily brief: written without the part Next trading day. ValueError: no such day"
        in report.unwritten
    )


def test_the_brief_names_a_finished_research_job_on_one_day_only(
    http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_markets(monkeypatch)
    api, _ = terminal(http, lambda _s: weekday_rows())

    def lines(now: datetime = NOW) -> tuple[list[str], list[str]]:
        report = scan(api, now=now, state=state, pacer=Quiet().pacer())
        return brief_texts(api, report.brief_id), report.unwritten

    before, _ = lines()
    asked = {"theme": "calm stocks", "asset_class": "stock", "horizon": 5, "runs": 1}
    job = agent_files.new_job({**asked, "rounds": None})
    assert lines()[0] == before  # it still runs
    agent_files.write_json(job / "state.json", {"state": "finished", "run": 1, "reason": "x"})
    told = "Research agent: 0 factors on 'calm stocks'. Ask: what did the research agent find?"
    assert lines()[0] == [*before[:-1], told, before[-1]]
    assert lines()[0] == [*before[:-1], told, before[-1]]
    phone = (state / "briefs" / "brief-2026-12-07.html").read_text(encoding="utf-8")
    assert phone.count(html.escape(told)) == 1
    assert told not in lines(NOW + timedelta(days=1))[0]
    (agent_files.root() / "told.json").write_text("not json")
    said, notes = lines()
    assert said == before
    assert [note for note in notes if note.startswith("Research agent: not in the brief. ")]
