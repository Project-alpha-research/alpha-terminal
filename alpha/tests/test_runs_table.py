"""The run ledger as a table on Home: `runs_frame`, `write_runs_table`, its command, its triggers.

Expected values are literals written from the order's column table, never recomputed by the code
under test. The real-terminal cases drive real engine calls and read the table back through the
terminal's own rows route, as the widget does.
"""

from __future__ import annotations

import math
import os
import threading
from datetime import UTC, datetime

import alpha_terminal.engine.runs_table as runs_table
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import (
    MAX_RUNS,
    TABLE,
    refresh_in_background,
    runs_frame,
    write_runs_table,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import kind_words, run_line
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.providers.lse import LseProvider

pytestmark = pytest.mark.usefixtures("state")

S = '# run: AAPL 1d\ntrades = [{"entry_i": 2, "exit_i": 5}]'
WALK = '# run: AAPL 1d\nk = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


NO_COSTS = {"on": None, "pct": None, "from": None, "total": None}


def literal(run_index: int, **fields: object) -> dict:
    row = {
        "run_index": run_index,
        "kind": "run",
        "engine_version": 7,
        "recorded_at": "2026-12-09T14:35:59.123456+00:00",
        "market": "AAPL|1d",
        "bars_from": None,
        "bars_to": None,
        "bar_count": 10,
        "readings": {},
        "costs": NO_COSTS,
        "labels": [],
    }
    return {**row, **fields}


def two_rows() -> list[dict]:
    first = literal(
        1,
        bars_from=1577836800,
        bars_to=1672444800,
        readings={
            "sharpeRatio": 0.8,
            "alphaDeflatedSharpe": 0.41,
            "alphaTrialCount": 3,
            "alphaEarlierSharpe": 0.5,
            "alphaRecentSharpe": 1.4,
        },
        costs={"on": True, "pct": 0.1, "from": "default", "total": 142.0},
    )
    second = literal(
        2,
        kind="walkforward",
        market="BTC/USD|1h",
        readings={"alphaOosSharpe": 1.2, "alphaProbOverfit": 0.3},
    )
    return [first, second]


def column(frame: pd.DataFrame, name: str) -> list[float]:
    return [None if math.isnan(v) else v for v in frame[name].tolist()]


def test_1_two_literal_rows_become_the_columns_of_the_order() -> None:
    frame = runs_frame(two_rows())
    assert list(frame.index) == [pd.Timestamp("2000-01-02"), pd.Timestamp("2000-01-03")]
    expected = {
        "run": [1, 2],
        "kind": [1, 3],
        "version": [7, 7],
        "recorded": [20261209.1435, 20261209.1435],
        "bars_from": [20200101, None],
        "bars_to": [20221231, None],
        "bars": [10, 10],
        "tf_minutes": [1440, 60],
        "sharpe": [0.8, 1.2],
        "dsr": [0.41, None],
        "trials": [3, None],
        "pbo": [None, 0.3],
        "perm_p": [None, None],
        "net": [None, None],
        "costs_on": [1.0, None],
        "cost_pct": [0.1, None],
        "cost_total": [142.0, None],
        "lookahead": [None, None],
        "earlier_sharpe": [0.5, None],
        "recent_sharpe": [1.4, None],
        "error": [None, None],
        "m_AAPL": [1, None],
        "m_BTC/USD": [None, 1],
    }
    assert list(frame.columns) == list(expected)
    for name, values in expected.items():
        assert column(frame, name) == values, name


def test_a_market_with_no_name_is_unknown_and_a_zero_reading_is_kept() -> None:
    row = literal(
        1, market="|1w", readings={"sharpeRatio": 0.0, "alphaLookaheadFlags": 0}, labels=["error"]
    )
    frame = runs_frame([row])
    assert column(frame, "m_unknown") == [1]
    assert column(frame, "tf_minutes") == [10080]
    assert column(frame, "sharpe") == [0.0]
    assert column(frame, "lookahead") == [0]
    assert column(runs_frame([literal(1, market="X|tick")]), "tf_minutes") == [None]


@pytest.mark.parametrize(
    ("readings", "value"),
    [
        ({"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 0}, 0),
        ({"alphaLookaheadChecked": 0, "alphaLookaheadFlags": 0}, -1),
        ({"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 3}, 3),
        ({"alphaLookaheadFlags": 0}, 0),  # a panel test counts its checks under another key
        ({"alphaLookaheadFlags": 2}, 2),
        # Suspected by the price of its fills alone, with the rerun check made or skipped.
        ({"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 0, "alphaBestPriceFlag": 1}, 1),
        ({"alphaLookaheadChecked": 0, "alphaLookaheadFlags": 0, "alphaBestPriceFlag": 1}, 1),
    ],
)
def test_a_run_not_checked_for_look_ahead_is_minus_one(readings: dict, value: int) -> None:
    assert column(runs_frame([literal(1, readings=readings)]), "lookahead") == [value]


@pytest.mark.parametrize(
    ("labels", "readings", "value"),
    [
        (["lookahead-suspected"], {}, 1),  # a row of before the count was kept
        (["costs-off", "lookahead-suspected"], {"sharpeRatio": 1.0}, 1),
        (["lookahead-suspected"], {"alphaLookaheadFlags": 3}, 3),
        (["costs-off"], {}, None),
    ],
)
def test_a_row_with_the_label_and_no_count_is_suspected(
    labels: list[str], readings: dict, value: int | None
) -> None:
    frame = runs_frame([literal(1, labels=labels, readings=readings)])
    assert column(frame, "lookahead") == [value]


@pytest.mark.parametrize(
    ("timeframe", "minutes"),
    [
        *[("1s", 1 / 60), ("30s", 0.5), ("1m", 1), ("5m", 5), ("15m", 15), ("30m", 30)],
        *[("1h", 60), ("4h", 240), ("1d", 1440), ("1w", 10080)],
    ],
)
def test_a_timeframe_of_their_list_gives_its_minutes(timeframe: str, minutes: float) -> None:
    assert timeframe in LseProvider.timeframes
    assert runs_frame([literal(1, market=f"X|{timeframe}")])["tf_minutes"].tolist() == [minutes]


def test_only_tick_of_their_timeframes_gives_no_minutes() -> None:
    frame = runs_frame(
        [literal(n, market=f"X|{t}") for n, t in enumerate(LseProvider.timeframes, start=1)]
    )
    empty = frame["tf_minutes"].isna()
    assert [t for t, none in zip(LseProvider.timeframes, empty, strict=True) if none] == ["tick"]


def test_a_kind_without_a_code_gets_its_own_column(api: TerminalApi) -> None:
    append_row({"kind": "made_up_kind", "market": "SPY|1d"})
    receipt = write_runs_table(api)
    assert "kind" not in receipt.columns
    append_row({"kind": "run", "market": "SPY|1d"})
    write_runs_table(api)
    rows = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert [(r["kind"], r["k_made_up_kind"]) for r in rows] == [(None, 1.0), (1, None)]


def test_a_kind_is_read_as_words_with_or_without_an_entry() -> None:
    kinds = ("made_up_kind", "panel", "stress")
    assert [kind_words(kind) for kind in kinds] == [
        "Made up kind",
        "Many markets at once",
        "Harder look",
    ]
    assert [kind_words(kind) for kind in ("lookalike", "unusual")] == ["Lookalike", "Unusual now"]
    line = run_line(literal(3, kind="panel"), "Last run")
    assert line.startswith("Last run: run 3, Many markets at once, ")


def test_2_only_the_last_500_runs_are_kept() -> None:
    frame = runs_frame([literal(n) for n in range(1, 601)])
    assert len(frame) == MAX_RUNS == 500
    assert frame["run"].iloc[0] == 101
    assert frame["run"].iloc[-1] == 600


def test_3_an_error_row_has_its_flag_and_no_readings() -> None:
    frame = runs_frame([literal(1, labels=["error"])])
    assert column(frame, "error") == [1.0]
    for name in ("sharpe", "costs_on", "bars_from"):
        assert math.isnan(frame[name].iloc[0]), name


def test_4_real_engine_calls_arrive_whole_through_the_terminal(api: TerminalApi, f10) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "AAPL", "1d")
    engine.montecarlo(S, f10(), runs=20, seed=1)
    engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=2, train=0.6)
    receipt = write_runs_table(api)
    assert receipt is not None
    assert receipt.name == TABLE
    assert receipt.rows == 3
    answer = api.get(f"/api/data/{TABLE}/rows")
    names = [f["name"] for f in answer["fields"]]
    assert names[:2] == ["time", "run"]
    assert "m_aapl" in names
    assert [r["run"] for r in answer["rows"]] == [1, 2, 3]
    assert [r["kind"] for r in answer["rows"]] == [1, 2, 3]
    assert [r["m_aapl"] for r in answer["rows"]] == [1, 1, 1]
    assert [r["time"][:10] for r in answer["rows"]] == ["2000-01-02", "2000-01-03", "2000-01-04"]


def test_5_an_empty_ledger_writes_nothing_and_asks_nothing() -> None:
    asked: list[str] = []

    class Silent(TerminalApi):
        def post(self, path, body):  # type: ignore[no-untyped-def]
            asked.append(path)

        def get(self, path, params=None, *, window=None):  # type: ignore[no-untyped-def]
            asked.append(path)

    assert write_runs_table(Silent(client=TestClient(build_app()))) is None
    assert asked == []


def test_6_the_command_says_when_the_terminal_does_not_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text(_one_line())
    assert main(["runs-table", "--url", "http://127.0.0.1:9"]) == 1
    assert "does not answer" in capsys.readouterr().err


def _one_line() -> str:
    import json

    from alpha_terminal.engine.ledger import SCHEMA

    return json.dumps({**literal(1), "schema": SCHEMA}) + "\n"


def test_the_command_says_how_many_runs_it_wrote_or_that_there_are_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], f10
) -> None:
    # The command closes its client, so each call gets a new one on the same real app.
    app = build_app()
    monkeypatch.setattr(
        cli,
        "TerminalApi",
        lambda url: TerminalApi(client=TestClient(app, base_url="http://127.0.0.1")),
    )
    assert main(["runs-table"]) == 0
    assert capsys.readouterr().out == "No research runs in the ledger yet.\n"
    AlphaEngine().run(S, f10(), "AAPL", "1d")
    assert main(["runs-table"]) == 0
    assert capsys.readouterr().out == "Research runs table: 1 runs written.\n"


def join_new(before: set[threading.Thread]) -> None:
    """Wait for the background writes the test started, and no other thread."""
    for thread in set(threading.enumerate()) - before:
        thread.join(timeout=10)


def test_7_without_the_launcher_address_no_thread_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHA_TERMINAL_URL", raising=False)
    before = threading.active_count()
    refresh_in_background()
    assert threading.active_count() == before
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "")
    refresh_in_background()
    assert threading.active_count() == before


def test_8_each_outside_call_starts_one_write_and_an_inner_run_none(
    table_writer: None, monkeypatch: pytest.MonkeyPatch, f10
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    calls: list[str] = []
    monkeypatch.setattr(runs_table, "WAIT_SECONDS", 0)
    monkeypatch.setattr(runs_table, "write_runs_table", lambda api: calls.append("write"))
    before = set(threading.enumerate())
    engine = AlphaEngine()
    engine.run(S, f10(), "AAPL", "1d")
    engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=2, train=0.6)
    join_new(before)
    assert calls == ["write", "write"]


def test_a_failed_background_write_is_logged_and_never_raised(
    table_writer: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, f10
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    before = set(threading.enumerate())
    with caplog.at_level("WARNING", logger="alpha_terminal"):
        result = AlphaEngine().run(S, f10(), "AAPL", "1d")
        join_new(before)
    assert result.stats["totalTrades"] == 1
    assert "does not answer" in caplog.text


def test_9_main_leaves_the_address_of_the_terminal_it_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALPHA_TERMINAL_URL", raising=False)
    monkeypatch.setattr(cli.uvicorn, "run", lambda *a, **k: None)
    assert main(["--no-browser", "--port", "7799"]) == 0
    assert os.environ["ALPHA_TERMINAL_URL"] == "http://127.0.0.1:7799"


def test_9b_a_test_that_sets_nothing_never_sees_the_address_of_an_earlier_one() -> None:
    assert os.environ["ALPHA_TERMINAL_URL"] == "http://127.0.0.1:9"


def test_13_a_damaged_ledger_is_one_sentence_and_no_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    assert main(["runs-table", "--url", "http://127.0.0.1:9"]) == 1
    err = capsys.readouterr().err
    assert "is damaged at line 1" in err
    assert "Traceback" not in err


def test_tested_ideas_gives_the_newest_runs_in_a_text_the_assistant_can_read() -> None:
    for n in range(1, 41):
        paid = {**NO_COSTS, "on": n != 40, "pct": 0.0 if n == 40 else 0.1}
        row = literal(n, readings={"sharpeRatio": n / 10}, costs=paid, script_hash="88ddb99f783f")
        append_row({k: v for k, v in row.items() if k not in ("run_index", "recorded_at")})
    text = runs_table.tested_ideas()
    _, *lines, last = text.splitlines()
    assert [int(line.split(" | ")[0]) for line in lines] == list(range(40, 10, -1))
    today = f"{datetime.now(UTC):%Y-%m-%d}"
    assert lines[0] == (
        f"40 | {today} | rule 88ddb99f | AAPL 1d | Backtest | Sharpe 4.00, not after costs"
    )
    assert lines[1].endswith("| Sharpe 3.90, 0.10% a side")
    assert last == "10 older runs are not shown."
    assert len(text) < 3000
    assert runs_table.tested_ideas(newest=39).endswith(" older runs are not shown.")
    assert runs_table.tested_ideas(newest=1).endswith("\n39 older runs are not shown.")


def test_tested_ideas_names_what_a_run_was_and_what_is_wrong_with_it() -> None:
    assert runs_table.tested_ideas() == (
        "No run is recorded yet. Test an idea first, then ask again."
    )
    rows = [
        literal(1, kind="setup_lab", options={"name": "Gap up " * 9}, readings={}),
        literal(2, kind="walkforward", readings={"alphaOosSharpe": 1.2}),
        literal(3, labels=["error"], error="broken"),
        literal(4, readings={"sharpeRatio": 9.0}, labels=["lookahead-suspected"]),
    ]
    for row in rows:
        append_row(row)
    lines = runs_table.tested_ideas().splitlines()[:0:-1]
    assert "| Gap up Gap up Gap..." in lines[0] and lines[0].endswith("| Setup Lab | no Sharpe")
    assert lines[1].endswith("| Walk-forward | Sharpe 1.20, not after costs")
    assert lines[2].endswith("| ended with an error")
    assert lines[3].endswith("| Sharpe 9.00, not after costs, look-ahead suspected")
    text = "x" * 500
    for _ in range(40):
        append_row(literal(1, options={"name": text}, market=f"{text}|1d", kind=text))
    assert len(runs_table.tested_ideas(newest=44)) < 3000


def test_tested_ideas_tells_a_run_not_checked_for_look_ahead_from_a_checked_one() -> None:
    paid = {**NO_COSTS, "on": True, "pct": 0.1}
    for checked, flags, labels in ((8, 0, []), (0, 0, []), (8, 6, ["lookahead-suspected"])):
        counts = {"alphaLookaheadChecked": checked, "alphaLookaheadFlags": flags}
        readings = {"sharpeRatio": 1.48, **counts}
        append_row(literal(1, readings=readings, costs=paid, labels=labels))
    lines = runs_table.tested_ideas().splitlines()[:0:-1]
    assert [line.split(" | ")[-1] for line in lines] == [
        "Sharpe 1.48, 0.10% a side",
        "Sharpe 1.48, 0.10% a side, not checked for look-ahead",
        "Sharpe 1.48, 0.10% a side, look-ahead suspected",
    ]
