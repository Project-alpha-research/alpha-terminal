"""One idea on many markets: the pure helpers, `sweep` with fakes, and `sweep` through the real app.

Seams: `row_from_answer`, `summarise` and `render` are pure; `sweep` is driven with a fake terminal
(`post` records its calls), a fake pacer that counts and a fake clock; one case goes through the
built app so the ledger rows are the engine's own. No case touches the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.bars import DAY_DEFINITION
from alpha_terminal.home.universe import Market, Universe
from alpha_terminal.launcher import build_app
from alpha_terminal.sweep import row_from_answer, summarise, sweep
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

ONE_TRADE = 'trades = [{"entry_i": 2, "exit_i": 5}]'
SUMMARY_KEYS = {
    "markets",
    "tested",
    "errors",
    "gain_after_costs",
    "gain_in_both_parts",
    "flagged",
    "median_return_per_year_pct",
    "median_sharpe",
}


def answer(**changes: float) -> dict:
    """The stats a good run gives (case 1's numbers); `changes` replace single keys."""
    stats = {
        "sharpeRatio": 1.2,
        "totalTrades": 14,
        "maxDrawdownPct": 8.5,
        "extended": {"annualizedReturn": 6.0},
        "alphaCostPct": 0.1,
        "alphaCostsOn": 1,
        "alphaTrialCount": 4,
        "alphaLookaheadFlags": 0,
        "alphaFillsOutsideBar": 0,
        "alphaLeverageFlag": 0,
        "alphaSplitDate": "2022-03-01",
        "alphaEarlierReturnPerYearPct": 9.0,
        "alphaEarlierSharpe": 1.5,
        "alphaEarlierTrades": 8,
        "alphaEarlierMaxDrawdownPct": 7.0,
        "alphaRecentReturnPerYearPct": 2.0,
        "alphaRecentSharpe": 0.4,
        "alphaRecentTrades": 6,
        "alphaRecentMaxDrawdownPct": 8.5,
        "alphaRunId": 3,
    }
    stats.update(changes)
    return {"stats": stats}


def made(ret: float, sharpe: float, earlier: float = 1.0, recent: float = 1.0, **more) -> dict:
    return answer(
        extended={"annualizedReturn": ret},
        sharpeRatio=sharpe,
        alphaEarlierReturnPerYearPct=earlier,
        alphaRecentReturnPerYearPct=recent,
        **more,
    )


class Counter:
    """A pacer that counts, and writes its waits into the log the fake terminal also writes to."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.waits = 0

    def wait(self) -> None:
        self.waits += 1
        self.log.append("wait")


class Fake:
    """A fake terminal. `given` maps a symbol to an answer or an error; others get `answer()`."""

    def __init__(self, given: dict | None = None, *, log: list[str] | None = None) -> None:
        self.given = given or {}
        self.log = log if log is not None else []
        self.calls: list[tuple[str, dict, float | None]] = []
        self.now = 0.0
        self.step = 0.0

    def post(self, path: str, body: dict, *, timeout: float | None = None) -> dict:
        self.log.append("post")
        self.calls.append((path, body, timeout))
        self.now += self.step
        item = self.given.get(body["symbol"], answer())
        if isinstance(item, Exception):
            raise item
        return item

    def clock(self) -> float:
        return self.now


def run(fake: Fake, symbols: str | list[str] | None, script: str = "x", **kwargs) -> dict:
    kwargs.setdefault("pacer", Counter(fake.log))
    return sweep(script, symbols, api=fake, clock=fake.clock, **kwargs)


# --- the row ---------------------------------------------------------------------------------


def test_a_row_carries_the_readings_of_the_answer() -> None:
    row = row_from_answer("SPY", answer())
    assert row["ok"] is True
    assert row["symbol"] == "SPY"
    assert (row["returnPerYearPct"], row["sharpe"], row["trades"]) == (6.0, 1.2, 14)
    assert row["maxDrawdownPct"] == 8.5
    assert row["earlier"] == {
        "returnPerYearPct": 9.0,
        "sharpe": 1.5,
        "trades": 8,
        "maxDrawdownPct": 7.0,
    }
    assert row["recent"] == {
        "returnPerYearPct": 2.0,
        "sharpe": 0.4,
        "trades": 6,
        "maxDrawdownPct": 8.5,
    }
    assert (row["commissionPct"], row["trials"], row["runId"]) == (0.1, 4, 3)
    assert row["splitDate"] == "2022-03-01"
    assert row["flags"] == []


def test_every_flag_is_named_in_its_order() -> None:
    row = row_from_answer(
        "SPY",
        answer(
            alphaLookaheadFlags=2,
            alphaCostsOn=0,
            alphaRunId=0,
            totalTrades=0,
            alphaFillsOutsideBar=1,
            alphaLeverageFlag=1,
        ),
    )
    assert row["flags"] == [
        "look-ahead suspected at 2 cut points",
        "not after costs",
        "not recorded",
        "no trades",
        "fills outside the bar",
        "leverage above 1",
    ]


def test_a_market_with_trades_that_was_not_checked_has_the_flag() -> None:
    def flags(**changes: float) -> list[str]:
        return row_from_answer("SPY", answer(**changes))["flags"]

    assert flags(alphaLookaheadChecked=0, totalTrades=12) == ["not checked for look-ahead"]
    assert flags(alphaLookaheadChecked=8, totalTrades=12) == []
    # Without a trade there is no cut point to check.
    assert flags(alphaLookaheadChecked=0, totalTrades=0) == ["no trades"]


# --- the summary -----------------------------------------------------------------------------


def test_the_summary_holds_counts_and_medians_only() -> None:
    rows = [
        row_from_answer("A", made(10, 1.0, earlier=2, recent=3, alphaCostsOn=1, alphaRunId=1)),
        row_from_answer("B", made(-2, 0.5, earlier=-1, recent=3, alphaCostsOn=1, alphaRunId=1)),
        row_from_answer("C", made(4, -0.2, earlier=2, recent=-3, alphaCostsOn=1, alphaRunId=1)),
        {"ok": False, "symbol": "D", "reason": "x"},
    ]
    summary = summarise(rows, 4)
    assert set(summary) == SUMMARY_KEYS
    assert (summary["markets"], summary["tested"], summary["errors"]) == (4, 3, 1)
    assert summary["gain_after_costs"] == 2
    assert summary["gain_in_both_parts"] == 1
    assert summary["flagged"] == 0
    assert summary["median_return_per_year_pct"] == 4.0
    assert summary["median_sharpe"] == 0.5


def test_a_gain_without_costs_is_not_a_gain_after_costs() -> None:
    rows = [row_from_answer("A", made(10, 1.0, alphaCostsOn=0))]
    summary = summarise(rows, 1)
    assert summary["gain_after_costs"] == 0
    assert summary["flagged"] == 1


def test_the_medians_are_none_when_no_market_was_tested() -> None:
    summary = summarise([{"ok": False, "symbol": "A", "reason": "x"}], 1)
    assert summary["median_return_per_year_pct"] is None
    assert summary["median_sharpe"] is None


# --- sweep with a fake terminal --------------------------------------------------------------


def test_one_market_posts_the_pinned_script_to_the_backtest_route() -> None:
    fake = Fake()
    run(fake, ["AAA"], "# run: SPY 1d\nx", options={"commission_pct": 0})
    [(path, body, _)] = fake.calls
    assert path == "/api/backtest"
    assert (body["provider"], body["engine"], body["limit"], body["timeframe"]) == (
        "lse",
        "python",
        0,
        "1d",
    )
    assert body["symbol"] == "AAA"
    assert body["script"].startswith("# run: AAA 1d\n# run: SPY 1d")
    assert body["options"]["extended_stats"] is True
    assert body["options"]["commission_pct"] == 0


def test_one_market_may_be_a_plain_text() -> None:
    fake = Fake()
    result = run(fake, "COST")
    assert [body["symbol"] for _, body, _ in fake.calls] == ["COST"]
    assert (result["summary"]["markets"], result["left"]) == (1, [])


def test_a_market_the_terminal_refuses_gets_a_row_and_the_others_go_on() -> None:
    fake = Fake({"B": TerminalApiError("candles failed", 502)})
    result = run(fake, ["A", "B", "C"])
    assert [r["symbol"] for r in result["rows"]] == ["A", "B", "C"]
    assert [r["ok"] for r in result["rows"]] == [True, False, True]
    assert "candles failed" in result["rows"][1]["reason"]
    assert result["left"] == []


def test_the_time_budget_stops_the_sweep_and_says_how_to_go_on() -> None:
    fake = Fake()
    fake.step = 30.0
    result = run(fake, list("ABCDE"), seconds=100)
    assert [timeout for *_, timeout in fake.calls] == [95, 65, 35]
    assert result["left"] == ["D", "E"]
    assert "2 of 5 markets are left" in result["text"]
    assert "symbols=['D', 'E'], seconds=100" in result["text"]
    assert result["summary"]["markets"] == 5


def test_no_time_at_all_runs_nothing_and_leaves_every_market() -> None:
    fake = Fake()
    result = run(fake, ["A", "B"], seconds=14)
    assert fake.calls == []
    assert result["left"] == ["A", "B"]


def test_the_pacer_waits_before_each_post() -> None:
    fake = Fake()
    pacer = Counter(fake.log)
    run(fake, ["A", "B", "C"], pacer=pacer)
    assert pacer.waits == 3
    assert fake.log == ["wait", "post"] * 3


def test_without_symbols_the_owners_universe_is_swept(monkeypatch: pytest.MonkeyPatch) -> None:
    universe = Universe(
        (Market("AAA", "etf"), Market("BBB", "etf")), ("CCC: left out for a test.",)
    )
    monkeypatch.setattr(sweep_module, "build_universe", lambda api: universe)
    fake = Fake()
    result = run(fake, None)
    assert [body["symbol"] for _, body, _ in fake.calls] == ["AAA", "BBB"]
    assert "CCC: left out for a test." in result["text"]


def test_a_terminal_that_does_not_answer_stops_the_sweep() -> None:
    fake = Fake({"B": TerminalApiError("does not answer", None)})
    result = run(fake, list("ABCDE"))
    assert len(fake.calls) == 2
    assert [r["symbol"] for r in result["rows"]] == ["A"]
    assert result["left"] == ["B", "C", "D", "E"]
    assert "Stopped at B: does not answer" in result["text"]
    assert "4 of 5 markets are left" in result["text"]


def test_a_connection_that_breaks_at_the_third_market_keeps_the_two_finished_rows() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["symbol"] == "C":
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        return httpx.Response(200, json=answer())

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    result = sweep("x", list("ABCD"), api=TerminalApi(client=client), pacer=Counter([]))
    assert [r["symbol"] for r in result["rows"]] == ["A", "B"]
    assert result["left"] == ["C", "D"]
    assert "Stopped at C: ALPHA Terminal stopped answering during POST" in result["text"]


# --- the text --------------------------------------------------------------------------------


def test_the_text_says_each_fact_once_and_judges_nothing() -> None:
    fake = Fake({"B": made(-3, -0.5), "C": TerminalApiError("the terminal said no", 500)})
    text = run(fake, ["A", "B", "C"])["text"]
    assert text.count("survivors only") == 1
    assert text.count("Each market counts as one try") == 1
    assert text.count("UTC days") == 1
    assert DAY_DEFINITION in text
    for word in ("passed", "failed", "supported", "rejected", "robust", "grade"):
        assert word not in text.lower()


def test_an_intraday_sweep_does_not_say_what_a_daily_bar_is() -> None:
    text = run(Fake(), ["A"], timeframe="1h")["text"]
    assert "UTC days" not in text
    assert "survivors only" in text


def test_the_text_is_a_header_a_line_per_market_and_a_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = Fake({"B": TerminalApiError("x", 400)})
    result = run(fake, ["A", "B"])
    header, good, bad, summary = result["text"].splitlines()[:4]
    for name in ("market", "return/yr", "Sharpe", "trades", "worst fall", "commission", "tries"):
        assert name in header
    for name in ("earlier return/yr", "earlier Sharpe", "recent return/yr", "recent Sharpe"):
        assert name in header
    assert "flags" in header
    for number in ("6.0", "1.2", "14", "8.5", "0.1", "4", "9.0", "1.5", "2.0", "0.4"):
        assert number in good
    assert bad.startswith("B")
    assert bad.endswith("x")
    assert not any(ch.isdigit() for ch in bad)
    for part in ("markets 2", "tested 1", "errors 1"):
        assert part in summary
    assert capsys.readouterr().out == result["text"] + "\n"


def test_small_numbers_keep_the_digits_that_tell_them_apart() -> None:
    fake = Fake({"A": made(6, 0.449, alphaCostPct=0.04, alphaEarlierSharpe=0.351)})
    _, row, summary = run(fake, ["A"])["text"].splitlines()[:3]
    cells = row.split(" | ")
    assert (cells[2], cells[5], cells[8], cells[10]) == ("0.45", "0.04", "0.35", "0.40")
    assert "median Sharpe 0.45." in summary


def test_a_median_of_no_market_has_no_percent_sign() -> None:
    fake = Fake({"A": TerminalApiError("x", 400), "B": TerminalApiError("x", 400)})
    text = run(fake, ["A", "B"])["text"]
    assert "median return/yr none," in text
    assert "none%" not in text
    assert "median return/yr 6.0%," in run(Fake(), ["A"])["text"]


# --- the client ------------------------------------------------------------------------------


def test_post_can_set_the_time_limit_of_one_request() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={})

    api = TerminalApi(
        client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x")
    )
    api.post("/a", {}, timeout=7.0)
    api.post("/a", {})
    assert seen[0]["read"] == 7.0
    assert seen[1]["read"] != 7.0


# --- through the real app --------------------------------------------------------------------


class Bars:
    name = "lse"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        return self.frame


def test_two_markets_through_the_app_are_two_rows_in_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, walk400: pd.DataFrame
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    app = build_app()
    app.state.registry.register(Bars(walk400))
    api = TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))
    result = sweep(ONE_TRADE, ["AAA", "BBB"], api=api, pacer=Counter([]))
    assert [r["ok"] for r in result["rows"]] == [True, True]
    ledger = read_rows()
    assert [row["market"] for row in ledger] == ["AAA|1d", "BBB|1d"]
    assert ledger[0]["script_hash"] == ledger[1]["script_hash"]
    assert [r["runId"] for r in result["rows"]] == [row["run_index"] for row in ledger]
    json.dumps(result)
