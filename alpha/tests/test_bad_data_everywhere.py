"""A price jump or a gap in the bars shows on every answer that used these bars.

BADUP has one close of +60% and no bar for 10 days; EDGE has a move of +49%, one of -29% and a hole
of 7 days, all at the limits, so nothing of it may be named. The figures of `BEFORE` were printed by
the calls before they named a fault: a sentence never moves a figure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas import find, run
from alpha_terminal.launcher import build_app
from alpha_terminal.portfolio_test import portfolio_test
from alpha_terminal.portfolio_test import study as portfolio_study
from alpha_terminal.rank_markets import race, rank_markets
from alpha_terminal.rank_markets import study as rank_study
from alpha_terminal.reports.page import idea_document
from alpha_terminal.research import bars_store
from alpha_terminal.research.bars_store import ResearchPanel, load_panel
from alpha_terminal.research.pair_trade import pair_trade
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.rank_account import rank_account
from alpha_terminal.sweep import row_from_answer, summarise, sweep
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

DAYS = pd.bdate_range("2023-01-02", periods=900)  # a Monday
JUMP_AT, LATE_AT = 700, 300
HOLE = 500  # a Monday: the week from it on has no bar
JUMP_DAY = f"{DAYS[JUMP_AT]:%Y-%m-%d}"
FRIDAY = f"{DAYS[HOLE - 1]:%Y-%m-%d}"
JUMP_LINE = "A price jump is a one-day move over 50% up or 30% down."
NOT_DAILY = "These bars are not daily, so they were not checked for price jumps and gaps."
BUY = 'trades = [{"entry_i": 2, "exit_i": 5}]'
PLAIN = [f"M{n:02d}" for n in range(22)]


def bars(
    moves: dict[int, float] | None = None, hole: int = 0, seed: int | None = None, start: int = 0
) -> pd.DataFrame:
    """Weekday bars from 100, with these returns on these days and no bar on `hole` days."""
    returns = np.zeros(len(DAYS))
    if seed is not None:
        returns = np.random.default_rng(seed).normal(0, 0.01, len(DAYS))
    for at, move in (moves or {}).items():
        returns[at] = move
    keep = np.ones(len(DAYS), dtype=bool)
    keep[HOLE : HOLE + hole] = False
    keep[:start] = False
    close = 100 * np.cumprod(1 + returns[keep])
    prices = {name: close for name in ("open", "high", "low", "close")}
    return pd.DataFrame({**prices, "volume": 1000.0}, index=DAYS[keep])


def badup(seed: int | None = None) -> pd.DataFrame:
    return bars({JUMP_AT: 0.60}, hole=5, seed=seed)


def edge(seed: int | None = None) -> pd.DataFrame:
    return bars({200: 0.49, 400: -0.29}, hole=4, seed=seed)


def fill_library(*, bad: bool = True) -> list[str]:
    """22 plain markets, one that begins later, EDGE, and BADUP when `bad`."""
    held = {name: bars(seed=n) for n, name in enumerate(PLAIN)}
    held |= {"LATE": bars(seed=50, start=LATE_AT), "EDGE": edge(51)}
    held |= {"BADUP": badup(52)} if bad else {}
    rows = {}
    for symbol, frame in held.items():
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "asset_class": "stock", "rows": len(frame),
            "first": f"{frame.index[0]:%Y-%m-%d}", "last": f"{frame.index[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)
    return list(held)


def candles(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.reset_index(drop=True)
    out.insert(0, "ts", frame.index.as_unit("s").asi8)
    return out


# --- the sweep, an idea and the page of a script ---------------------------------------------


class Provider:
    name = "lse"
    held = {"BADUP": badup(), "EDGE": edge()}

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        return candles(self.held[symbol])


@pytest.fixture
def api() -> TerminalApi:
    app = build_app()
    app.state.registry.register(Provider())
    return TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))


def flags_of(**stats) -> tuple[list[str], int]:
    clean = {"totalTrades": 3, "alphaRunId": 1, "alphaCostsOn": 1, "alphaLookaheadFlags": 0}
    row = row_from_answer("A", {"stats": {**clean, "alphaLookaheadChecked": 8, **stats}})
    return row["flags"], summarise([row])["flagged"]


def test_a_row_of_a_sweep_counts_the_jumps_and_the_gaps() -> None:
    both = flags_of(alphaDataJumps=1, alphaDataGaps=2)
    assert both == (["1 price jump", "2 gaps over 7 days"], 1)
    other = flags_of(alphaDataJumps=2, alphaDataGaps=1)
    assert other == (["2 price jumps", "1 gap over 7 days"], 1)
    assert flags_of(alphaDataJumps=0, alphaDataGaps=0) == flags_of() == ([], 0)


def check_table(text: str) -> None:
    [bad] = [line for line in text.splitlines() if line.startswith("BADUP | ")]
    [good] = [line for line in text.splitlines() if line.startswith("EDGE | ")]
    assert "1 price jump; 1 gap over 7 days" in bad
    assert "jump" not in good and "gap" not in good
    assert text.count(JUMP_LINE) == 1


def test_a_sweep_and_an_idea_flag_the_bad_market_alone(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_table(sweep(BUY, ["BADUP", "EDGE"], api=api)["text"])
    assert JUMP_LINE not in sweep(BUY, ["EDGE"], api=api)["text"]
    monkeypatch.setattr(run, "sweep", lambda script, **more: sweep(script, api=api, **more))
    check_table(find.run_idea("moving-average-trend", symbol=["BADUP", "EDGE"]))


def runs_table(rows: list[dict]) -> list[str]:
    texts = [block.get("text", "") for block in idea_document("script-1", rows)]
    return next(text for text in texts if text.startswith("Run  ")).splitlines()


def test_the_page_marks_the_older_run_on_the_bad_market(api: TerminalApi) -> None:
    sweep(BUY, ["BADUP", "EDGE"], api=api)
    rows = read_rows()
    header, newest, older = runs_table(rows)
    at = slice(header.index("Bad data"), header.index("Look-ahead"))
    assert (newest[at].strip(), older[at].strip()) == ("", "1 jump, 1 gap")
    del rows[0]["readings"]["alphaDataJumps"], rows[0]["readings"]["alphaDataGaps"]
    header, _, older = runs_table(rows)
    at = slice(header.index("Bad data"), header.index("Look-ahead"))
    assert older[at].strip() == "not checked"


def test_bars_that_are_not_daily_say_once_that_they_were_not_checked() -> None:
    frame = candles(badup())
    assert NOT_DAILY not in AlphaEngine().run(BUY, frame, "T", "1d").stats["alphaNotes"]
    frame["ts"] = frame["ts"].iloc[0] + np.arange(len(frame)) * 4 * 3600
    frame.loc[HOLE:, "ts"] += 10 * 86400
    engine = AlphaEngine()
    for stats in (
        engine.run(BUY, frame, "T", "4h").stats,
        engine.montecarlo(BUY, frame, runs=20, seed=1),
    ):
        assert stats["alphaNotes"].count(NOT_DAILY) == 1
        assert not {"alphaDataJumps", "alphaDataGaps"} & set(stats)


# --- the calls on many markets ---------------------------------------------------------------


def portfolio_lab(program: str, payload: dict, timeout: float) -> dict:
    """Every trade filled with one share, and an account that grows a little each day."""
    ts = payload["ts"]
    fills = [
        {"trade": n, "size": 1.0, "entry_price": t["entry_price"], "exit_price": t["exit_price"],
         "entry_ts": int(ts[t["entry_day"]]), "exit_ts": int(ts[t["exit_day"]]), "pnl": 1.0,
         "commission": 0.1}
        for n, t in enumerate(payload["trades"])
    ]  # fmt: skip
    steps = np.arange(len(ts))
    return {
        "equity": payload["capital"] * (1 + 0.001 * steps + 0.001 * (steps % 2)),
        "exposure": np.full(len(ts), 0.5),
        "fills": fills, "cut": [], "full": [], "empty": [], "highest_exposure": 0.5,
    }  # fmt: skip


def rank_lab(program: str, payload: dict, timeout: float) -> dict:
    shape = payload["bars"]["close"].shape
    scores = np.random.default_rng(0).normal(size=(1 + payload["deals"], *shape))
    scores[:, : payload["folds"][0]["read"][0]] = np.nan
    if program == "rank_models":
        model = {"scores": scores[0], "shuffled": scores[1:], "families": {"volume": 0.1}}
        return {"models": [{"name": name, **model} for name in payload["models"]]}
    today = np.arange(shape[1], dtype=float)
    return {"scores": scores[0], "shuffled": scores[1:], "today": today, "fits": []}


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(portfolio_study, "run_lab", portfolio_lab)
    monkeypatch.setattr(rank_study, "run_lab", rank_lab)
    monkeypatch.setattr(race, "run_lab", rank_lab)


def rise(panel: ResearchPanel) -> pd.DataFrame:
    return panel.close.pct_change(20, fill_method=None)


def trade_over(first: int, last: int) -> str:
    """One trade a market, between these places in the list of all days."""
    a, b = (int(DAYS[at].timestamp()) for at in (first, last))
    return f"trades = [{{'entry_i': int((df.ts < {a}).sum()), 'exit_i': int((df.ts < {b}).sum())}}]"


def of_portfolio(names: list[str]) -> tuple[str, dict, list[float]]:
    got = portfolio_test(trade_over(100, 110), names)
    return got.text, got.data["faults"], [got.data["return_pct"], got.data["hold"]["return_pct"]]


def of_panel(names: list[str]) -> tuple[str, dict, list[float]]:
    got = panel_test(rise, name="rise", panel=load_panel(None, names))
    keys = ("alphaPanelIcMean", "alphaPanelTopReturnPerYearPct")
    return got["text"], got["faults"], [got["readings"][key] for key in keys]


def of_account(names: list[str]) -> tuple[str, dict, list[float]]:
    got = rank_account(rise, name="rise", buy=3, hold=6, symbols=names)
    rule = got.data["rows"]["rule"]
    return got.text, got.data["faults"], [rule["year_pct"], rule["fall_pct"]]


def of_pair(names: list[str]) -> tuple[str, dict, list[float]]:
    got = pair_trade("EDGE", "BADUP" if "BADUP" in names else "M00")
    first = next(iter(got.data["rows"].values()))
    return got.text, got.data["faults"], [first["year_pct"], first["worst_fall_pct"]]


def of_ranking(names: list[str]) -> tuple[str, dict, list[float]]:
    got = rank_markets(symbols=names)
    return got.text, got.data["faults"], [got.data["real"][k]["mean"] for k in ("top", "all")]


def of_race(names: list[str]) -> tuple[str, dict, list[float]]:
    got = rank_markets(symbols=names, models=["linear"])
    line = got.data["lines"]["momentum"]
    return got.text, got.data["faults"], [line[k]["mean"] for k in ("rank_corr", "top_less_all")]


CALLS = {
    "portfolio_test": of_portfolio,
    "panel_test": of_panel,
    "rank_account": of_account,
    "pair_trade": of_pair,
    "rank_markets": of_ranking,
    "race": of_race,
}
BEFORE = {
    "portfolio_test": [89.99999999999999, -9.941525769735637],
    "panel_test": [0.014477279242496637, -5.518021889506153],
    "rank_account": [-1.2651895651081158, 22.812385970759216],
    "pair_trade": [12.277702333392227, 11.852484370645787],
    "rank_markets": [-0.002297768460658251, -0.000777848936194376],
    "race": [-0.007802623732856296, -0.00039758097557756125],
}


@pytest.mark.usefixtures("lab")
@pytest.mark.parametrize("call", CALLS)
def test_a_call_on_many_markets_names_the_bad_one_and_moves_no_figure(call: str) -> None:
    text, faults, figures = CALLS[call](fill_library())
    of = "1 of 2 markets" if call == "pair_trade" else "1 of 25 markets"
    [jump] = [line for line in text.splitlines() if "one-day move" in line]
    [gap] = [line for line in text.splitlines() if "gap over" in line]
    said = f"{of} has a one-day move over 50% up or 30% down: BADUP (+60% on {JUMP_DAY}"
    assert jump.startswith(said)
    assert gap == f"{of} has a gap over 7 days: BADUP (10 days, from {FRIDAY})."
    assert [[f["symbol"] for f in faults[kind]] for kind in ("jump", "gap")] == [["BADUP"]] * 2
    assert figures == pytest.approx(BEFORE[call], rel=1e-9)


@pytest.mark.usefixtures("lab")
@pytest.mark.parametrize("call", CALLS)
def test_markets_at_the_limits_and_one_that_begins_later_get_no_line(call: str) -> None:
    text, faults, _ = CALLS[call](fill_library(bad=False))
    assert "one-day move" not in text and "gap over" not in text
    assert faults == {"jump": [], "gap": []}


@pytest.mark.usefixtures("lab")
@pytest.mark.parametrize(("span", "is_open"), [((695, 705), True), ((100, 110), False)])
def test_a_portfolio_says_when_a_trade_was_open_on_the_jump(
    span: tuple[int, int], is_open: bool
) -> None:
    fill_library()
    text = portfolio_test(trade_over(*span), ["BADUP", "EDGE"]).text
    assert f"BADUP (+60% on {JUMP_DAY}{', a trade was open' if is_open else ''})." in text


@pytest.mark.parametrize(("jump_at", "is_open"), [(300, True), (JUMP_AT, False)])
def test_a_pair_says_when_a_trade_was_open_on_the_jump(jump_at: int, is_open: bool) -> None:
    """A trade is open from 2023-12-21, before day 300; the later jump is what starts the next."""
    fill_library()
    bars_store._write_bars("BADUP", bars({jump_at: 0.60}, hole=5, seed=52))
    text = pair_trade("BADUP", "EDGE").text
    said = f"BADUP (+60% on {DAYS[jump_at]:%Y-%m-%d}{', a trade was open' if is_open else ''})."
    assert said in text


def test_a_coin_beside_stocks_is_judged_on_its_own_days() -> None:
    """+30% on a Saturday and on a Sunday is no one-day move over 50%, though Monday shows 69%."""
    fill_library()
    days = pd.date_range(DAYS[0], DAYS[-1])
    close = pd.Series(100.0, index=days)
    saturday = days[days.day_of_week == 5][50]
    close[close.index >= saturday] *= 1.3
    close[close.index > saturday] *= 1.3
    coin = pd.DataFrame({name: close for name in ("open", "high", "low", "close")})
    bars_store._write_bars("COIN", coin.assign(volume=1.0))
    rows = {row["symbol"]: row for row in bars_store.index()}
    coin_row = {"symbol": "COIN", "asset_class": "crypto", "rows": len(days)}
    bars_store._write_index(rows | {"COIN": rows["M00"] | coin_row})
    got = rank_account(rise, name="rise", buy=1, hold=2, symbols=["COIN", "EDGE", "M00"])
    assert got.data["faults"] == {"jump": [], "gap": []}
    assert pair_trade("COIN", "M00").data["faults"] == {"jump": [], "gap": []}
