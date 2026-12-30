"""A price jump or a gap in the bars shows on every answer that used these bars.

BADUP has one close of +60% and no bar for 10 days; EDGE has a move of +49%, one of -29% and a hole
of 7 days, all at the limits, so nothing of it may be named. The figures of `BEFORE` were printed by
the calls before they named a fault: a sentence never moves a figure.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.forecast import forecast
from alpha_terminal.forecast import study as forecast_study
from alpha_terminal.ideas import find, run
from alpha_terminal.ideas.know import what_do_we_know
from alpha_terminal.ideas.story import idea_story, story_parts
from alpha_terminal.launcher import build_app
from alpha_terminal.next_check import next_check
from alpha_terminal.options.expected import expected_move
from alpha_terminal.portfolio_test import portfolio_test
from alpha_terminal.portfolio_test import study as portfolio_study
from alpha_terminal.rank_markets import race, rank_markets
from alpha_terminal.rank_markets import study as rank_study
from alpha_terminal.reports.page import idea_document
from alpha_terminal.research import bars_store
from alpha_terminal.research.bars_store import ResearchPanel, load_panel
from alpha_terminal.research.character import character_table
from alpha_terminal.research.pair_trade import pair_trade
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.rank_account import rank_account
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.shapes import find_shape
from alpha_terminal.sweep import row_from_answer, summarise, sweep
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.trade_filter import study as filter_study
from alpha_terminal.trade_filter.study import trade_filter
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
    return hold(held)


def hold(held: dict[str, pd.DataFrame]) -> list[str]:
    """Make these markets the whole library."""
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
    "trade_filter": [0.8979563876389406, 1.2031681426821876],
    "characters": [-1.5759171933491716, -0.6963452509910413],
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


# --- six answers that read bars and named no fault of them ------------------------------------

JUMP_WORDS = "has a one-day move over 50% up or 30% down"
CONTRACTS = "How LSE joins one contract to the next is not known"


def fault_lines_in(text: str) -> list[str]:
    return [line for line in text.splitlines() if "one-day move" in line or "gap over" in line]


def bad_lines(markets: str, more: str = "") -> list[str]:
    """The two lines that name BADUP; `more` is what was open on the day of the jump."""
    return [
        f"{markets} {JUMP_WORDS}: BADUP (+60% on {JUMP_DAY}{more}).",
        f"{markets} has a gap over 7 days: BADUP (10 days, from {FRIDAY}).",
    ]


@pytest.fixture
def idea_bars(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.DataFrame]:
    """The bars that an idea reads, by market; a test may change them."""
    held = {"BADUP": badup(), "EDGE": edge()}
    monkeypatch.setattr(run, "load_bars", lambda symbol, **_: candles(held[symbol]))
    return held


@pytest.mark.parametrize(("true_on", "more"), [(699, ", a match was open"), (599, "")])
def test_the_table_of_an_idea_names_the_bad_market(
    idea_bars: dict[str, pd.DataFrame], true_on: int, more: str
) -> None:
    """The rule is true on a day of large volume, and reads the 20 days after it."""
    idea_bars["BADUP"].loc[DAYS[true_on], "volume"] = 9000.0
    text = find.run_idea("high-volume-premium", symbol=["BADUP", "EDGE"])
    assert fault_lines_in(text) == bad_lines("1 of 2 markets", more)
    # Here the open is the close of the same day, so the entry is after the jump: only the costs.
    [shown] = [line for line in text.splitlines() if line.startswith("BADUP ")]
    assert "-0.20" in shown


def test_an_idea_of_five_versions_names_its_one_market_once(
    idea_bars: dict[str, pd.DataFrame],
) -> None:
    """A fall of 12% ten days before the jump is a match of two versions, and not of the others."""
    text = find.run_idea("bounce-after-a-fall", symbol="BADUP")
    assert fault_lines_in(text) == bad_lines("1 of 1 market")
    idea_bars["BADUP"] = bars({690: -0.12, JUMP_AT: 0.60}, hole=5)
    text = find.run_idea("bounce-after-a-fall", symbol="BADUP")
    assert fault_lines_in(text) == bad_lines("1 of 1 market", ", a match was open")


def test_a_market_without_a_line_in_the_table_is_not_counted(
    idea_bars: dict[str, pd.DataFrame],
) -> None:
    idea_bars["SHORT"] = badup().tail(15)
    text = find.run_idea("bounce-after-a-fall", symbol=["BADUP", "SHORT"])
    assert "No result for SHORT" in text
    assert fault_lines_in(text) == bad_lines("1 of 1 market")
    assert fault_lines_in(find.run_idea("bounce-after-a-fall", symbol="EDGE")) == []


def filter_lab(program: str, payload: dict, timeout: float) -> dict:
    """Every second trade is kept."""
    count = len(payload["gained"])
    kept = np.full(count, np.nan)
    for _, read in payload["folds"]:
        kept[read] = np.array(read) % 2
    return {"kept": kept, "kept_dealt": np.tile(kept, (payload["deals"], 1)), "use": np.ones(13)}


def filtered(held: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch, first: int = 0):
    """`trade_filter` on these markets: a trade of ten days begins on every 13th bar."""
    monkeypatch.setattr(filter_study, "run_lab", filter_lab)
    hold(held)

    def rule(df: pd.DataFrame) -> pd.Series:
        at = pd.Series(np.arange(len(df)))
        return (at % 13 == 0) & (at >= first)

    return trade_filter(rule=rule, stop_atr=None, stop_pct=90.0)


def test_a_trade_filter_names_the_bad_market(monkeypatch: pytest.MonkeyPatch) -> None:
    held = {"EDGE": edge(51), "BADUP": badup(52)}
    got = filtered(held, monkeypatch)
    assert fault_lines_in(got.text) == bad_lines("1 of 2 markets", ", a trade was open")
    assert [f["symbol"] for f in got.data["faults"]["jump"]] == ["BADUP"]
    assert CONTRACTS not in got.text
    figures = [got.data[k]["mean"] for k in ("all", "kept")]
    assert figures == pytest.approx(BEFORE["trade_filter"], rel=1e-9)
    futures = filtered({"GC.F": edge(51), "ES.F": edge(53)}, monkeypatch)
    assert fault_lines_in(futures.text) == [] and futures.text.count(CONTRACTS) == 1
    assert futures.data["faults"] == {"jump": [], "gap": []}


def test_a_trade_that_was_left_out_was_not_open_on_the_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the first 252 bars a trade has no whole row, so the filter does not read it."""
    held = {"EDGE": edge(51), "BADUP": bars({100: 0.60}, seed=52)}
    got = filtered(held, monkeypatch)
    said = f"1 of 2 markets {JUMP_WORDS}: BADUP (+60% on {DAYS[100]:%Y-%m-%d})."
    assert got.data["left_out"] > 0 and fault_lines_in(got.text) == [said]


SHAPE = np.random.default_rng(4).normal(0, 0.02, 20)


def shaped(*starts: int, bad: bool) -> pd.DataFrame:
    """Flat bars, each opened at the close before, with one shape of 20 days at these places."""
    moves = {start + n: move for start in starts for n, move in enumerate(SHAPE)}
    moves |= {JUMP_AT: 0.60} if bad else {}
    frame = bars(moves, hole=5 if bad else 0)
    opened = frame["close"].shift(1).fillna(100.0)
    high, low = (getattr(np, name)(opened, frame["close"]) for name in ("maximum", "minimum"))
    return frame.assign(open=opened, high=high, low=low)


def look(symbol: str, start: int, **more):
    days = (f"{DAYS[at]:%Y-%m-%d}" for at in (start, start + 19))
    return find_shape(symbol, *days, commission_pct=0, **more)


def test_a_shape_search_names_another_market_with_a_find(api: TerminalApi) -> None:
    hold({"EDGE": shaped(600, bad=False), "BADUP": shaped(680, bad=True), "FLAT": bars()})
    got = look("EDGE", 600, top=1, as_page=True, api=api)
    [found] = got.data["finds"]
    # The find ends on the evening before the jump, so its entry is the open of that day.
    assert (found["symbol"], found["to"]) == ("BADUP", int(DAYS[699].timestamp()))
    assert found["after"][5] == pytest.approx(0.60)
    assert got.data["rows"][5]["mean"] == pytest.approx(0.60)
    said = bad_lines("1 of 1 market", ", a find was open")
    assert fault_lines_in(got.text) == said
    assert [f["symbol"] for f in got.data["faults"]["jump"]] == ["BADUP"]
    [page] = api._client.get("/api/notebooks").json()
    blocks = api._client.get(f"/api/notebooks/{page['id']}").json()["blocks"]
    page_text = " ".join(" ".join(block.get("text", "") for block in blocks).split())
    assert all(line in page_text for line in said)


def test_a_find_that_was_over_before_the_jump_was_not_open_then() -> None:
    hold({"EDGE": shaped(600, bad=False), "BADUP": shaped(300, bad=True), "FLAT": bars()})
    assert fault_lines_in(look("EDGE", 600, top=1).text) == bad_lines("1 of 1 market")


def test_the_market_that_was_asked_for_is_not_named_twice() -> None:
    hold({"EDGE": shaped(600, bad=False), "BADUP": shaped(100, 680, bad=True)})
    got = look("BADUP", 680, top=2)
    assert {find["symbol"] for find in got.data["finds"]} == {"BADUP", "EDGE"}
    assert fault_lines_in(got.text) == [
        f"1 one-day move over 50% up or 30% down (largest +60% on {JUMP_DAY}): check that it is a "
        "real price.",
        f"1 gap over 7 days (longest 10 days, from {FRIDAY}).",
    ]
    assert got.data["faults"] == {"jump": [], "gap": []}


def forecast_lab(program: str, payload: dict, timeout: float) -> dict:
    """Every path rises by 1% a day."""
    close, days = payload["bars"]["close"], payload["days"]
    path = 1.01 ** np.arange(1, days + 1)
    closes = [np.tile(close[at] * path, (payload["paths"], 1)) for at in payload["days_asked"]]
    dates = [int(DAYS[-1].timestamp()) + 86400 * n for n in range(1, days + 1)]
    return {"done": payload["days_asked"], "skipped": [], "closes": np.array(closes),
            "dates": dates, "seconds": 1.0}  # fmt: skip


@pytest.mark.parametrize(
    ("before_last", "earlier", "named"),
    [(500, 0, False), (500, 20, True), (13, 0, True), (13, 20, True), (600, 20, False)],
)
def test_a_forecast_names_a_jump_in_the_bars_it_read(
    monkeypatch: pytest.MonkeyPatch, before_last: int, earlier: int, named: bool
) -> None:
    """400 bars for each day; with 20 earlier days the oldest bar is 599 before the last."""
    monkeypatch.setattr(forecast_study, "run_lab", forecast_lab)
    at = len(DAYS) - 1 - before_last
    df = candles(bars({at: 0.60}))
    got = forecast("X", days=10, earlier=earlier, weights="fake", df=df)
    said = (
        f"1 one-day move over 50% up or 30% down (largest +60% on {DAYS[at]:%Y-%m-%d}): check that "
        "it is a real price."
    )
    assert fault_lines_in(got.text) == ([said] if named else [])
    assert got.data["bars_faults"] == ([said] if named else [])
    assert "Day: middle" in got.text.partition(said)[2] if named else True
    assert got.data["range"]["middle"][0] == pytest.approx(161.6)


class Options:
    """The routes of the terminal that `expected_move` asks, with one pair of options or none."""

    def __init__(self, priced: bool) -> None:
        pair = {"strike": 160, "expiry": "2026-06-22", "last_price": 4.0, "iv": 0.3}
        seen = {"last_trade_at": "2026-06-12T17:00:00Z", "updated_at": "2026-06-12T17:30:00Z"}
        kinds = ("call", "put") if priced else ()
        self.rows = [
            {"contract_type": kind, "underlying_price": 160.0, **pair, **seen} for kind in kinds
        ]

    def get(self, path: str, params: dict | None = None) -> list[dict]:
        return self.rows if path == "/api/options/chain" else []


@pytest.mark.parametrize("priced", [True, False])
def test_the_expected_move_names_the_jump_in_the_past_of_the_stock(priced: bool) -> None:
    """Five of the 247 windows of the last 252 bars hold the jump: 300 / 247 = 1.21%."""
    hold({"BADUP": bars({774: 0.60}).tail(300), "EDGE": edge(51)})
    now = datetime(2026, 6, 12, 22, tzinfo=UTC)
    got = expected_move("BADUP", "2026-06-22", api=Options(priced), now=now)
    assert ("priced" in got.data) == priced
    assert got.data["past"]["last_year_windows"] == 247
    assert "Mean size in the last 252 bars: 1.21% (247 windows)." in got.text
    said = (
        f"1 one-day move over 50% up or 30% down (largest +60% on {DAYS[774]:%Y-%m-%d}): check "
        "that it is a real price."
    )
    assert fault_lines_in(got.text) == got.data["past"]["bars_faults"] == [said]
    assert got.text.index("The stock's own past") < got.text.index(said)
    clean = expected_move("EDGE", "2026-06-22", api=Options(priced), now=now)
    assert "The stock's own past" in clean.text and fault_lines_in(clean.text) == []


def test_the_table_of_characters_names_the_bad_market() -> None:
    hold({"EDGE": edge(51), "BADUP": badup(52), "FLAT": bars()})
    got = character_table()
    assert fault_lines_in(got.text) == bad_lines("1 of 2 markets")  # FLAT never moved
    assert [f["symbol"] for f in got.data["faults"]["gap"]] == ["BADUP"]
    strength = {market["symbol"]: market["strength"] for market in got.data["markets"]}
    assert [strength["BADUP"], strength["EDGE"]] == pytest.approx(BEFORE["characters"], rel=1e-9)


# --- a later look at a kept Setup Lab run ----------------------------------------------------

KEPT = (
    "The bars of this run have 1 one-day move over 50% up or 30% down and 1 gap over 7 days: check "
    "that the prices are real."
)


def kept_setup(name: str, frame: pd.DataFrame) -> dict:
    setup_lab(candles(frame), lambda df: df.index % 25 == 3, symbol=name, horizons=(1, 5, 10))
    return read_rows()[-1]


def fault_counts(row: dict) -> list[int]:
    return [row["readings"][key] for key in ("alphaDataJumps", "alphaDataGaps")]


def test_later_looks_at_a_setup_name_the_faults_of_its_bars(api: TerminalApi) -> None:
    row = kept_setup("BADUP", badup())
    assert fault_counts(row) == [1, 1]
    run = row["run_index"]
    for text in (str(next_check(run)), idea_story(str(run), api=api)):
        assert text.count(KEPT) == 1
    # Each line with a figure of the run has it once: the last run, and the idea it belongs to.
    lines = [line for line in what_do_we_know("BADUP").splitlines() if " over 5 bars" in line]
    assert [line.count(KEPT) for line in lines] == [1, 1]


def test_later_looks_at_a_setup_at_the_limits_name_nothing(api: TerminalApi) -> None:
    row = kept_setup("EDGE", edge())
    assert fault_counts(row) == [0, 0]
    run = row["run_index"]
    for text in (str(next_check(run)), what_do_we_know("EDGE"), idea_story(str(run), api=api)):
        assert "one-day move" not in text and "gap over" not in text


def test_an_older_setup_row_without_the_two_counts_has_no_sentence() -> None:
    row = kept_setup("BADUP", badup())
    del row["readings"]["alphaDataJumps"], row["readings"]["alphaDataGaps"]
    older = append_row({k: v for k, v in row.items() if k not in ("run_index", "recorded_at")})
    assert "The bars of this run" not in str(next_check(older["run_index"]))


def test_the_story_of_a_setup_says_each_fault_once() -> None:
    """Its notes name them, so the parts on the data and on the limits do not."""
    run = kept_setup("BADUP", badup())["run_index"]
    said = [item for part in story_parts(str(run)) for item in part.items if isinstance(item, str)]
    text = "\n".join(said).lower()
    assert text.count("over 50% up or 30% down") == 1
    assert text.count("over 7 days") == 1
