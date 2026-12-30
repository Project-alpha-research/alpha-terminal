"""Every look at a run on a future, and each call on a market, says that the joining is not known.

One made-up market is read under two names, `W05.F` and `W05`, so the name alone makes the
difference. It falls by 5% at each 47th bar, as at a change of contract, and by less than 2% on any
other day. The answers of the tests themselves are in `test_contract_note.py`.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.anatomy import trade_anatomy
from alpha_terminal.can_it_see import can_it_see
from alpha_terminal.challenge import challenge
from alpha_terminal.compare_runs import compare
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.follow_health import health
from alpha_terminal.home.signal_parts import signal_parts
from alpha_terminal.how_bad import how_bad
from alpha_terminal.ideas.mix import add_to_mix, mix_ideas
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.together import ideas_together
from alpha_terminal.intraday.entry import entry_timing
from alpha_terminal.intraday.ideas import night_day
from alpha_terminal.intraday.report import day_sessions
from alpha_terminal.known_factors import known_factors
from alpha_terminal.launcher import build_app
from alpha_terminal.learn.explained import explain
from alpha_terminal.luck import luck_check
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.next_check import next_check
from alpha_terminal.rank_markets import race, rank_markets
from alpha_terminal.rank_markets import study as rank_study
from alpha_terminal.real_costs import real_costs
from alpha_terminal.reports.more_numbers import more_numbers
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.pair_trade import pair_trade
from alpha_terminal.return_source import where_from
from alpha_terminal.setup_lab.when_trades import when_trades
from alpha_terminal.shapes import mine_shapes, unusual, unusual_now
from alpha_terminal.sizing import bet_size, compare_sizes, position
from alpha_terminal.sizing.position import position_size
from alpha_terminal.stress import stress
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT
from alpha_terminal.trade_filter import study as filter_study
from alpha_terminal.trade_filter.study import trade_filter
from alpha_terminal.versions import all_versions
from alpha_terminal.why_losing import why_losing
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

SAID = "How LSE joins one contract to the next is not known"
SENTENCE = f"{SAID}; a jump at a change of contract can be in these returns."
FILE = "My Data file 'W05.F', a local file and not LSE market data"
FIRST_DAY = "2020-01-01"
TRADES = """hold = int(params.get("hold", 5))
trades = [{"entry_i": i, "exit_i": i + hold} for i in range(2, len(df) - 12, 7)]"""
NIGHT = datetime(2024, 3, 13, 1, tzinfo=UTC)


def market(count: int = 1500, seed: int = 5) -> pd.DataFrame:
    moves = np.random.default_rng(seed).uniform(-0.012, 0.0126, count)
    moves[46::47] = -0.05
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close) * 1.002, np.minimum(opened, close) * 0.998
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    ts = pd.date_range(FIRST_DAY, periods=count).as_unit("s").asi8
    return pd.DataFrame({"ts": ts, **prices})


def run_on(symbol: str, seed: int = 5, **options: object) -> int:
    given = {"commission_pct": 0.1, **options}
    AlphaEngine().run(TRADES, market(seed=seed), symbol, "1d", given)
    return len(read_rows())


def library(*names: str, count: int = 1500) -> None:
    """These markets, which move apart; a name that ends with `.F` is a future."""
    known = {}
    for seed, name in enumerate(names, 5):
        frame = market(count, seed).drop(columns="ts")
        frame.index = pd.date_range(FIRST_DAY, periods=count)
        known[Market(name, "futures" if name.endswith(".F") else "etf")] = CleanBars(frame, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2045, 1, 1), known=known)


def check(text: str, times: int) -> None:
    assert text.count(SAID) == text.count(SENTENCE) == times
    assert len(text) < MAX_TEXT


# --- the looks at one kept run ---------------------------------------------------------------


def filter_lab(_program: str, payload: dict, _timeout: float) -> dict:
    read = np.concatenate([part for _, part in payload["folds"]])
    kept = np.full(len(payload["gained"]), np.nan)
    kept[read] = np.arange(len(read)) % 2
    dealt = np.full((payload["deals"], len(kept)), np.nan)
    dealt[:, read] = np.arange(len(read)) % 3 > 0
    return {"chance": kept, "kept": kept, "kept_dealt": dealt, "use": np.arange(13, 0, -1) / 100}


class Hours:
    """The terminal's candle route: half hours of three New York days, flat at 100."""

    def __init__(self) -> None:
        days = ("2024-03-07", "2024-03-08", "2024-03-11")
        at = [
            pd.date_range(f"{day} 04:00", f"{day} 20:00", freq="30min", tz="America/New_York")[:-1]
            for day in days
        ]
        ts = [int(one.timestamp()) for day in at for one in day]
        prices = dict.fromkeys(("open", "high", "low", "close"), 100.0)
        self.bars = pd.DataFrame({"ts": ts, **prices, "volume": 1.0})

    def get(self, _path: str, params: dict) -> dict:
        page = self.bars[self.bars["ts"] >= params["start"]].head(params["limit"])
        return {"candles": page.to_numpy().tolist()}


def entry_look(run: int) -> object:
    return entry_timing(run, api=Hours(), now=NIGHT)


LOOKS: dict[str, Callable[[int], object]] = {
    "how_bad": how_bad,
    "why_losing": why_losing,
    "real_costs": real_costs,
    "luck_check": luck_check,
    "trade_anatomy": trade_anatomy,
    "when_trades": when_trades,
    "where_from": where_from,
    "trade_filter": trade_filter,
    "compare_sizes": compare_sizes,
    "more_numbers": more_numbers,
    "show_result": show_result,
    "entry_timing": entry_look,
    "challenge": lambda run: challenge(
        run, {"account": 1e4, "target": 1e3, "max_loss": 1e3, "trailing": False, "fee": 100}
    ),
    "all_versions": lambda run: all_versions(run, {"hold": [3, 5, 8]}),
    "stress": stress,
    "bet_size": bet_size,
    "can_it_see": can_it_see,
    "next_check": next_check,
    "explain": lambda run: explain("sharpe", run),
}


@pytest.mark.parametrize("look", LOOKS)
def test_a_look_at_a_run_on_a_future_says_it_once(
    look: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(filter_study, "run_lab", filter_lab)
    on_future, on_other = (str(LOOKS[look](run_on(symbol))) for symbol in ("W05.F", "W05"))
    check(on_future, 1)
    assert SAID not in on_other


def test_known_factors_says_it_once() -> None:
    library("SPY", "W05")
    on_future, on_other = (
        str(known_factors(run_on(symbol), sector="")) for symbol in ("W05.F", "W05")
    )
    check(on_future, 1)
    assert SAID not in on_other


@pytest.mark.parametrize("look", [how_bad, stress, bet_size, show_result])
def test_a_run_on_a_file_named_like_a_future_gets_no_sentence(look: Callable) -> None:
    text = str(look(run_on("W05.F", alpha_data_source=FILE)))
    assert "W05.F" in text
    assert SAID not in text


# --- the looks at several runs ---------------------------------------------------------------

TOGETHER: dict[str, Callable[[list[int]], object]] = {
    "compare": lambda runs: compare(*runs),
    "ideas_together": ideas_together,
    "mix_ideas": lambda runs: mix_ideas(runs=runs),
    "add_to_mix": lambda runs: add_to_mix(runs[1], to=runs[0]),
}


@pytest.mark.parametrize("call", TOGETHER)
@pytest.mark.parametrize(
    ("names", "times"),
    [(("W05.F", "W05"), 1), (("W05", "W05.F"), 1), (("W05.F", "W06.F"), 1), (("W05", "W06"), 0)],
)
def test_several_runs_say_it_once(call: str, names: tuple[str, str], times: int) -> None:
    runs = [run_on(name, seed) for seed, name in enumerate(names, 5)]
    check(str(TOGETHER[call](runs)), times)


@pytest.mark.parametrize(("second", "times"), [("W06.F", 1), ("W06", 0)])
def test_a_kept_pair_with_a_future_says_it_beside_a_run(second: str, times: int) -> None:
    """The row of a pair names both markets, and the future may stand first."""
    library(second, "XLK")
    pair_trade(second, "XLK")
    pair = len(read_rows())
    check(str(ideas_together([pair, run_on("W05")])), times)


class Lse:
    """The provider: the first `shown` bars of the market, under any name."""

    name, shown = "lse", 300

    def configured(self) -> bool:
        return True

    def candles(self, _symbol: str, _timeframe: str, **_: object) -> pd.DataFrame:
        return market().iloc[: self.shown]


@pytest.mark.parametrize(("symbol", "times"), [("W05.F", 1), ("W05", 0)])
def test_ideas_followed_on_paper_say_it_once(symbol: str, times: int) -> None:
    app, bars = build_app(), Lse()
    app.state.registry.register(bars)
    client = TestClient(app, base_url="http://127.0.0.1")
    api = TerminalApi(client=client)
    hold = "trades = [{'entry_i': 1, 'exit_i': len(df) - 1}]"
    for name, script in (("one", hold), ("two", TRADES)):
        asked = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": script}
        client.post("/api/backtest", json={**asked, "options": {"commission_pct": 0.1}})
        save_idea(name, run=len(read_rows()), api=api)
        follow(name, api=api)
    bars.shown += 40
    update_follows(api)
    check(str(why_losing("one", api=api)), times)
    check(str(health("one", api=api)), times)
    check(str(ideas_together(paper=True)), times)


# --- the calls on a market or a group --------------------------------------------------------


def of_size(symbol: str) -> object:
    return position_size(5000, entry=100, stop=96, symbol=symbol)


@pytest.mark.parametrize("call", [signal_parts, of_size])
def test_a_call_on_the_daily_bars_says_it_once(
    call: Callable[[str], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = market()
    bars.attrs["note"] = ""
    for module in (sys.modules["alpha_terminal.home.signal_parts"], position):
        monkeypatch.setattr(module, "load_bars", lambda _symbol, **_: bars)
    check(str(call("W05.F")), 1)
    check(str(call("W05")), 0)
    bars.attrs["note"] = f"Data: {FILE}."
    check(str(call("W05.F")), 0)


def test_the_worst_fall_of_a_future_is_a_change_of_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(position, "load_bars", lambda _symbol, **_: market())
    text = str(of_size("W05.F"))
    assert "Worst one-day fall of W05.F, close to close: 5.00% on " in text
    check(text, 1)


@pytest.mark.parametrize("call", [night_day, day_sessions])
def test_a_call_on_the_hours_says_it_once(call: Callable) -> None:
    check(str(call("W05.F", api=Hours(), now=NIGHT)), 1)
    check(str(call("W05", api=Hours(), now=NIGHT)), 0)


def test_the_sessions_of_a_file_named_like_a_future_get_no_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def from_file(*_: object, **__: object) -> pd.DataFrame:
        bars = Hours().bars
        bars.attrs["note"] = f"30m bars. Data: {FILE}."
        return bars

    report = sys.modules["alpha_terminal.intraday.report"]
    monkeypatch.setattr(report, "load_intraday", from_file)
    text = str(day_sessions("W05.F", my_data=True, now=NIGHT))
    assert "3 whole sessions" in text
    check(text, 0)


def test_unusual_now_says_it_when_it_shows_a_future(monkeypatch: pytest.MonkeyPatch) -> None:
    def lab(_program: str, payload: dict, _timeout: float) -> dict:
        found = {"percentile": 50.0, "likeness": 0.5, "score": 1.0}
        return dict.fromkeys(payload["markets"], found)

    monkeypatch.setattr(unusual, "run_lab", lab)
    library("W05.F", "W05")
    check(str(unusual_now(symbols=["W05", "W05.F"])), 1)
    check(str(unusual_now(symbols=["W05"])), 0)


def test_mined_shapes_say_it_for_the_class_and_for_all_markets() -> None:
    library(*(f"W{n:02}.F" for n in range(8)), "W05", "W06", "W07", "W08")
    check(str(mine_shapes("futures")), 1)
    check(str(mine_shapes("all")), 1)
    check(str(mine_shapes("etf")), 0)


def rank_lab(program: str, payload: dict, _timeout: float) -> dict:
    shape = payload["bars"]["close"].shape
    scores = np.random.default_rng(0).normal(size=(1 + payload["deals"], *shape))
    scores[:, : payload["folds"][0]["read"][0]] = np.nan
    if program == "rank_models":
        model = {"scores": scores[0], "shuffled": scores[1:], "families": {"volume": 0.1}}
        return {"models": [{"name": name, **model} for name in payload["models"]]}
    today = np.arange(shape[1], dtype=float)
    return {"scores": scores[0], "shuffled": scores[1:], "today": today, "fits": []}


@pytest.mark.parametrize("models", [None, ["linear"]])
def test_a_ranking_with_a_future_says_it_once(
    models: list[str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in (rank_study, race):
        monkeypatch.setattr(module, "run_lab", rank_lab)
    futures, funds = ([f"W{n:02}{end}" for n in range(20)] for end in (".F", ""))
    library(*futures, *funds)
    check(str(rank_markets(models=models, asset_class="futures")), 1)
    check(str(rank_markets(models=models, asset_class="etf")), 0)
    check(str(rank_markets(models=models, asset_class=None)), 1)
    check(str(rank_markets(models=models, symbols=[*funds, futures[0]])), 1)
    check(str(rank_markets(models=models, symbols=funds)), 0)
