"""A result on a future says once that the joining of its contracts is not known.

Seams: `clean.contract_note`, a backtest, the seven Setup Lab answers and the ten other calls that
print figures of a future. One made-up market is read under two names, `W05.F` and `W05`, so the
name alone makes the difference. The calls that ask the terminal go through the built app.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.clean import contract_note, contracts_note
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.forecast import forecast
from alpha_terminal.forecast import study as forecast_study
from alpha_terminal.ideas.run import run_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.portfolio_test import portfolio_test
from alpha_terminal.portfolio_test import study as portfolio_study
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.character import character, character_table
from alpha_terminal.research.correlations import correlations
from alpha_terminal.research.two_markets import two_markets
from alpha_terminal.research.volatility_ahead import volatility_ahead
from alpha_terminal.setup_lab import (
    candle_table,
    compare_setup,
    scan_setup,
    setup_lab,
    setup_many,
    take_apart,
    trade_setup,
    when_it_works,
)
from alpha_terminal.setup_lab import load as load_module
from alpha_terminal.shapes.lookalike import lookalike
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata

SAID = "How LSE joins one contract to the next is not known"
SENTENCE = f"{SAID}; a jump at a change of contract can be in these returns."
FILE = "My Data file 'W05.F', a local file and not LSE market data"
FIRST_DAY = "2025-01-01"
LONG_AGO = "2022-06-01"  # 1,300 bars from here end before today


def market(count: int = 475, first: str = FIRST_DAY, seed: int = 5) -> pd.DataFrame:
    """A random walk whose price is raised by 4% every 63 bars, as at a change of contract."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, count)))
    opened = np.r_[100.0, close[:-1]]
    joined = 1.04 ** (np.arange(count) // 63)
    prices = {
        "open": opened * joined,
        "high": np.maximum(opened, close) * joined * 1.004,
        "low": np.minimum(opened, close) * joined * 0.996,
        "close": close * joined,
        "volume": 1000.0,
    }
    ts = pd.date_range(first, periods=count).as_unit("s").asi8
    return pd.DataFrame({"ts": ts, **prices})


def rule(df: pd.DataFrame) -> pd.Series:
    return pd.Series(df.index % 21 == 20, index=df.index)


def fill(classes: Mapping[str, str], count: int = 475) -> None:
    """The bars library with the made-up market under each name, in the class given."""
    frame = market(count).drop(columns="ts")
    frame.index = pd.date_range(FIRST_DAY, periods=count)
    known = {Market(name, group): CleanBars(frame, 0, {}) for name, group in classes.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2045, 1, 1), known=known)


def backtest(bars: pd.DataFrame, symbol: str, source: str = "") -> str:
    script = 'trades = [{"entry_i": 60, "exit_i": 70}]'
    options = {"alpha_data_source": source} if source else {}
    return AlphaEngine().run(script, bars, symbol, "1d", options).stats["alphaNotes"]


def apart(bars: pd.DataFrame, symbol: str) -> str:
    conditions = {"each month": rule, "up": lambda df: df.close > df.open}
    return take_apart(conditions, bars, symbol=symbol).text


ANSWERS: dict[str, Callable[[pd.DataFrame, str], str]] = {
    "backtest": backtest,
    "setup_lab": lambda bars, symbol: setup_lab(bars, rule, symbol=symbol).text,
    "trade_setup": lambda bars, symbol: trade_setup(bars, rule, symbol=symbol).text,
    "take_apart": apart,
    "candle_table": lambda bars, symbol: candle_table(bars, symbol=symbol).text,
    "when_it_works": lambda bars, symbol: when_it_works(bars, rule, symbol=symbol).text,
    "compare_setup": lambda bars, symbol: compare_setup(bars, rule, symbol=symbol).text,
}


@pytest.mark.parametrize("name", ANSWERS)
def test_an_answer_on_a_future_says_it_once(name: str) -> None:
    on_future, on_other = (ANSWERS[name](market(), symbol) for symbol in ("W05.F", "W05"))
    assert on_future.count(SAID) == on_future.count(SENTENCE) == 1
    assert SAID not in on_other
    assert len(on_future) < MAX_TEXT


@pytest.mark.parametrize("name", ANSWERS)
def test_a_file_of_the_owner_gets_no_sentence(name: str) -> None:
    bars = market()
    if name == "backtest":
        assert SAID not in backtest(bars, "W05.F", FILE)
        return
    bars.attrs["note"] = f"Data: {FILE}."  # as `load_bars` writes it
    text = ANSWERS[name](bars, "W05.F")
    assert FILE in text
    assert SAID not in text


@pytest.mark.parametrize(
    ("symbol", "source", "said"),
    [
        ("W05.F", "", True),
        ("w05.f", "", True),
        ("W05.F", "LSE market data (My Data has no dataset named 'W05.F')", True),
        ("W05.F", FILE, False),
        ("W05", "", False),
        ("BTC/USD", "", False),
        ("", "", False),
    ],
)
def test_which_names_get_the_sentence(symbol: str, source: str, said: bool) -> None:
    want = SENTENCE if said else ""
    assert contract_note(symbol, market(), source) == want
    assert contract_note(symbol, None, source) == want


@pytest.mark.parametrize(("group", "said"), [("futures", 1), ("all", 1), ("etf", 0), ("stocks", 0)])
def test_setup_many_says_it_once_when_it_read_a_future(group: str, said: int) -> None:
    fill({"W05.F": "futures", "FUND": "etf", "SHARE": "stock"})
    assert setup_many(rule, group).text.count(SAID) == said


def test_setup_many_says_nothing_of_contracts_without_a_future() -> None:
    fill({"W05": "etf", "SHARE": "stock"})
    assert SAID not in setup_many(rule).text


def test_all_six_classes_of_the_library_fit_in_one_answer() -> None:
    classes = ("stock", "etf", "crypto", "forex", "futures", "commodity")
    fill({f"{group}{n}": group for group in classes for n in range(2)}, 3700)
    result = setup_many(rule, name="n" * 60)
    text = result.text
    assert text.count(SENTENCE) == 1
    assert len(text) < MAX_TEXT
    # Every group and horizon keeps its row and its two parts; what is cut is said and is in .data.
    assert text.count("  diff earlier ") == 12
    assert "So are the random means (mean less diff) and the counts of weeks." in text
    row = result.data["groups"]["futures"]["horizons"][5]
    assert row["random_mean"] is not None
    assert row["weeks"] > 100


def test_no_figure_moves_with_the_sentence() -> None:
    bars, own = market(), market()
    own.attrs["note"] = f"Data: {FILE}."
    said, silent = (setup_lab(b, rule, symbol="W05.F").data for b in (bars, own))
    assert said["horizons"] == silent["horizons"]
    assert [note for note in said["notes"] if note != SENTENCE] == silent["notes"]


# --- the ten other answers -------------------------------------------------------------------

HOLD = 'trades = [{"entry_i": 60, "exit_i": 70}]'
SETUP, SCRIPT = "bounce-after-a-fall", "bitcoin-averages"  # ideas for `setup_lab` and for `sweep`


def library(*names: str, count: int = 483) -> None:
    """These markets alone, which move apart; with 483 bars `rule` is True on the last one."""
    shutil.rmtree(state_dir() / "bars", ignore_errors=True)
    known = {}
    for seed, name in enumerate(names, 5):
        frame = market(count, seed=seed).drop(columns="ts")
        frame.index = pd.date_range(FIRST_DAY, periods=count)
        known[Market(name, "futures" if name.endswith(".F") else "etf")] = CleanBars(frame, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2045, 1, 1), known=known)


class Lse:
    """The made-up LSE: the market under every name but `BAD.F`, which it refuses."""

    name = "lse"

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **_: object) -> pd.DataFrame:
        if symbol == "BAD.F":
            raise RuntimeError("no bars")
        return market(600, seed=sum(symbol.encode()))


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app()
    app.state.registry.register(Lse())
    inside = TestClient(app, base_url="http://127.0.0.1")

    def send(request: httpx.Request) -> httpx.Response:
        got = inside.request(
            request.method, str(request.url), content=request.content, headers=request.headers
        )
        return httpx.Response(got.status_code, content=got.content)

    def api(*_args: object, **_options: object) -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(send), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    for module in (load_module, sweep_module):
        monkeypatch.setattr(module, "TerminalApi", api)


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two programs of the lab: an account that stays as it is, and paths that go nowhere."""

    def account(_program: str, payload: dict, _seconds: float) -> dict:
        days = len(payload["ts"])
        nothing = {"fills": [], "cut": [], "full": [], "empty": [], "highest_exposure": 0.0}
        return {"equity": np.full(days, payload["capital"]), "exposure": np.zeros(days), **nothing}

    def paths(_program: str, payload: dict, _seconds: float) -> dict:
        asked, bars, days = payload["days_asked"], payload["bars"], payload["days"]
        spread = np.linspace(0.9, 1.1, payload["paths"])[:, None] * np.ones(days)
        closes = np.array([bars["close"][at] * spread for at in asked])
        dates = [int(bars["ts"][-1]) + 86400 * (n + 1) for n in range(days)]
        return {"done": asked, "skipped": [], "closes": closes, "dates": dates, "seconds": 1.0}

    monkeypatch.setattr(portfolio_study, "run_lab", account)
    monkeypatch.setattr(forecast_study, "run_lab", paths)


def from_library(call: Callable[[str], object], *more: str, count: int = 483) -> Callable:
    """The answer of a call on the library, which holds the market and `more`."""

    def answer(symbol: str) -> str:
        library(symbol, *more, count=count)
        return str(call(symbol))

    return answer


OTHERS: dict[str, Callable[[str], str]] = {
    "sweep": lambda symbol: sweep(HOLD, [symbol])["text"],
    "portfolio_test": from_library(lambda symbol: portfolio_test(HOLD, [symbol])),
    "run_idea, one market": lambda symbol: run_idea(SETUP, symbol=symbol, version=5),
    "run_idea, its versions": lambda symbol: run_idea(SETUP, symbol=symbol),
    "run_idea, a script": lambda symbol: run_idea(SCRIPT, symbol=symbol),
    "lookalike": lambda symbol: str(lookalike(symbol, df=market())),
    "scan_setup": from_library(lambda _symbol: scan_setup(rule)),
    "two_markets": from_library(lambda symbol: two_markets(symbol, "SPY"), "SPY"),
    "correlations": from_library(lambda symbol: correlations([symbol, "SPY"]), "SPY"),
    "character": from_library(character, count=1300),
    "character_table": from_library(lambda _symbol: character_table(), "SPY", count=1300),
    "volatility_ahead": from_library(volatility_ahead, count=1300),
    "forecast": lambda symbol: str(forecast(symbol, df=market(), weights="fake")),
}


@pytest.mark.usefixtures("state", "terminal", "lab")
@pytest.mark.parametrize("name", OTHERS)
def test_every_other_answer_on_a_future_says_it_once(name: str) -> None:
    on_future, on_other = (OTHERS[name](symbol) for symbol in ("W05.F", "W05"))
    assert on_future.count(SAID) == on_future.count(SENTENCE) == 1
    assert SAID not in on_other
    assert len(on_future) < MAX_TEXT


SEVERAL: dict[str, Callable[[list[str]], object]] = {
    "sweep": lambda names: sweep(HOLD, names)["text"],
    "portfolio_test": lambda names: portfolio_test(HOLD, names),
    "run_idea": lambda names: run_idea(SETUP, symbol=names),
    "run_idea, a script": lambda names: run_idea(SCRIPT, symbol=names),
    "scan_setup": lambda _names: scan_setup(rule),
    "two_markets": lambda names: two_markets(*names[:2]),
    "correlations": correlations,
}


@pytest.mark.usefixtures("state", "terminal", "lab")
@pytest.mark.parametrize("names", [["W05.F", "W05"], ["W05", "W05.F"], ["W05.F", "W06.F", "W07.F"]])
@pytest.mark.parametrize("name", SEVERAL)
def test_several_markets_say_it_once(name: str, names: list[str]) -> None:
    library(*names, "SPY")
    text = str(SEVERAL[name](names))
    assert text.count(SAID) == text.count(SENTENCE) == 1
    assert len(text) < MAX_TEXT


@pytest.mark.usefixtures("state", "terminal")
def test_a_future_without_figures_brings_no_sentence() -> None:
    text = sweep(HOLD, ["W05", "BAD.F"])["text"]
    assert "BAD.F | " in text
    assert SAID not in text


@pytest.mark.usefixtures("state")
def test_a_scan_says_it_only_when_a_future_matches() -> None:
    library("W05", "W05.F")
    first = market(483, seed=5).close.iloc[0]

    def only_w05(df: pd.DataFrame) -> pd.Series:
        return rule(df) & (df.close.iloc[0] == pytest.approx(first))

    found = scan_setup(only_w05)
    assert [match["symbol"] for match in found.data["matches"]] == ["W05"]
    assert SAID not in found.text


@pytest.mark.usefixtures("state")
def test_the_table_says_it_only_for_a_future_it_shows() -> None:
    """30 markets, of which the text shows ten at each end of the order."""
    names = [f"M{n:02}" for n in range(30)]
    library(*names, count=1300)
    order = [one["symbol"] for one in character_table().data["markets"]]
    for at, times in ((15, 0), (0, 1), (-1, 1)):
        library(*(f"{name}.F" if name == order[at] else name for name in names), count=1300)
        text = character_table().text
        assert text.count(f"{order[at]}.F ") == text.count(SAID) == times


@pytest.mark.usefixtures("state", "terminal")
@pytest.mark.parametrize(
    "call",
    [
        lambda name: sweep(HOLD, [name], my_data=True)["text"],
        lambda name: run_idea(SETUP, symbol=name, my_data=True),
        lambda name: lookalike(name, my_data=True),
        lambda name: two_markets(name, "SPY", my_data=[name]),
        lambda name: correlations([name, "SPY"], my_data=[name]),
        lambda name: character(name, my_data=True),
        lambda name: volatility_ahead(name, my_data=True),
    ],
)
def test_a_file_named_like_a_future_gets_no_sentence(call: Callable[[str], object]) -> None:
    rows = market(1300, LONG_AGO).round(5).rename(columns={"ts": "time"})
    userdata.import_csv("W05.F", rows.to_csv(index=False))
    text = str(call("W05.F"))
    assert "Data: My Data file 'W05.F'" in text
    assert SAID not in text


@pytest.mark.usefixtures("state", "lab")
def test_a_portfolio_reads_no_file_so_its_name_brings_no_sentence() -> None:
    rows = market().round(5).rename(columns={"ts": "time"})
    userdata.import_csv("W05.F", rows.to_csv(index=False))
    library("W05")
    text = portfolio_test(HOLD, ["W05", "W05.F"]).text
    assert "Not in the bars library: W05.F." in text
    assert SAID not in text


@pytest.mark.usefixtures("state", "lab")
def test_a_portfolio_keeps_the_sentence_when_notes_are_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library("W05.F")
    notes = [f"Note {n} " + "x" * 200 + "." for n in range(20)]
    monkeypatch.setattr(portfolio_study, "facts", lambda _found, _data: notes)
    text = portfolio_test(HOLD, ["W05.F"]).text
    assert "more notes are in .data['notes']." in text
    assert text.count(SENTENCE) == 1
    assert len(text) < MAX_TEXT


@pytest.mark.usefixtures("state", "terminal")
def test_an_idea_on_many_futures_keeps_the_sentence_when_its_rows_are_cut() -> None:
    text = run_idea(SCRIPT, symbol=[f"{'W' * 60}{n:02}.F" for n in range(20)])
    assert "of the result were cut." in text
    assert text.count(SENTENCE) == 1
    assert len(text) < MAX_TEXT


@pytest.mark.parametrize(
    ("names", "said"),
    [([], ""), (["W05"], ""), (["W05", "W05.F", "W06.F"], SENTENCE)],
)
def test_a_list_of_markets_gets_the_sentence_once(names: list[str], said: str) -> None:
    assert contracts_note(names) == said
