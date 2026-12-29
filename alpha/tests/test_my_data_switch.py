"""The owner's own price files, asked for with `my_data=`: one market, many, or a mixed list.

The calls run through the built app, so My Data is their own store. LSE is a made-up provider that
writes down each request for bars. Its RIVER is flat at 100, so a price tells the source.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.signal_parts import signal_parts
from alpha_terminal.ideas.run import run_idea
from alpha_terminal.intraday import load as intraday_load
from alpha_terminal.intraday.report import day_sessions
from alpha_terminal.known_factors import known_factors
from alpha_terminal.launcher import build_app
from alpha_terminal.own_trades.exits import exit_habits
from alpha_terminal.research import bars_store
from alpha_terminal.research.character import character
from alpha_terminal.research.correlations import correlations
from alpha_terminal.research.two_markets import two_markets
from alpha_terminal.research.volatility_ahead import volatility_ahead
from alpha_terminal.setup_lab import load as load_module
from alpha_terminal.shapes import unusual
from alpha_terminal.shapes.lookalike import lookalike
from alpha_terminal.sizing.position import position_size
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.contracts import NotSupported
from lse_terminal.providers import userdata

DAYS = pd.bdate_range("2024-01-01", periods=262)
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
RIVER_LINE = "Data: My Data file 'RIVER', a local file and not LSE market data."
NO_NOPE = "My Data has no price file named NOPE."

pytestmark = pytest.mark.usefixtures("state")


def bars(close: np.ndarray, days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    days = pd.bdate_range("2019-01-01", periods=len(close)) if days is None else days
    prices = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1000.0})


def walk(seed: int, count: int = 1500) -> pd.DataFrame:
    """A random walk from 100. My Data keeps five decimals, so the prices have two."""
    moves = np.random.default_rng(seed).normal(0.0002, 0.01, count - 1)
    return bars(np.round(100 * np.exp(np.r_[0.0, np.cumsum(moves)]), 2))


def put_file(symbol: str, frame: pd.DataFrame) -> None:
    userdata.import_csv(symbol, frame.rename(columns={"ts": "time"}).to_csv(index=False))


class Lse:
    """The made-up LSE: its markets, the requests for bars it got, and who was asked in all."""

    name = "lse"

    def __init__(self) -> None:
        flat = bars(np.full(262, 100.0), DAYS)
        self.markets = {"RIVER": flat, "SPY": flat, "NOPE": flat}
        self.asked: list[str] = []
        self.silent = False

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **_: object) -> pd.DataFrame:
        self.asked.append(symbol)
        if symbol not in self.markets:
            raise NotSupported("LSE provider needs an API key")
        return self.markets[symbol]


@pytest.fixture(autouse=True)
def lse(monkeypatch: pytest.MonkeyPatch) -> Lse:
    """The built app behind every client that a call makes by itself."""
    made = Lse()
    app = build_app()
    app.state.registry.register(made)
    inside = TestClient(app, base_url="http://127.0.0.1")

    def send(request: httpx.Request) -> httpx.Response:
        if made.silent:
            raise httpx.ConnectError("gone", request=request)
        got = inside.request(
            request.method, str(request.url), content=request.content, headers=request.headers
        )
        return httpx.Response(got.status_code, content=got.content)

    def api(*_args: object, **_options: object) -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(send), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    for module in (load_module, sweep_module, intraday_load):
        monkeypatch.setattr(module, "TerminalApi", api)
    made.api = api
    put_file("RIVER", bars(np.linspace(100, 110, 262), DAYS))
    return made


# --- sweep ---------------------------------------------------------------------------------------


def test_a_sweep_reads_the_file_only_when_asked(lse: Lse) -> None:
    """1,000 shares bought at 100 with 0.1% a side; the file ends at 110, LSE's RIVER at 100."""
    text = sweep(HOLD, ["RIVER"], my_data=True)["text"]
    assert lse.asked == []
    assert RIVER_LINE in text.splitlines()
    assert "My Data" not in sweep(HOLD, ["RIVER"])["text"]
    own, other = read_rows()
    assert own["readings"]["netProfit"] == pytest.approx(110_000 - 100 - 110 - 100_000)
    assert own["readings"]["alphaDataSource"].startswith("My Data file 'RIVER'")
    assert other["readings"]["netProfit"] == pytest.approx(-200)


@pytest.mark.parametrize("named", [["RIVER"], "RIVER"])
def test_a_mixed_list_reads_each_market_from_its_own_source(
    lse: Lse, monkeypatch: pytest.MonkeyPatch, named: object
) -> None:
    sent: list[str] = []
    post = TerminalApi.post

    def noted(self: TerminalApi, path: str, body: dict, **more: object) -> dict:
        sent.append(body["provider"])
        return post(self, path, body, **more)

    monkeypatch.setattr(TerminalApi, "post", noted)
    found = sweep(HOLD, ["RIVER", "SPY"], my_data=named)
    assert (sent, lse.asked) == (["userdata", "lse"], ["SPY"])
    assert RIVER_LINE in found["text"].splitlines()
    assert [row["source"][:12] for row in found["rows"]] == ["My Data file", ""]


@pytest.mark.parametrize("kind", ["none", "series"])
def test_a_name_without_a_price_file_is_never_read_from_lse(lse: Lse, kind: str) -> None:
    if kind == "series":
        userdata.import_csv("NOPE", "time,rain\n2021-01-04,1.5\n2021-01-05,2.5\n", kind="series")
    found = sweep(HOLD, ["RIVER", "NOPE"], my_data=True)
    assert f"NOPE | {NO_NOPE}" in found["text"].splitlines()
    assert (len(read_rows()), lse.asked) == (1, [])


def test_a_fault_of_the_script_gets_no_hint() -> None:
    text = sweep("boom()", ["RIVER"])["text"]
    assert "NameError" in text and "My Data" not in text


def test_a_name_that_is_not_among_the_markets_runs_nothing(lse: Lse) -> None:
    text = sweep(HOLD, ["RIVER"], my_data=["RIVR"])["text"]
    assert text == "my_data names RIVR, which is not among the markets of this call."
    assert (lse.asked, read_rows()) == ([], [])


@pytest.mark.parametrize(("frame", "extra"), [("1d", ""), ("1w", "timeframe='1w', ")])
def test_the_hint_stands_once_under_the_summary(lse: Lse, frame: str, extra: str) -> None:
    lse.markets.clear()
    text = sweep(HOLD, ["RIVER", "NOPE"], timeframe=frame)["text"]
    call = f"sweep(script, symbols=['RIVER'], {extra}my_data=True)"
    assert text.count(f"My Data has a file named RIVER: {call} reads it.") == 1
    assert text.count("My Data has") == 1


def test_the_markets_that_are_left_keep_the_switch() -> None:
    put_file("AMBER", bars(np.linspace(100, 110, 262), DAYS))

    def left(symbols: list[str], my_data: object) -> str:
        times = iter([0.0, 0.0, 90.0])
        options = {"my_data": my_data, "seconds": 100, "clock": lambda: next(times)}
        return sweep(HOLD, symbols, **options)["text"]

    assert "symbols=['AMBER'], seconds=100, my_data=True)." in left(["RIVER", "AMBER"], True)
    assert "symbols=['SPY'], seconds=100)." in left(["RIVER", "SPY"], ["RIVER"])
    mixed = left(["RIVER", "AMBER", "SPY"], ["RIVER", "AMBER"])
    assert "symbols=['AMBER', 'SPY'], seconds=100, my_data=['AMBER'])." in mixed


def test_files_without_names_are_asked_for(lse: Lse) -> None:
    text = sweep(HOLD, my_data=True)["text"]
    assert "symbols=" in text and "RIVER" in text and "\n" not in text
    assert lse.asked == []


def test_a_long_file_is_read_without_the_switch(lse: Lse) -> None:
    put_file("RIVER_LONG", bars(np.linspace(100, 110, 262), DAYS))
    assert "My Data file 'RIVER_LONG'" in sweep(HOLD, ["RIVER_LONG"])["text"]
    assert lse.asked == []


# --- run_idea ------------------------------------------------------------------------------------

SETUP, SCRIPT = "bounce-after-a-fall", "bitcoin-averages"


@pytest.mark.parametrize(
    ("idea", "asked", "call"),
    [
        (SETUP, {"symbol": "RIVER", "version": 5}, 'symbol="RIVER", version=5'),
        (SETUP, {"symbol": ["RIVER", "AMBER"]}, 'symbol=["RIVER", "AMBER"]'),
        (SCRIPT, {"symbol": "RIVER"}, 'symbol="RIVER"'),
    ],
)
def test_an_idea_runs_on_files_and_its_hint_names_run_idea(
    lse: Lse, idea: str, asked: dict, call: str
) -> None:
    for seed, name in enumerate(("RIVER", "AMBER")):
        put_file(name, walk(seed, 600))
    text = run_idea(idea, **asked, my_data=True)
    assert "Data: My Data file" in text and "not LSE market data" in text
    assert text.count("Data: My Data") == 1
    rows = read_rows()
    assert rows and lse.asked == []
    assert all(
        (row.get("data_source") or row["readings"]["alphaDataSource"]).startswith("My Data file")
        for row in rows
    )
    lse.markets.clear()
    text = run_idea(idea, **asked)
    assert f': run_idea("{idea}", {call}, my_data=True) reads ' in text
    assert text.count("My Data has") == 1 and "sweep(" not in text and "load_bars(" not in text


@pytest.mark.parametrize(
    ("idea", "asked", "said"),
    [
        (SETUP, {"since": "2000-01-01"}, "long files"),
        (SETUP, {"group": "stocks"}, "bars library"),
        ("cross-sectional-momentum", {}, "bars library"),
        (SETUP, {"symbol": "RIVER", "my_data": ["RIVR"]}, "my_data names RIVR"),
    ],
)
def test_a_way_that_reads_other_bars_says_so_and_runs_nothing(
    idea: str, asked: dict, said: str
) -> None:
    text = run_idea(idea, **{"my_data": True, **asked})
    assert said in text and "\n" not in text
    assert read_rows() == []


# --- one name in every other call ----------------------------------------------------------------


def on_a_run(symbol: str, **more: object) -> object:
    """The parts of a run on LSE's RIVER; only its market part, SPY, has a file or has none."""
    if not read_rows():
        put_file("SPY", walk(3))
        sweep(HOLD, ["RIVER"], my_data=True)
    return known_factors(1, sector="", **more)


def of_trades(symbol: str, **more: object) -> object:
    Path("mine.csv").write_text(
        "time,symbol,side,qty,price\n"
        f"2024-03-04T15:00:00Z,{symbol},buy,1,100\n2024-03-06T15:00:00Z,{symbol},sell,1,101\n"
    )
    return exit_habits("mine.csv", api=load_module.TerminalApi(), **more)


ONE = {
    "character": character,
    "volatility_ahead": volatility_ahead,
    "lookalike": lookalike,
    "signal_parts": signal_parts,
    "day_sessions": day_sessions,
    "position_size": lambda name, **more: position_size(
        10_000, entry=100, stop=95, symbol=name, **more
    ),
    "exit_habits": of_trades,
    "correlations": lambda name, **more: correlations([name, "GONE"], **more),
    "two_markets": lambda name, **more: two_markets("GONE", name, **more),
    "unusual_now": lambda name, **more: unusual.unusual_now(symbols=[name], **more),
    "known_factors": on_a_run,
}
HINTS = {
    "position_size": 'position_size(..., symbol="RIVER", my_data=True)',
    "exit_habits": 'exit_habits("mine.csv", my_data=True)',
    "correlations": 'correlations(["RIVER", "GONE"], my_data=["RIVER"])',
    "two_markets": 'two_markets("GONE", "RIVER", my_data=["RIVER"])',
    "unusual_now": 'unusual_now(symbols=["RIVER"], my_data=True)',
    "known_factors": 'known_factors(1, sector="", my_data=True)',
}


def said_by(call: Callable, name: str, **more: object) -> str:
    """The text of the answer, or of the error where the call raises its sentence."""
    try:
        return str(call(name, **more))
    except (RuntimeError, ValueError) as error:
        return str(error)


@pytest.mark.parametrize("name", ONE)
def test_a_market_that_cannot_be_read_gets_the_whole_call(
    lse: Lse, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    lse.markets.clear()
    text = said_by(ONE[name], "RIVER")
    hint = HINTS.get(name, f'{name}("RIVER", my_data=True)')
    file = "SPY" if name == "known_factors" else "RIVER"
    assert f"My Data has a file named {file}: {hint} reads it." in text
    assert "load_bars(" not in text
    if name != "unusual_now":  # it reads the library alone, so it never asks the terminal
        lse.silent = True
        assert "My Data has" not in said_by(ONE[name], "RIVER")


@pytest.mark.parametrize("name", [name for name in ONE if name != "known_factors"])
def test_a_name_without_a_file_is_told_and_lse_is_not_asked(
    lse: Lse, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    assert NO_NOPE in said_by(ONE[name], "NOPE", my_data=True)
    assert lse.asked == []


def test_spy_beside_the_markets_is_a_file_only_when_a_list_names_it(lse: Lse) -> None:
    for seed, name in enumerate(("RIVER", "AMBER", "SPY")):
        put_file(name, walk(seed))
    del lse.markets["SPY"]
    text = str(correlations(["RIVER", "AMBER"], my_data=True))
    call = 'correlations(["RIVER", "AMBER"], my_data=["RIVER", "AMBER", "SPY"])'
    assert f"My Data has a file named SPY: {call} reads it." in text
    lse.asked.clear()
    text = str(correlations(["RIVER", "AMBER"], my_data=["RIVER", "AMBER", "SPY"]))
    assert "Data: My Data files 'RIVER', 'AMBER', 'SPY', local files and not LSE" in text
    assert "cannot be read" not in text and lse.asked == []


# --- the same figures ----------------------------------------------------------------------------


def put_library(symbol: str, frame: pd.DataFrame) -> None:
    table = frame.set_index(pd.to_datetime(frame["ts"], unit="s"))
    bars_store._write_bars(symbol, table)
    ends = {"first": f"{table.index[0]:%Y-%m-%d}", "last": f"{table.index[-1]:%Y-%m-%d}"}
    row = {"symbol": symbol, "asset_class": "etf", "rows": len(table), "findings": 0, **ends}
    held = {one["symbol"]: one for one in bars_store.index()}
    bars_store._write_index(held | {symbol: row | {"refreshed_at": "2026-12-01"}})


def figures(text: str) -> str:
    """The answer without what must differ: the source, the class that was not known, the run."""
    source = r"Data: My Data .*? market data\."
    of_class = r"(RIVER: )?The market's class .*? were kept\."
    repeat = r"The same (?:test was made before|look as run)[^.]*\.\s*"
    run = r"Recorded as run \d+(?:, counted as[^.]*\.\s*)?"
    text = re.sub(rf"{source}|{of_class}|{repeat}|{run}", "", text)
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


SAME = {
    **{name: ONE[name] for name in ("character", "volatility_ahead", "signal_parts")},
    # Few stretches, because a longer first line of a long text pushes the oldest ones out.
    "lookalike": lambda name, **more: lookalike(name, top=4, **more),
    "correlations": lambda name, **more: correlations([name, "SPY"], **more),
    "two_markets": lambda name, **more: two_markets(name, "SPY", **more),
}


@pytest.mark.parametrize("name", SAME)
def test_a_file_gives_the_figures_of_the_same_bars_in_the_library(lse: Lse, name: str) -> None:
    own, other = walk(1), walk(2)
    put_file("RIVER", own)
    lse.markets["RIVER"] = own
    put_library("RIVER", own)
    put_library("SPY", walk(3))
    wanted = str(SAME[name]("RIVER"))
    assert "My Data" not in wanted
    lse.markets["RIVER"] = other
    put_library("RIVER", other)
    more = {"my_data": ["RIVER"]} if name in ("correlations", "two_markets") else {"my_data": True}
    lse.asked.clear()
    found = str(SAME[name]("RIVER", **more))
    assert RIVER_LINE in found and lse.asked == []
    assert figures(found) == figures(wanted)
    assert figures(str(SAME[name]("RIVER"))) != figures(wanted)


def test_a_file_and_a_market_three_times_as_high_move_together(lse: Lse) -> None:
    own = walk(1)
    put_file("RIVER", own)
    prices = ["open", "high", "low", "close"]
    lse.markets["SPY"] = own.assign(**{name: own[name] * 3 for name in prices})
    found = correlations(["RIVER", "SPY"], my_data=["RIVER"])
    assert found.data["pairs"][0][2] == pytest.approx(1)
    assert RIVER_LINE in found.text.splitlines()
