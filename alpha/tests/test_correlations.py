"""`correlations`: which markets move together, on calm days and in a falling market.

The library is written by its own `refresh`. The made-up SPY loses 20% at bar 300, 550 and 800 and
is back at its old level 100 bars later, so by hand: a fall counts from the day after the drop to
the day of the way back, 100 days each, and 699 of the 999 returns are on calm days.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import terminal_api
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.research.bars_store import refresh, stored_bars
from alpha_terminal.research.correlations import correlations
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

BARS = 1000
DAYS = pd.bdate_range(end="2026-12-07", periods=BARS)
CHANCE = "This change cannot be told apart from chance."
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'


def frame(close: np.ndarray, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    prices = {name: close for name in ("open", "high", "low", "close")}
    return pd.DataFrame(prices, index=days).assign(volume=1000.0)


def walk(seed: int, sigma: float = 0.01) -> np.ndarray:
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sigma, BARS)))


def spy(*drops: int) -> np.ndarray:
    level = np.ones(BARS)
    for bar in drops:
        level[bar : bar + 100] = 0.8
    return walk(0, 0.001) * level


def fill(closes: Mapping[str, np.ndarray]) -> None:
    known = {Market(name, "stock"): CleanBars(frame(c), 0, {}) for name, c in closes.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


def three() -> dict[str, np.ndarray]:
    stocks = spy(300, 550, 800)
    return {"SPY": stocks, "TWIN": stocks * 3, "ALONE": walk(1)}


def words(text: str) -> list[list[str]]:
    return [line.split() for line in text.splitlines()]


def test_equal_markets_move_as_one_on_both_kinds_of_days() -> None:
    fill(three())
    result = correlations(["SPY", "TWIN", "ALONE"])
    text = str(result)
    assert "1,000 common days" in text
    assert f"{DAYS[0]:%Y-%m-%d} to 2026-12-07" in text
    assert ["SPY", "and", "TWIN", "1.00", "1.00"] in words(text)
    assert (result.data["calm_days"], result.data["falling_days"]) == (699, 300)
    assert "The 300 falling days come from 3 separate falls. With few falls this range" in text
    # Three ones and two more in nine squares, and nearly nothing in the other four: 9 / 5.
    assert "These 3 markets behave like about 1.8 separate ones on calm days and 1.8 on" in text
    assert "It does not say that one moves the other." in text
    assert "It can be a day of recovery." in text
    assert "extended hours" in text and "survivors only" in text and "ividends" in text
    assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())
    alone = str(correlations(["SPY", "TWIN"]))
    assert "These 2 markets behave like about 1.0 separate ones on calm days and 1.0 on" in alone


def test_a_planted_change_has_a_range_and_a_steady_link_is_not_told_from_chance() -> None:
    stocks = spy(300, 550, 800)
    a, b = (np.random.default_rng(seed).normal(0, 0.01, BARS) for seed in (1, 2))
    falling = np.zeros(BARS, dtype=bool)
    for bar in (301, 551, 801):
        falling[bar : bar + 100] = True
    joined = np.where(falling, 0.8 * a + 0.6 * b, b)
    fill({"SPY": stocks, "A": np.exp(np.cumsum(a)), "B": np.exp(np.cumsum(joined)), "C": walk(3)})
    result = correlations(["A", "B"])
    low, high = result.data["range"]
    assert 0.5 < low < 0.8 < high < 1.0
    assert f"95% range {low:+.2f} to {high:+.2f}" in str(result)
    assert CHANCE not in str(result)
    assert CHANCE in str(correlations(["A", "C"]))


def test_few_falling_days_have_no_range() -> None:
    fill({"SPY": spy(959), "A": walk(1), "B": walk(2)})  # 40 days, 960 to 999
    result = correlations(["A", "B"])
    assert result.data["range"] is None
    assert "Only 40 falling days: no range." in str(result)
    assert "The 40 falling days come from 1 separate fall." in str(result)
    assert "this range" not in str(result)


def test_a_market_that_never_falls_says_so() -> None:
    fill({"SPY": spy(), "A": walk(1), "B": walk(2)})
    text = str(correlations(["A", "B"]))
    assert "Only 0 falling days: no range." in text
    assert "not defined" in text
    assert "nan" not in text


def test_eight_markets_show_the_five_most_and_the_five_least_joined_pairs() -> None:
    names = [f"MARKET{k}" for k in range(8)]
    shared = np.random.default_rng(9).normal(0, 0.01, BARS)
    # The bigger its number, the more of a market's move is its own.
    closes = {
        name: np.exp(np.cumsum(shared + np.random.default_rng(k).normal(0, 0.004 * k, BARS)))
        for k, name in enumerate(names)
    }
    fill({"SPY": spy(300, 550, 800), **closes})
    text = str(correlations(names))
    rows = [line for line in words(text) if line[1:2] == ["and"] and line[0] in names]
    assert len(rows) == 10
    assert [row[0] for row in rows[:1]] == ["MARKET0"] and rows[0][2] == "MARKET1"
    over_all = [float(row[3]) for row in rows]
    assert over_all == sorted(over_all, reverse=True)
    table = pd.DataFrame(closes).pct_change().corr().to_numpy()[np.triu_indices(8, 1)]
    expected = sorted(table, reverse=True)
    assert over_all == pytest.approx([*expected[:5], *expected[-5:]], abs=0.0051)
    assert len(text) < 3000


def test_later_closes_change_no_earlier_kind_of_day() -> None:
    closes = three()
    fill(closes)
    # The third fall is the only one that later closes hold.
    assert correlations(["TWIN", "ALONE"]).data["falls"] == 3
    before = correlations(["TWIN", "ALONE"]).data["fell"]
    changed = closes["SPY"].copy()
    changed[700:] = 1.0
    later = {
        Market(name, "stock"): CleanBars(frame(c), 0, {})
        for name, c in {**closes, "SPY": changed}.items()
    }
    refresh(TerminalApi(), list(later), Pacer(), today=date(2026, 12, 9), known=later)
    after = correlations(["TWIN", "ALONE"]).data["fell"]
    # `fell` begins at the second bar; the day of bar 700 still reads the close of bar 699.
    assert before[:700] == after[:700]
    assert before != after


def test_a_market_that_cannot_be_read_is_named_and_the_others_are_shown() -> None:
    fill(three())
    result = correlations(["SPY", "GONE", "ALONE"])
    assert "Left out: GONE: " in str(result)
    assert ["SPY", "and", "ALONE"] in [line[:3] for line in words(str(result))]
    assert result.data["symbol"] == "SPY+ALONE"


@contextmanager
def counting_server() -> Iterator[tuple[str, list[str]]]:
    """A real local server in the place of the owner's terminal: it keeps each path it is asked."""
    asked: list[str] = []

    class Count(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_error(503)

        def log_message(self, *_args: object) -> None:
            """No line for each request."""

    with HTTPServer(("127.0.0.1", 0), Count) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}", asked
        server.shutdown()


def test_no_bars_are_asked_from_the_terminal_the_owner_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill(three())
    with counting_server() as (url, asked):
        monkeypatch.setattr(terminal_api, "DEFAULT_URL", url)
        text = str(correlations(["SPY", "GONE", "ALONE"]))
    assert "Left out: GONE: " in text
    assert asked == []


def test_without_spy_the_days_have_no_kind_and_the_table_stays() -> None:
    fill({"A": walk(1), "B": walk(2)})
    text = str(correlations(["A", "B"]))
    assert "SPY cannot be read" in text
    assert "A" in text and "separate ones" not in text
    assert "falling days: no range" not in text


@pytest.mark.parametrize(
    "asked", [[], ["SPY"], "SPY", ["SPY", "SPY"], ["SPY", "GONE"], [f"M{k}" for k in range(13)]]
)
def test_too_few_or_too_many_markets_get_one_sentence_and_no_row(asked: list[str]) -> None:
    fill(three())
    text = str(correlations(asked))
    assert "\n" not in text and text.endswith(".")
    assert "12" in text or "GONE" in text
    assert read_rows() == []


def test_markets_without_days_in_common_get_one_sentence_and_no_row() -> None:
    old = pd.bdate_range("2010-01-01", periods=BARS)
    known = {
        Market("SPY", "stock"): CleanBars(frame(walk(1)), 0, {}),
        Market("OLD", "stock"): CleanBars(frame(walk(2), old), 0, {}),
    }
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)
    assert "0 days in common" in str(correlations(["SPY", "OLD"]))
    assert read_rows() == []


def test_one_ledger_row_that_is_no_try() -> None:
    fill(three())
    bars = stored_bars("SPY")
    tries = AlphaEngine().run(HOLD, bars, "SPY", "1d", {}).stats["alphaTrialCount"]
    ledger_path().unlink()
    result = correlations(["SPY", "TWIN"])
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["market"]) == ("market_study", 0, "SPY+TWIN|1d")
    assert row["bar_count"] == 1000
    assert "Recorded as run 1" in str(result)
    assert runs_frame([row])["k_market_study"].tolist() == [1.0]
    assert headline_lines(row)[0] == "Last run: run 1, Market study, SPY+TWIN 1d."
    assert AlphaEngine().run(HOLD, bars, "SPY", "1d", {}).stats["alphaTrialCount"] == tries
    correlations(["SPY", "TWIN"])
    correlations(["SPY", "ALONE"])
    keys = [r["look_key"] for r in read_rows() if r["kind"] == "market_study"]
    assert keys[0] == keys[1] != keys[2]


def test_a_ledger_that_cannot_be_written_still_gives_the_answer() -> None:
    fill(three())
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    text = str(correlations(["SPY", "TWIN"]))
    assert "Not recorded; not in the try count." in text
    assert "Recorded as run" not in text
    assert "1.00" in text
