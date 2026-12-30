"""Every Setup Lab answer names a bad price and a hole in its bars, and how many bars met the rule.

One made-up market is read by all eight answers, once with two planted faults and once without. The
pinned means were printed before the answers named the faults: a sentence never moves a figure.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import (
    compare_setup,
    event_days,
    scan_setup,
    setup_lab,
    setup_many,
    take_apart,
    trade_setup,
    when_it_works,
)
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT

pytestmark = pytest.mark.usefixtures("state")

BARS = 1400
SETUP_VOLUME = 7.0
MATCHES = range(19, BARS, 30)  # the last one is the last bar
JUMP = 1221  # the second bar after the match on bar 1219
CUT = 606  # the first of the six bars cut out
END = "2026-12-24"


def market(faults: bool = True, *, jump: float = 1.6, seed: int = 1) -> pd.DataFrame:
    """1,400 weekday bars; the volume marks the bars of the made-up setup."""
    days = pd.bdate_range(end=END, periods=BARS + 6 if faults else BARS)
    if faults:
        days = days.delete(range(CUT, CUT + 6))
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.005, BARS)))
    if faults:
        close[JUMP:] *= jump * close[JUMP - 1] / close[JUMP]
    opened = np.r_[100.0, close[:-1]]
    volume = np.full(BARS, 1000.0)
    volume[list(MATCHES)] = SETUP_VOLUME
    return pd.DataFrame(
        {
            "open": opened,
            "high": np.maximum(opened, close) * 1.001,
            "low": np.minimum(opened, close) * 0.999,
            "close": close,
            "volume": volume,
        },
        index=days,
    )


def candles(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.reset_index(drop=True)
    out.insert(0, "ts", frame.index.as_unit("s").asi8)
    return out


def rule(df: pd.DataFrame) -> pd.Series:
    return df.volume == SETUP_VOLUME


def at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


def fill(frames: Mapping[str, pd.DataFrame]) -> None:
    known = {Market(symbol, "stock"): CleanBars(frame, 0, {}) for symbol, frame in frames.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 25), known=known)


def around_releases(frame: pd.DataFrame):
    """`event_days` with a release on the day after each match."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[{"symbol": "SPY", "category": "ETFs"}])
        if request.url.path == "/api/economic-calendar":
            row = {"event": "Made Up Release", "region": "US"}
            days = [frame.index[bar + 1] for bar in MATCHES if bar + 1 < BARS]
            return httpx.Response(
                200, json=[row | {"datetime": f"{day:%Y-%m-%d}T18:00:00Z"} for day in days]
            )
        return httpx.Response(200, json={"candles": candles(frame).to_numpy().tolist()})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    now = datetime(2026, 12, 25, 12, tzinfo=UTC)
    return event_days("SPY", "made up", api=TerminalApi(client=client), now=now)


def from_library(ask):
    def asked(frame: pd.DataFrame):
        fill({"SPY": frame})
        return ask(rule)

    return asked


ANSWERS = {
    "setup_lab": lambda f: setup_lab(candles(f), rule, symbol="SPY"),
    "trade_setup": lambda f: trade_setup(candles(f), rule, symbol="SPY"),
    "take_apart": lambda f: take_apart({"low volume": rule}, candles(f), symbol="SPY"),
    "event_days": around_releases,
    "when_it_works": lambda f: when_it_works(candles(f), rule, symbol="SPY"),
    "compare_setup": lambda f: compare_setup(candles(f), rule, symbol="SPY", seconds=0),
    "setup_many": from_library(setup_many),
    "scan_setup": from_library(scan_setup),
}
JUMP_DAY, GAP_DAY = "2026-04-20", "2023-11-30"


@pytest.mark.parametrize("name", ANSWERS)
def test_every_answer_names_the_bad_price_and_the_hole(name: str) -> None:
    faulty = ANSWERS[name](market()).text
    for words in ("+60%", JUMP_DAY, "gap over 7 days", GAP_DAY, "was open"):
        assert words in faulty
    assert len(faulty) < MAX_TEXT


@pytest.mark.parametrize("name", ANSWERS)
def test_no_answer_names_a_fault_that_is_not_there(name: str) -> None:
    clean = ANSWERS[name](market(faults=False)).text
    for words in ("+60%", JUMP_DAY, "gap over 7 days", GAP_DAY):
        assert words not in clean


def test_naming_the_faults_moves_no_mean() -> None:
    found = {
        name: ANSWERS[name](market()).data
        for name in ("when_it_works", "compare_setup", "setup_many", "scan_setup")
    }
    five, twenty, random_five = 0.009392530241834531, 0.009505516988786877, -0.001057691062531376
    assert found["when_it_works"]["mean"] == pytest.approx(five, rel=1e-9)
    assert found["compare_setup"]["horizons"][20]["mean"] == pytest.approx(twenty, rel=1e-9)
    means = {name: row["mean"] for name, row in found["compare_setup"]["lines"].items()}
    assert means == pytest.approx(
        {
            "same_kind": 0.0052905263368043355,
            "drift": 0.0033932676571504297,
            "mirror": -0.014277405017375327,
            "random_exits": 0.010955042785812191,
        },
        rel=1e-9,
    )
    rows = found["setup_many"]["groups"]["stock"]["horizons"]
    assert [rows[h]["mean"] for h in (5, 20)] == pytest.approx([five, twenty], rel=1e-9)
    assert rows[5]["random_mean"] == pytest.approx(random_five, rel=1e-9)
    past = found["scan_setup"]["matches"][0]["past"]
    assert (past["n"], past["mean"]) == (46, pytest.approx(five, rel=1e-9))
    assert past["random_mean"] == pytest.approx(-0.0008621836270885199, rel=1e-9)


@pytest.mark.parametrize("ask", [compare_setup, when_it_works])
def test_days_in_a_row_are_said_to_be_counted_as_trades(ask) -> None:
    df = candles(market(faults=False))
    result = ask(df, at(*range(200, 261), *range(300, 321)), symbol="SPY", horizon=5)
    assert "Matches: 82 bars met the rule, in 2 separate runs of days." in result.text
    assert "only 2 would be left" in result.text
    # As trades of 5 bars: 13 from bar 200 on and 5 from bar 300 on.
    assert len(result.data["match_bars"]) == 18


def test_many_markets_count_those_with_a_fault_and_name_them() -> None:
    fill({"AAA": market(), "BBB": market(False), "CCC": market(False, seed=2)})
    result = setup_many(rule)
    assert (
        f"\n1 of 3 markets has a one-day move over 50% up or 30% down: AAA (+60% on {JUMP_DAY}, "
        "a match was open).\n" in result.text
    )
    assert (
        f"\n1 of 3 markets has a gap over 7 days: AAA (11 days, from {GAP_DAY}).\n" in result.text
    )


def test_five_markets_are_named_the_largest_first_and_the_rest_counted() -> None:
    jumps = {f"M{n}": 1.6 + n / 10 for n in range(6)} | {"FALL": 0.2}
    fill({symbol: market(jump=jump) for symbol, jump in jumps.items()})
    result = setup_many(rule)
    (line,) = [text for text in result.text.splitlines() if "one-day move" in text]
    assert line.startswith("7 of 7 markets have a one-day move over 50% up or 30% down: M5 (+110%")
    assert [line.index(f"{name} (") for name in ("M5", "M4", "M3", "FALL", "M2")] == sorted(
        line.index(f"{name} (") for name in ("M5", "M4", "M3", "FALL", "M2")
    )
    assert "M1 (" not in line
    assert line.endswith(" and 2 more.")
    named = [row["symbol"] for row in result.data["faults"]["jump"]]
    assert named == ["M5", "M4", "M3", "FALL", "M2", "M1", "M0"]
    assert len(result.data["faults"]["gap"]) == 7


def test_a_jump_outside_every_match_is_not_said_to_be_open() -> None:
    fill({"AAA": market()})
    rare = lambda df: rule(df) & (df.index < 1000)  # noqa: E731
    assert f"AAA (+60% on {JUMP_DAY})." in setup_many(rare).text


def test_a_smaller_jump_that_a_match_was_open_on_is_named_too() -> None:
    frame = market()
    frame.iloc[1110:, :4] *= 3.0  # no match is open on bar 1110 at a horizon of 5
    fill({"AAA": frame})
    text = setup_many(rule, horizons=5).text
    assert f"a match was open on the jump of {JUMP_DAY}" in text
    assert "+60%" not in text


def test_a_match_is_open_until_the_longest_horizon() -> None:
    frame = market(faults=False)
    frame.iloc[1231:, :4] *= 1.6  # 12 bars after the match on bar 1219; the next is on bar 1249
    fill({"AAA": frame})
    both, short = setup_many(rule, horizons=(5, 20)).text, setup_many(rule, horizons=5).text
    assert "1 of 1 market has a one-day move" in both
    assert "a match was open" in both
    assert "1 of 1 market has a one-day move" in short
    assert "a match was open" not in short


def test_a_long_answer_with_faults_on_every_market_stays_short() -> None:
    known = {
        Market(f"{group.upper()}LONGNAME{n}/USD", group): CleanBars(market(seed=n), 0, {})
        for group in ("stock", "etf", "crypto", "forex")
        for n in range(6)
    }
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 25), known=known)
    text = setup_many(rule, name="n" * 60).text
    assert "24 of 24 markets have a one-day move" in text
    assert text.count("h=5 n=") == text.count("h=20 n=") == 4
    assert len(text) < MAX_TEXT
