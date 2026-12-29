"""A price jump and a gap show on each call that reads the bars of one market or of a few.

BADUP is a random walk with one close of +60% and no bar for 10 days, and CLEAN is the same walk
without both. EDGE has a move of +49%, one of -29% and a hole of 7 days: all at the limits, so
nothing of it may be named. The figures of `BEFORE` were printed by the calls before they named a
fault: a sentence never moves a figure.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research import bars_store
from alpha_terminal.research.adds_anything import adds_anything
from alpha_terminal.research.bars_store import ResearchPanel, load_panel
from alpha_terminal.research.character import character
from alpha_terminal.research.correlations import correlations
from alpha_terminal.research.two_markets import two_markets
from alpha_terminal.research.volatility_ahead import volatility_ahead
from alpha_terminal.setup_lab import candle_table
from alpha_terminal.shapes import find_shape, lookalike, mine_shapes
from alpha_terminal.text import MAX_TEXT

pytestmark = pytest.mark.usefixtures("state")

DAYS = pd.bdate_range("2018-01-01", periods=1600)  # a Monday
HOLE, JUMP_AT = 1000, 1300  # HOLE is a Monday: the week from it on has no bar
FRIDAY, JUMP_DAY = f"{DAYS[HOLE - 1]:%F}", f"{DAYS[JUMP_AT]:%F}"
JUMP = f"1 one-day move over 50% up or 30% down (largest +60% on {JUMP_DAY}): "
GAP = f"1 gap over 7 days (longest 10 days, from {FRIDAY})."
OTHERS = [f"M{n:02}" for n in range(21)]


def bars(seed: int, moves: dict[int, float] | None = None, hole: int = 0) -> pd.DataFrame:
    """Weekday bars of a random walk, with these returns on these days and no bar on `hole` days."""
    returns = np.random.default_rng(seed).normal(0.0002, 0.01, len(DAYS))
    returns[list(moves or {})] = list((moves or {}).values())
    keep = np.ones(len(DAYS), dtype=bool)
    keep[HOLE : HOLE + hole] = False
    close = 100 * np.cumprod(1 + returns)[keep]
    opened = np.r_[100.0, close[:-1]] * 1.001
    high, low = np.maximum(opened, close) * 1.003, np.minimum(opened, close) * 0.996
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=DAYS[keep])


def made(name: str) -> pd.DataFrame:
    if name == "BADUP":
        return bars(52, {JUMP_AT: 0.60}, hole=5)
    # Without Monday to Thursday it is 7 days from Friday to Friday.
    return bars(52, {400: 0.49, 700: -0.29}, hole=4) if name == "EDGE" else bars(52)


def with_ts(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.reset_index(drop=True)
    out.insert(0, "ts", frame.index.as_unit("s").asi8)
    return out


def fill(name: str) -> list[str]:
    """A library of 21 plain markets and the one that is asked for."""
    held = {other: bars(n) for n, other in enumerate(OTHERS)} | {name: made(name)}
    rows = {}
    for symbol, frame in held.items():
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "asset_class": "stock", "rows": len(frame),
            "first": f"{frame.index[0]:%F}", "last": f"{frame.index[-1]:%F}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)
    return list(held)


# --- the calls on one market -----------------------------------------------------------------


def of_lookalike(name: str) -> tuple[str, list[float]]:
    got = lookalike(name, df=with_ts(made(name)))
    row = got.data["horizons"][20]
    return got.text, [row["mean"], row["random_mean"]]


def of_candles(name: str) -> tuple[str, list[float]]:
    got = candle_table(with_ts(made(name)), symbol=name)
    rows = [row for row in got.data["candles"] if row["n"]]
    return got.text, [got.data["usable_mean"], rows[0]["mean"], rows[0]["p"]]


def of_volatility(name: str) -> tuple[str, list[float]]:
    fill(name)
    got = volatility_ahead(name)
    return got.text, [got.data["now"]["long"], got.data["now"]["month"]]


def of_shape(name: str) -> tuple[str, list[float]]:
    fill(name)
    got = find_shape(name, "2020-01-01", "2020-02-14")
    row = got.data["rows"][20]
    return got.text, [row["mean"], row["whole"]["difference"]]


def of_character(name: str) -> tuple[str, list[float]]:
    fill(name)
    got = character(name)
    return got.text, [got.data["found"]["ratios"][5]["value"], got.data["found"]["hurst"]["value"]]


ONE: dict[str, Callable[[str], tuple[str, list[float]]]] = {
    "lookalike": of_lookalike,
    "candle_table": of_candles,
    "volatility_ahead": of_volatility,
    "find_shape": of_shape,
    "character": of_character,
}


# --- the calls on several markets ------------------------------------------------------------


def rise(panel: ResearchPanel) -> pd.DataFrame:
    return panel.close.pct_change(20, fill_method=None)


def fall(panel: ResearchPanel) -> pd.DataFrame:
    return -panel.close.pct_change(5, fill_method=None)


def of_correlations(name: str) -> tuple[str, dict, list[float]]:
    fill(name)
    got = correlations([name, "M00", "M01"])
    return got.text, got.data, [got.data["means"]["all"]]


def of_two(name: str) -> tuple[str, dict, list[float]]:
    fill(name)
    got = two_markets(name, "M00")
    return got.text, got.data, [got.data["ratio"], got.data["means"]["all"]]


def of_adds(name: str) -> tuple[str, dict, list[float]]:
    panel = load_panel(None, fill(name))
    got = adds_anything(rise, fall, name="rise", old_name="fall", panel=panel)
    return got.text, got.data, [got.data["beyond"]["mean"], got.data["change"]["mean"]]


def of_mining(name: str) -> tuple[str, dict, list[float]]:
    fill(name)
    got = mine_shapes("stocks")
    return got.text, got.data, [got.data["rows"][0]["unseen"]["difference"]]


SEVERAL = {
    "correlations": (of_correlations, 3),
    "two_markets": (of_two, 2),
    "adds_anything": (of_adds, 22),
    "mine_shapes": (of_mining, 22),
}
BEFORE = {
    ("lookalike", "BADUP"): [0.0038758330860270665, 0.007657790940428491],
    ("candle_table", "BADUP"): [-0.00039668507104498503, -0.0005927814663778904, 0.973013493],
    ("volatility_ahead", "BADUP"): [4.8822980986548, 3.7076355293555436],
    ("find_shape", "BADUP"): [0.0034007603932286116, 0.00459773754661734],
    ("character", "BADUP"): [1.023672100517319, 0.5695202384672264],
    ("correlations", "BADUP"): [0.0009221298360397954],
    ("two_markets", "BADUP"): [1.6972498446511408, 0.013385838847059047],
    ("adds_anything", "BADUP"): [0.014984808152510024, 5.9079062871794665],
    ("mine_shapes", "BADUP"): [0.0036506677400508377],
    ("lookalike", "CLEAN"): [0.005792605797079718, -0.0008331251752675914],
    ("candle_table", "CLEAN"): [-0.0023638283157023368, -0.003534957511454254, 0.786606697],
    ("volatility_ahead", "CLEAN"): [3.1550401374174717, 3.7076355293555787],
    ("find_shape", "CLEAN"): [0.0034007603932286116, 0.00459773754661734],
    ("character", "CLEAN"): [0.939659898535275, 0.5686471418801495],
    ("correlations", "CLEAN"): [0.0011777495150989599],
    ("two_markets", "CLEAN"): [1.0565173983551013, 0.01400169574544013],
    ("adds_anything", "CLEAN"): [0.015414123488657658, 5.929725817295391],
    ("mine_shapes", "CLEAN"): [0.0007730105960749509],
}


@pytest.mark.parametrize("call", ONE)
@pytest.mark.parametrize("name", ["BADUP", "CLEAN", "EDGE"])
def test_a_call_on_one_market_names_the_faults_and_moves_no_figure(call: str, name: str) -> None:
    text, figures = ONE[call](name)
    times = int(name == "BADUP")
    assert (text.count(JUMP), text.count(GAP)) == (times, times)
    assert (text.count("one-day move"), text.count("gap over")) == (times, times)
    assert len(text) < MAX_TEXT
    if name != "EDGE":
        assert figures == pytest.approx(BEFORE[call, name], rel=1e-6)


@pytest.mark.parametrize("call", SEVERAL)
@pytest.mark.parametrize("name", ["BADUP", "CLEAN", "EDGE"])
def test_a_call_on_several_markets_names_the_bad_one(call: str, name: str) -> None:
    ask, count = SEVERAL[call]
    text, data, figures = ask(name)
    lines = [line for line in text.splitlines() if "one-day move" in line or "gap over" in line]
    of = f"1 of {count} markets has a"
    assert lines == (
        [
            f"{of} one-day move over 50% up or 30% down: BADUP (+60% on {JUMP_DAY}).",
            f"{of} gap over 7 days: BADUP (10 days, from {FRIDAY}).",
        ]
        if name == "BADUP"
        else []
    )
    named = [[fault["symbol"] for fault in data["faults"][kind]] for kind in ("jump", "gap")]
    assert named == ([["BADUP"]] * 2 if name == "BADUP" else [[], []])
    assert len(text) < MAX_TEXT
    if name != "EDGE":
        assert figures == pytest.approx(BEFORE[call, name], rel=1e-6)


def test_the_longest_lookalike_keeps_both_sentences_and_gives_up_old_lines() -> None:
    text, _ = of_lookalike("BADUP")
    assert "older ones are in .data" in text  # so the text was at its limit
    assert text.index(JUMP) < text.index(GAP) < text.index("The closest ")


def test_a_fault_after_the_last_day_asked_for_is_not_named() -> None:
    frame = with_ts(made("BADUP"))
    before = lookalike("BADUP", df=frame, as_of=f"{DAYS[HOLE - 1]:%F}").text
    assert "one-day move" not in before and "gap over" not in before
    between = lookalike("BADUP", df=frame, as_of=f"{DAYS[JUMP_AT - 1]:%F}").text
    assert GAP in between and "one-day move" not in between


@pytest.mark.parametrize(("first", "last", "said"), [(980, 1030, (0, 1)), (900, 940, (0, 0))])
def test_a_shape_outside_the_group_names_only_the_faults_of_its_own_days(
    first: int, last: int, said: tuple[int, int]
) -> None:
    """BADUP is a fund here, so its other days are not among the stocks that are searched."""
    fill("BADUP")
    rows = {row["symbol"]: row for row in bars_store.index()}
    rows["BADUP"] |= {"asset_class": "etf"}
    bars_store._write_index(rows)
    text = find_shape("BADUP", f"{DAYS[first]:%F}", f"{DAYS[last]:%F}", group="stocks").text
    assert (text.count(JUMP), text.count(GAP)) == said


def test_a_hole_of_one_market_is_no_hole_of_the_market_beside_it() -> None:
    """The common days have the hole too; the other market traded on it."""
    fill("BADUP")
    assert [fault["symbol"] for fault in two_markets("M00", "BADUP").data["faults"]["gap"]] == [
        "BADUP"
    ]
