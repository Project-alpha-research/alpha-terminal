"""The character of a market through the two calls, on made-up markets in a made-up library."""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.clean import UNKNOWN_CLASS
from alpha_terminal.engine.kinds import KIND_WORDS
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.character import character, character_table
from alpha_terminal.research.nature import half_life
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

BARS = 2500


@pytest.fixture(autouse=True)
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(symbol: str, **_: object) -> pd.DataFrame:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr("alpha_terminal.research.character.load_bars", missing)


# The three made-up markets of `test_nature.py`; a test file may not import another one.
def trending(seed: int) -> np.ndarray:
    made = np.random.default_rng(seed).normal(0, 0.01, BARS)
    for i in range(1, BARS):
        made[i] += 0.15 * made[i - 1]
    return made


def snapping(seed: int) -> np.ndarray:
    shocks, keep = np.random.default_rng(seed).normal(0, 0.01, BARS), 0.5 ** (1 / 20)
    level = np.zeros(BARS + 1)
    for i in range(BARS):
        level[i + 1] = keep * level[i] + shocks[i]
    return np.diff(level)


def wild_and_calm(seed: int) -> np.ndarray:
    rng, spread, made = np.random.default_rng(seed), 1e-4, np.zeros(BARS)
    for i in range(BARS):
        made[i] = np.sqrt(spread) * rng.normal()
        spread = 2e-6 + 0.09 * made[i] ** 2 + 0.89 * spread
    return made


def fill(moves: dict[str, np.ndarray], asset_class: str = "etf", day: int = 8) -> None:
    known = {}
    for symbol, steps in moves.items():
        close = 100 * np.exp(np.r_[0.0, np.cumsum(steps)])
        days = pd.date_range(end="2026-12-07", periods=len(close))
        frame = pd.DataFrame({name: close for name in ("open", "high", "low", "close")}, index=days)
        known[Market(symbol, asset_class)] = CleanBars(frame.assign(volume=1000.0), 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, day), known=known)


def test_the_first_line_names_the_market_and_its_sentence() -> None:
    fill({"GLD": trending(1), "SPY": wild_and_calm(3), "TLT": snapping(2)})
    first = character("GLD").text.split("\n")[0]
    assert first.startswith("GLD: 2,501 daily bars, 2020-02-02 to 2026-12-07. ")
    assert "It tended to trend." in first
    assert "It tended to snap back." in character("TLT").text.split("\n")[0]
    assert "Cannot be told apart from random prices." in character("SPY").text.split("\n")[0]


def test_every_figure_stands_beside_random_prices() -> None:
    fill({"TLT": snapping(2), "GLD": trending(1)})
    found = character("TLT")
    lines = {line.split("  ")[0]: line for line in found.text.split("\n")}
    for name in (
        "Variance ratio, 5 bars",
        "Variance ratio, 20 bars",
        "Variance ratio, 60 bars",
        "Hurst",
        "One day with the next",
        "Volatility clustering",
        "Half-life, bars",
    ):
        assert " to " in lines[name], name
    assert lines["Variance ratio, 5 bars"].endswith("above 1 moves carry on, below 1 they turn")
    assert found.data["found"]["half_life"] == pytest.approx(20, abs=8)
    ends = [half_life(found.data["found"]["pull"][end]) for end in ("low", "high")]
    shown = ["no pull" if end is None else f"{end:,.0f}" for end in ends]
    assert f"  {shown[0]} to {shown[1]}  " in lines["Half-life, bars"]
    assert (
        "A half-life is printed for random prices too. Read it only when the pull lies outside "
        "the random range." in found.text
    )
    assert "The character of a market can change." in found.text


def test_the_earlier_part_does_not_read_the_bars_after_the_split() -> None:
    moves = trending(1)
    later = moves.copy()
    cut = len(moves) * 2 // 3
    later[cut:] = snapping(5)[cut:]
    changed = moves.copy()
    changed[:cut] = snapping(5)[:cut]
    fill({"AAA": moves, "BBB": later, "CCC": changed})
    first, second, third = (character(name).data for name in ("AAA", "BBB", "CCC"))
    assert first["recent"] == pytest.approx(third["recent"])
    assert first["earlier"] != third["earlier"]
    assert len({row["look_key"] for row in read_rows()}) == 3
    # 2,500 moves: the first of the recent third ends on the 1,668th bar.
    assert first["split_day"] == f"{pd.date_range(end='2026-12-07', periods=2501)[1667]:%Y-%m-%d}"
    assert first["earlier"] == second["earlier"]
    assert first["recent"] != second["recent"]


@pytest.mark.parametrize(
    ("moves", "said"),
    [
        (trending(1)[:99], "GLD has 100 daily bars; this needs 251."),
        (trending(1)[:249], "GLD has 250 daily bars; this needs 251."),
        (np.zeros(400), "GLD did not move on any of its 401 daily bars, so there is nothing to"),
    ],
)
def test_too_few_bars_and_a_flat_market_are_one_sentence(moves: np.ndarray, said: str) -> None:
    fill({"GLD": moves})
    text = str(character("GLD"))
    assert text.startswith(said)
    assert "\n" not in text
    assert read_rows() == []


def test_an_unknown_market_and_an_empty_library_are_one_sentence() -> None:
    assert str(character("NOPE")) == "LSE sent no daily bars for NOPE."
    assert "run alpha-terminal scan" in str(character_table())
    assert read_rows() == []


def test_the_table_puts_trending_first_and_snapping_last() -> None:
    made = {f"M{s}": trending(s) for s in range(10)}
    made |= {f"M{s}": snapping(s) for s in range(10, 20)}
    made |= {f"M{s}": wild_and_calm(s) for s in range(20, 60)}
    fill({**made, "SHORT": trending(1)[:100], "FLAT": np.zeros(400)})
    found = character_table()
    shown = re.findall(r"^(M\d+) ", found.text, re.MULTILINE)
    assert set(shown[:10]) == {f"M{s}" for s in range(10)}
    assert set(shown[10:]) == {f"M{s}" for s in range(10, 20)}
    corrected = {row["symbol"]: row["corrected"] for row in found.data["markets"]}
    assert all(corrected[f"M{s}"] >= 0.05 for s in range(20, 60))
    # Ten markets share the smallest rare value that 2,000 draws can give, 1 / 2,001. Without the
    # correction for 60 markets M0 would keep it, and 20 markets would lie under 0.05, not 16.
    assert corrected["M0"] == pytest.approx(60 / 2001 / 10)
    assert sum(value < 0.05 for value in corrected.values()) == 16
    assert (
        "60 markets were looked at. About 3 of them would have a rare value of 0.05 or less by "
        "luck alone. The corrected value counts all of them. Values under 0.05 after correction: "
        "16." in found.text
    )
    assert "Left out: 1 market with fewer than 251 bars, 1 that did not move." in found.text
    assert len(found.text) < 3000
    (row,) = read_rows()
    assert (row["kind"], row["market"], row["variants"]) == ("market_study", "LIBRARY:ALL|1d", 0)


def test_each_market_of_the_table_is_read_on_its_own_days() -> None:
    close = 100 * np.exp(np.cumsum(trending(1)))
    days = pd.bdate_range(end="2026-12-07", periods=len(close))
    frame = pd.DataFrame({name: close for name in ("open", "high", "low", "close")}, index=days)
    fill({"COIN": wild_and_calm(3)})
    weekdays = {Market("GLD", "etf"): CleanBars(frame.assign(volume=1000.0), 0, {})}
    refresh(TerminalApi(), list(weekdays), Pacer(), today=date(2026, 12, 8), known=weekdays)
    markets = {row["symbol"]: row for row in character_table().data["markets"]}
    alone = character("GLD").data["found"]
    for step, figure in markets["GLD"]["ratios"].items():
        assert figure["value"] == pytest.approx(alone["ratios"][step]["value"])


def test_a_small_group_is_shown_once_and_named_by_its_class() -> None:
    fill({f"M{s}": trending(s)[:300] for s in range(4)}, "crypto")
    found = character_table("crypto")
    assert sorted(re.findall(r"^(M\d+) ", found.text, re.MULTILINE)) == ["M0", "M1", "M2", "M3"]
    assert read_rows()[0]["symbol"] == "LIBRARY:crypto"
    assert "holds no stock market" in str(character_table("stock"))
    assert len(read_rows()) == 1


def test_other_closes_are_another_look() -> None:
    for seed in (1, 2):
        fill({"GLD": trending(seed)}, day=7 + seed)
        character("GLD")
        character_table()
    assert len({row["look_key"] for row in read_rows()}) == 4


def test_a_market_the_library_lacks_is_read_from_the_terminal(monkeypatch) -> None:
    close = 100 * np.exp(np.cumsum(trending(1)))
    bars = pd.DataFrame({"ts": 86_400 * np.arange(1, BARS + 1), "close": close})
    bars.attrs["note"] = UNKNOWN_CLASS
    monkeypatch.setattr("alpha_terminal.research.character.load_bars", lambda symbol, **_: bars)
    text = str(character("NEW"))
    assert text.startswith("NEW: 2,500 daily bars, 1970-01-02 to 1976-11-05. It tended to trend.")
    assert UNKNOWN_CLASS in text


def test_a_market_that_stopped_moving_has_no_recent_ratio() -> None:
    moves = trending(1)
    moves[1500:] = 0.0
    fill({"GLD": moves})
    assert " in the earlier two thirds of the days, not defined since " in str(character("GLD"))


def test_a_damaged_library_is_one_sentence() -> None:
    fill({"GLD": trending(1)})
    (state_dir() / "bars" / "GLD.csv.gz").write_bytes(b"broken")
    said = "The bars file for GLD cannot be read. Run alpha-terminal scan to write it again."
    assert str(character("GLD")) == str(character_table()) == said
    assert read_rows() == []


def test_a_ledger_that_cannot_be_written_does_not_withhold_the_result() -> None:
    fill({"GLD": trending(1)})
    ledger_path().mkdir(parents=True)
    for text in (str(character("GLD")), str(character_table())):
        assert "Not recorded; not in the try count." in text
        assert "GLD" in text
        assert "Recorded as run" not in text


def test_the_row_the_words_and_the_same_call_again(walk400: pd.DataFrame, without_repeat) -> None:
    fill({"GLD": trending(1)})
    texts = [str(character("GLD")) for _ in range(2)]
    first, second = read_rows()
    assert texts[0].replace("run 1;", "run 2;") == without_repeat(texts[1])
    assert first["look_key"] == second["look_key"]
    assert (first["kind"], first["market"], first["variants"]) == ("market_study", "GLD|1d", 0)
    assert first["options"]["study"] == "character"
    assert list(runs_frame([first])["k_market_study"]) == [1.0]
    assert KIND_WORDS["market_study"] == "Market study"
    for part in (
        "This describes the days it was given. It is not a signal, and no cost is in it.",
        "survivors only",
        "UTC days",
        "extended hours",
        "without dividends",
        "above 0.5 carries on, below 0.5 turns; compare with the range",
    ):
        assert part in texts[0], part
    assert len(texts[0]) < 3000
    assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", texts[0].lower()))
    script = 'trades = [{"entry_i": 5, "exit_i": 50}, {"entry_i": 60, "exit_i": 90}]'
    result = AlphaEngine().run(script, walk400, "GLD", "1d", {})
    assert result.stats["alphaTrialCount"] == 1
