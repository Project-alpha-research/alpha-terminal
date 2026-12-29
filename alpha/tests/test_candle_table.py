"""The 18 candles as one family: the figures by hand, luck on random prices, a planted effect.

Every market is made up here. The random walks hold no candle effect, so what they show is luck.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.setup_lab import SetupLabError, candle_table
from alpha_terminal.setup_lab.candles import WARMUP, candles

# The package holds the function under the name of its module, so the module is found this way.
MODULE = sys.modules[candle_table.__module__]
DAY = 86400
START = 1420070400  # 2015-01-01
LSE_SENTENCE = "LSE's daily bar is a UTC day with the hours before and after the market"
CANDLE_LINE = re.compile(
    r"^[a-z ]+ \| (no match|\d+ [+-]\d+\.\d\d \| (none|[+-]\d+\.\d\d) \d+, "
    r"(none|[+-]\d+\.\d\d) \d+ \| \d\.\d{2,4} \d\.\d{2,4})$"
)


@pytest.fixture(autouse=True)
def own_state(state):
    return state


def frame(opened, high, low, close) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(close)) * DAY,
            "open": opened,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1.0,
        }
    )


def walk(seed: int, n: int = 2500) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(r.normal(0, 0.015, n)))
    opened = np.r_[100.0, close[:-1]] * np.exp(r.normal(0, 0.004, n))
    high = np.maximum(opened, close) * np.exp(np.abs(r.normal(0, 0.006, n)))
    low = np.minimum(opened, close) * np.exp(-np.abs(r.normal(0, 0.006, n)))
    return frame(opened, high, low, close)


def rising(*dojis: int, n: int = 90) -> pd.DataFrame:
    """Bars that open at 100 + 0.2 a bar and close 0.2 higher, but 0.05 higher on a doji."""
    opened = 100 + 0.2 * np.arange(n)
    close = opened + 0.2
    close[list(dojis)] = opened[list(dojis)] + 0.05
    return frame(opened, opened + 1.2, opened - 1, close)


def by_name(result) -> dict[str, dict]:
    return {row["candle"]: row for row in result.data["candles"]}


def candle_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if CANDLE_LINE.match(line)]


def test_the_figures_of_one_candle_by_hand() -> None:
    # Bar 24 is before the warm-up, 42 is only 2 bars after 40, and 43 is 3 after it.
    df = rising(24, 26, 40, 42, 43, 70)
    result = candle_table(df, symbol="SPY", horizon=2, commission_pct=0.1)
    doji = by_name(result)["doji"]
    assert doji["bars"] == [26, 40, 43, 70]
    # From the next open to the close of the second bar, less 0.1% twice. Bar 42 closes at 108.45.
    own = [105.8 / 105.4 - 1, 108.45 / 108.2 - 1, 109.2 / 108.8 - 1, 114.6 / 114.2 - 1]
    assert doji["mean"] == pytest.approx(np.mean(own) - 0.002)
    assert doji["earlier"] == {"n": 3, "mean": pytest.approx(np.mean(own[:3]) - 0.002)}
    assert doji["recent"] == {"n": 1, "mean": pytest.approx(own[3] - 0.002)}
    assert "\ndoji | 4 +0.13 | +0.13 3, +0.15 1 | " in result.text
    first = result.text.splitlines()[0]
    assert "SPY" in first and "2015-01-01 to 2015-03-31" in first
    # A usual bar gains 0.4 on an open near 111.6, less 0.2%; a close on a doji is 0.15 lower.
    assert "2 bars" in first and "0.10% a side" in first
    assert "all 63 usable bars +0.15%" in first


def test_every_candle_has_its_line_in_the_order_of_the_file() -> None:
    result = candle_table(rising(40), symbol="SPY")
    lines = candle_lines(result.text)
    assert [line.split(" | ")[0] for line in lines] == list(candles(rising(40)).columns)
    assert len(lines) == 18
    assert "hammer | no match" in lines


def test_a_match_without_its_full_horizon_is_named_and_not_counted() -> None:
    result = candle_table(rising(40, 88), symbol="SPY")
    assert by_name(result)["doji"]["n"] == 1
    assert "1 match is too recent" in result.text


def test_random_prices_show_no_more_than_luck() -> None:
    rows = [
        row
        for seed in range(20)
        for row in candle_table(walk(seed), symbol="RANDOM").data["candles"]
        if row["n"]
    ]
    raw, fixed = (np.array([row[key] for row in rows]) for key in ("p", "corrected_p"))
    assert len(raw) > 300
    assert 0.01 <= np.mean(raw < 0.05) <= 0.10
    assert np.mean(fixed < 0.05) <= 0.02


def test_a_planted_effect_shows_on_its_own_candle_alone() -> None:
    df = walk(2)
    prices = df[["open", "high", "low", "close"]].to_numpy(copy=True)
    for m in np.flatnonzero(candles(df)["doji"]):
        prices[m + 3 :] *= 1.02
    planted = frame(*prices.T)
    rows = by_name(candle_table(planted, symbol="SPY"))
    assert rows.pop("doji")["corrected_p"] < 0.05
    assert all(row["corrected_p"] >= 0.05 for row in rows.values() if row["n"])


def test_kept_matches_are_more_than_the_horizon_apart() -> None:
    kept = {}
    for horizon in (1, 5, 20):
        rows = candle_table(walk(3), symbol="SPY", horizon=horizon).data["candles"]
        assert all((np.diff(row["bars"]) > horizon).all() for row in rows)
        kept[horizon] = sum(row["n"] for row in rows)
    assert kept[1] > kept[20]


def test_one_candle_never_moves_the_figure_of_another(monkeypatch: pytest.MonkeyPatch) -> None:
    df = walk(4)
    before = by_name(candle_table(df, symbol="SPY"))
    monkeypatch.setattr(
        MODULE,
        "candles",
        lambda bars: candles(bars).assign(hammer=False),
    )
    after = by_name(candle_table(df, symbol="SPY"))
    assert before["hammer"]["n"] and not after["hammer"]["n"]
    assert all(after[name]["p"] == row["p"] for name, row in before.items() if name != "hammer")


def test_later_bars_move_no_earlier_match() -> None:
    before, horizon, cut = walk(5, 900), 5, 600
    after = before.copy()
    for name in ("open", "high", "low", "close"):
        after.loc[cut:, name] = 3 * walk(6, 900).loc[cut:, name]
    one, two = (
        {
            (row["candle"], bar, value)
            for row in candle_table(df, symbol="SPY", horizon=horizon).data["candles"]
            for bar, value in zip(row["bars"], row["returns"], strict=True)
        }
        for df in (before, after)
    )
    assert one != two
    early = {found for found in one if found[1] + horizon < cut}
    assert len(early) > 50
    assert early == {found for found in two if found[1] + horizon < cut}


def test_a_candle_that_reads_the_next_bar_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "Look-ahead" not in candle_table(walk(7, 400), symbol="SPY").text
    monkeypatch.setattr(
        MODULE,
        "candles",
        lambda df: pd.DataFrame({"cheat": df.close.shift(-1) > df.close}),
    )
    assert "Look-ahead suspected at bar " in candle_table(walk(7, 400), symbol="SPY").text


def test_one_call_is_one_row_that_counts_its_candles(without_repeat) -> None:
    first, second = (candle_table(walk(8, 300), symbol="SPY") for _ in range(2))
    fresh = "Recorded as run 1; each candle tested counts as one try."
    again = "The same look as run 1, so no new try (run 2)."
    assert first.text.replace(fresh, again) == without_repeat(second.text) != first.text
    one, two = read_rows()
    tested = sum(row["n"] > 0 for row in first.data["candles"])
    assert 0 < tested < 18
    assert (one["kind"], one["variants"]) == ("candle_table", tested)
    assert f"{tested} candles were tested." in first.text
    assert one["options"]["horizons"] == [5]
    assert one["look_key"] == two["look_key"]
    assert runs_frame([one])["kind"].tolist() == [16]
    assert list(KIND_CODES.values()).count(16) == 1
    assert headline_lines(one)[0].startswith("Last run: run 1, Candle table, ")


def test_every_setting_makes_another_look() -> None:
    df = rising(40)
    for bars, change in (
        (df, {}),
        (df.assign(close=df.close + 0.01), {}),
        (df.assign(ts=df.ts + DAY), {}),
        (df, {"symbol": "QQQ"}),
        (df, {"horizon": 3}),
        (df, {"commission_pct": 0.2}),
        (df, {"seed": 8}),
    ):
        candle_table(bars, **{"symbol": "SPY", **change})
    keys = [row["look_key"] for row in read_rows()]
    assert len(set(keys)) == len(keys) == 7


def test_the_text_of_all_18_candles_is_short_and_holds_the_sentences() -> None:
    result = candle_table(walk(0), symbol="LONGNAME")
    assert all(row["n"] for row in result.data["candles"])
    text = result.text
    assert len(text) < 3000
    assert len(candle_lines(text)) == 18
    for sentence in (
        "18 candles were tested. By luck alone about 1 in 20 has a p under 0.05. "
        "The corrected p counts all of them.",
        "In a check on 300 random price series, 4 such tables showed a corrected p under 0.05.",
        "Programs draw the limits of a candle in different ways; these are ours.",
        "survivors only",
        "UTC days",
    ):
        assert sentence in text
    assert "*" not in text
    assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))


@pytest.mark.parametrize(
    ("symbol", "said"),
    [("SPY", True), ("BTC/USD", False), ("GOLD.F", False), ("SPY_LONG", False)],
)
def test_the_hours_of_the_bar_are_said_for_stocks_and_funds_of_lse(symbol, said) -> None:
    assert (LSE_SENTENCE in candle_table(rising(40), symbol=symbol).text) == said


def test_a_commission_of_0_is_said() -> None:
    assert "not after costs" in candle_table(rising(40), symbol="SPY", commission_pct=0).text
    assert "not after costs" not in candle_table(rising(40), symbol="SPY").text


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    text = candle_table(rising(40), symbol="SPY").text
    assert len(candle_lines(text)) == 18
    assert text.splitlines()[1].startswith("Not recorded; not in the try count.")
    assert "Recorded" not in text


@pytest.mark.parametrize(
    ("bars", "words"),
    [(WARMUP + 5 + 1, "SPY has 31 bars, too few"), (WARMUP + 5 + 2, "None of the 18 candles")],
)
def test_nothing_to_read_is_one_sentence_and_no_row(bars: int, words: str) -> None:
    text = candle_table(rising(n=bars), symbol="SPY").text
    assert text.startswith(words)
    assert text.count(".") == 1
    assert read_rows() == []


def test_the_smallest_market_with_a_match_is_read() -> None:
    df = rising(WARMUP, n=WARMUP + 5 + 2)
    assert by_name(candle_table(df, symbol="SPY"))["doji"]["n"] == 1


def test_an_impossible_horizon_is_named() -> None:
    with pytest.raises(SetupLabError, match="horizon must be 1 or more"):
        candle_table(walk(1, 100), symbol="SPY", horizon=0)
