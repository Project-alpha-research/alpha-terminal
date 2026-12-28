"""Setup trade: a setup traded with a stop, a target and a time limit, on bars made by hand.

The hand-made market is flat: open and close 100, high 101, low 99. So the 14-bar average true
range is 2, and the default stop of 2 average true ranges is 4 below the entry, at 96.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.setup_lab import SetupLabError, SetupLabResult, trade_setup

DAY = 86400
MATCH = 20  # a trade of this match enters at the open of bar 21


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def market(count: int = 60, **bars: tuple[float, float, float, float]) -> pd.DataFrame:
    """The flat market; `b22=(open, high, low, close)` sets bar 22."""
    prices = np.tile([100.0, 101.0, 99.0, 100.0], (count, 1))
    for name, bar in bars.items():
        prices[int(name[1:])] = bar
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"])
    frame.insert(0, "ts", 1577836800 + np.arange(count) * DAY)
    return frame.assign(volume=1000.0)


def true_at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


def trade(df: pd.DataFrame, *matches: int, **options) -> SetupLabResult:
    options.setdefault("commission_pct", 0)
    return trade_setup(df, true_at(*(matches or (MATCH,))), symbol="SPY", **options)


def ends(result: SetupLabResult) -> tuple:
    row = result.data["trades"]
    return row["ended"], row["mean_held"]


def test_a_clean_target_pays_two_r_before_costs() -> None:
    bars = market(b23=(100, 109, 99, 100))  # the target is 100 + 2 * 4 = 108
    result = trade(bars, target_r=2.0)
    assert result.data["trades"]["mean"] == pytest.approx(2.0)
    assert result.data["trades"]["mean_pct"] == pytest.approx(0.08)
    assert ends(result) == ({"stop": 0, "target": 1, "time": 0}, 3)


@pytest.mark.parametrize(
    ("options", "bar", "r", "ended"),
    [
        ({}, (100, 101, 95, 100), -1.0, "stop"),
        ({}, (90, 91, 89, 90), -2.5, "stop"),  # opens below the stop of 96: filled at 90
        ({"target_r": 2.0}, (100, 109, 95, 100), -1.0, "stop"),  # reaches both
        ({"target_r": 2.0}, (112, 113, 111, 112), 3.0, "target"),  # opens above the target
        # The open comes before the rest of the bar, so the target was filled first.
        ({"target_r": 2.0}, (112, 113, 95, 100), 3.0, "target"),
        ({"stop_pct": 5.0}, (100, 101, 95, 100), -1.0, "stop"),
        ({"stop_pct": 5.0, "target_r": 1.0}, (100, 105, 99, 100), 1.0, "target"),
        ({"direction": "short"}, (100, 105, 99, 100), -1.0, "stop"),
        ({"direction": "short"}, (110, 111, 109, 110), -2.5, "stop"),
        ({"direction": "short", "target_r": 2.0}, (100, 101, 91, 100), 2.0, "target"),
        ({"direction": "short", "target_r": 2.0}, (88, 89, 87, 88), 3.0, "target"),
    ],
)
def test_the_fill_of_each_exit(options: dict, bar: tuple, r: float, ended: str) -> None:
    result = trade(market(b23=bar), **options)
    (one,) = result.data["trade_list"]
    assert (one["ended"], one["held"]) == (ended, 3)
    assert one["r"] == pytest.approx(r)


def test_the_entry_bar_can_already_hit_the_stop() -> None:
    (one,) = trade(market(b21=(100, 101, 95, 100))).data["trade_list"]
    assert (one["ended"], one["held"], one["r"]) == ("stop", 1, pytest.approx(-1.0))


@pytest.mark.parametrize(("direction", "r"), [("long", 0.5), ("short", -0.5)])
def test_the_time_limit_leaves_at_the_close_of_its_bar(direction: str, r: float) -> None:
    bars = market(b25=(100, 102, 99, 102), b26=(100, 150, 50, 100))
    (one,) = trade(bars, max_bars=5, direction=direction).data["trade_list"]
    assert (one["ended"], one["held"], one["r"]) == ("time", 5, pytest.approx(r))


def test_costs_are_taken_from_r_and_percent() -> None:
    # 0.10% a side of 100 is 0.20, and the risk is 4: 0.05R.
    result = trade(market(b23=(100, 109, 99, 100)), target_r=2.0, commission_pct=None)
    assert result.data["trades"]["mean"] == pytest.approx(1.95)
    assert result.data["trades"]["mean_pct"] == pytest.approx(0.078)
    assert "Costs: 0.10% a side (default)." in result.text
    lost = trade(market(), commission_pct=None)
    assert "\nlost money after costs\n" in lost.text
    free = trade(market(b23=(100, 101, 95, 100)))
    assert "\nlost money, not after costs\n" in free.text


def test_the_defaults_have_no_target() -> None:
    exits = trade(market()).data["exits"]
    assert exits == {
        "direction": "long",
        "stop_atr": 2.0,
        "stop_pct": None,
        "target_r": None,
        "max_bars": 10,
    }


def test_the_printed_figures_of_four_trades() -> None:
    hit, up = (100, 101, 95, 100), (100, 109, 99, 100)
    # The 95 and the 109 widen later average true ranges, so a percentage stop keeps 1R at 4.
    bars = market(120, b21=up, b41=hit, b61=hit, b83=up)
    result = trade(bars, 20, 40, 60, 80, stop_pct=4.0, target_r=2.0)
    row = result.data["trades"]
    assert (row["n"], row["share_gain"], row["losing_run"]) == (4, 0.5, 2)
    assert (row["mean"], row["median"]) == (pytest.approx(0.5), pytest.approx(0.5))
    # The recent part starts at two thirds of the time from bar 0 to bar 119: at bar 80.
    assert (row["earlier"]["n"], row["recent"]["n"]) == (3, 1)
    text = result.text
    assert "Trades n=4 gains 50% mean +0.50R median +0.50R mean +2.00% (not after costs)" in text
    assert "worst run of losses 2; ended by stop 2, target 2, time 0; mean bars held 1.5" in text
    assert "earlier +0.00R (n=3) | recent +2.00R (n=1)" in text
    assert "Same exits on random dates: mean " in text
    assert "(95% range " in text
    assert "survivors only" in text
    assert not set(FORBIDDEN_WORDS) & set(text.lower().split())


def test_a_match_without_all_its_bars_is_left_out_and_counted() -> None:
    # Bar 49 has its ten bars; bar 50 does not, though its stop is hit on the next bar.
    assert trade(market(), 49).data["trades"]["n"] == 1
    result = trade(market(b51=(100, 101, 95, 100)), 20, 50)
    assert [t["bar"] for t in result.data["trade_list"]] == [20]
    assert "1 match too recent for a full trade" in result.text
    none = trade(market(), 50)
    assert none.data["trades"]["mean"] is None
    assert "n=0 no complete trades" in none.text


def test_a_match_during_an_open_trade_is_dropped_and_counted() -> None:
    result = trade(market(100), 20, 32, 40, 52, max_bars=20)
    # 40 joins 32; the trade of 20 leaves at the close of bar 40, so 32 is dropped and 52 is not.
    assert [t["bar"] for t in result.data["trade_list"]] == [20, 52]
    assert "4 bars met the rule; 3 separate matches" in result.text
    assert "1 dropped because a trade was still open." in result.text
    at_the_exit = trade(market(100), 20, 32, max_bars=12)
    assert [t["bar"] for t in at_the_exit.data["trade_list"]] == [20, 32]


def test_a_rule_that_is_often_true_gives_a_result() -> None:
    always = trade_setup(market(300), lambda df: df.close > 0, symbol="SPY")
    assert always.data["trades"]["n"] == 1
    often = trade_setup(market(300), lambda df: df.index % 12 == 0, symbol="SPY", max_bars=20)
    assert often.data["trades"]["n"] == 11  # bars 24, 48 ... 264: each other match is dropped


def test_an_average_true_range_stop_waits_for_fourteen_bars() -> None:
    assert trade(market(), 13).data["match_days"] == 0
    assert trade(market(), 14).data["trades"]["n"] == 1
    assert trade(market(), 13, stop_pct=5.0).data["trades"]["n"] == 1
    assert trade(market(), 20, warmup=21).data["match_days"] == 0


def walk(count: int, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    opened = np.r_[100.0, close[:-1]]
    high = np.maximum(opened, close) * (1 + abs(rng.normal(0, 0.004, count)))
    low = np.minimum(opened, close) * (1 - abs(rng.normal(0, 0.004, count)))
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": np.nan}
    return pd.DataFrame({"ts": 1262304000 + np.arange(count) * DAY, **prices})


def above_its_mean(df: pd.DataFrame) -> pd.Series:
    return df.close > df.close.rolling(20).mean()


def test_later_bars_change_no_entry_stop_or_earlier_trade() -> None:
    before = walk(400)
    first = trade_setup(before, above_its_mean, symbol="SPY", warmup=20, target_r=2.0)
    compared = 0
    for cut in (t["bar"] for t in first.data["trade_list"][1:]):
        after = before.copy()
        # The entry at the open after the match stays; everything later is another market.
        after.loc[cut + 1 :, ["high", "low", "close"]] *= [3.0, 0.3, 2.0]
        after.loc[cut + 2 :, "open"] *= 1.5
        second = trade_setup(after, above_its_mean, symbol="SPY", warmup=20, target_r=2.0)
        old = [t for t in first.data["trade_list"] if t["bar"] <= cut]
        new = [t for t in second.data["trade_list"] if t["bar"] <= cut]
        assert old[:-1] == new[:-1]
        assert (old[-1]["entry"], old[-1]["stop"]) == (new[-1]["entry"], new[-1]["stop"])
        compared += 1
    assert compared >= 5


@pytest.mark.parametrize("direction", ["long", "short"])
def test_a_random_walk_cannot_be_told_apart_from_random_dates(direction: str) -> None:
    result = trade_setup(
        walk(3000),
        above_its_mean,
        symbol="SPY",
        warmup=20,
        target_r=2.0,
        direction=direction,
        commission_pct=0,
    )
    low, high = result.data["trades"]["range"]
    assert low < 0 < high
    assert "cannot be told apart from random dates" in result.text


def test_a_rule_that_reads_the_next_bar_is_flagged() -> None:
    cheat = trade_setup(walk(300), lambda d: d.close.shift(-1) > d.close, symbol="SPY")
    assert "Look-ahead suspected at bar " in cheat.text


def test_a_price_jump_during_a_trade_is_named() -> None:
    bars = market(b25=(100, 201, 99, 200), b26=(200, 201, 99, 100))
    assert "A trade was open on that day." in trade(bars).text
    assert "A trade was open on that day." not in trade(bars, 40).text


def test_one_call_is_one_row_and_another_stop_is_another_try() -> None:
    texts, counts = [], []
    for stop in (2.0, 2.0, 3.0):
        result = trade(market(), stop_atr=stop, target_r=2.0, max_bars=5)
        texts.append(result.text)
        counts.append(earlier_looks(read_rows(), "SPY|1d", "")[0])
    assert "This call counted as one try (run 1)." in texts[0]
    assert "The same look was made before, so it adds no try (run 2)." in texts[1]
    assert counts == [1, 1, 2]
    rows = read_rows()
    assert len(rows) == 3
    first, same, other = rows
    assert first["look_key"] == same["look_key"] != other["look_key"]
    assert (first["source"], first["kind"], first["variants"]) == ("setup_lab", "setup_trade", 1)
    exits = {k: other["options"][k] for k in ("direction", "stop_atr", "target_r", "max_bars")}
    assert exits == {"direction": "long", "stop_atr": 3.0, "target_r": 2.0, "max_bars": 5}
    assert "This call counted as one try (run 3)." in result.text
    assert runs_frame(rows)["kind"].tolist() == [11, 11, 11]
    assert headline_lines(first)[0] == "Last run: run 1, Setup trade, SPY 1d."


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = trade(market()).text
    assert "Trades n=1 " in text
    assert "Not recorded; not in the try count." in text


FLAT = market().assign(high=100.0, low=100.0)


@pytest.mark.parametrize(
    ("bars", "options", "words"),
    [
        (market(), {"warmup": -1}, "warmup must be 0 or more"),
        (market(), {"direction": "up"}, "direction must be"),
        (market(), {"max_bars": 0}, "max_bars must be a whole number"),
        (market(), {"stop_atr": 0}, "The stop"),
        (market(), {"stop_pct": -1}, "The stop"),
        (market(), {"target_r": 0}, "leave it out for no target"),
        (market(b30=(100, 99, 98, 99)), {}, "cannot be traded: .* open outside its bar range"),
        (FLAT, {}, "Send stop_pct instead"),
    ],
)
def test_a_call_that_cannot_be_answered_says_what_to_change(bars, options, words) -> None:
    with pytest.raises(SetupLabError, match=words):
        trade(bars, **options)
    assert read_rows() == []


def test_a_short_trade_says_that_borrowed_shares_are_not_counted() -> None:
    said = "The cost of borrowing the shares for a short trade is not counted."
    assert said in trade(market(), direction="short").text
    assert said not in trade(market()).text
