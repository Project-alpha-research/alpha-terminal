"""When does a setup work: the fixed slices, how surprising each is, and the text the owner reads.

Every market is made up here. The planted one has an effect only after a deep fall; the random ones
have none, so what they show is luck.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.setup_lab import SetupLabError, when_it_works
from alpha_terminal.setup_lab.states import QUESTIONS, states
from alpha_terminal.setup_lab.when import SINCE, bars_since_match, corrected, surprise

pytestmark = pytest.mark.usefixtures("state")

DAY = 86400
START = 1420070400  # Thursday 2015-01-01
SLICE_LINE = re.compile(
    r"^.+ \| \d+ [+-]\d+\.\d\d [+-]\d+\.\d\d \| "
    r"(none|[+-]\d+\.\d\d) \d+, (none|[+-]\d+\.\d\d) \d+ \| \d\.\d{4} \d\.\d{3}$"
)


def frame(opened, close, high=None, low=None, volume=0.0) -> pd.DataFrame:
    opened, close = np.asarray(opened, dtype=float), np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(close)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) if high is None else high,
            "low": np.minimum(opened, close) if low is None else low,
            "close": close,
            "volume": volume,
        }
    )


def walk(seed: int, count: int) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, count)))
    return frame(np.r_[100.0, close[:-1]], close)


def full_walk(seed: int, count: int) -> pd.DataFrame:
    """A walk with gaps, wicks and volume, so every question has every answer."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, count)))
    opened = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.006, count))
    high = np.maximum(opened, close) * np.exp(rng.exponential(0.01, count))
    low = np.minimum(opened, close) * np.exp(-rng.exponential(0.01, count))
    return frame(opened, close, high, low, rng.lognormal(10, 1, count))


def at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


def slice_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if SLICE_LINE.match(line)]


def by_slice(result) -> dict[tuple[str, str], dict]:
    return {(row["question"], row["label"]): row for row in result.data["slices"]}


# The slices


@pytest.mark.parametrize("k", [100, 250, 300, 500, 777, 1100])
def test_a_label_never_depends_on_a_later_bar(k: int) -> None:
    df = full_walk(5, 1200)
    pd.testing.assert_frame_equal(states(df.iloc[:k]), states(df).iloc[:k])


def test_the_wick_words() -> None:
    df = frame([100, 109, 100], [101, 109.5, 100], high=[110, 110, 100], low=[99, 100, 100])
    assert states(df)["wick"].tolist() == ["long upper", "long lower", "neither"]


def test_a_question_has_no_label_before_its_history_is_there() -> None:
    known = states(full_walk(5, 400)).notna()
    first = {question: int(known[question].argmax()) for question in QUESTIONS}
    assert (first["volatility"], first["200-bar average"]) == (80, 199)
    assert (first["volume"], first["fall from the 60-bar high"]) == (60, 59)
    assert (first["weekday"], first["wick"], first["gap at the open"]) == (0, 0, 1)
    assert known.iloc[199:].all(axis=None)


def test_the_words_of_day_fall_and_gap() -> None:
    close = np.r_[np.full(60, 100.0), 96.0, 90.0, 80.0]
    got = states(frame(np.r_[np.full(60, 100.0), 100.6, 95.9, 89.0], close))
    assert got["weekday"].tolist()[:4] == ["Thursday", "Friday", "Saturday", "Sunday"]
    assert got["fall from the 60-bar high"].tolist()[60:] == ["under 5%", "5% to 15%", "over 15%"]
    assert got["gap at the open"].tolist()[60:] == ["up 0.5% or more", "small", "down 0.5% or more"]


def test_the_distance_to_the_last_kept_match() -> None:
    got = bars_since_match(100, [5, 30])
    assert got[0] == got[5] == "over 60 or no match before"
    assert (got[6], got[15], got[16], got[25]) == (None, None, "11 to 20", "11 to 20")
    # Bar 30 is a match itself: its distance is to the one before it.
    assert (got[26], got[30], got[31]) == ("21 to 60", "21 to 60", None)
    assert (got[90], got[91]) == ("21 to 60", "over 60 or no match before")


# How surprising


def test_a_mean_no_draw_reaches_has_the_smallest_p() -> None:
    ordinary = np.r_[np.zeros(995), np.ones(5)]
    assert surprise(np.ones(5), ordinary, np.random.default_rng(1)) == pytest.approx(1 / 2001)


def test_all_bars_of_a_slice_are_no_surprise() -> None:
    ordinary = np.random.default_rng(1).normal(size=37)
    assert surprise(ordinary[::-1], ordinary, np.random.default_rng(1)) == 1.0


def test_no_bar_is_drawn_twice() -> None:
    # Nine of 10 bars are drawn: only leaving out the 1 gets as far from the mean as the nine zeros.
    # With a bar put back after each draw, p would be about 0.6.
    ordinary = np.array([0.0] * 9 + [1.0])
    p = surprise(np.zeros(9), ordinary, np.random.default_rng(1))
    assert p == pytest.approx(0.1, abs=0.03)


def test_a_low_mean_surprises_as_much_as_a_high_one() -> None:
    # One of 10 bars is drawn; the largest and the smallest are equally far from the mean of 0.
    ordinary = np.array([-5.0, 5.0, *[0.0] * 8])
    for own in (-5.0, 5.0):
        assert surprise(np.array([own]), ordinary, np.random.default_rng(1)) == pytest.approx(
            0.2, abs=0.03
        )


def test_the_corrected_p_counts_every_slice() -> None:
    # Benjamini and Hochberg by hand: 0.01*4/1, 0.02*4/2, 0.03*4/3 and 0.5*4/4.
    assert corrected([0.5, 0.01, 0.03, 0.02]) == pytest.approx([0.5, 0.04, 0.04, 0.04])


# The whole call


def every_15th(df: pd.DataFrame) -> pd.Series:
    return pd.Series((df.index >= 60) & (df.index % 15 == 0))


def planted() -> pd.DataFrame:
    """After a match more than 15% under the 60-bar high, the next five moves get 1% more."""
    moves = np.random.default_rng(2).normal(0, 0.02, 2500)
    closes: list[float] = []
    close = 100.0
    for t, move in enumerate(moves):
        close *= np.exp(move)
        closes.append(close)
        if t >= 60 and t % 15 == 0 and close < 0.85 * max(closes[-60:]):
            moves[t + 1 : t + 6] += 0.01
    return frame(np.r_[100.0, closes[:-1]], closes)


def test_an_effect_that_is_there_only_after_a_deep_fall_is_found_there() -> None:
    result = when_it_works(planted(), every_15th, symbol="SPY", warmup=60)
    fall = "fall from the 60-bar high"
    rows = by_slice(result)
    deep = rows[fall, "over 15%"]
    assert deep["mean"] - deep["ordinary"] > 0.015
    assert deep["corrected_p"] < 0.05
    assert rows[fall, "under 5%"]["corrected_p"] > 0.2
    assert rows[fall, "5% to 15%"]["corrected_p"] > 0.2
    (line,) = [row for row in slice_lines(result.text) if row.startswith("fall over 15% | ")]
    assert line.startswith("fall over 15% | 36 +4.")
    assert deep["earlier"]["n"] + deep["recent"]["n"] == deep["n"] == 36


def test_random_prices_show_no_more_than_luck() -> None:
    raw, fixed = [], []
    for seed in range(20):
        mask = np.random.default_rng(1000 + seed).random(2500) < 0.06
        result = when_it_works(
            walk(seed, 2500), lambda df, mask=mask: mask[: len(df)], symbol="RANDOM"
        )
        raw += [row["p"] for row in result.data["slices"]]
        fixed += [row["corrected_p"] for row in result.data["slices"]]
    assert len(raw) > 300
    assert 0.01 <= np.mean(np.array(raw) < 0.05) <= 0.10
    assert np.mean(np.array(fixed) < 0.05) <= 0.02


def hand_made() -> pd.DataFrame:
    """90 flat bars; the bars at 20 and 75 close 10% and 4% higher two bars later."""
    close = np.full(90, 100.0)
    close[22], close[77] = 110.0, 104.0
    return frame(np.full(90, 100.0), close, high=120.0, low=99.0)


def test_the_figures_of_one_slice_by_hand() -> None:
    result = when_it_works(hand_made(), at(20, 75, 89), symbol="SPY", horizon=2, commission_pct=0.5)
    row = by_slice(result)["wick", "long upper"]
    # Each trade pays 0.5% twice. 88 bars have two bars after them, two of them gain, and one of
    # the 88 (bar 22, which closes at 110 of 99 to 120) has no long wick.
    assert row["n"] == 2
    assert row["mean"] == pytest.approx((0.10 + 0.04) / 2 - 0.01)
    assert row["ordinary"] == pytest.approx(0.14 / 87 - 0.01)
    assert row["earlier"] == {"n": 1, "mean": pytest.approx(0.09)}
    assert row["recent"] == {"n": 1, "mean": pytest.approx(0.03)}
    first = result.text.splitlines()[0]
    assert "2 matches, mean +6.00% 2 bars later" in first
    assert "all 88 usable bars -0.84%" in first
    assert "1 more match is too recent" in first
    assert "wick long upper | 2 +6.00 -0.84 | +9.00 1, +3.00 1 | " in result.text
    # Bar 20 has a label for the day, the wick, the gap and the last match; bar 75 the fall too.
    assert (
        "Matches with a label not known yet: 200-bar average 2, volatility 2, "
        "fall from the 60-bar high 1." in result.text
    )
    assert "Volume is left out: this market reports none." in result.text
    assert "UTC days" in result.text
    assert "survivors only" in result.text
    assert "0.50% a side (as sent)" in result.text


def test_several_matches_too_recent_are_counted() -> None:
    text = when_it_works(hand_made(), at(20, 60, 75), symbol="SPY", horizon=40).text
    assert "1 match, mean " in text
    assert "2 more matches are too recent." in text


def every_slice(**options):
    df = full_walk(11, 2500)
    steps = np.random.default_rng(4).choice([12, 13, 17, 26, 40, 75], 200)
    bars = 210 + np.cumsum(steps)
    return when_it_works(df, at(*bars), symbol="LONGNAME/USD", warmup=200, **options)


def test_all_27_slices_fit_in_the_text() -> None:
    result = every_slice(horizon=20)
    assert len(result.text) < 3000
    assert len(slice_lines(result.text)) == 27
    labels = {**QUESTIONS, **SINCE}
    assert list(by_slice(result)) == [(q, word) for q, words in labels.items() for word in words]
    assert (
        "27 slices were looked at. By luck alone about 1 in 20 has a p under 0.05. "
        "The corrected p counts all of them." in result.text
    )
    assert "The slices overlap: one effect can show in several." in result.text
    assert "No match in:" not in result.text


def test_only_a_long_horizon_says_that_matches_overlap() -> None:
    sentence = "Matches can overlap at this horizon, so the p values are too small."
    assert sentence in every_slice(horizon=11).text
    assert sentence not in every_slice(horizon=10).text


def test_a_slice_without_a_match_is_named_and_not_counted() -> None:
    result = when_it_works(hand_made(), at(20, 75), symbol="SPY", horizon=2)
    (line,) = [row for row in result.text.splitlines() if row.startswith("No match in: ")]
    assert "wick long lower, wick neither" in line
    assert "volume" not in line
    printed = slice_lines(result.text)
    assert len(printed) + line.count(", ") + 1 == 24  # the 27 without the three of volume
    assert f"{len(printed)} slices were looked at." in result.text
    assert read_rows()[-1]["variants"] == len(printed)


def test_bars_after_the_horizon_move_no_earlier_match() -> None:
    def above_its_mean(df: pd.DataFrame) -> pd.Series:
        return df.close > df.close.rolling(20).mean()

    before, horizon, cut = full_walk(3, 900), 5, 600
    after = before.copy()
    other = full_walk(4, 900)
    for name in ("open", "high", "low", "close", "volume"):
        after.loc[cut:, name] = 3 * other.loc[cut:, name]
    one, two = (
        when_it_works(df, above_its_mean, symbol="SPY", warmup=20, horizon=horizon).data["matches"]
        for df in (before, after)
    )
    assert one != two
    early = [match for match in one if match["bar"] + horizon < cut]
    assert len(early) > 10
    assert early == [match for match in two if match["bar"] + horizon < cut]


def test_a_rule_that_reads_the_next_bar_is_flagged() -> None:
    cheat = when_it_works(walk(3, 400), lambda df: df.close.shift(-1) > df.close, symbol="SPY")
    assert "Look-ahead suspected at bar " in cheat.text
    clean = when_it_works(walk(3, 400), lambda df: df.close > df.open, symbol="SPY")
    assert "Look-ahead" not in clean.text


def test_one_call_is_one_row_that_counts_its_slices(without_repeat) -> None:
    first, second = every_slice(), every_slice()
    fresh = "Recorded; each slice counts as one try."
    again = "The same look as run 1, so no new try (run 2)."
    assert first.text.replace(fresh, again) == without_repeat(second.text) != first.text
    one, two = read_rows()
    assert (one["source"], one["kind"]) == ("when_it_works", "when_it_works")
    assert one["variants"] == len(slice_lines(first.text)) == 27
    assert one["look_key"] == two["look_key"]
    assert len(one["look_key"]) == 64
    assert one["options"]["horizons"] == [5]
    assert (one["costs"]["pct"], one["costs"]["from"]) == (0.1, "default")
    assert runs_frame([one])["kind"].tolist() == [8]
    assert headline_lines(one)[0].startswith("Last run: run 1, When it works, ")


def test_every_setting_makes_another_look() -> None:
    df = hand_made()
    moved = df.assign(close=df.close + 1)
    later = df.assign(ts=df.ts + DAY)
    base = {"symbol": "SPY", "horizon": 2, "warmup": 0, "commission_pct": 0.1, "seed": 7}
    for bars, rule, change in (
        (df, at(20, 75), {}),
        (moved, at(20, 75), {}),
        (later, at(20, 75), {}),
        (df, at(20, 74), {}),
        *(
            (df, at(20, 75), change)
            for change in (
                {"symbol": "QQQ"},
                {"horizon": 3},
                {"warmup": 1},
                {"commission_pct": 0.2},
                {"seed": 8},
            )
        ),
    ):
        when_it_works(bars, rule, **{**base, **change})
    keys = [row["look_key"] for row in read_rows()]
    assert len(set(keys)) == len(keys) == 9


def test_a_commission_of_0_is_said() -> None:
    result = every_slice(commission_pct=0)
    assert "not after costs" in result.text
    assert "not after costs" not in every_slice().text
    assert "commission_pct was -1" in every_slice(commission_pct=-1).text


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = every_slice().text
    assert len(slice_lines(text)) == 27
    assert text.splitlines()[1].startswith("Not recorded; not in the try count.")
    assert "Recorded" not in text


@pytest.mark.parametrize(
    ("rule", "options", "words"),
    [
        (at(), {}, "The rule matched no bar of SPY"),
        (at(3), {"warmup": 10}, "The rule matched no bar of SPY"),
        (at(88), {}, "No match of SPY has 5 bars after it yet"),
        (at(20), {"warmup": 85}, "SPY has 90 bars, too few"),
    ],
)
def test_nothing_to_slice_is_one_sentence(rule, options: dict, words: str) -> None:
    text = when_it_works(hand_made(), rule, symbol="SPY", **options).text
    assert text.startswith(words)
    assert text.count(".") == 1
    assert read_rows() == []


@pytest.mark.parametrize("options", [{"warmup": -1}, {"horizon": 0}])
def test_an_impossible_window_is_named(options: dict) -> None:
    with pytest.raises(SetupLabError, match="warmup must be 0 or more and horizon 1 or more"):
        when_it_works(hand_made(), at(20), symbol="SPY", **options)
