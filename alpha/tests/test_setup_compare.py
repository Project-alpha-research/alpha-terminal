"""Is this my signal, or was everything going up? One setup beside five fair comparisons.

Every market is made up here. The planted one only has a trend, so a rule that follows the trend
beats random dates and does not beat other dates in the same trend. The random walks have nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.setup_lab import SetupLabError, compare, compare_setup
from alpha_terminal.setup_lab.states import states

pytestmark = pytest.mark.usefixtures("state")

DAY = 86400
START = 1577836800  # 2020-01-01
RANGED = ("same_kind", "drift", "mirror", "random_exits")
KIND_SENTENCE = (
    "The setup did better than any date, but not better than other dates in the same kind of "
    "market."
)


def frame(opened, close) -> pd.DataFrame:
    opened, close = np.asarray(opened, dtype=float), np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(close)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) * 1.001,
            "low": np.minimum(opened, close) * 0.999,
            "close": close,
            "volume": 1000.0 + np.arange(len(close)),
        }
    )


def from_moves(moves: np.ndarray) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(moves))
    return frame(np.r_[100.0, close[:-1]], close)


def walk(seed: int, count: int = 3000) -> pd.DataFrame:
    return from_moves(np.random.default_rng(seed).normal(0, 0.01, count))


def planted(seed: int) -> pd.DataFrame:
    drift = np.where(np.arange(3000) // 500 % 2 == 0, 0.002, -0.002)
    return from_moves(np.random.default_rng(seed).normal(0, 0.008, 3000) + drift)


def flat(count: int = 90) -> pd.DataFrame:
    return frame(np.full(count, 100.0), np.full(count, 100.0))


def new_month_in_an_uptrend(df: pd.DataFrame) -> pd.Series:
    month = pd.to_datetime(df.ts, unit="s").dt.month
    return (month != month.shift(1)) & (df.close > df.close.rolling(200).mean())


def at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


def asked(df: pd.DataFrame, rule=new_month_in_an_uptrend, **change):
    base = {"symbol": "SPY", "warmup": 200, "commission_pct": 0, "borrow_pct": 0}
    return compare_setup(df, rule, **(base | change))


def holds_0(row: dict) -> bool:
    return row["range"][0] <= 0 <= row["range"][1]


# What the comparisons tell apart


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_trend_beats_random_dates_and_not_dates_in_the_same_trend(seed: int) -> None:
    result = asked(planted(seed))
    lines = result.data["lines"]
    assert result.data["horizons"][20]["range"][0] > 0
    assert holds_0(lines["same_kind"])
    assert lines["same_kind"]["mean"] > 0.01
    assert result.data["shuffled"]["read"] == 200
    assert result.data["shuffled"]["share"] <= 0.05
    assert KIND_SENTENCE in result.text
    assert "cannot be told apart from other dates in the same kind of market" in result.text
    assert "cannot be told apart from random dates" not in result.text


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_random_walk_has_nothing_to_tell_apart(seed: int) -> None:
    result = asked(walk(seed))
    assert all(holds_0(result.data["lines"][name]) for name in RANGED)
    assert 0.05 <= result.data["shuffled"]["share"] <= 0.95
    assert KIND_SENTENCE not in result.text
    for words in (
        "other dates in the same kind of market",
        "plain drift",
        "the same entries sold short",
        "the same entries with random exits",
    ):
        assert f"cannot be told apart from {words}" in result.text


def test_a_setup_that_did_worse_than_random_dates_is_not_said_to_do_better() -> None:
    df = planted(1)
    falling = lambda d: new_month_in_an_uptrend(d.assign(close=1 / d.close))  # noqa: E731
    result = asked(df, falling)
    assert result.data["horizons"][20]["range"][1] < 0
    assert holds_0(result.data["lines"]["same_kind"])
    assert KIND_SENTENCE not in result.text


# Each line by hand


def one_trade() -> pd.DataFrame:
    """Bought at 100 at the open of bar 31, sold at 110 at the close of bar 50."""
    df = flat()
    df.loc[50, ["high", "close"]] = 110.0
    return df


def test_the_setup_and_its_mirror_by_hand() -> None:
    result = compare_setup(one_trade(), at(30), symbol="SPY", commission_pct=0.1, borrow_pct=1)
    mirror = result.data["lines"]["mirror"]
    assert result.data["horizons"][20]["mean"] == pytest.approx(0.098)
    assert mirror["mean"] == pytest.approx(-0.10 - 0.002 - 0.01 * 20 / 365)
    assert mirror["diff"] == pytest.approx(0.098 + 0.10 + 0.002 + 0.01 * 20 / 365)
    assert "+9.80%" in result.text
    assert "-10.25%" in result.text
    assert "borrow cost 1.00% a year, an assumption" in result.text


def test_the_borrow_cost_counts_the_days_of_the_calendar() -> None:
    df = one_trade()
    df["ts"] = START + np.arange(len(df)) * 3 * DAY
    result = compare_setup(df, at(30), symbol="SPY", commission_pct=0, borrow_pct=10)
    # From bar 31 to bar 50 is 19 steps of 3 days, and the first day counts too.
    assert result.data["lines"]["mirror"]["mean"] == pytest.approx(-0.10 - 0.10 * 58 / 365)


def test_plain_drift_is_every_usable_bar_held_as_long() -> None:
    result = compare_setup(one_trade(), at(30), symbol="SPY", commission_pct=0.1)
    drift = result.data["lines"]["drift"]
    # 70 bars have 20 bars after them, and one of them ends at 110.
    assert drift["mean"] == pytest.approx(0.10 / 70 - 0.002)
    assert (drift["diff"], drift["range"]) == (pytest.approx(0.098 - drift["mean"]), None)


@pytest.mark.parametrize(("commission", "mean"), [(0, 0.05), (0.1, 0.048)])
def test_random_exits_are_held_from_1_to_twice_the_horizon_less_1(commission, mean) -> None:
    # The close is 1% higher for each bar held after each of ten matches; the opens stay at 100.
    matches = range(30, 1030, 100)
    close = np.full(1090, 100.0)
    for bar in matches:
        close[bar + 1 : bar + 60] = 100.0 + np.arange(1, 60)
    df = frame(np.full(1090, 100.0), close)
    result = compare_setup(df, at(*matches), symbol="SPY", horizon=5, commission_pct=commission)
    row = result.data["lines"]["random_exits"]
    assert row["setup"] == pytest.approx(mean)
    assert row["mean"] == pytest.approx(mean, abs=0.0015)
    # A hold of 1 to 9 bars has a spread of 2.58%, and both the holds and the matches are drawn:
    # 1.96 * 2.58% * root(1.9 / 10) = 2.2%. Both sides pay the commission, so it leaves the range
    # where it was.
    assert row["range"] == pytest.approx((-0.022, 0.022), abs=0.0025)


def test_a_match_without_room_for_a_random_exit_is_left_out_and_counted() -> None:
    df = one_trade()
    result = compare_setup(df, at(30, 65), symbol="SPY", commission_pct=0)
    row = result.data["lines"]["random_exits"]
    assert (result.data["horizons"][20]["n"], row["n"], row["left_out"]) == (2, 1, 1)
    # Its own mean over the match that stays, not over both.
    assert row["setup"] == pytest.approx(0.10)
    (line,) = [text for text in result.text.splitlines() if text.startswith("5. ")]
    assert "1 match left out" in line
    assert "+10.00%" in line


def test_a_match_without_a_label_is_left_out_of_the_matched_dates_and_counted() -> None:
    result = compare_setup(walk(5, 600), at(100, 300, 400), symbol="SPY", seconds=0)
    row = result.data["lines"]["same_kind"]
    assert (row["n"], row["left_out"]) == (2, 1)
    (line,) = [text for text in result.text.splitlines() if text.startswith("1. ")]
    assert "1 match left out" in line
    none = compare_setup(flat(), at(30), symbol="SPY", seconds=0)
    assert none.data["lines"]["same_kind"]["range"] is None
    (line,) = [text for text in none.text.splitlines() if text.startswith("1. ")]
    assert "no figure, 1 match left out" in line


def test_a_matched_date_is_never_the_match_itself() -> None:
    # Only the match gains, so any date that is not the match returns 0.
    df = frame(np.full(400, 100.0), np.full(400, 100.0))
    df.loc[320, ["high", "close"]] = 110.0
    row = compare_setup(df, at(300), symbol="SPY", commission_pct=0).data["lines"]["same_kind"]
    assert (row["setup"], row["mean"]) == (pytest.approx(0.10), 0.0)


def returning(close: pd.Series, wanted: np.ndarray, horizon: int) -> pd.DataFrame:
    """Bars with these closes, each opening where a match on the bar before returns `wanted`.

    The labels of line 1 read closes only, so the opens set the returns and move no label.
    """
    opened = close.to_numpy(copy=True)
    opened[1 : len(close) - horizon + 1] = close[horizon:] / (1 + wanted[: len(close) - horizon])
    return frame(opened, close)


def test_matched_dates_share_the_side_of_the_average_and_the_volatility_third() -> None:
    close = walk(5, 1500).close
    kinds = states(walk(5, 1500))[["200-bar average", "volatility"]].apply(tuple, axis=1)
    gains = {
        ("above", "calm third"): 0.01,
        ("above", "middle third"): 0.02,
        ("above", "wild third"): 0.03,
        ("below", "calm third"): 0.04,
        ("below", "middle third"): 0.05,
        ("below", "wild third"): 0.06,
    }
    df = returning(close, kinds.map(gains).fillna(0.5).to_numpy(dtype=float), 5)
    for kind, gain in gains.items():
        bar = int(np.flatnonzero(kinds == kind)[0])
        result = compare_setup(df, at(bar), symbol="SPY", horizon=5, commission_pct=0, seconds=0)
        assert result.data["lines"]["same_kind"]["mean"] == pytest.approx(gain), kind


def test_a_matched_date_is_drawn_anew_in_each_draw() -> None:
    # Ten matches return 10%; every other date returns 1% or 3%, by turns.
    matches = range(300, 1500, 120)
    wanted = np.where(np.arange(1500) % 2 == 0, 0.01, 0.03)
    wanted[matches] = 0.10
    df = returning(walk(5, 1500).close, wanted, 5)
    result = compare_setup(df, at(*matches), symbol="SPY", horizon=5, commission_pct=0, seconds=0)
    row = result.data["lines"]["same_kind"]
    assert row["mean"] == pytest.approx(0.02, abs=0.002)
    # The spread of 1% of the dates and the draw of the matches: 8% less and plus 0.85%.
    assert row["range"] == pytest.approx((0.0715, 0.0885), abs=0.003)


# The shuffled histories


def is_real(df: pd.DataFrame) -> bool:
    """The volume of these bars counts up, so only a shuffled copy has it out of order.

    The look-ahead check changes the bars after the match on bar 30, so only those up to it count.
    """
    return df.volume.iloc[:31].is_monotonic_increasing


def stepped(moves: dict[int, float]) -> pd.DataFrame:
    """90 bars that open at the close before and stand still, except the bars of `moves`."""
    steps = np.zeros(90)
    steps[list(moves)] = list(moves.values())
    close = 100 * np.cumprod(1 + steps)
    return frame(np.r_[100.0, close[:-1]], close)


def test_the_shuffled_histories_pay_the_commission() -> None:
    found = compare_setup(flat(), at(30), symbol="SPY", commission_pct=0.1).data["shuffled"]
    assert (found["low"], found["middle"], found["high"]) == pytest.approx((-0.002,) * 3)


def test_a_match_inside_the_warm_up_of_a_shuffled_history_does_not_count() -> None:
    def rule(df: pd.DataFrame) -> pd.Series:
        return df.index == (30 if is_real(df) else 5)

    found = compare_setup(flat(), rule, symbol="SPY", warmup=20).data["shuffled"]
    assert (found["read"], found["no_match"], found["with_match"]) == (200, 200, 0)


def test_matches_close_together_in_a_shuffled_history_are_one() -> None:
    def rule(df: pd.DataFrame) -> pd.Series:
        # True on the bar before the 10% day and on the day itself, which returns 0.
        big = df.close > df.open * 1.05
        return big | big.shift(-1, fill_value=False)

    result = compare_setup(stepped({40: 0.10}), rule, symbol="SPY", horizon=1, commission_pct=0)
    found = result.data["shuffled"]
    assert found["with_match"] == 200
    assert (found["low"], found["middle"], found["high"]) == pytest.approx((0.10,) * 3)


def test_the_shuffled_histories_show_their_5th_to_95th_percentile() -> None:
    # In order, the 5th percentile of 200 means lies at the 10th and the 11th from the bottom.
    wanted = iter([-0.2] * 8 + [-0.1] * 7 + [0.0] * 170 + [0.1] * 7 + [0.2] * 8)

    def rule(df: pd.DataFrame) -> pd.Series:
        if is_real(df):
            return df.index == 30
        moves = (df.close / df.open - 1).to_numpy()
        return df.index == np.flatnonzero(np.isclose(moves[1:], next(wanted)))[0]

    df = stepped({20: 0.1, 40: -0.1, 60: 0.2, 80: -0.2})
    result = compare_setup(df, rule, symbol="SPY", horizon=1, commission_pct=0)
    found = result.data["shuffled"]
    assert found["with_match"] == 200
    assert (found["low"], found["middle"], found["high"]) == pytest.approx((-0.1, 0.0, 0.1))
    (line,) = [text for text in result.text.splitlines() if text.startswith("2. ")]
    assert "-10.00%" in line
    assert "+10.00%" in line


def seen_histories(df: pd.DataFrame, **options) -> list[pd.DataFrame]:
    seen: list[pd.DataFrame] = []

    def rule(bars: pd.DataFrame) -> pd.Series:
        if not is_real(bars):
            seen.append(bars)
        return bars.index == 30

    compare_setup(df, rule, symbol="SPY", **options)
    return seen


def test_a_shuffled_history_keeps_its_ends_its_dates_and_each_volume_with_its_bar() -> None:
    df = walk(8, 120)
    df["open"] *= np.exp(np.random.default_rng(1).normal(0, 0.004, 120))
    copies = seen_histories(df)
    assert len(copies) == 200
    shape = dict(zip(df.volume, df.close / df.open, strict=True))
    for copy in copies:
        assert copy.iloc[0][["open", "close"]].tolist() == df.iloc[0][["open", "close"]].tolist()
        assert copy.close.iloc[-1] == pytest.approx(df.close.iloc[-1], rel=1e-9)
        assert copy.ts.equals(df.ts)
        assert sorted(copy.volume) == sorted(df.volume)
        moves = copy.close / copy.open
        assert moves.tolist() == pytest.approx([shape[volume] for volume in copy.volume], rel=1e-9)
    assert not copies[0].close.equals(copies[1].close)


def test_a_bar_whose_high_and_low_do_not_hold_its_prices_is_shuffled_too() -> None:
    df = walk(8, 120)
    df.loc[40, ["high", "low"]] = [df.close[40] * 0.99, df.close[40] * 1.01]
    assert len(seen_histories(df)) == 200


def test_prices_that_cannot_be_shuffled_leave_the_other_lines() -> None:
    df = one_trade()
    df.loc[10, "low"] = 0.0
    result = compare_setup(df, at(30, 65), symbol="SPY")
    assert "2. The same rule on shuffled histories: no figure" in result.text
    assert "OHLC prices must be finite and positive" in result.text
    assert result.data["lines"]["mirror"]["diff"] is not None


def test_copies_without_a_match_and_copies_that_raise_are_counted_and_the_others_go_on() -> None:
    calls = {"shuffled": 0}

    def rule(df: pd.DataFrame) -> pd.Series:
        if not is_real(df):
            calls["shuffled"] += 1
        copy = calls["shuffled"]
        if copy in (3, 5):
            raise KeyError("no such column")
        return df.index == (30 if copy < 150 else -1)

    result = compare_setup(one_trade(), rule, symbol="SPY")
    found = result.data["shuffled"]
    assert (found["read"], found["no_match"], found["with_match"]) == (200, 51, 147)
    assert list(found["errors"]) == [3, 5]
    assert "51 had no match" in result.text
    assert "The rule raised an error on 2 (copies 3, 5; the first: KeyError" in result.text


def test_the_shuffles_stop_when_the_seconds_are_used_up(monkeypatch) -> None:
    clock = iter(range(1000))
    monkeypatch.setattr(compare, "monotonic", lambda: next(clock))
    result = compare_setup(one_trade(), at(30), symbol="SPY", seconds=8)
    assert result.data["shuffled"]["read"] == 7
    assert "7 of 200 shuffled histories were read in 8 seconds" in result.text
    none = compare_setup(one_trade(), at(30), symbol="SPY", seconds=0)
    assert none.data["shuffled"]["read"] == 0
    assert "2. The same rule on shuffled histories: no figure" in none.text
    assert "0 of 200 shuffled histories were read in 0 seconds" in none.text


# Look-ahead


def test_bars_after_the_last_exit_move_nothing_that_was_known() -> None:
    def rule(df: pd.DataFrame) -> pd.Series:
        return new_month_in_an_uptrend(df) & (df.index < 950)

    before = walk(2, 1500)
    one = asked(before, rule, commission_pct=0.1, borrow_pct=1, seconds=0)
    cut = one.data["match_bars"][-1] + 2 * 20  # the last random exit is on the bar before it
    after = before.copy()
    names = ["open", "high", "low", "close", "volume"]
    after.loc[cut:, names] = 3 * walk(9, 1500).loc[cut:, names]
    two = asked(after, rule, commission_pct=0.1, borrow_pct=1, seconds=0)
    assert len(one.data["match_bars"]) > 5
    assert one.data["match_bars"] == two.data["match_bars"]
    assert one.data["match_labels"] == two.data["match_labels"]
    assert states(before)[:cut].equals(states(after)[:cut])
    assert one.data["lines"]["mirror"] == two.data["lines"]["mirror"]
    assert one.data["lines"]["random_exits"] == two.data["lines"]["random_exits"]
    assert one.data["lines"]["drift"] != two.data["lines"]["drift"]


def cheat(df: pd.DataFrame) -> pd.Series:
    return (df.index % 15 == 0) & (df.close.shift(-1) > df.close)


def test_a_rule_that_reads_the_next_bar_is_flagged_and_the_text_stays_short() -> None:
    df = walk(3, 900)
    df.attrs["note"] = "n" * 500
    result = compare_setup(df, cheat, symbol="LONGNAME/USD", commission_pct=-1)
    assert "Look-ahead suspected at bar " in result.text
    assert "more look-ahead sentences are left out" in result.text
    assert len(result.text) < 3000
    assert [line[:3] for line in result.text.splitlines() if line[1:3] == ". "] == [
        "1. ", "2. ", "3. ", "4. ", "5. "
    ]  # fmt: skip
    assert "Look-ahead" not in asked(walk(3), seconds=0).text


# The text and the record


def test_the_text_states_what_it_rests_on() -> None:
    text = asked(walk(1), at(300, 312)).text
    for words in (
        "UTC days",
        "survivors only",
        "0.00% a side (as sent), not after costs",
        "h=20: matches overlap, so they are not independent",
        "earlier ",
        "| recent ",
        "Shuffling also removes trends, calm and wild spells and calendar effects, so a result "
        "above it can come from those.",
    ):
        assert words in text
    assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())
    assert "overlap" not in asked(walk(1), at(300, 330), seconds=0).text


def test_the_same_question_twice_is_the_same_text_and_the_same_look(without_repeat) -> None:
    first, second = asked(walk(1, 900)), asked(walk(1, 900))
    assert "Recorded as one try." in first.text
    again = "The same look as run 1, so no new try (run 2)."
    assert first.text.replace("Recorded as one try.", again) == without_repeat(second.text)
    one, two = read_rows()
    assert (one["source"], one["kind"]) == ("setup_compare", "setup_compare")
    assert one["variants"] == 1
    assert one["look_key"] == two["look_key"]
    assert len(one["look_key"]) == 64
    assert one["options"]["horizons"] == [20]
    assert one["options"]["borrow_pct"] == 0
    assert runs_frame([one])["kind"].tolist() == [12]
    assert list(KIND_CODES.values()).count(12) == 1
    assert headline_lines(one)[0].startswith("Last run: run 1, Setup beside comparisons, ")


def test_every_setting_makes_another_look() -> None:
    df = one_trade()
    for bars, rule, change in (
        (df, at(30), {}),
        (df.assign(close=df.close + 1), at(30), {}),
        (df.assign(ts=df.ts + DAY), at(30), {}),
        (df, at(31), {}),
        (df, at(30), {"symbol": "QQQ"}),
        (df, at(30), {"warmup": 1}),
        (df, at(30), {"horizon": 19}),
        (df, at(30), {"commission_pct": 0.2}),
        (df, at(30), {"borrow_pct": 2}),
        (df, at(30), {"seed": 8}),
    ):
        compare_setup(bars, rule, **({"symbol": "SPY", "seconds": 0} | change))
    keys = [row["look_key"] for row in read_rows()]
    assert len(set(keys)) == len(keys) == 10


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = compare_setup(one_trade(), at(30), symbol="SPY").text
    assert text.splitlines()[1].startswith("Not recorded; not in the try count.")
    assert "-10.25%" in text
    assert "Recorded" not in text


@pytest.mark.parametrize(
    ("rule", "words"),
    [
        (at(), "The rule matched no bar of SPY, so there is nothing to compare."),
        (at(80), "No match of SPY has 20 bars after it yet."),
    ],
)
def test_no_match_is_one_sentence_and_no_try(rule, words: str) -> None:
    assert compare_setup(flat(), rule, symbol="SPY").text == words
    assert read_rows() == []


@pytest.mark.parametrize(
    ("options", "words"),
    [
        ({"warmup": -1}, "warmup must be 0 or more and horizon 1 or more"),
        ({"horizon": 0}, "warmup must be 0 or more and horizon 1 or more"),
        ({"borrow_pct": -1}, "borrow_pct must be a number of 0 or more"),
        ({"borrow_pct": float("nan")}, "borrow_pct must be a number of 0 or more"),
        ({"seed": -1}, "seed must be a whole number of 0 or more"),
    ],
)
def test_an_impossible_setting_is_named(options: dict, words: str) -> None:
    with pytest.raises(SetupLabError, match=words):
        compare_setup(flat(), at(30), symbol="SPY", **options)
