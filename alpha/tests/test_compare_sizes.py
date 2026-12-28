"""`compare_sizes`: five size rules on the same trades, each with the same average size.

The weights are tested on trades made here; the table, the tries and the text on real runs through
our engine. The expected figures are worked by hand or read from the run itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.sizing import compare_sizes
from alpha_terminal.sizing.compare import RULES, book, size_rules
from lse_terminal.backtest.contract import Trade

SAME, STOP, STEADY, FALL, GAIN = RULES
EVERY_20 = "trades = [{'entry_i': i, 'exit_i': i + 7} for i in range(30, len(df) - 7, 20)]"


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def bars(returns: np.ndarray) -> pd.DataFrame:
    """Daily bars with these returns into each close; each bar opens at the close before."""
    close = 100 * np.cumprod(1 + returns)
    opens = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(len(close)) * 86400,
            "open": opens,
            "high": np.maximum(opens, close) * 1.002,
            "low": np.minimum(opens, close) * 0.998,
            "close": close,
            "volume": 1000.0,
        }
    )


def swings(count: int = 400) -> pd.DataFrame:
    return bars(np.where(np.arange(count) % 2 == 0, 0.011, -0.010))


def walk(seed: int = 3, count: int = 400) -> pd.DataFrame:
    return bars(np.random.default_rng(seed).normal(0.0005, 0.01, count))


def trade(entry_i: int, exit_i: int, gain: float, side: str = "long", price: float = 100.0):
    """A trade from `price` that wins or loses `gain` of its value."""
    leave = price * (1 + gain if side == "long" else 1 - gain)
    made = Trade(entry_i, exit_i, side, price, leave, float("nan"), 0.0, 0.0, exit_i - entry_i)
    made._entry_i, made._exit_i = entry_i, exit_i
    return made


def rules(trades: list[Trade], frame: pd.DataFrame, share: float = 1.0, rate: float = 0.0):
    return size_rules(trades, frame, share=share, capital=1000.0, rate=rate)


def backtest(frame: pd.DataFrame, script: str = EVERY_20, pct: float = 0.1) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": pct})
    return len(read_rows())


def seeded(count: int = 25) -> list[Trade]:
    rng = np.random.default_rng(8)
    return sorted(
        (
            trade(int(i), int(i + rng.integers(1, 30)), float(rng.normal(0.01, 0.08)))
            for i in rng.integers(25, 350, count)
        ),
        key=lambda t: (t._entry_i, t._exit_i),
    )


def test_with_constant_swings_steady_risk_is_the_same_share_and_the_run() -> None:
    run = backtest(swings())
    own = read_rows()[0]["readings"]
    rows = {row["rule"]: row for row in compare_sizes(run).data["rows"]}
    same, steady = rows[SAME], rows[STEADY]
    for key in ("year_pct", "sharpe", "worst_fall_pct"):
        assert steady[key] == pytest.approx(same[key], abs=1e-9)
    assert same["sharpe"] == pytest.approx(own["sharpeRatio"], abs=1e-9)
    assert same["worst_fall_pct"] == pytest.approx(own["maxDrawdownPct"], abs=1e-9)
    assert same["year_pct"] == pytest.approx(22.3, abs=0.05)
    assert compare_sizes(run).data["trades"] == 19


def test_the_two_rules_on_the_path_by_hand() -> None:
    calm = walk(count=60)
    lost = rules([trade(30, 35, -0.12), trade(40, 45, 0.05)], calm)[FALL]
    assert list(lost.weights) == [1.0, 0.5]
    assert list(lost.sizes) == pytest.approx([4 / 3, 2 / 3])
    won = rules([trade(30, 35, 0.12), trade(40, 45, 0.05)], calm)[GAIN]
    assert list(won.weights) == [1.0, 1.5]
    assert list(won.sizes) == pytest.approx([0.8, 1.2])
    # A gain that the cost uses up is no gain.
    costly = rules([trade(30, 35, 0.001), trade(40, 45, 0.05)], calm, rate=0.001)[GAIN]
    assert list(costly.weights) == [1.0, 1.0]


def test_the_two_rules_on_the_bars_by_hand() -> None:
    frame = walk(count=60)
    (one, two) = (trade(30, 35, 0.01), trade(41, 45, 0.01))
    found = rules([one, two], frame)
    close = frame["close"].to_numpy()
    for k, entry in enumerate((30, 41)):
        moves = np.diff(close[entry - 21 : entry]) / close[entry - 21 : entry - 1]
        assert len(moves) == 20
        assert found[STEADY].weights[k] == pytest.approx(1 / np.std(moves, ddof=1))
        before = frame.iloc[entry - 14 : entry]
        last = close[entry - 15 : entry - 1]
        ranges = np.maximum(before.high, last) - np.minimum(before.low, last)
        assert found[STOP].weights[k] == pytest.approx(close[entry - 1] / (2 * ranges.mean()))


@pytest.mark.parametrize("share", [1.0, 0.4])
def test_each_rule_holds_the_same_on_average(share: float) -> None:
    trades = seeded()
    held = np.array([max(1, t.bars_held) for t in trades])
    for sized in rules(trades, walk(), share=share).values():
        assert (held * sized.sizes).sum() / held.sum() == pytest.approx(share, abs=1e-9)


def test_steady_risk_holds_less_when_the_market_is_wild() -> None:
    rng = np.random.default_rng(4)
    frame = bars(np.r_[rng.normal(0, 0.005, 200), rng.normal(0, 0.03, 200)])
    trades = [trade(i, i + 5, 0.01) for i in range(30, 390, 10)]
    for rule in (STEADY, STOP):
        sizes = rules(trades, frame)[rule].sizes
        calm = [size for t, size in zip(trades, sizes, strict=True) if t._entry_i <= 200]
        wild = [size for t, size in zip(trades, sizes, strict=True) if t._entry_i > 221]
        assert max(wild) < min(calm)


@pytest.mark.parametrize("at", [3, 11, 20])
def test_later_bars_and_open_trades_move_no_weight(at: int) -> None:
    trades, frame = seeded(), walk()
    entry = trades[at]._entry_i
    changed = frame.copy()
    changed.loc[entry:, ["open", "high", "low", "close"]] *= 1.7
    # Every trade still open at this entry ends in another way.
    ended = [
        t if t._exit_i < entry else trade(t._entry_i, t._exit_i, -0.5 * (k % 2) + 0.2)
        for k, t in enumerate(trades)
    ]
    first, second = rules(trades, frame, rate=0.001), rules(ended, changed, rate=0.001)
    for rule in RULES:
        assert list(first[rule].weights[: at + 1]) == list(second[rule].weights[: at + 1])


def test_a_trade_that_left_at_the_open_is_known_and_one_at_the_close_is_not() -> None:
    frame = walk(count=60)
    opens, closes = frame["open"][40], frame["close"][40]

    def weight(leave: float) -> float:
        first = trade(30, 40, 0.0, price=leave * 0.8)
        first.exit_price = leave
        return rules([first, trade(40, 45, 0.01)], frame)[GAIN].weights[1]

    assert (weight(opens), weight(closes)) == (1.5, 1.0)


def test_the_booking_starts_each_trade_from_the_closed_equity() -> None:
    frame = walk()
    trades = [trade(30, 35, 0.10, price=100.0), trade(35, 40, -0.10, "short", price=100.0)]
    trades[0].exit_price = float(frame["open"][35])
    gain = trades[0].exit_price / 100 - 1
    sized = rules(trades, frame, share=0.5)[SAME]
    booked = book(trades, frame, sized, capital=1000.0, rate=0.0)
    wanted = 1000 * (1 + 0.5 * gain) * (1 - 0.5 * 0.10)
    assert booked.final_equity == pytest.approx(wanted)


def test_a_short_trade_gains_in_each_rule_when_the_price_falls() -> None:
    script = EVERY_20.replace("'exit_i': i + 7", "'exit_i': i + 7, 'side': 'short'")
    down = bars(np.where(np.arange(400) % 2 == 0, 0.004, -0.010))
    rows = compare_sizes(backtest(down, script)).data["rows"]
    assert [row["rule"] for row in rows] == list(RULES)
    assert all(row["year_pct"] > 0 for row in rows)


def test_a_trade_without_enough_bars_before_it_is_in_no_row() -> None:
    script = EVERY_20 + "\ntrades.insert(0, {'entry_i': 10, 'exit_i': 15})"
    first = compare_sizes(backtest(swings(), script))
    second = compare_sizes(backtest(swings()))
    for one, other in zip(first.data["rows"], second.data["rows"], strict=True):
        assert one.pop("rule") == other.pop("rule")
        assert one == pytest.approx(other, rel=1e-9)
    assert (first.data["trades"], first.data["left_out"]) == (19, 1)
    assert "1 trade is left out of every row" in str(first)
    assert "left out of every row" not in str(second)


def test_a_market_that_did_not_move_gives_no_weight() -> None:
    frame = walk()
    frame.loc[60:100, ["open", "high", "low", "close"]] = float(frame["close"][59])
    reading = compare_sizes(backtest(frame, EVERY_20))
    assert reading.data["left_out"] == 1  # only the entry at bar 90 has 20 still bars before it


def test_the_tries_are_counted_once_and_the_run_is_left_as_it_was() -> None:
    run = backtest(walk())
    first = ledger_path().read_text().splitlines()[0]
    text = str(compare_sizes(run))
    rows = read_rows()
    assert (rows[1]["kind"], rows[1]["look"], rows[1]["variants"]) == ("look", "compare_sizes", 4)
    assert len(rows[1]["variant_sharpes"]) == 4
    counted = earlier_looks(rows, "TEST|1d", "none")[0]
    assert counted == 5
    compare_sizes(run)
    assert earlier_looks(read_rows(), "TEST|1d", "none")[0] == counted
    assert ledger_path().read_text().splitlines()[0] == first
    assert "it adds 4 tries on this market" in text
    assert "Picking the best of these rows is a choice made after seeing them." in text


def test_a_script_with_its_own_sizes_makes_the_same_share_a_try_too() -> None:
    script = EVERY_20.replace("i + 7}", "i + 7, 'qty': 0.5 * 100000 / df.open[i]}")
    reading = compare_sizes(backtest(walk(), script))
    assert read_rows()[1]["variants"] == 5 and len(read_rows()[1]["variant_sharpes"]) == 5
    assert reading.data["share"] == pytest.approx(0.5, abs=0.05)
    assert "The script chose its own sizes. The row same share replaces them" in str(reading)


def test_overlapping_trades_without_sizes_are_not_the_run_itself() -> None:
    script = EVERY_20.replace("i + 7}", "i + 25}").replace("len(df) - 7", "len(df) - 25")
    text = str(compare_sizes(backtest(walk(), script)))
    assert read_rows()[1]["variants"] == 5
    assert "so the row same share is not the run itself." in text


def test_the_text_says_what_it_leaves_out_and_stays_short() -> None:
    script = "trades = [{'entry_i': i, 'exit_i': i + 30, 'qty': 1500.0} for i in range(5, 360, 12)]"
    text = str(compare_sizes(backtest(walk(), script)))
    assert len(text) < 2000
    assert text.startswith("Run 1: TEST 1d") and text.endswith(SURVIVORS)
    for part in (
        "Sizes above 1.00 need borrowed money; its interest is not counted.",
        "The size uses closed profits only.",
        "a stop at 2 average ranges is assumed",
        "nobody could have known it at the start",
        "commission 0.10% a side",
    ):
        assert part in text
    assert not {word.strip(".,:;()").lower() for word in text.split()} & set(FORBIDDEN_WORDS)


@pytest.mark.parametrize("script", ["trades = []", "trades = [{'entry_i': 30, 'exit_i': 33}] * 2"])
def test_too_few_trades_are_one_sentence_and_no_try(script: str) -> None:
    text = str(compare_sizes(backtest(walk(), script)))
    assert "\n" not in text and "at least 3" in text
    assert len(read_rows()) == 1


def test_what_cannot_be_read_is_one_sentence() -> None:
    assert str(compare_sizes(1)).startswith("No run is recorded yet")


def test_bars_without_a_volume_column_are_read() -> None:
    trades, frame = [trade(30, 35, 0.01), trade(40, 45, 0.01)], walk(count=60)
    with_volume, without = rules(trades, frame), rules(trades, frame.drop(columns="volume"))
    assert list(with_volume[STOP].sizes) == list(without[STOP].sizes)


def test_a_trade_the_run_held_with_nothing_does_not_set_the_share() -> None:
    # Without a cost, rounding leaves a trace of cash here: twenty trades hold about 0 beside the
    # open one, and the middle of all sizes would be 0 too.
    script = (
        "trades = [{'entry_i': 66, 'exit_i': 72}, {'entry_i': 72, 'exit_i': 200}] + "
        "[{'entry_i': 72 + k, 'exit_i': 74 + k} for k in range(2, 60, 3)]"
    )
    assert compare_sizes(backtest(walk(), script, pct=0)).data["share"] == pytest.approx(1.0)


def test_the_fall_is_measured_from_the_highest_value_and_on_the_share_held() -> None:
    frame = walk(count=80)

    def weight(*gains: float, share: float = 1.0) -> float:
        trades = [trade(25 + 5 * k, 28 + 5 * k, gain) for k, gain in enumerate((*gains, 0.0))]
        return rules(trades, frame, share=share)[FALL].weights[-1]

    assert (weight(-0.099), weight(-0.101)) == (1.0, 0.5)
    assert weight(0.20, -0.11) == 0.5  # above the start, but 11% below the highest value
    assert weight(-0.12, share=0.5) == 1.0  # half the account lost 12%, the account 6%


def test_a_short_trade_that_gained_is_a_gain() -> None:
    trades = [trade(30, 35, 0.05, "short"), trade(40, 45, 0.01)]
    assert list(rules(trades, walk(count=60))[GAIN].weights) == [1.0, 1.5]


def test_a_trade_within_one_bar_counts_as_one_bar_held() -> None:
    trades = [trade(30, 30, 0.01), trade(40, 45, 0.01)]
    sized = rules(trades, walk(count=60))[STEADY]
    one, five = sized.weights
    assert sized.sizes[0] == pytest.approx(one * 6 / (one + 5 * five))


def test_a_trade_that_enters_and_leaves_at_one_open_is_not_known_to_the_one_beside_it() -> None:
    frame = walk(count=60)
    price = float(frame["open"][40])
    beside = trade(40, 40, 0.0, price=price)
    trades = [trade(40, 40, 0.05, price=price), beside, trade(45, 50, 0.01)]
    assert list(rules(trades, frame)[GAIN].weights[:2]) == [1.0, 1.0]


def test_the_bars_a_trade_needs_before_it_are_21() -> None:
    script = EVERY_20 + "\ntrades += [{'entry_i': i, 'exit_i': i + 1} for i in (20, 21)]"
    found = compare_sizes(backtest(walk(), script)).data
    assert (found["trades"], found["left_out"]) == (20, 1)


def test_a_price_that_only_grows_steadily_has_no_risk_to_measure() -> None:
    text = str(compare_sizes(backtest(bars(np.full(200, 0.001)))))
    assert text.startswith("Run 1 has 0 trades with 21 bars of moving prices")


def test_the_share_is_the_middle_size_and_the_largest_size_is_after_the_scaling() -> None:
    script = (
        "part = {30: 0.9, 50: 0.2, 70: 0.2, 90: 0.2, 110: 0.2}\n"
        "trades = [{'entry_i': i, 'exit_i': i + 7, 'qty': p * 100000 / df.open[i]} "
        "for i, p in part.items()]"
    )
    found = compare_sizes(backtest(swings(), script, pct=0)).data
    assert found["share"] == pytest.approx(0.2, abs=0.01)
    rows = {row["rule"]: row for row in found["rows"]}
    assert rows[STEADY]["largest_size"] == pytest.approx(found["share"])


def with_stop(made: Trade, stop: float) -> Trade:
    made._stop = stop
    return made


def test_the_stop_of_the_trade_itself_sets_its_weight() -> None:
    frame = walk(count=70)
    trades = [
        with_stop(trade(30, 35, 0.01), 95.0),
        with_stop(trade(40, 45, 0.01), 90.0),
        with_stop(trade(50, 55, 0.01, "short"), 104.0),
        trade(60, 65, 0.01),
    ]
    weights = rules(trades, frame)[STOP].weights
    assert list(weights[:3]) == pytest.approx([20.0, 10.0, 25.0])
    assert weights[3] == rules([trade(60, 65, 0.01)], frame)[STOP].weights[0]
    frame.loc[50:, ["open", "high", "low", "close"]] *= 1.7
    assert list(rules(trades, frame)[STOP].weights[:3]) == list(weights[:3])


def test_a_run_with_stops_uses_them_and_says_how_many() -> None:
    def looked(stop: str) -> tuple[dict, str]:
        script = EVERY_20.replace("i + 7}", f"i + 7, 'stop': {stop}}}")
        reading = compare_sizes(backtest(walk(), script))
        return {row.pop("rule"): row for row in reading.data["rows"]}, str(reading)

    # The same distance for each trade is the same weight for each, so the row same share.
    rows, text = looked("df.open[i] * 0.95")
    assert rows[STOP] == pytest.approx(rows[SAME])
    assert "19 of 19 trades have a stop of their own" in text and "assumed" not in text
    mixed, text = looked("df.open[i] * 0.95 if i < 100 else None")
    assert "4 of 19 trades have a stop of their own" in text
    assert "for the others a stop at 2 average ranges is assumed" in text
    none, text = looked("None")
    assert "the run keeps no stop, so a stop at 2 average ranges is assumed" in text
    assert len({rows[STOP]["year_pct"], mixed[STOP]["year_pct"], none[STOP]["year_pct"]}) == 3
    assert all(rows[rule] == mixed[rule] == none[rule] for rule in RULES if rule != STOP)
