"""`real_costs`: the same trades at other costs, filled later, and with stops filled after a gap.

The expected figures are worked by hand on small bars. Each case that reads the text or the ledger
makes a real run through our engine first; the fills are also tested on trades made here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.late import fill_after_gap, move
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, raw_trades
from alpha_terminal.engine.recorded import load_run as load
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.real_costs import real_costs
from alpha_terminal.reports.words import FORBIDDEN_WORDS

LATE = ("next_open", "next_close", "day_late")


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def backtest(frame: pd.DataFrame, trades: list[dict] | str, pct: float = 0, **options) -> int:
    script = trades if isinstance(trades, str) else f"trades = {trades!r}"
    symbol = options.pop("symbol", "TEST")
    AlphaEngine().run(script, frame, symbol, "1d", {"commission_pct": pct, **options})
    return len(read_rows())


def bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Daily bars from 2020-01-01 out of (open, high, low, close)."""
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype="float64")
    frame.insert(0, "ts", 1577836800 + np.arange(len(frame)) * 86400)
    return frame.assign(volume=1000.0)


def rows_of(run: int) -> dict[str, dict]:
    return {row["when"]: row for row in real_costs(run).data["fills"]}


def seeded(rng: np.random.Generator, sized: bool) -> list[dict]:
    """50 trades on 400 bars: with sizes of their own they overlap, without they never do."""
    if not sized:
        return [{"entry_i": i, "exit_i": i + int(rng.integers(1, 7))} for i in range(20, 370, 7)]
    starts = rng.integers(1, 380, 50)
    return [
        {
            "entry_i": int(i),
            "exit_i": int(i + rng.integers(1, 15)),
            "qty": float(rng.uniform(1, 60)),
            "side": str(rng.choice(["long", "short"])),
        }
        for i in starts
    ]


def test_a_trade_at_the_opens_moves_to_each_later_price(f10) -> None:
    run = backtest(f10(), [{"entry_i": 2, "exit_i": 5}])
    found = rows_of(run)
    assert found["tested"]["return_pct"] == pytest.approx(300 / 102)
    assert found["next_open"]["return_pct"] == pytest.approx(300 / 102)
    assert found["next_close"]["return_pct"] == pytest.approx(300 / 103)
    assert found["day_late"]["return_pct"] == pytest.approx(300 / 103)
    text = str(real_costs(run))
    assert "one day later" in text and "2.94%" in text and "2.91%" in text


def test_a_moved_trade_carries_its_new_bars_and_times(f10) -> None:
    trades, frame = raw_trades(load(backtest(f10(), [{"entry_i": 2, "exit_i": 5}])))
    (late,) = move(trades, frame, "day_late").trades
    assert (late._entry_i, late._exit_i, late.bars_held) == (3, 6, 3)
    assert (late.entry_ts, late.exit_ts) == (frame["ts"][3], frame["ts"][6])
    assert (trades[0]._entry_i, trades[0].entry_price) == (2, 102.0)  # the given trade is kept


def test_an_edge_that_needs_the_close_it_trades_on_leaves_no_late_trade() -> None:
    frame = bars([(101.0, 101.5, 99.5, 100.0)] * 20)
    run = backtest(frame, [{"entry_i": i, "exit_i": i + 1, "entry": 100.0} for i in (1, 3, 5, 7)])
    found = rows_of(run)
    assert found["tested"]["return_pct"] == pytest.approx(4.060401)
    for when in LATE:
        assert found[when]["return_pct"] == 0.0
        assert (found[when]["trades"], found[when]["too_short"]) == (0, 4)
    said = (
        "4 of 4 trades were too short to make this late (next open), 4 (next close), "
        "4 (one day later)."
    )
    assert said in str(real_costs(run))


def test_a_flat_bar_is_read_as_a_fill_at_the_open() -> None:
    # Bars 2 and 5 open where they close. An open is decided on the bar before, so the next open
    # is the same open; a close would be decided on the bar itself and move to the bar after.
    rows = [(100.0 + i, 103.0 + i, 97.0 + i, 101.0 + i) for i in range(10)]
    rows[2], rows[5] = (102.0, 104.0, 100.0, 102.0), (105.0, 107.0, 103.0, 105.0)
    run = backtest(bars(rows), [{"entry_i": 2, "exit_i": 5, "entry": 102.0, "exit": 105.0}])
    trades, frame = raw_trades(load(run))
    (late,) = move(trades, frame, "next_open").trades
    assert (late._entry_i, late._exit_i) == (2, 5)


def test_a_resting_order_keeps_its_bar_and_price(f10) -> None:
    run = backtest(f10(), [{"entry_i": 2, "exit_i": 6, "exit": 107.5}])
    trades, frame = raw_trades(load(run))
    for when in LATE:
        (late,) = move(trades, frame, when).trades
        assert (late._exit_i, late.exit_price) == (6, 107.5)


def test_a_late_entry_after_the_resting_exit_is_too_short(f10) -> None:
    # Entry at the open of bar 2 and a target inside the same bar: at the close it is too late.
    run = backtest(f10(), [{"entry_i": 2, "exit_i": 2, "exit": 103.5}])
    found = rows_of(run)
    assert found["next_open"]["trades"] == 1  # the open itself moves nowhere
    assert [found[when]["too_short"] for when in LATE] == [0, 1, 1]


def test_the_end_of_the_bars_closes_a_late_exit_and_drops_a_late_entry(f10) -> None:
    run = backtest(
        f10(),
        [
            {"entry_i": 5, "exit_i": 9, "exit": 110.0},
            {"entry_i": 9, "exit_i": 9, "entry": 110.0, "exit": 110.0},
        ],
    )
    trades, frame = raw_trades(load(run))
    late = move(trades, frame, "day_late")
    (kept,) = late.trades
    assert (kept._exit_i, kept.exit_price) == (9, 110.0)  # the last close
    assert (late.too_short, late.after_end) == (0, 1)
    assert "1 of 2 trades would start after the last bar" in str(real_costs(run))


def test_the_cost_ladder_by_hand(f10) -> None:
    frame = bars([(100.0, 101.0, 99.0, 100.0)] * 5 + [(110.0, 111.0, 109.0, 110.0)] * 5)
    run = backtest(frame, [{"entry_i": 2, "exit_i": 6}], pct=0.1, capital=1000)
    reading = real_costs(run)
    ladder = {row["rate"]: row["final"] for row in reading.data["costs"]}
    assert ladder == pytest.approx(
        {0.0: 1100.0, 0.05: 1098.95, 0.1: 1097.90, 0.25: 1094.75, 0.5: 1089.50}
    )
    # 1,000 bought and 1,100 sold; the break-even rate takes the whole profit of 100.
    years = 10 / 365.25
    # Two bars before the entry, four that hold (the entry cost paid, no gain until bar 5's close).
    average = float(np.mean([1000.0] * 2 + [999.0] * 3 + [1099.0] + [1097.9] * 4))
    assert reading.data["turnover"] == pytest.approx(2100 / average / years)
    assert reading.data["cost_year_pct"] == pytest.approx(2.1 / average / years * 100)
    assert reading.data["break_even"] == pytest.approx(100 / 21)
    assert "0.10% (this run)" in str(reading)


def test_a_rate_outside_the_list_gets_its_own_row(f10) -> None:
    run = backtest(f10(), [{"entry_i": 2, "exit_i": 5}], pct=0.125)
    assert [r["rate"] for r in real_costs(run).data["costs"]] == [0, 0.05, 0.1, 0.125, 0.25, 0.5]
    assert "0.125% (this run)" in str(real_costs(run))


@pytest.mark.parametrize("sized", [True, False])
def test_a_higher_rate_never_leaves_more(walk400, sized: bool) -> None:
    trades = seeded(np.random.default_rng(7), sized)
    finals = [r["final"] for r in real_costs(backtest(walk400, trades, 0.1)).data["costs"]]
    assert len(trades) == 50 and finals == sorted(finals, reverse=True)
    assert len(set(finals)) == len(finals)


CALM = (100.0, 101.0, 99.0, 100.0)


@pytest.mark.parametrize(
    ("bar", "trade", "tested", "gapped"),
    [
        # A long stop at 95: the bar opens at 90, below it; then at 97, above it.
        ((90.0, 96.0, 89.0, 92.0), {"exit": 95.0}, -5.0, -10.0),
        ((97.0, 98.0, 89.0, 92.0), {"exit": 95.0}, -5.0, -5.0),
        # The mirror: a short stop at 105.
        ((110.0, 111.0, 104.0, 108.0), {"exit": 105.0, "side": "short"}, -5.0, -10.0),
        ((103.0, 111.0, 102.0, 108.0), {"exit": 105.0, "side": "short"}, -5.0, -5.0),
        # A target above the close before rests on the other side; a jump over it changes nothing.
        ((108.0, 110.0, 104.0, 109.0), {"exit": 105.0}, 5.0, 5.0),
    ],
)
def test_a_stop_behind_a_gap_fills_at_the_open(bar, trade, tested, gapped) -> None:
    run = backtest(bars([CALM] * 4 + [bar]), [{"entry_i": 1, "exit_i": 4, **trade}])
    reading = real_costs(run)
    assert rows_of(run)["tested"]["return_pct"] == pytest.approx(tested)
    assert reading.data["gap"]["return_pct"] == pytest.approx(gapped)
    assert reading.data["gap"]["changed"] == (tested != gapped)
    said = "1 fill changed" if tested != gapped else "No fill lies at a stop that the price jumped"
    assert said in str(reading)


def test_an_entry_stop_behind_a_gap_fills_at_the_open() -> None:
    frame = bars([CALM] * 2 + [(108.0, 110.0, 104.0, 109.0)] + [CALM] * 3)
    trades, used = raw_trades(load(backtest(frame, [{"entry_i": 2, "exit_i": 4, "entry": 105.0}])))
    (filled,), changed = fill_after_gap(trades, used)
    assert (filled.entry_price, filled._entry_i, changed) == (108.0, 2, 1)


def test_an_exit_on_its_own_entry_bar_did_not_rest_before_the_open() -> None:
    # Bought at the open of 90 and sold at 95 in the same bar: no order was there to jump over.
    frame = bars([CALM] * 2 + [(90.0, 96.0, 89.0, 92.0)] + [CALM])
    trades, used = raw_trades(load(backtest(frame, [{"entry_i": 2, "exit_i": 2, "exit": 95.0}])))
    assert fill_after_gap(trades, used)[1] == 0


@pytest.mark.parametrize("when", LATE)
def test_later_bars_move_no_earlier_fill(walk400, when: str) -> None:
    script = (
        "trades = [{'entry_i': i, 'exit_i': i + 5, 'exit': df.close[i + 5] if i % 2 else None}"
        " for i in range(20, 380, 9)]"
    )
    trades, frame = raw_trades(load(backtest(walk400, script)))
    cut, changed = 200, frame.copy()
    changed.loc[cut:, ["open", "high", "low", "close"]] *= 3.0

    def fills(used: pd.DataFrame) -> list[tuple]:
        early = [t for t in trades if t._exit_i + 2 < cut]
        moved = move(early, used, when).trades
        return [(t.entry_ts, t.exit_ts, t.entry_price, t.exit_price) for t in moved]

    assert len(fills(frame)) == 20 and fills(frame) == fills(changed)


def test_a_look_adds_one_row_and_no_try_and_leaves_the_run_as_it_was(walk400, state: Path) -> None:
    run = backtest(walk400, seeded(np.random.default_rng(3), False), 0.1)
    kept = {p: p.read_bytes() for p in (state / "results").iterdir()}
    first = ledger_path().read_text().splitlines()[0]
    text = str(real_costs(run))
    rows = read_rows()
    assert len(rows) == 2 and (rows[1]["kind"], rows[1]["variants"]) == ("look", 0)
    assert (rows[1]["look"], rows[1]["options"]) == ("real_costs", {"run": 1})
    assert ledger_path().read_text().splitlines()[0] == first
    assert {p: p.read_bytes() for p in kept} == kept
    assert text.startswith("Run 1: TEST 1d") and text.endswith(SURVIVORS)
    assert "commission 0.10% a side" in text and "it adds no try" in text


def test_the_text_is_short_and_holds_no_word_that_grades(walk400) -> None:
    text = str(real_costs(backtest(walk400, seeded(np.random.default_rng(3), True), 0.125)))
    assert len(text) < 2500
    words = {word.strip(".,:;()").lower() for word in text.split()}
    assert not words & {*FORBIDDEN_WORDS, "robust", "fragile"}
    assert "The trades are the script's own" in text


def test_stocks_say_what_the_first_price_of_the_day_is(f10) -> None:
    trades = [{"entry_i": 2, "exit_i": 5}]
    said = "On stocks the first price of the day here is a trade outside New York hours"
    assert said in str(real_costs(backtest(f10(), trades)))
    assert said not in str(real_costs(backtest(f10(), trades, symbol="BTC/USD")))


def test_what_cannot_be_read_is_one_sentence(f10) -> None:
    assert str(real_costs(1)).startswith("No run is recorded yet")
    empty = backtest(f10(), [])
    before = len(read_rows())
    text = str(real_costs(empty))
    assert text == "Run 1 made no trades, so there is nothing to book at other costs or prices."
    assert str(real_costs(99)).startswith("There is no run 99")
    assert len(read_rows()) == before


def test_a_fill_that_lands_on_the_last_bar_is_made_there(f10) -> None:
    # A day late, the entry at the open of bar 8 is filled at the open of bar 9, the last one.
    trades, frame = raw_trades(
        load(backtest(f10(), [{"entry_i": 5, "exit_i": 8}, {"entry_i": 8, "exit_i": 9}]))
    )
    late = move(trades, frame, "day_late")
    first, second = late.trades
    assert (first._exit_i, first.exit_price) == (9, 109.0)
    assert (second._entry_i, second.entry_price, second.exit_price) == (9, 109.0, 110.0)
    assert (late.too_short, late.after_end) == (0, 0)


def test_two_resting_orders_on_one_bar_stay_a_trade(f10) -> None:
    script = [{"entry_i": 2, "exit_i": 2, "entry": 101.5, "exit": 102.5}]
    trades, frame = raw_trades(load(backtest(f10(), script)))
    for when in LATE:
        moved = move(trades, frame, when)
        assert (len(moved.trades), moved.too_short) == (1, 0)


def test_moved_trades_stand_in_the_order_of_their_new_entries(f10) -> None:
    # The first is bought at the close of bar 3 and moves to bar 5; the second rests on bar 4.
    script = [
        {"entry_i": 3, "exit_i": 7, "entry": 104.0},
        {"entry_i": 4, "exit_i": 7, "entry": 104.5},
    ]
    trades, frame = raw_trades(load(backtest(f10(), script)))
    assert [t._entry_i for t in move(trades, frame, "day_late").trades] == [4, 5]


def test_a_fill_on_the_first_bar_has_no_close_before_it(f10) -> None:
    # The last close is 110 and the first open 100: read as the bar before, it would name a stop.
    script = [{"entry_i": 0, "exit_i": 5, "entry": 99.5, "side": "short"}]
    trades, frame = raw_trades(load(backtest(f10(), script)))
    frame.loc[0, "open"] = 98.0
    assert fill_after_gap(trades, frame)[1] == 0


def test_the_row_with_jumped_stops_pays_the_cost_of_the_run() -> None:
    frame = bars([CALM] * 4 + [(90.0, 96.0, 89.0, 92.0)])
    run = backtest(frame, [{"entry_i": 1, "exit_i": 4, "exit": 95.0}], pct=0.5)
    # All the money in at 100 and out at 90, 0.5% of the value on each side.
    wanted = (0.9 - 0.005 * 1.9 - 1) * 100
    assert real_costs(run).data["gap"]["return_pct"] == pytest.approx(wanted)


def test_a_run_with_a_short_trade_says_that_borrowed_shares_are_not_counted(f10) -> None:
    said = "The cost of borrowing the shares for a short trade is not counted."
    both = [{"entry_i": 2, "exit_i": 4}, {"entry_i": 5, "exit_i": 7, "side": "short"}]
    assert said in str(real_costs(backtest(f10(), both)))
    assert "borrow" not in str(real_costs(backtest(f10(), both[:1])))
