"""The notes and the places of the marks in the trade pictures, on bars planted by hand.

The bars stand at 100 but for the days on which a trade is made to move, so the worst point, the
best point and the result of each trade can be read off the plan below.
"""

from __future__ import annotations

from collections.abc import Sequence
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.anatomy import excursions
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.terminal_api import TerminalApi

DAY = 86400
PRICE = "Trades on the price"
DOTS = "Worst point against best point"
# In at the open of a bar at 100, out at the open of a later bar: in, out, low, high, exit price.
PLAN = (
    (2, 6, 95, 125, 110),  # +10%, gave back 15
    (10, 14, 98, 104, 102),  # +2%
    (24, 28, 90, 103, 92),  # -8%
    (32, 42, 97, 120, 99),  # -1%, gave back 21
)


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger and the page index of each test are its own."""


def flat(count: int) -> pd.DataFrame:
    """Daily bars at 100 from Monday 2017-01-02 on."""
    first = int(pd.Timestamp("2017-01-02", tz="UTC").timestamp())
    prices = dict.fromkeys(("open", "high", "low", "close"), 100.0)
    return pd.DataFrame({"ts": first + np.arange(count) * DAY, **prices, "volume": 1e3})


def planned() -> pd.DataFrame:
    bars = flat(45)
    for first, last, low, high, out in PLAN:
        bars.loc[first + 1, "low"] = low
        bars.loc[first + 2, "high"] = high
        bars.loc[last, ["open", "high", "low"]] = [out, max(out, 100), min(out, 100)]
    return bars


def backtest(frame: pd.DataFrame, script: str) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": 0})
    return len(read_rows())


def test_the_notes_of_four_planned_trades(shown_run) -> None:
    spans = [{"entry_i": first, "exit_i": last} for first, last, *_ in PLAN]
    run = backtest(planned(), f"trades = {spans}")
    found = excursions(load_run(run).result["trades"], load_run(run).bars)
    for one, (_, _, low, high, _) in zip(found, PLAN, strict=True):
        assert (one.worst, one.best) == pytest.approx((low / 100 - 1, high / 100 - 1))
    shown = shown_run(run)
    assert sorted(shown.notes(PRICE)) == sorted(
        [
            "4 trades: 2 gained, 2 lost.",
            "Largest loss: -8.0% not after costs, 2017-01-26 to 2017-01-30.",
            "Largest gain: +10.0% not after costs, 2017-01-04 to 2017-01-08.",
            "Longest time without a trade: 10 days, 2017-01-16 to 2017-01-26.",
            "Longest held: 10 days, from 2017-02-03.",
        ]
    )
    # Of two trades, 9 in 10 are both, so each level is the further one of the two.
    assert sorted(shown.notes(DOTS)) == sorted(
        [
            "4 trades: 2 gained, 2 lost.",
            "Largest loss: -8.00%, in on 2017-01-26.",
            "9 in 10 of the trades that gained never fell below -5.00%.",
            "9 in 10 of the trades that lost never rose above +20.00%.",
            "Gave back the most: +20.00% at its best point, -1.00% at the end.",
        ]
    )


def test_the_share_in_a_trade_counts_the_bars_of_the_window() -> None:
    """One trade from bar 150 to the open of bar 160: ten steps from one close to the next."""
    run = backtest(flat(320), 'trades = [{"entry_i": 150, "exit_i": 160}]')
    ts = load_run(run).bars["ts"]
    reading = show_result(run, api=TerminalApi("http://127.0.0.1:9"))
    held = {window["ts"]: window["held"] * 126 for window in reading.data["rolling"]}
    counted = [held[int(ts[bar])] for bar in (150, 151, 160, 276, 277, 286)]
    assert counted == pytest.approx([0, 1, 10, 10, 9, 0])


def test_the_share_of_windows_below_zero_and_the_ends(shown_run) -> None:
    """A market that falls in its first half and rises in its second."""
    steps = np.r_[np.full(200, -0.002), np.full(200, 0.004)]
    steps = steps + np.random.default_rng(4).normal(0, 0.003, 400)
    close = 100 * np.exp(np.cumsum(steps))
    open_ = np.r_[close[0], close[:-1]]
    bars = flat(400).assign(
        open=open_, close=close, high=np.maximum(open_, close), low=np.minimum(open_, close)
    )
    run = backtest(bars, 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]')
    moves = pd.Series(close).pct_change().dropna()
    moves.iloc[-1] = 0.0  # the trade leaves at the open of the last bar, the close before it
    windows = moves.rolling(126)
    sharpe = (windows.mean() / windows.std() * np.sqrt(load_run(run).per_year)).dropna()
    below = f"{(sharpe < 0).mean() * 100:.0f}%"
    assert below not in ("0%", "50%", "100%")
    notes = shown_run(run).notes("Sharpe of the last 126 bars")
    assert f"Share of windows below 0: {below}." in notes
    ends = {"Highest": sharpe.max(), "Lowest": sharpe.min(), "Newest": sharpe.iloc[-1]}
    for word, value in ends.items():
        assert any(note.startswith(f"{word}: {value:.2f}, the 126 bars to ") for note in notes)


def part(mark: ElementTree.Element, tag: str) -> ElementTree.Element:
    """The one part of this kind that a mark is drawn with."""
    (found,) = [one for one in mark.iter() if one.tag.endswith(f"}}{tag}")]
    return found


def centre(mark: ElementTree.Element) -> tuple[float, float]:
    circle = part(mark, "circle")
    return float(circle.get("cx")), float(circle.get("cy"))


def scale_of(values: Sequence[float], places: Sequence[float]) -> float:
    """Pixels for one unit, after a check that every place lies on that one scale."""
    slope, start = np.polyfit(values, places, 1)
    assert places == pytest.approx(slope * np.array(values) + start, abs=0.2)
    return slope


def test_a_mark_stands_at_its_stored_prices_and_days(shown_run, f10) -> None:
    script = (
        'trades = [{"entry_i": 2, "exit_i": 5, "stop": 99}, '
        '{"entry_i": 6, "exit_i": 8, "dir": "short", "stop": 109}]'
    )
    run = backtest(f10(), script)
    trades = load_run(run).result["trades"]
    shown = shown_run(run)
    prices, heights, times, across = [], [], [], []
    stops = shown.marks(PRICE, "stop")
    for trade, mark, stop in zip(trades, shown.marks(PRICE, "trade"), stops, strict=True):
        corners = part(mark, "polygon").get("points").split()
        tip, base, _ = (tuple(map(float, corner.split(","))) for corner in corners)
        # The point of the entry lies inside the triangle, 5 of its 8 pixels from the tip.
        entry = (tip[0], tip[1] + (base[1] - tip[1]) * 5 / 8)
        leave = centre(mark)
        ends = part(stop, "path").get("d").removeprefix("M").split("L")
        (left, level), (right, same) = (map(float, end.split()) for end in ends)
        assert level == same
        assert (left + right) / 2 == pytest.approx(entry[0], abs=0.1)
        prices += [trade["entry_price"], trade["exit_price"], trade["stop"]]
        heights += [entry[1], leave[1], level]
        times += [trade["entry_ts"] / DAY, trade["exit_ts"] / DAY]
        across += [entry[0], leave[0]]
    assert prices == [102, 105, 99, 106, 108, 109]
    # The y of a picture grows downwards.
    assert scale_of(prices, heights) < -5
    assert scale_of(np.array(times) - times[0], across) > 5


def test_a_dot_stands_right_by_its_worst_and_up_by_its_best_point(shown_run) -> None:
    spans = [{"entry_i": first, "exit_i": last} for first, last, *_ in PLAN]
    shown = shown_run(backtest(planned(), f"trades = {spans}"))
    across, up = zip(*map(centre, shown.marks(DOTS, "dot")), strict=True)
    assert scale_of([100 - low for _, _, low, _, _ in PLAN], across) > 5
    assert scale_of([high - 100 for _, _, _, high, _ in PLAN], up) < -2


def test_one_trade_without_a_stop_puts_every_dot_in_percent(shown_run) -> None:
    spans = [{"entry_i": first, "exit_i": last} for first, last, *_ in PLAN[:2]]
    spans[0]["stop"] = 90
    shown = shown_run(backtest(planned(), f"trades = {spans}"))
    first, second = shown.titles(DOTS, "dot")
    assert first.endswith("worst -5.00%, best +25.00%, result +10.00%")
    assert second.endswith("worst -2.00%, best +4.00%, result +2.00%")
    assert any("because 1 trade has no usable stop on record" in text for text in shown.prose)


def test_a_largest_loss_smaller_than_every_gain_keeps_its_dot(shown_run) -> None:
    """Of 410 trades 409 gain 2% and one loses 1%, so by size alone it would be left out."""
    count, loser = 410, 300
    bars = flat(3 * count + 3)
    leave = 3 * np.arange(count) + 2
    bars.loc[leave, ["open", "high"]] = 102.0
    bars.loc[leave[loser], ["open", "high", "low"]] = [99.0, 100.0, 99.0]
    run = backtest(
        bars, f'trades = [{{"entry_i": 3 * k + 1, "exit_i": 3 * k + 2}} for k in range({count})]'
    )
    results = [trade["pnl_pct"] for trade in load_run(run).result["trades"]]
    assert len(results) == count
    assert [k for k, made in enumerate(results) if made < 1.5] == [loser]
    shown = shown_run(run)
    dots = shown.marks(DOTS, "dot")
    assert len(dots) == 400
    lost = [
        dot
        for dot, title in zip(dots, shown.titles(DOTS, "dot"), strict=True)
        if title.endswith("result -1.00%")
    ]
    assert len(lost) == 1
    rings = [one for one in shown.pictures[DOTS].iter() if one.get("class") == "ring"]
    assert [(float(r.get("cx")), float(r.get("cy"))) for r in rings] == [centre(lost[0])]


# In, out, low, high, exit price, as in PLAN; each trade enters at a bar that opens at 100.
FELL = (2, 6, 80, 100, 80)
NEVER_UP = (2, 6, 70, 100, 70)


@pytest.mark.parametrize(
    ("trades", "said"),
    [
        ([FELL, (10, 14, 98, 110, 100)], "+10.00% at its best point, +0.00% at the end."),
        # A best point of +1% that ends at -30% had only that 1% to give back.
        (
            [(2, 6, 70, 101, 70), (10, 14, 98, 110, 100)],
            "+10.00% at its best point, +0.00% at the end.",
        ),
        ([FELL], None),
        ([NEVER_UP, (10, 14, 98, 120, 99)], "+20.00% at its best point, -1.00% at the end."),
        # 5 given back beside 8: a loss counts only from the best point down to the entry.
        (
            [(2, 6, 98, 130, 125), (10, 14, 98, 108, 99)],
            "+8.00% at its best point, -1.00% at the end.",
        ),
        # A gain that kept all of it is still the only trade that was ever up.
        ([NEVER_UP, (10, 14, 98, 110, 110)], "+10.00% at its best point, +10.00% at the end."),
    ],
)
def test_the_trade_that_gave_back_the_most_was_up_first(shown_run, trades, said) -> None:
    bars = flat(20)
    for first, last, low, high, out in trades:
        bars.loc[first + 1, "low"] = low
        bars.loc[first + 2, "high"] = high
        bars.loc[last, ["open", "high", "low"]] = [out, max(out, 100), min(out, 100)]
    spans = [{"entry_i": first, "exit_i": last} for first, last, *_ in trades]
    notes = shown_run(backtest(bars, f"trades = {spans}")).notes(DOTS)
    given = [note for note in notes if note.startswith("Gave back")]
    assert given == ([f"Gave back the most: {said}"] if said else [])
