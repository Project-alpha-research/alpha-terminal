"""The look-ahead check and the bar of a fill: what a script may know at its entry or exit.

First 100 still weekdays, where each flagged bar is worked out by hand. Then one fixed walk of 1,300
bars, where each script that reads its own bar must be flagged and each honest one must not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.later_bars import changed_copies
from alpha_terminal.engine.lookahead import Lookahead, check, most_reruns
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.runner import PythonRunner

pytestmark = pytest.mark.usefixtures("state")


def still() -> pd.DataFrame:
    """The close is over the open on the bars 10, 30 and 94, and under it on all others."""
    days = pd.bdate_range("2025-05-01", periods=100).as_unit("s").asi8
    frame = pd.DataFrame({"ts": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 99.5})
    frame.loc[[10, 30, 94], "close"] = 100.5
    return frame.assign(volume=1000)


def look(script: str, frame: pd.DataFrame, k: int = 8) -> Lookahead:
    runner = PythonRunner()
    fed = frame.copy()
    trades = runner._normalize(runner._execute(script, fed, {}, {}, 120.0)[0], fed)
    return check(runner, script, frame, {}, {}, 120.0, trades, k, fed)


def bars_flagged(found: Lookahead, kind: str = "entry") -> list[int]:
    return [bar for bar, at in found.flags if at == kind]


def own_bar(rule: str, side: str = "long") -> str:
    """Buy at the open of bar `i` by a rule on bar `i` itself, and sell at the next open."""
    return f"""o, h, l, c = df.open, df.high, df.low, df.close
usual = c.pct_change().rolling(20).std().shift(1) * o
rule = ({rule}).to_numpy()
trades = [{{"entry_i": i, "exit_i": i + 1, "dir": "{side}"}}
          for i in range(1, len(df) - 1) if rule[i]]"""


def day_trade(sold_at: str, rule: str = "c[i] > o[i]") -> str:
    """After such a day, in at the next open and out inside that same bar."""
    return f"""o, c = df.open.to_numpy(), df.close.to_numpy()
trades = [{{"entry_i": i + 1, "exit_i": i + 1, "exit_price": df.{sold_at}[i + 1]}}
          for i in range(len(df) - 1) if {rule}]"""


def test_a_close_not_under_the_open_by_hand() -> None:
    found = look(own_bar("c >= o"), still())
    # Entries 10, 30 and 94, exits 11 and 95. Each entry bar gets both pairs, each exit bar one.
    # No entry follows bar 94 in the falling copy, so that copy says nothing about it.
    assert found == Lookahead(checked=5, reruns=16, flags=((10, "entry"), (30, "entry")), errors=0)


def test_a_close_over_the_open_by_hand() -> None:
    assert look(own_bar("c > o"), still()).flags == ((10, "entry"), (30, "entry"), (94, "entry"))


def test_a_day_trade_that_leaves_at_the_close_by_hand() -> None:
    found = look(day_trade("close"), still())
    assert found.flags == () and found.checked == 5


def test_a_day_trade_that_leaves_at_the_high_by_hand() -> None:
    assert bars_flagged(look(day_trade("high"), still())) == [11, 31, 95]


def test_one_exit_bar_that_is_hidden_gets_both_pairs_and_a_whole_one_gets_one() -> None:
    trade = 'trades = [{"entry_i": 5, "exit_i": 8, "exit_price": %s}]'
    assert look(trade % "100.0", still()).reruns == 8
    assert look(trade % "99.5", still()).reruns == 6  # it left at the close, so its bar stays


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8])
def test_no_check_makes_more_reruns_than_it_says(k: int) -> None:
    often = own_bar("c < o")
    for bars in (still(), still()[:4], still()[:5], still()[:6], still()[:9]):
        found = look(often, bars.copy(), k)
        assert 0 < found.reruns <= most_reruns(k) <= 16


def test_the_shaped_copies_by_hand() -> None:
    given = still()
    quiet, wild = changed_copies(given, 30, hide=True, shaped=True)
    prices = ["open", "high", "low", "close"]
    assert quiet.loc[30, prices].tolist() == pytest.approx([100, 100, 70, 75])
    assert wild.loc[30, prices].tolist() == pytest.approx([100, 140, 100, 135])
    assert (quiet.volume[30], wild.volume[30]) == (0, 10_000)
    flat = changed_copies(given, 30, hide=True)
    for copy, other in zip((quiet, wild), flat, strict=True):
        assert copy[:30].to_numpy().tolist() == given[:30].to_numpy().tolist()
        pd.testing.assert_frame_equal(copy[31:], other[31:])
    pd.testing.assert_frame_equal(given, still())


def walk(seed: int, move: float = 0.015) -> pd.DataFrame:
    """1,300 bars of 24 small steps each, so the high and the low belong to the path."""
    steps = np.random.default_rng(seed).normal(0, move / 24**0.5, (1300, 24))
    path = 100 * np.exp(np.cumsum(steps)).reshape(steps.shape)
    opened = np.r_[100.0, path[:-1, -1]]
    # A small step between two days, so that some bars gap up.
    opened *= 1 + np.random.default_rng(seed + 1000).normal(0, 0.002, len(opened))
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(len(opened)) * 86400,
            "open": opened,
            "high": np.maximum(opened, path.max(axis=1)),
            "low": np.minimum(opened, path.min(axis=1)),
            "close": path[:, -1],
            "volume": 1e6,
        }
    )


READS_ITS_OWN_BAR = {
    "close not under the open": own_bar("c >= o"),
    "low not under yesterday's": own_bar("~(l < l.shift(1))"),
    "high not over yesterday's": own_bar("~(h > h.shift(1))", "short"),
    "close not over the open": own_bar("~(c > o)", "short"),
    "a range under its mean": own_bar("(h - l) < (h - l).rolling(10).mean().shift(1)"),
    "no large fall": own_bar("(o - c) < 0.3 * usual"),
    "tomorrow is no down day": """o, c = df.open, df.close
fine = (~(c.shift(-1) < o.shift(-1))).to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(20, len(df) - 2) if fine[i]]""",
    # These two need the flat pair: both shaped copies have a wide bar and a large body.
    "a range over 1.3 times its mean": own_bar(
        "(h - l) > 1.3 * (h - l).rolling(10).mean().shift(1)"
    ),
    "a large body, up or down": own_bar("(c - o).abs() > usual"),
}


@pytest.mark.parametrize("script", READS_ITS_OWN_BAR.values(), ids=READS_ITS_OWN_BAR.keys())
@pytest.mark.parametrize("move", [0.006, 0.04], ids=["quiet", "wild"])
def test_a_script_that_reads_its_own_bar_is_flagged(script: str, move: float) -> None:
    found = look(script, walk(1, move))
    assert found.flagged_cuts > 0 and found.reruns == 16 and found.errors == 0


def stop_or_ten_days(moves: float) -> str:
    """Out at a stop inside the bar, or at the open after ten days."""
    return f"""o, l, c = df.open.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
usual = df.close.pct_change().rolling(20).std().to_numpy()
trades = []; free = 0
for i in range(20, len(df) - 12):
    if i + 1 < free or c[i] >= c[i - 1]:
        continue
    e, stop = i + 1, o[i + 1] * (1 - {moves} * usual[i])
    out, price = e + 10, o[e + 10]
    for j in range(e, e + 10):
        if l[j] <= stop:
            out, price = j, min(o[j], stop) if j > e else stop
            break
    # Stopped inside the bar: the next purchase waits for the bar after it.
    free = out + (out < e + 10)
    trades.append({{"entry_i": e, "exit_i": out, "exit_price": price}})"""


HONEST = {
    "yesterday closed lower": """c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(df) - 2) if c[i] < c[i - 1]]""",
    "a gap up, in at that open": own_bar("o > c.shift(1)"),
    "in at the open, out at the close": day_trade("close", "c[i] < o[i]"),
    "a stop of 4 usual moves": stop_or_ten_days(4),
}


@pytest.mark.parametrize("script", HONEST.values(), ids=HONEST.keys())
def test_an_honest_script_is_not_flagged(script: str) -> None:
    for seed in range(4):
        found = look(script, walk(seed))
        assert found.flags == () and found.checked == 8 and found.errors == 0, seed


def test_a_stop_of_a_trade_that_is_still_open_flags_no_exit_bar_by_hand() -> None:
    # The purchase on bar 30 has a stop at 80 that is never hit, so it is not written down. In the
    # falling copy of exit bar 40 the stop is hit inside that bar, which is no fault of the script.
    script = """trades = [{"entry_i": 5, "exit_i": 8}, {"entry_i": 20, "exit_i": 40}]
hit = [i for i in range(30, len(df)) if df.low[i] <= 80]
if hit: trades.append({"entry_i": 30, "exit_i": hit[0], "exit_price": min(df.open[hit[0]], 80)})"""
    found = look(script, still())
    assert found.flags == () and found.checked == 4


def test_bars_without_volume_and_whole_number_prices_work() -> None:
    script = own_bar("c >= o")
    assert bars_flagged(look(script, still().drop(columns="volume"))) == [10, 30]
    whole = still().round().astype("int64")  # the closes are 100, so every day is bought
    found = look(script, whole)
    assert found.errors == 0 and found.flagged_cuts > 0


def test_the_note_names_the_honest_causes() -> None:
    notes = AlphaEngine().run(own_bar("c >= o"), still(), "T", "1d", {"commission_pct": 0})
    assert (
        "a stop or limit order inside the bar, a purchase at the same close that the rule reads, "
        "or unseeded random numbers can also cause this."
    ) in notes.stats["alphaNotes"]


def after_such_a_day(
    entry: str, exit_price: str | None = None, first: int = 1, side: str = "long", size: str = ""
) -> str:
    """In `first` bars after a close over the open, out one bar later; `e` and `x` are the bars."""
    sold = f', "exit_price": {exit_price}' if exit_price else ""
    return f"""o, h, l, c = (df[n].to_numpy() for n in ("open", "high", "low", "close"))
trades = []
for i in range(len(df)):
    e, x = i + {first}, i + {first} + 1
    if e >= 0 and x < len(df) and c[i] > o[i]:
        trades.append({{"entry_i": e, "exit_i": x, "dir": "{side}",
                       "entry_price": {entry}{sold}{size}}})"""


@pytest.mark.parametrize(
    ("price", "side"),
    [
        ("l[x] + 0.98 * (h[x] - l[x])", "long"),
        ("l[x] + 0.05 * (h[x] - l[x])", "short"),
        ("h[x] * 0.999", "long"),
    ],
    ids=["98% of the range", "short, 5% of the range", "the high less 0.1%"],
)
def test_an_exit_price_made_from_the_range_is_flagged_by_hand(price: str, side: str) -> None:
    found = look(after_such_a_day("o[e]", price, side=side), still())
    assert found.flags == ((12, "exit"), (96, "exit")) and found.errors == 0


@pytest.mark.parametrize(
    "price",
    [
        "100.8 if h[x] >= 100.8 else o[x]",
        "99.2 if l[x] <= 99.2 else o[x]",
        "(h[x] + l[x] + c[x]) / 3",
    ],
    ids=["a limit", "a stop", "the mean of high, low and close"],
)
def test_an_order_inside_the_bar_is_not_flagged_by_hand(price: str) -> None:
    found = look(after_such_a_day("o[e]", price), still())
    assert found.flags == () and found.checked == 5


def test_the_higher_of_open_and_close_is_flagged_where_it_is_the_open() -> None:
    script = """trades = [{"entry_i": e, "exit_i": e + 1,
           "exit_price": max(df.open[e + 1], df.close[e + 1])} for e in (9, 49, 93)]"""
    # Sold at the close on 10 and 94 and at the open on 50: one cut for each kind of exit.
    found = look(script, still())
    assert found.flags == ((50, "exit"),) and found.checked == 5


def test_three_kinds_of_exit_get_a_cut_each_and_no_more_reruns() -> None:
    script = """trades = [{"entry_i": e, "exit_i": e + 5, "exit_price": price}
          for e, price in ((9, 100.0), (29, 99.5), (49, 100.7), (69, 100.0))][:%d]"""
    assert look(script % 4, still()).checked == 7
    few = look(script % 3, still())
    assert few.checked == 6 and few.reruns == most_reruns(8) == 16


@pytest.mark.parametrize(
    ("side", "size"),
    [("long", ""), ("short", ', "qty": 1000 / c[e]')],
    ids=["one size", "a short for a fixed amount"],
)
def test_an_honest_purchase_at_the_close_is_not_flagged_by_hand(side: str, size: str) -> None:
    found = look(after_such_a_day("c[e]", side=side, size=size), still())
    assert found.flags == () and found.checked == 5 and found.errors == 0


@pytest.mark.parametrize("first", [0, -1], ids=["such a day itself", "the bar before such a day"])
def test_a_purchase_at_a_close_that_the_rule_reads_stays_flagged(first: int) -> None:
    found = look(after_such_a_day("c[e]", first=first), still())
    assert bars_flagged(found) == [10 + first, 30 + first, 94 + first]


def test_a_purchase_at_the_lower_of_open_and_close_is_flagged() -> None:
    script = """trades = [{"entry_i": e, "exit_i": e + 1,
           "entry_price": min(df.open[e], df.close[e])} for e in (9, 30, 49, 93)]"""
    assert {30, 93} <= set(bars_flagged(look(script, still())))


def test_a_script_that_drops_rows_or_rounds_and_buys_at_the_close_is_not_flagged() -> None:
    buy = """c = df.close.to_numpy()
trades = [{"entry_i": i, "exit_i": i + 1, "entry_price": c[i]} for i in range(1, len(df) - 1)]"""
    for change in ("df.drop(df.index[:20], inplace=True)", 'df["close"] = df.close.round(1)'):
        found = look(f"{change}\n{buy}", walk(2))
        assert found.flags == () and found.checked == 8 and found.errors == 0, change


def test_the_widened_copies_by_hand() -> None:
    given = still()
    for bars in (given, given.drop(columns="volume"), given.round().astype("int64")):
        kept = bars.copy()
        plain = changed_copies(bars, 30)
        for copy, other in zip(changed_copies(bars, 30, widen=True), plain, strict=True):
            assert (copy.high[30], copy.low[30]) == pytest.approx((101.2, 98.8))
            assert (copy.open[30], copy.close[30]) == (bars.open[30], bars.close[30])
            assert copy[:30].to_numpy().tolist() == bars[:30].to_numpy().tolist()
            pd.testing.assert_frame_equal(copy.drop(index=30), other.drop(index=30))
            if "volume" in bars:
                assert copy.volume[30] == 1000
        pd.testing.assert_frame_equal(bars, kept)


@pytest.mark.parametrize("k", [2, 3])
def test_a_check_of_few_cut_points_looks_at_one_exit(k: int) -> None:
    script = """o, c = df.open.to_numpy(), df.close.to_numpy()
down = [i for i in range(len(df)) if c[i] < o[i]]
trades = [{"entry_i": e, "exit_i": next(i for i in down if i > e)}
          for e in range(1, 90, 9) if down[-1] > e]"""
    found = look(script, still(), k)
    assert found.checked == k and [at for _, at in found.flags] == ["exit"]
