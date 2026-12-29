"""The look-ahead check on scripts that read far: the volume of their own bar, or bars days ahead.

Each script runs on the same five seeded walks of 1,300 bars. The prices are chance alone, and a day
that rises much has about twice the volume, so a script that reads ahead looks like an edge. The
honest scripts read nothing ahead, and many of them write a trade down only when it has ended.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.later_bars import changed_copies
from alpha_terminal.engine.runner import AlphaEngine

SEEDS = range(5)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def walk(seed: int, n: int = 1300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    opened = np.r_[100.0, close[:-1]] * (1 + rng.normal(0, 0.001, n))
    volume = 1e6 * rng.uniform(0.8, 1.2, n) * np.where(close > 1.008 * opened, 2.0, 1.0)
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(n) * 86400,
            "open": opened,
            "high": np.maximum(opened, close) * (1 + rng.uniform(0, 0.004, n)),
            "low": np.minimum(opened, close) * (1 - rng.uniform(0, 0.004, n)),
            "close": close,
            "volume": volume,
        }
    )


def flags(script: str, frame: pd.DataFrame) -> tuple[int, int]:
    stats = AlphaEngine().run(script, frame, "T", "1d", {"commission_pct": 0}).stats
    assert stats["alphaLookaheadErrors"] == 0
    return stats["alphaLookaheadFlags"], stats["alphaLookaheadChecked"]


def one_at_a_time(rule: str, hold: int = 2) -> str:
    """Decide on bar i, buy at the next open, hold, and only then look again."""
    return f"""hold = int(params.get("hold", {hold}))
o, h, l, c, v = df.open, df.high, df.low, df.close, df.volume
rule = ({rule}).to_numpy()
trades = []; i = 10
while i < len(df) - 1 - hold:
    if rule[i]:
        trades.append({{"entry_i": i + 1, "exit_i": i + 1 + hold}}); i += hold
    i += 1
"""


OWN_VOLUME = """hold = int(params.get("hold", 1))
usual = df.volume.rolling(20).mean().shift(1)
trades = [{"entry_i": i, "exit_i": i + hold}
          for i in range(20, len(df) - hold, 2) if df.volume[i] > 1.6 * usual[i]]"""
NOT_LOWER = one_at_a_time("~(c.shift(-5) < c)", 5)
BEST_OF_FIVE = """c = df.close.to_numpy()
trades = [{"entry_i": e, "exit_i": e + 1 + int(c[e : e + 5].argmax())}
          for e in range(10, len(df) - 6, 8)]"""
WRITTEN_WHEN_UP = """c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 6}
          for i in range(10, len(df) - 7, 7) if c[i + 3] > c[i + 2]]"""
READS_AHEAD = {
    "the volume of its own bar": OWN_VOLUME,
    "3 days later 2% higher": one_at_a_time("c.shift(-3) > 1.02 * c"),
    "the low of a centred window": one_at_a_time("l == l.rolling(7, center=True).min()"),
    "higher in 5 days": one_at_a_time("c.shift(-5) > c", 5),
    "not lower in 5 days": NOT_LOWER,
    "a return above 1%": one_at_a_time("c.pct_change().shift(-3) > 0.01"),
    "day 5 is 2% above day 2": one_at_a_time("c.shift(-5) > 1.02 * c.shift(-2)"),
    "an up day in 3 days": one_at_a_time("c.shift(-3) > o.shift(-3)", 5),
    "a down day in 3 days": one_at_a_time("c.shift(-3) < o.shift(-3)", 5),
    "a small range in 4 days": one_at_a_time("(h / l - 1).shift(-4) < 0.02", 5),
    "less volume in 3 days": one_at_a_time("v.shift(-3) < 0.8 * v.shift(-2)", 5),
    "a wild later week": one_at_a_time("c.pct_change().rolling(5).std().shift(-7) > 0.013", 8),
    "an up day in 30 days": one_at_a_time("c.shift(-30) > o.shift(-30)", 40),
    "written down when day 3 was up": WRITTEN_WHEN_UP,
}


@pytest.mark.parametrize("script", READS_AHEAD.values(), ids=READS_AHEAD.keys())
def test_a_script_that_reads_ahead_is_flagged_on_every_walk(script: str) -> None:
    assert all(flags(script, walk(seed))[0] > 0 for seed in SEEDS)


def test_leaving_after_the_best_of_the_next_closes_is_flagged_on_most_walks() -> None:
    assert sum(flags(BEST_OF_FIVE, walk(seed))[0] > 0 for seed in SEEDS) >= 3


@pytest.mark.parametrize("script", [OWN_VOLUME, NOT_LOWER], ids=["volume", "not lower"])
def test_a_walk_forward_flags_it_too(script: str) -> None:
    for seed in SEEDS:
        answer = AlphaEngine().walkforward(
            script, walk(seed), {"hold": "1,2,3"}, folds=3, options={"commission_pct": 0}
        )
        assert answer["alphaLookaheadFlags"] > 0, seed


# A trade is written down only when it ends, so in a changed copy the last one may never appear.
ABOVE_AND_BELOW = """up = (df.close > df.close.rolling(200).mean()).to_numpy()
trades = []; e = None
for i in range(200, len(df) - 1):
    if e is None or up[i] != up[i - 1]:
        if e is not None:
            trades.append({"entry_i": e, "exit_i": i + 1, "dir": "long" if up[i - 1] else "short"})
        e = i + 1"""
ONLY_A_TARGET = """c = df.close.to_numpy(); o = df.open.to_numpy(); trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and c[i] < c[i - 1]: e = i + 1
    elif e is not None and i >= e and c[i] < 0.95 * o[e]:
        trades.append({"entry_i": e, "exit_i": i + 1, "dir": "short"}); e = None"""
TRAILING = """c = df.close.to_numpy(); trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None:
        if c[i] > c[i - 20]: e = i + 1; top = c[i]
        continue
    top = max(top, c[i])
    if c[i] < 0.9 * top:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""
OVERLAPPING = """c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 11}
          for i in range(3, len(df) - 11) if c[i] > c[i - 3]]"""
SIZED = """swing = df.close.pct_change().rolling(20).std().to_numpy(); c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 6, "qty": 100 / swing[i] / c[i]}
          for i in range(20, len(df) - 7, 6)]"""
HEAVY = """usual = df.volume.rolling(20).mean().shift(1)
trades = [{"entry_i": i + 1, "exit_i": i + 2}
          for i in range(20, len(df) - 2, 2) if df.volume[i] > 1.6 * usual[i]]"""
AT_THE_CLOSE = """c = df.close.to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 4, "exit": c[i + 4]}
          for i in range(20, len(df) - 5, 5) if c[i] > c[i - 5]]"""
HONEST = {
    "above and below the average": ABOVE_AND_BELOW,
    "a short with only a target": ONLY_A_TARGET,
    "a trailing exit": TRAILING,
    "overlapping trades": OVERLAPPING,
    "a size from the volatility": SIZED,
    "heavy volume, one bar later": HEAVY,
    "a sale at the close": AT_THE_CLOSE,
}


@pytest.mark.parametrize("script", HONEST.values(), ids=HONEST.keys())
def test_an_honest_script_is_flagged_on_no_walk(script: str) -> None:
    for seed in SEEDS:
        found, checked = flags(script, walk(seed))
        assert found == 0 and checked > 0, seed


def test_an_open_trade_is_left_out_even_when_its_twin_has_ended() -> None:
    # Two equal purchases on one bar: one is sold two bars later, one waits for its target.
    script = """c = df.close.to_numpy(); o = df.open.to_numpy(); trades = []
for e in range(20, len(df) - 60, 120):
    trades.append({"entry_i": e, "exit_i": e + 2})
    done = [i for i in range(e, len(df) - 1) if c[i] > 1.05 * o[e]]
    if done and done[0] + 1 > e + 2: trades.append({"entry_i": e, "exit_i": done[0] + 1})
    if not done: break"""
    assert flags(script, walk(1))[0] == 0


def by_hand(lag: int) -> tuple[int, int]:
    """100 still weekdays with heavy volume on the bars 10, 20 and 85, bought `lag` bars later."""
    days = pd.bdate_range("2025-05-01", periods=100).as_unit("s").asi8
    frame = pd.DataFrame({"ts": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    frame["volume"] = 1000
    frame.loc[[10, 20, 85], "volume"] = 5000
    script = f"""trades = [{{"entry_i": i + {lag}, "exit_i": i + {lag + 1}}}
          for i in range(len(df) - {lag + 1}) if df.volume[i] > 2000]"""
    return flags(script, frame)


def test_the_volume_of_the_bar_it_buys_at_by_hand() -> None:
    # Entries 10, 20 and 85, exits 11 and 86. Without its volume the purchase on 10 or on 20 is
    # gone, and the one on 85 follows. No entry follows bar 85, so it gives no evidence.
    assert by_hand(0) == (2, 5)


def test_the_same_script_one_bar_later_by_hand() -> None:
    assert by_hand(1) == (0, 5)


def still(n: int = 5) -> pd.DataFrame:
    """Whole numbers, so a copy must make them float first."""
    return pd.DataFrame(
        {"ts": range(n), "open": 100, "high": 101, "low": 99, "close": 100, "volume": 10}
    )


def test_the_two_copies_by_hand() -> None:
    given = still()
    quiet, wild = changed_copies(given, 1)
    assert quiet.open.tolist() == pytest.approx([100, 100, 48.5, 47.045, 45.63365])
    assert wild.open.tolist() == pytest.approx([100, 100, 206, 224.54, 231.2762])
    assert quiet.loc[2].tolist() == pytest.approx([2, 48.5, 48.5, 48.4515, 48.4515, 0])
    assert wild.loc[2].tolist() == pytest.approx([2, 206, 216.3, 199.82, 210.12, 100])
    assert wild.volume.tolist() == pytest.approx([10, 10, 100, 120, 144])
    for copy in (quiet, wild):
        assert copy.loc[:1].to_numpy().tolist() == given.loc[:1].to_numpy().tolist()
    pd.testing.assert_frame_equal(given, still())


def test_a_hidden_bar_keeps_only_its_open() -> None:
    quiet, wild = changed_copies(still(), 1, hide=True)
    assert quiet.loc[1].tolist() == [1, 100, 100, 100, 100, 0]
    assert wild.loc[1].tolist() == [1, 100, 100, 100, 100, 100]
    assert quiet.loc[0].tolist() == wild.loc[0].tolist() == [0, 100, 101, 99, 100, 10]


def test_the_old_bars_go_on_after_sixty_at_the_new_level() -> None:
    given = walk(0, 100)
    for copy in changed_copies(given, 9):
        prices = ["open", "high", "low", "close"]
        ratio = copy.loc[70:, prices] / given.loc[70:, prices]
        assert ratio.to_numpy() == pytest.approx(ratio.iloc[0, 0])
        assert ratio.iloc[0, 0] == pytest.approx(copy.close[69] / given.close[69])
        assert copy.volume[70:].tolist() == given.volume[70:].tolist()


def test_a_frame_without_volume_and_a_cut_on_the_last_bar_work() -> None:
    for copy in changed_copies(still().drop(columns="volume"), 4):
        assert copy.close.tolist() == [100] * 5 and "volume" not in copy
    script = one_at_a_time("c.shift(-3) > o.shift(-3)", 5).replace(", v = ", " = ")
    script = script.replace(", df.volume", "")
    assert flags(script, walk(0).drop(columns="volume"))[0] > 0
