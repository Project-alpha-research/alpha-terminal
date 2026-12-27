"""Which parts of a rule do any work: one part removed at a time, on bars made here.

The planted market has a setup that pays only when a second condition is also met, and a third
condition that is a coin toss. The bars for the exits are made by hand, so each fill is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.setup_lab import SetupLabError, take_apart

START = 1577836800  # 2020-01-01
DAY = 86400
PLANTED = {name: (lambda d, name=name: d[name]) for name in ("setup", "useful", "useless")}


@pytest.fixture(autouse=True)
def own_state(state):
    return state


def planted(seed: int = 1, n: int = 2500) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    setup = r.random(n) < 0.12
    useful = r.random(n) < 0.5
    useless = r.random(n) < 0.5
    moves = r.normal(0, 0.01, n)
    for bar in np.flatnonzero(setup & useful):
        moves[bar + 1 : bar + 6] += 0.006
    close = 100 * np.exp(np.cumsum(moves))
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": START + np.arange(n) * DAY,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
            "setup": setup,
            "useful": useful,
            "useless": useless,
        }
    )


def apart(df: pd.DataFrame, conditions=PLANTED, **change):
    return take_apart(conditions, df, **({"symbol": "SPY", "commission_pct": 0.1} | change))


def parts(result) -> dict[str, dict]:
    return {row["part"]: row for row in result.data["versions"]}


def test_a_planted_filter_is_told_from_a_coin_toss() -> None:
    result = apart(planted())
    rows = parts(result)
    full, useful, useless = rows["the full rule"], rows["useful"], rows["useless"]
    assert (full["n"], useful["n"], useless["n"]) == (70, 133, 147)
    means = [full["mean"], useful["mean"], useless["mean"]]
    assert means == pytest.approx([0.0328, 0.0187, 0.0348], abs=6e-5)
    assert (useful["diff"], useless["diff"]) == pytest.approx((0.0141, -0.0020), abs=6e-5)
    assert useful["range"] == pytest.approx((0.0096, 0.0190), abs=5e-4)
    assert useless["range"] == pytest.approx((-0.0060, 0.0023), abs=5e-4)
    assert (useful["thrown"]["n"], useless["thrown"]["n"]) == (63, 77)
    assert useful["thrown"]["mean"] == pytest.approx(0.0031, abs=6e-5)
    assert useless["thrown"]["mean"] == pytest.approx(0.0366, abs=6e-5)
    assert rows["setup"]["range"][0] > 0

    text = result.text
    said = (
        "Without 'useless' the result cannot be told apart from the full rule, so the simpler "
        "rule is as good a description."
    )
    assert said in text
    assert text.count("cannot be told apart") == 1
    assert text.index("'useless'") < text.index("'setup'") < text.index("'useful'")


@pytest.mark.parametrize("seed", range(2, 9))
def test_the_signs_do_not_hang_on_one_draw(seed: int) -> None:
    rows = parts(apart(planted(seed)))
    assert rows["useful"]["range"][0] > 0
    assert rows["setup"]["range"][0] > 0
    assert rows["useless"]["range"][0] <= 0 <= rows["useless"]["range"][1]


EXITS = {"stop_atr": 1.0, "target_r": 1.5, "max_bars": 4}


@pytest.mark.parametrize("exits", [{}, EXITS])
def test_the_bars_and_the_outcomes_add_up(exits: dict) -> None:
    rows = parts(apart(planted(), **exits))
    full = rows["the full rule"]
    for name in PLANTED:
        without, thrown = rows[name], rows[name]["thrown"]
        assert without["n"] == full["n"] + thrown["n"]
        total = full["n"] * full["mean"] + thrown["n"] * thrown["mean"]
        assert without["n"] * without["mean"] == pytest.approx(total, abs=1e-12)


def test_two_equal_conditions_hide_each_other() -> None:
    twice = {"one": lambda d: d.setup, "the same again": lambda d: d.setup}
    result = apart(planted(), twice)
    for name in twice:
        row = parts(result)[name]
        assert (row["diff"], row["range"], row["thrown"]["n"]) == (0, (0, 0), 0)
    assert "Two parts that do the same job can both look useless" in result.text


def test_without_its_only_condition_the_rule_is_every_bar() -> None:
    df = planted()
    result = apart(df, {"setup": PLANTED["setup"]}, warmup=100, commission_pct=0)
    row = parts(result)["setup"]
    # A match at bar t enters at the open of t + 1 and leaves at the close of t + 5.
    usable = [df.close[t + 5] / df.open[t + 1] - 1 for t in range(100, 2495)]
    assert row["n"] == 2395
    assert row["mean"] == pytest.approx(np.mean(usable))
    assert "every bar: 2395 bars, " in result.text
    assert "not after costs" in result.text


def by_hand(count: int = 100, **bars: tuple[float, float, float, float]) -> pd.DataFrame:
    """Flat bars with an average range of 2.5; `b22=(open, high, low, close)` sets bar 22."""
    prices = np.tile([100.0, 101.25, 98.75, 100.0], (count, 1))
    for name, bar in bars.items():
        prices[int(name[1:])] = bar
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"])
    frame.insert(0, "ts", START + np.arange(count) * DAY)
    return frame.assign(volume=1000.0)


def at(*bars: int) -> dict:
    return {"the day": lambda d: d.index.isin(bars)}


STOPPED_THEN_UP = {"b22": (100, 101, 94, 100), "b24": (100, 111, 99, 100)}


def test_a_trade_with_and_without_its_stop() -> None:
    result = apart(by_hand(**STOPPED_THEN_UP), at(20), stop_atr=2, target_r=2)
    rows = parts(result)
    assert rows["the full rule"]["mean"] == pytest.approx(-0.052)  # out at 95
    assert rows["stop"]["mean"] == pytest.approx(0.098)  # out at the target of 110
    assert rows["stop"]["ended"] == {
        "n": 1,
        "mean": pytest.approx(-0.052),
        "mean_without": pytest.approx(0.098),
    }
    assert rows["target"]["ended"]["n"] == rows["time limit"]["ended"]["n"] == 0
    text = result.text
    assert (
        "Leave at the stop (2 average ranges), at the target (2 times the risk), or after 10 bars."
    ) in text
    assert "ended 1 trade, -5.20% with it, +9.80% without" in text
    assert "Long only." in text
    assert "0.10% a side" in text


def test_a_longer_time_limit_lets_the_trade_run() -> None:
    # Bar 30 is the last of ten; the target of 110 is only reached on bar 40.
    bars = by_hand(b30=(100, 101, 99, 99), b40=(100, 111, 99, 100))
    row = parts(apart(bars, at(20), target_r=2, commission_pct=0))["time limit"]
    assert (row["ended"]["mean"], row["ended"]["mean_without"]) == pytest.approx((-0.01, 0.10))


def test_a_target_without_a_stop_takes_a_risk_of_two_ranges() -> None:
    result = apart(by_hand(**STOPPED_THEN_UP), at(20), target_r=2)
    rows = parts(result)
    assert rows["the full rule"]["mean"] == pytest.approx(0.098)
    assert "stop" not in rows
    assert "There is no stop; the risk is taken as 2 average ranges." in result.text


def test_a_time_limit_that_changes_nothing_is_said_in_its_own_words() -> None:
    result = apart(by_hand(200), at(20, 60, 100), stop_atr=2)
    assert parts(result)["time limit"]["range"] == (0, 0)
    assert "A time limit of 50 bars cannot be told apart from 10." in result.text
    assert "the time limit is made longer, not removed" in result.text


def test_one_block_of_days_gives_no_range() -> None:
    result = apart(by_hand(), at(20), stop_atr=2)
    assert parts(result)["stop"]["range"] is None
    assert "no range: all bars fall in one block of 77 days" in result.text


def test_a_bar_without_room_for_the_longest_version_is_counted_and_left_out() -> None:
    result = apart(by_hand(), at(20, 49, 50, 99), stop_atr=2)
    assert parts(result)["the full rule"]["n"] == 2
    assert "2 more are too recent: the longest version needs 50 bars after them." in (result.text)


@pytest.mark.parametrize("exits", [{}, EXITS])
def test_later_bars_change_nothing_before_them(exits: dict) -> None:
    before = planted()
    after = before.copy()
    after.loc[1500:, ["open", "high", "low", "close"]] *= 3
    after.loc[1500:, list(PLANTED)] = ~after.loc[1500:, list(PLANTED)]
    longest = 20 if exits else 5  # five times the time limit of 4

    def seen(df: pd.DataFrame) -> list[dict]:
        return [b for b in apart(df, **exits).data["bars"] if b["bar"] + longest < 1500]

    assert len(seen(before)) > 100
    assert seen(before) == seen(after)


def test_a_condition_that_reads_the_next_bar_is_named() -> None:
    ahead = {"setup": PLANTED["setup"], "tomorrow rises": lambda d: d.close.shift(-1) > d.close}
    text = apart(planted(), ahead).text
    assert "The whole rule: Look-ahead suspected at bar" in text
    assert 'Condition "tomorrow rises": Look-ahead suspected at bar' in text
    assert 'Condition "setup"' not in text
    assert "Look-ahead" not in apart(planted()).text


@pytest.mark.parametrize("flagged", [False, True])
def test_five_conditions_and_three_exits_fit_in_one_answer(flagged: bool) -> None:
    # Always true, so nothing changes without a part and each one gets its longest sentence.
    def always(d: pd.DataFrame) -> pd.Series:
        return pd.Series(len(d) == 2500 if flagged else True, index=d.index)

    df = planted()
    if flagged:
        df.loc[2000:, ["open", "high", "low", "close"]] *= 2
        df.loc[2200:, "ts"] += 40 * DAY
    names = [f"condition {i}, above the {i}0-day average price" for i in range(5)]
    result = apart(df, dict.fromkeys(names, always), stop_atr=9, target_r=9)
    text = result.text
    assert len(text) < 3000
    assert "left out here" not in text
    assert text.count("; difference ") == 8
    assert text.count("the simpler rule is as good a description") == 1
    under = text[text.index("Without each of these alone the result cannot be told apart") :]
    assert all(f"\n'condition {i}, " in under for i in range(5))
    assert ("The whole rule: Look-ahead suspected" in text) == flagged


def test_one_row_in_the_ledger_counts_every_version() -> None:
    result = apart(planted())
    apart(planted(), **EXITS)
    apart(planted())
    plain, exits, again = read_rows()
    assert (plain["kind"], plain["variants"], exits["variants"]) == ("take_apart", 4, 7)
    assert plain["options"]["conditions"] == list(PLANTED)
    assert (plain["options"]["horizon"], plain["options"]["exits"]) == (5, None)
    assert exits["options"]["exits"] == EXITS
    assert plain["look_key"] == again["look_key"] != exits["look_key"]
    assert runs_frame([plain])["kind"].tolist() == [14]
    assert list(KIND_CODES.values()).count(14) == 1
    assert headline_lines(plain)[0].startswith("Last run: run 1, Rule taken apart, ")
    assert "4 versions, each one a try (run 1)." in result.text
    assert "survivors only" in result.text
    assert not set(FORBIDDEN_WORDS) & set(result.text.lower().replace(".", " ").split())


def test_every_setting_makes_another_look() -> None:
    df = planted()
    other = PLANTED | {"useless": lambda d: ~d.useless}
    changes = [
        (df, PLANTED, {}),
        (df.assign(close=df.close * 1.01), PLANTED, {}),
        (df.assign(ts=df.ts + DAY), PLANTED, {}),
        (df, other, {}),
        *(
            (df, PLANTED, change)
            for change in (
                {"symbol": "QQQ"},
                {"warmup": 1},
                {"horizon": 6},
                {"commission_pct": 0.2},
                {"seed": 8},
                {"target_r": 2},
                {"stop_atr": 2, "target_r": 2},
            )
        ),
    ]
    for bars, conditions, change in changes:
        apart(bars, conditions, **change)
    assert len({row["look_key"] for row in read_rows()}) == len(changes)


def test_a_ledger_that_cannot_be_written_still_gives_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = apart(planted()).text
    assert "Not recorded; not in the try count." in text
    assert "70 bars, +3.28%" in text


def test_a_rule_without_a_usable_bar_is_one_sentence_and_no_try() -> None:
    for bars in ((), (98,)):
        assert "nothing to take apart" in apart(by_hand(), at(*bars)).text
    assert read_rows() == []


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"warmup": -1}, "warmup must be"),
        ({"horizon": 0}, "horizon 1 or more"),
        ({"stop_atr": 0}, "number above 0"),
        ({"max_bars": 5}, "max_bars goes with stop_atr or target_r"),
    ],
)
def test_a_wrong_setting_is_a_plain_sentence(change: dict, said: str) -> None:
    with pytest.raises(SetupLabError, match=said):
        apart(by_hand(), at(20), **change)


def test_bars_that_never_move_give_a_sentence_that_fits_this_call() -> None:
    flat = by_hand().assign(high=100.0, low=100.0)
    with pytest.raises(SetupLabError, match="Leave out stop_atr and target_r"):
        apart(flat, at(20), stop_atr=2)
