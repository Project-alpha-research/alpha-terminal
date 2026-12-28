"""`split_by`: a recorded run split by an outside series, by what was known the bar before.

Every outside file here is made up and stored in a temporary folder. Each run is a real run of our
engine on planted bars, so the expected figures are worked out by hand.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.fall_warnings import falls, warning, warning_line
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.split_by import group_bars, split_by

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
FREE = {"commission_pct": 0}


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "main" / "context"


def store(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))


def fred(folder: Path, name: str, first: str, values: np.ndarray) -> None:
    """One value a day; the value of a day is known at the close of the next day's bar."""
    days = pd.date_range(first, periods=len(values), freq="D")
    table = pd.DataFrame({"obs_date": days.date, "value": values})
    table["known_from"] = (days + pd.Timedelta(days=1)).date
    store(folder / "fred" / f"{name}.parquet", table.assign(series_id=name, known_until=None))


def bars(close: np.ndarray, first: str = "2020-01-02") -> pd.DataFrame:
    """Daily bars whose open is the close before."""
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ts": pd.date_range(first, periods=len(close), freq="D").as_unit("s").asi8,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1e3,
        }
    )


def backtest(frame: pd.DataFrame, script: str = HOLD, symbol: str = "TEST", **options) -> int:
    AlphaEngine().run(script, frame, symbol, "1d", {**FREE, **options})
    return len(read_rows())


def shown(reading: object) -> dict[str, dict]:
    return {group["name"]: group for group in reading.data["groups"]}


CLOSES = np.array(
    [100.0] * 10 + [98, 95, 90, 85, 80, 90, 100] + [100] * 8 + [97, 94, 100] + [100] * 12
)


def test_a_warning_by_hand() -> None:
    assert len(CLOSES) == 40
    inside = np.isin(np.arange(40), [5, 6, 11, 12, 13, 25, 26])
    found = warning(CLOSES, inside, fall=10, within=5)
    assert (found["counted"], found["followed"]) == (35, 6)
    assert found["base"] == pytest.approx(6 / 35)
    assert (found["bars"], found["bars_followed"]) == (7, 2)
    assert (found["starts"], found["false_starts"]) == (3, 2)
    assert falls(CLOSES, 10) == [(9, 12, 16)]
    assert (found["falls"], found["never"], found["delay"]) == (1, 0, 2)


def test_a_fall_that_never_ended_and_one_the_group_never_saw() -> None:
    close = np.r_[100.0, 89, 100, 120, 100, 90, 95]
    assert falls(close, 10) == [(0, 1, 2), (3, 4, 7)]
    found = warning(close, np.arange(7) == 5, fall=10, within=1)
    assert (found["falls"], found["never"], found["delay"]) == (2, 1, 2)
    none = warning(close, np.zeros(7, dtype=bool), fall=10, within=1)
    assert (none["never"], none["delay"], none["starts"]) == (2, None, 0)


def test_the_middle_delay_and_a_warning_on_the_first_bar() -> None:
    close = np.array([100.0, 80, 100, 80, 80, 100, 80, 80, 80, 80, 80, 80, 100])
    inside = np.isin(np.arange(13), [0, 1, 3, 11])
    found = warning(close, inside, fall=10, within=1)
    # Falls from the bars 0, 2 and 5; the group is there after 0, 1 and 6 bars.
    assert (found["falls"], found["never"], found["delay"]) == (3, 0, 1)
    # Warnings on the bars 0, 3 and 11; only the close after bar 0 is lower.
    assert (found["starts"], found["false_starts"]) == (3, 2)


def test_the_words_of_the_warning(folder: Path) -> None:
    vix = np.full(41, 14.0)
    vix[[5, 6, 11, 12, 13, 25, 26]] = 35.0  # known at the close of the same number of bar
    fred(folder, "VIXCLS", "2020-01-01", vix)
    text = str(split_by(backtest(bars(CLOSES)), "VIXCLS", fall=10, within=5))
    assert "after 17.1% of all 35 counted bars" in text
    assert (
        "over 30: such a close came after 28.6% of its 7 bars. The group began 3 times; 2 times no "
        "such close followed. In the 1 whole decline (from a high until the price is back), it was "
        "first there 2 bars after the high." in text
    )
    assert text.count("The day of the high is only known afterwards. This describes the past.") == 1


def test_the_words_for_each_number_of_declines() -> None:
    found = {"bars": 20, "bars_followed": 5, "starts": 1, "false_starts": 1}

    def said(falls: int, never: int, delay: float | None) -> str:
        return warning_line("yes", {**found, "falls": falls, "never": never, "delay": delay}, 5)

    start = (
        "yes: such a close came after 25.0% of its 20 bars. The group began 1 time; 1 time no such "
        "close followed. "
    )
    back = "(from a high until the price is back)"
    assert said(3, 1, 4) == (
        f"{start}In the 3 whole declines {back}, the middle one had it 4 bars after the high; "
        "in 1 it never came."
    )
    assert said(2, 0, 1) == (
        f"{start}In the 2 whole declines {back}, the middle one had it 1 bar after the high."
    )
    assert said(1, 1, None) == f"{start}In the 1 whole decline {back}, it never came."
    assert said(0, 0, None) == f"{start}There was no whole decline {back}."


def test_the_bar_before_decides(folder: Path) -> None:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 60)))
    run = backtest(bars(close))
    k = 20
    vix = np.full(61, 14.0)
    vix[k] = 35.0
    fred(folder, "VIXCLS", "2020-01-01", vix)
    groups = shown(split_by(run, "VIXCLS"))
    assert (groups["over 30"]["bars"], groups["under 15"]["bars"]) == (1, 58)
    per_year = read_rows()[0]["bars_per_year"]
    into_next = close[k + 1] / close[k] - 1
    assert groups["over 30"]["run"] == pytest.approx(into_next * per_year * 100)
    assert groups["over 30"]["market"] == pytest.approx(into_next * per_year * 100)


def test_a_later_value_changes_no_earlier_group(folder: Path) -> None:
    run = backtest(bars(np.linspace(100, 130, 60)))
    vix = np.linspace(10, 40, 61)
    fred(folder, "VIXCLS", "2020-01-01", vix)
    before = split_by(run, "VIXCLS").data["group_of_bar"]
    vix[41:] = 12.0
    fred(folder, "VIXCLS", "2020-01-01", vix)
    after = split_by(run, "VIXCLS").data["group_of_bar"]
    assert after[:41] == before[:41]
    assert after[41:] != before[41:]


def test_a_run_that_earns_after_a_low_vix_and_loses_after_a_high_one(folder: Path) -> None:
    n = 400
    calm = np.arange(n) // 20 % 2 == 0
    fred(folder, "VIXCLS", "2020-01-01", np.r_[np.where(calm, 14.0, 35.0), 14.0])
    # The return into a bar belongs to the state of the bar before it.
    moves = np.r_[1.0, np.where(calm[:-1], 1.001, 0.999)]
    whole = """trades = [{"entry_i": 0, "exit_i": len(df) - 1,
           "entry": df.close.iloc[0], "exit": df.close.iloc[-1]}]"""
    run = backtest(bars(100 * np.cumprod(moves)), whole)
    groups = shown(split_by(run, "VIXCLS"))
    per_year = read_rows()[0]["bars_per_year"]
    assert groups["under 15"]["run"] == pytest.approx(0.1 * per_year)
    assert groups["over 30"]["run"] == pytest.approx(-0.1 * per_year)
    assert groups["under 15"]["earlier"] == pytest.approx(0.1 * per_year)
    assert groups["over 30"]["recent"] == pytest.approx(-0.1 * per_year)
    assert groups["over 30"]["earlier_bars"] + groups["over 30"]["recent_bars"] == 199
    # The last third of the 399 days from the first bar to the last starts on bar 266.
    assert sum(group["recent_bars"] for group in groups.values()) == 400 - 266


def test_the_run_and_the_market_are_two_figures(folder: Path) -> None:
    fred(folder, "VIXCLS", "2020-01-01", np.r_[np.full(20, 14.0), np.full(21, 35.0)])
    # The market makes 1% into each of the bars 1 to 20 and loses 1% into each of 21 to 40.
    close = 100 * np.cumprod(np.r_[1.0, np.full(20, 1.01), np.full(20, 0.99)])
    # The run is in the market only from the close of bar 10 to the close of bar 25.
    part = """trades = [{"entry_i": 10, "exit_i": 25,
          "entry": df.close.iloc[10], "exit": df.close.iloc[25]}]"""
    reading = split_by(backtest(bars(close), part), "VIXCLS")
    groups = shown(reading)
    per_year = read_rows()[0]["bars_per_year"]
    calm, wild = groups["under 15"], groups["over 30"]
    assert (calm["bars"], wild["bars"]) == (20, 20)
    # It holds 10 of the 20 calm bars and 5 of the 20 wild ones; the others give it nothing.
    assert calm["run"] == pytest.approx(0.5 * per_year)
    assert calm["market"] == pytest.approx(1.0 * per_year)
    assert wild["run"] == pytest.approx(-0.25 * per_year)
    assert wild["market"] == pytest.approx(-1.0 * per_year)
    # The two parts are the run's too: bars 21 to 26 hold its 5 losses, bars 27 to 40 nothing.
    assert (wild["earlier_bars"], wild["recent_bars"]) == (6, 14)
    assert wild["earlier"] == pytest.approx(-5 / 6 * per_year)
    assert wild["recent"] == pytest.approx(0)
    # The table prints each figure under its own heading.
    lines = str(reading).splitlines()
    heading = next(line for line in lines if "Run a year" in line)
    row = next(line for line in lines if line.startswith("over 30") and "few bars" in line)
    assert heading.index("Run a year") < heading.index("Market a year")
    assert row.index(f" {int(-0.25 * per_year)}.") < row.index(f" {int(-per_year)}.")


def test_a_trade_belongs_to_the_state_before_its_entry(folder: Path) -> None:
    close = np.r_[np.linspace(100, 110, 30), np.linspace(110, 90, 30)]
    fred(folder, "VIXCLS", "2020-01-01", np.r_[np.full(30, 14.0), np.full(31, 35.0)])
    script = 'trades = [{"entry_i": i, "exit_i": i + 3} for i in (0, 10, 20, 30, 40, 50)]'
    reading = split_by(backtest(bars(close), script), "VIXCLS")
    groups = shown(reading)
    # Bar 30 is entered on the state of bar 29. Bar 0 has no bar before it.
    assert (groups["under 15"]["trades"], groups["under 15"]["winners"]) == (3, 2)
    assert (groups["over 30"]["trades"], groups["over 30"]["winners"]) == (2, 0)
    assert "All 6 trades: 50% winners." in str(reading)
    level = split_by(backtest(bars(np.full(60, 100.0)), script), "VIXCLS")
    assert "All 6 trades: 0% winners." in str(level)  # a trade of zero is not a winner


@pytest.mark.parametrize("name", ["DGS10", "funding", "VIXCLS"])
def test_a_group_uses_only_the_bars_up_to_its_own(name: str) -> None:
    walk = np.cumsum(np.random.default_rng(4).normal(0, 1, 1200)) + 20
    names, codes = group_bars(name, walk)
    for k in (200, 300, 700, 1000):
        earlier_names, earlier = group_bars(name, walk[:k])
        assert earlier_names == names
        assert earlier.tolist() == codes[:k].tolist()


def test_the_thirds_and_the_top_twentieth() -> None:
    rising = np.arange(800.0)
    names, codes = group_bars("DGS10", rising)
    assert names == ["lowest third", "middle third", "highest third"]
    assert (codes[:251] == -1).all() and (codes[251:] == 2).all()
    # The newest of 756 values, set by hand to stand in the middle and at the foot of its window.
    assert group_bars("DGS10", np.r_[rising[:755], 377.5])[1][-1] == 1
    assert group_bars("DGS10", np.r_[rising[:755], -1.0])[1][-1] == 0
    # A series that never moves stands in the middle, not at the top.
    assert set(group_bars("DGS10", np.full(300, 2.0))[1][251:]) == {1}
    names, codes = group_bars("funding", np.r_[np.arange(364.0), 346.5])
    assert names == ["not in the top 5%", "in the top 5%"]
    assert (codes[:179] == -1).all() and codes[179] == 1
    assert codes[-1] == 1  # 17 of the 365 values are higher
    assert group_bars("funding", np.r_[np.arange(364.0), 345.5])[1][-1] == 0


def test_the_fixed_edges() -> None:
    assert group_bars("VIXCLS", np.array([14.9, 15, 20, 30, 31, np.nan])) [1].tolist() == [
        0, 1, 2, 3, 3, -1,
    ]  # fmt: skip
    names, codes = group_bars("VIXCLS", np.array([17.9, 18, 25]), [25, 18])
    assert (names, codes.tolist()) == (["under 18", "18 to 25", "25 and over"], [0, 1, 2])
    names, codes = group_bars("T10Y2Y", np.array([-0.1, 0]))
    assert (names, codes.tolist()) == (["under 0", "0 and over"], [0, 1])
    names, codes = group_bars("gold_crowding", np.array([9, 10, 90, 91]))
    assert (names, codes.tolist()) == (["under 10", "10 to 90", "over 90"], [0, 1, 2, 2])


def test_every_bar_is_in_one_group_and_an_old_value_is_not_known(folder: Path) -> None:
    fred(folder, "VIXCLS", "2020-01-01", np.linspace(10, 40, 31))  # nothing after 31 January
    n = 90
    reading = split_by(backtest(bars(np.linspace(100, 120, n))), "VIXCLS")
    groups = shown(reading)
    assert sum(group["bars"] for group in groups.values()) == n - 1
    # The last value speaks of 31 January and may be 10 days old: bars 40 to 88 have none.
    assert groups["not known"]["bars"] == 49
    assert "not known" in str(reading)
    assert sum(group["share"] for group in groups.values()) == pytest.approx(1)


def test_a_recession_needs_no_file() -> None:
    frame = bars(np.linspace(100, 160, 700), "2020-02-03")
    reading = split_by(backtest(frame), "recession")
    groups = shown(reading)
    # Announced on 2020-06-08 and ended, by its announcement, on 2021-07-19.
    first, last = pd.Timestamp("2020-06-08"), pd.Timestamp("2021-07-19")
    assert groups["yes"]["bars"] == (last - first).days
    assert "A recession is counted from the day it was announced." in str(reading)


def positions(folder: Path, count: int) -> None:
    tuesday = pd.date_range("2016-01-05", periods=count, freq="7D")
    table = pd.DataFrame(
        {
            "report_date": tuesday.date,
            "known_from": (tuesday + pd.Timedelta(days=3, hours=20)).tz_localize("UTC"),
            "known_basis": "stamp",
            "open_interest": 1000,
            "noncomm_long": np.random.default_rng(2).integers(100, 500, count),
            "noncomm_short": 50,
        }
    )
    store(folder / "cftc" / "cot" / "088691.parquet", table)


def test_speculators_are_read_through_their_crowding(folder: Path) -> None:
    positions(folder, 260)
    run = backtest(bars(np.linspace(100, 160, 500), "2019-06-01"))
    reading = split_by(run, "gold_speculators")
    assert "gold_speculators is read through gold_crowding" in str(reading)
    assert shown(reading).keys() >= {"under 10", "10 to 90", "over 90"}
    assert read_rows()[-1]["options"]["series"] == "gold_crowding"
    split_by(run, "GOLD_CROWDING", edges=[90, 10])
    assert "GOLD_SPECULATORS is read through gold_crowding" in str(
        split_by(run, "GOLD_SPECULATORS")
    )
    assert len({row["look_key"] for row in read_rows()[1:]}) == 1
    # With edges it is the position itself, whose values are others.
    assert "is read through" not in str(split_by(run, "gold_speculators", edges=[10, 90]))
    assert read_rows()[-1]["options"]["series"] == "gold_speculators"
    assert read_rows()[-1]["options"]["edges"] == [10, 90]


def test_funding_takes_the_coin_from_the_run(folder: Path) -> None:
    at = pd.date_range("2020-01-01", periods=1500, freq="8h", tz="UTC")
    rates = np.random.default_rng(3).normal(1e-4, 1e-5, 1500)
    table = pd.DataFrame({"funding_time": at, "funding_rate": rates, "interval_hours": 8})
    path = folder / "bybit" / "linear" / "funding" / "BTCUSDT.parquet"
    store(path, table.assign(symbol="BTCUSDT", known_from=at))
    run = backtest(bars(np.linspace(100, 160, 480)), symbol="BTC/USD")
    reading = split_by(run, "funding")
    assert "in the top 5%" in shown(reading)
    assert "its place in its own last 365 bars up to that bar" in str(reading)
    stock = backtest(bars(np.linspace(100, 160, 480)))
    needs = 'funding needs the coin: add symbol="BTC/USD".'
    assert str(split_by(stock, "funding")) == needs
    # The coin of the run is the coin that was read, whether it was typed or not.
    split_by(run, "funding", symbol="btc/usd")
    assert read_rows()[-1]["look_key"] == read_rows()[-3]["look_key"]
    assert "in the top 5%" in shown(split_by(stock, "funding", symbol="BTC/USD"))
    # The groups of another coin are other groups: a new look, whose tries count.
    store(path.with_name("ETHUSDT.parquet"), table.assign(symbol="ETHUSDT", known_from=at))
    split_by(stock, "funding", symbol="ETH/USD")
    first, second = read_rows()[-2:]
    assert (first["options"]["symbol"], second["options"]["symbol"]) == ("BTC/USD", "ETH/USD")
    assert first["look_key"] != second["look_key"]


def test_one_look_is_recorded_with_its_groups_as_tries(folder: Path) -> None:
    fred(folder, "VIXCLS", "2020-01-01", np.r_[np.full(30, 14.0), np.full(31, 35.0)])
    run = backtest(bars(np.linspace(100, 110, 60)), commission_pct=0.1)
    before = read_rows()[0]
    text = str(split_by(run, "VIXCLS"))
    rows = read_rows()
    assert rows[0] == before and len(rows) == 2
    assert (rows[1]["kind"], rows[1]["look"], rows[1]["variants"]) == ("look", "split_by", 2)
    asked = {"run": 1, "series": "VIXCLS", "edges": None, "fall": 10, "within": 63}
    assert rows[1]["options"] == asked
    assert "The bars fall into 2 groups." in text and "it adds 2 tries on this market" in text
    assert "commission 0.10% a side" in text and SURVIVORS in text
    assert (
        "The groups were looked at after the run was known. A rule made from one is a new idea "
        "and needs its own test." in text
    )
    assert "under 15 (few bars)" not in text and "over 30 (few bars)" in text


@pytest.mark.parametrize(
    "asked",
    [
        [{"edges": [18, 25]}, {"edges": [25, 18]}, {"edges": [18, 25, 25.0]}],
        [{}, {"edges": []}, {"edges": [15, 20, 30]}, {"symbol": "ETH/USD"}, {"series": "vix"}],
    ],
)
def test_equal_groups_are_one_look(folder: Path, asked: list[dict]) -> None:
    fred(folder, "VIXCLS", "2020-01-01", np.linspace(10, 40, 61))
    run = backtest(bars(np.linspace(100, 110, 60)))
    groups = [split_by(run, **{"series": "VIXCLS", **more}).data["group_of_bar"] for more in asked]
    assert all(one == groups[0] for one in groups)
    looks = read_rows()[1:]
    assert len(looks) == len(asked)
    assert len({row["look_key"] for row in looks}) == 1


def test_the_text_names_what_was_asked(folder: Path) -> None:
    fred(folder, "VIXCLS", "2020-01-01", np.linspace(10, 40, 61))
    run = backtest(bars(np.linspace(100, 110, 60)))
    text = str(split_by(run, "VIX"))
    assert "Split by VIX: VIX; on 60 of 60 bars" in text and "is read through" not in text
    assert "The number on a bar is usually of 1 day earlier." in text
    assert shown(split_by(run, "VIX")) == shown(split_by(run, "VIXCLS"))


def test_what_cannot_be_read_is_one_sentence(folder: Path) -> None:
    assert "No run is recorded yet" in str(split_by(1, "VIXCLS"))
    run = backtest(bars(np.linspace(100, 110, 60)))
    asked = [
        (split_by(run, "VIXCLS"), "This computer has no file"),
        (split_by(run, "vixen"), "No outside series named vixen. Near it: "),
        (split_by(run, "recession", edges=["a"]), "edges= takes numbers, such as [18, 25]."),
        (split_by(run, "recession", fall=0), "fall= is a percentage between 0 and 100"),
        (split_by(run, "recession", within=0), "within= is a whole number of bars, 1 or more"),
    ]
    for reading, said in asked:
        assert said in str(reading) and "\n" not in str(reading)
    assert len(read_rows()) == 1


def test_a_long_text_loses_the_smallest_groups_first(folder: Path) -> None:
    n = 1500
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0002, 0.02, n)))
    vix = 10 + 30 * np.random.default_rng(2).random(n + 1) ** 2
    fred(folder, "VIXCLS", "2020-01-01", vix)
    script = 'trades = [{"entry_i": i, "exit_i": i + 9} for i in range(5, len(df) - 9, 11)]'
    run = backtest(bars(close), script, commission_pct=0.1)
    text = str(split_by(run, "VIXCLS"))
    assert len(text) < 3000
    assert all(
        text.count(f"\n{name}: such a close came after") == 1 for name in ("under 15", "over 30")
    )
    long = split_by(run, "VIXCLS", edges=list(range(12, 26)))
    assert len(str(long)) < 3000
    left_out = re.search(r"The warning lines of the (\d+) groups with the fewest bars", str(long))
    assert left_out
    sizes = sorted(shown(long).values(), key=lambda group: group["bars"])
    for group in sizes[: int(left_out[1])]:
        assert f"\n{group['name']}: such a close" not in str(long)
    many = str(split_by(run, "VIXCLS", edges=[10 + k / 4 for k in range(1, 110)]))
    assert len(many) < 3000 and "are not shown" in many
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "robust", "overfitted"}
