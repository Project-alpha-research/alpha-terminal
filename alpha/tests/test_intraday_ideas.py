"""The day rules and the two calls that run them, on bars small enough to work out by hand.

Seams: the scripts through our engine, `day_idea` through the built app with a made-up provider,
and `night_day` over a made-up candle route. No case touches the network.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.kinds import kind_words
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.intraday.day_ideas import SCRIPTS, night_and_day
from alpha_terminal.intraday.ideas import day_idea, night_day
from alpha_terminal.intraday.load import COLUMNS
from alpha_terminal.intraday.sessions import day_table, sessions
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient
from half_hours import AFTER, FAULTS, check_faults, step_bars

NY = "America/New_York"


def day(text: str, bars: dict[str, tuple]) -> pd.DataFrame:
    """Half-hour bars of one New York day, all at 100 but those given as "HH:MM": (o, h, l, c)."""
    rows = []
    for at in pd.date_range(f"{text} 04:00", f"{text} 20:00", freq="30min", tz=NY)[:-1]:
        prices = bars.get(at.strftime("%H:%M"), (100, 100, 100, 100))
        rows.append((int(at.timestamp()), *map(float, prices), 10.0))
    return pd.DataFrame(rows, columns=COLUMNS)


def run(name: str, *days: pd.DataFrame) -> tuple[list, dict]:
    bars = pd.concat(days, ignore_index=True)
    result = AlphaEngine().run(SCRIPTS[name].script, bars, "SPY", "30m", {"commission_pct": 0})

    def clock(ts: int) -> str:
        return pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(NY).strftime("%d %H:%M")

    trades = [
        (clock(t.entry_ts), clock(t.exit_ts), t.direction, t.entry_price, t.exit_price)
        for t in result.trades
    ]
    return trades, result.stats


def test_opening_range() -> None:
    second = {
        "09:30": (100, 101, 99, 100),
        "10:30": (100, 102, 100, 102),
        "11:00": (102.5, 103, 102, 103),
        "16:00": (104, 104, 104, 104),
    }
    trades, _ = run("opening-range", day("2024-03-07", {}), day("2024-03-08", second))
    assert trades == [("08 11:00", "08 16:00", "long", 102.5, 104)]


def test_rejection_of_yesterdays_low() -> None:
    first = {"09:30": (100, 102, 100, 100)}
    second = {"10:00": (100, 100.5, 98, 100.5), "10:30": (101, 101, 100, 100)}
    trades, _ = run("rejection", day("2024-03-07", first), day("2024-03-08", second))
    assert trades == [("08 10:30", "08 16:00", "long", 101, 100)]


def test_last_half_hour_follows_the_first() -> None:
    second = {
        "09:30": (101, 102, 101, 102),
        "15:30": (103, 104, 103, 104),
        "16:00": (104, 104, 104, 104),
    }
    trades, _ = run("last-half-hour", day("2024-03-07", {}), day("2024-03-08", second))
    assert trades == [("08 15:30", "08 16:00", "long", 103, 104)]


def test_return_to_the_vwap() -> None:
    wide = {"09:30": (100, 101, 99, 100)}  # a usual range of 2
    before = [day(f"{d:%Y-%m-%d}", wide) for d in pd.bdate_range("2024-03-04", periods=14)]
    last = {
        "10:00": (100, 100, 97, 97),
        "10:30": (97.5, 98, 97, 98),
        "11:00": (98, 100, 98, 100),
        "11:30": (99.5, 99.5, 99.5, 99.5),
    }
    trades, _ = run("vwap-return", *before, day("2024-03-22", last))
    assert trades == [("22 10:30", "22 11:30", "long", 97.5, 99.5)]


@pytest.mark.parametrize("name", SCRIPTS)
def test_no_rule_reads_a_later_bar(name: str) -> None:
    rng = np.random.default_rng(1)
    parts = [day(f"{d:%Y-%m-%d}", {}) for d in pd.bdate_range("2024-01-02", periods=60)]
    bars = pd.concat(parts, ignore_index=True)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(bars))))
    opened = np.r_[100, close[:-1]]
    bars["open"], bars["close"] = opened, close
    bars["high"] = np.maximum(opened, close) * 1.001
    bars["low"] = np.minimum(opened, close) * 0.999
    trades, stats = run(name, bars)
    assert len(trades) > 10
    assert stats["alphaLookaheadFlags"] == 0
    cut = len(bars) * 2 // 3
    earlier, _ = run(name, bars.iloc[:cut])
    assert earlier[:-1] == trades[: len(earlier) - 1]


def two_sessions() -> pd.DataFrame:
    """7 March closes at 98; 8 March opens at 100.94 and closes at 99.9306."""
    first = {"15:30": (100, 100, 98, 98)}
    second = {
        at: (100.94, 100.94, 100.94, 100.94)
        for at in pd.date_range("2024-03-08 09:30", "2024-03-08 15:30", freq="30min").strftime(
            "%H:%M"
        )
    }
    second["15:30"] = (100.94, 100.94, 99.9306, 99.9306)
    return pd.concat([day("2024-03-07", first), day("2024-03-08", second)], ignore_index=True)


def test_night_and_day_by_hand() -> None:
    moves = night_and_day(day_table(sessions(two_sessions())))
    assert moves.to_numpy().round(6).tolist() == [[3.0, -1.0]]


# --- day_idea ------------------------------------------------------------------------------------


class Provider:
    name = "lse"

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **_: object) -> pd.DataFrame:
        return self.bars


@pytest.fixture
def app(state) -> TerminalApi:
    """The real app over 20 days that each break out of their opening range."""
    rise = {"09:30": (100, 101, 99, 100), "10:30": (100, 102, 100, 102)}
    days = [day(f"{d:%Y-%m-%d}", rise) for d in pd.bdate_range("2024-03-04", periods=20)]
    built = build_app()
    built.state.registry.register(Provider(pd.concat(days, ignore_index=True)))
    return TerminalApi(client=TestClient(built, base_url="http://127.0.0.1"))


def test_a_day_idea_is_one_run_through_the_app(app, capsys: pytest.CaptureFixture[str]) -> None:
    found = day_idea("opening-range", "SPY", api=app)
    assert capsys.readouterr().out == ""
    (row,) = read_rows()
    assert (row["market"], row["kind"]) == ("SPY|30m", "run")
    idea = SCRIPTS["opening-range"]
    for once in (idea.rule, idea.source, found.data["sweep"]["text"], "at most 100,000 bars"):
        assert found.text.count(once) == 1
    assert "SPY: the first bar is of 2024-03-04" in found.text
    assert "x 0.20% = " in found.text
    assert found.text.count("These bars are not daily, so they were not checked") == 1
    assert len(found.text) < 3000


def test_the_owners_fee_and_parameters_reach_the_run(app) -> None:
    found = day_idea("vwap-return", "SPY", commission_pct=0.02, params={"away": 0.7}, api=app)
    (row,) = read_rows()
    assert row["options"] == {"commission_pct": 0.02, "params": {"away": 0.7}}
    assert "Parameters sent: away = 0.7" in found.text
    assert "x 0.04% = " in found.text


def test_without_a_symbol_the_usual_markets_run(app) -> None:
    day_idea("rejection", api=app)
    assert [row["market"] for row in read_rows()] == ["SPY|30m", "QQQ|30m"]


class Answers:
    """A terminal whose every backtest has 10 trades and this run number."""

    def __init__(self, run: int, pct: float = 0.1) -> None:
        self.run, self.pct = run, pct

    def post(self, _path: str, _body: dict, *, timeout: float) -> dict:
        costs = {"alphaCostPct": self.pct, "alphaCostsOn": int(self.pct > 0)}
        return {"stats": {"totalTrades": 10, "alphaRunId": self.run, **costs}}


def test_the_cost_of_ten_trades_in_half_a_year(state) -> None:
    half = int(365.25 * 86_400 / 2)
    append_row({"bars_from": 1_704_067_200, "bars_to": 1_704_067_200 + half})
    text = day_idea("opening-range", "SPY", api=Answers(1)).text
    assert "about 20 trades a year x 0.20% = 4% a year in commission" in text
    assert "the first bar is of 2024-01-01" in text
    free = day_idea("opening-range", "SPY", api=Answers(1, 0.0)).text
    assert "commission 0, so not after costs" in free


def test_a_run_that_is_not_recorded_has_no_cost_line(state) -> None:
    text = day_idea("opening-range", "SPY", api=Answers(0)).text
    assert "not recorded" in text
    assert "a year in commission" not in text
    assert "the first bar is of" not in text


def test_a_market_that_is_left_is_named_with_the_call_for_it(state) -> None:
    text = day_idea("opening-range", seconds=1, api=Answers(0)).text
    assert 'day_idea("opening-range", "QQQ")' in text


def test_a_terminal_that_is_silent_is_one_sentence_in_the_text(state) -> None:
    class Down:
        def post(self, *_: object, **__: object) -> dict:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert "ALPHA Terminal does not answer." in day_idea("opening-range", "SPY", api=Down()).text


@pytest.mark.parametrize("name", [None, "opening range"])
def test_an_unknown_name_lists_the_four(name: str | None) -> None:
    lines = day_idea(name).text.splitlines()
    assert [line for line in lines if ": " in line] == [
        f"{key}: {idea.rule}" for key, idea in SCRIPTS.items()
    ]
    assert len(SCRIPTS) == 4


# --- night_day -----------------------------------------------------------------------------------

NOW = datetime(2024, 6, 1, tzinfo=UTC)


class Candles:
    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars

    def get(self, _path: str, params: dict) -> dict:
        page = self.bars[self.bars["ts"] >= params["start"]].head(params["limit"])
        return {"candles": page.to_numpy().tolist()}


def many_days(count: int = 40, start: str = "2024-01-02") -> pd.DataFrame:
    """Sessions that open at 101 and close at 100: each night +1%, each day -0.990%."""
    prices = {"09:30": (101, 101, 100, 100)}
    days = pd.bdate_range(start, periods=count)
    return pd.concat([day(f"{d:%Y-%m-%d}", prices) for d in days], ignore_index=True)


def test_night_day_on_two_sessions(state) -> None:
    found = night_day("SPY", api=Candles(two_sessions()), now=NOW)
    assert found.data["moves"].to_numpy().round(6).tolist() == [[3.0, -1.0]]
    assert "+3.000" in found.text
    assert "-1.000" in found.text
    # Twice 0.10% off each: what is left of +3.00% and of -1.00%.
    assert found.data["after_costs"] == pytest.approx({"night": 2.8, "day": -1.2})
    assert found.data["ranges"]["night"] is None
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["market"]) == ("night_day", 2, "SPY|30m")
    assert row["timeframe"] == "30m"
    assert row["costs"]["pct"] == 0.1
    assert kind_words("night_day") == "Night and day"


def test_the_look_key_follows_the_question(state) -> None:
    api = Candles(two_sessions())
    for symbol, pct in (("SPY", None), ("SPY", None), ("SPY", 0.02), ("QQQ", None)):
        night_day(symbol, commission_pct=pct, api=api, now=NOW)
    keys = [row["look_key"] for row in read_rows()]
    assert keys[0] == keys[1]
    assert len(set(keys)) == 3


def test_the_same_look_again_adds_no_try(state) -> None:
    first, again = (night_day("SPY", api=Candles(two_sessions()), now=NOW).text for _ in range(2))
    assert "Recorded as run 1: 2 tries on SPY|30m." in first
    assert "The same look as run 1, so no new try (run 2)." in again


def test_a_new_session_names_the_first_run(state) -> None:
    said = "The same test was made before on older bars: run 1 on"
    bars = many_days(41)
    assert said not in night_day("SPY", api=Candles(bars[: 40 * 32]), now=NOW).text
    assert said in night_day("SPY", api=Candles(bars), now=NOW).text
    assert said not in night_day("SPY", commission_pct=0, api=Candles(bars), now=NOW).text


def test_the_table_the_ranges_and_the_words(state) -> None:
    bars = pd.concat([many_days(20, "2023-12-01"), many_days(40)], ignore_index=True)
    short = bars.drop(index=[32 + 23]).reset_index(drop=True)  # 4 December has no last half hour
    found = night_day("SPY", api=Candles(short), now=NOW)
    rows = found.data["parts"]
    assert list(rows) == ["All", "Earlier part", "Last third", "2024", "2023"]
    assert rows["All"]["night"]["mean"] == pytest.approx(1.0)
    assert rows["All"]["day"]["mean"] == pytest.approx(-100 / 101)
    assert rows["All"]["night"]["above"] == 100
    assert rows["All"]["night"]["year"] == pytest.approx(252)
    assert rows["All"]["night"]["spread"] == pytest.approx(0, abs=1e-9)
    counts = [rows[name]["sessions"] for name in ("Earlier part", "Last third")]
    assert (
        sum(counts)
        == rows["All"]["sessions"]
        == rows["2024"]["sessions"] + rows["2023"]["sessions"]
    )
    assert found.data["ranges"]["difference"] == pytest.approx((1 + 100 / 101,) * 2)
    assert "1 incomplete" in found.text
    assert "The night's move holds the dividend's fall but not the dividend." in found.text
    assert len(found.text) < 3000
    assert not [w for w in FORBIDDEN_WORDS if w in found.text.lower().split()]


def test_a_coins_night_is_named_for_what_it_is(state) -> None:
    text = night_day("BTC/USD", api=Candles(many_days()), now=NOW).text
    assert "the time between two New York sessions" in text
    assert "dividend" not in text


def test_a_commission_of_zero_says_so(state) -> None:
    text = night_day("SPY", commission_pct=0, api=Candles(many_days()), now=NOW).text
    assert "not after costs" in text


def test_hourly_bars_can_be_read(state) -> None:
    hours = pd.date_range("2024-03-07 04:00", "2024-03-08 19:00", freq="h", tz=NY)
    rows = [(int(t.timestamp()), 100.0, 100.0, 100.0, 100.0, 1.0) for t in hours]
    text = night_day("SPY", "1h", api=Candles(pd.DataFrame(rows, columns=COLUMNS)), now=NOW).text
    assert "a session begins at 10:00 here" in text


def test_later_sessions_change_no_earlier_move(state) -> None:
    bars = many_days()
    bars.loc[bars.index[-40:], ["open", "high", "low", "close"]] *= 1.5
    whole = night_day("AAA", api=Candles(bars), now=NOW).data["moves"]
    cut = night_day("BBB", api=Candles(bars.iloc[: 20 * 32]), now=NOW).data["moves"]
    assert len(cut) == 18  # 20 weekdays, less 15 January (a holiday) and the first session
    pd.testing.assert_frame_equal(whole.iloc[:18], cut)


def test_the_session_that_is_running_is_not_an_incomplete_one(state) -> None:
    bars = many_days(3, "2024-03-06")
    noon = pd.Timestamp("2024-03-08 12:00", tz=NY)
    api = Candles(bars[bars["ts"] < noon.timestamp()])
    found = night_day("SPY", api=api, now=noon.tz_convert("UTC").to_pydatetime())
    assert "0 incomplete" in found.text
    assert "still running" in found.text


def test_what_cannot_be_read_is_one_sentence_and_no_row(state) -> None:
    class Down:
        def get(self, *_: object) -> dict:
            raise TerminalApiError("ALPHA Terminal does not answer.")

    assert night_day("SPY", api=Down(), now=NOW).text == "ALPHA Terminal does not answer."
    assert night_day("SPY", "2m", api=Down(), now=NOW).text.startswith("Bars can be 5m")
    alone = night_day("SPY", api=Candles(day("2024-03-07", {})), now=NOW)
    assert "no night to measure" in alone.text
    assert read_rows() == []


def test_a_ledger_that_cannot_be_written_withholds_nothing(state) -> None:
    (state / "ledger").mkdir(parents=True)
    (state / "ledger" / "runs.jsonl").write_text("damaged\n")
    text = night_day("SPY", api=Candles(two_sessions()), now=NOW).text
    assert "Not recorded" in text
    assert "+3.000" in text


@pytest.mark.parametrize("case", FAULTS)
def test_a_false_night_or_a_hole_is_named(state, case: str) -> None:
    bars, wanted = FAULTS[case]
    check_faults(night_day("SPY", api=Candles(bars), now=AFTER).text, wanted)


@pytest.mark.parametrize(("step", "mean"), [(160, 60 / 39), (55, -45 / 39)])
def test_a_false_night_that_is_named_still_counts(state, step: float, mean: float) -> None:
    found = night_day("SPY", api=Candles(step_bars(step)), now=AFTER)
    assert len(found.data["moves"]) == 39
    assert found.data["parts"]["All"]["night"]["mean"] == pytest.approx(mean)
    assert f"{mean:+.3f}" in found.text
