"""`luck_check`: how much a result depends on the start day and on the years it covers.

Each case makes a real run through our engine on bars planted for it, so the expected figures are
worked out by hand and not by the code under test.
"""

from __future__ import annotations

import itertools
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.luck import luck_check
from alpha_terminal.luck.starts import starts
from alpha_terminal.reports.words import FORBIDDEN_WORDS

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
EVERY_21 = 'trades = [{"entry_i": i, "exit_i": i + 1} for i in range(0, len(df) - 1, 21)]'
FREE = {"commission_pct": 0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def flat_bars(first: str, close: np.ndarray, freq: str = "D") -> pd.DataFrame:
    """Bars whose four prices are equal."""
    days = pd.date_range(first, periods=len(close), freq=freq)
    prices = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1e3})


def rising(first: str, n: int, a_bar: float = 0.0002, freq: str = "D") -> pd.DataFrame:
    return flat_bars(first, 100 * (1 + a_bar) ** np.arange(n), freq)


def backtest(frame: pd.DataFrame, script: str = HOLD, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {**FREE, **options})
    return len(read_rows())


def test_a_planted_start_day_is_found() -> None:
    close = 100 * 1.02 ** np.cumsum(np.arange(430) % 21 == 1)
    run = backtest(flat_bars("2010-01-01", close), EVERY_21)
    assert read_rows()[0]["readings"]["netProfit"] == pytest.approx(100_000 * 0.51567, abs=1)
    reading = luck_check(run)
    found = reading.data["start_days"]
    # From bar 21 on: 20 of the 21 rises over the 408 bars left. Any other start sees none.
    worked_out = (1.02**20) ** (365.25 / 408) - 1
    assert found["own"] == pytest.approx(worked_out * 100, abs=1e-6)
    assert (found["low"], found["middle"], found["gained"], found["count"]) == (0, 0, 1, 21)
    assert found["high"] == found["own"]
    text = str(reading)
    assert f"this run's own start {worked_out:+.2%}" in text
    assert "lowest +0.00%, middle +0.00%" in text
    assert "1 of 21 gained" in text
    assert "The start day does not move this rule." not in text


def test_holding_does_not_depend_on_the_start(walk400: pd.DataFrame) -> None:
    reading = luck_check(backtest(walk400))
    shown = reading.data["late_starts"]
    assert [row["months"] for row in shown] == [3, 6]
    for row in shown:
        assert row["pct"] == pytest.approx(row["original_pct"], abs=1e-6)
        assert row["sharpe"] == pytest.approx(row["original_sharpe"], abs=1e-6)
    assert reading.data["start_days"]["gained"] in (0, 21)
    text = str(reading)
    assert (
        "The start day does not move this rule. A rule tied to the calendar (such as the last day "
        "of a month) has its day as a setting; use all_versions for that." in text
    )
    # 12 months later only 35 of the 400 bars are left.
    assert "Left out, fewer than 60 bars: 12 months later." in text


def test_a_late_start_begins_on_the_first_bar_on_or_after_the_day() -> None:
    reading = luck_check(backtest(rising("2010-01-01", 800)))
    assert [r["first_day"] for r in reading.data["late_starts"]] == [
        "2010-04-01",
        "2010-07-01",
        "2011-01-01",
    ]
    weekdays = luck_check(backtest(rising("2010-01-01", 800, freq="B")))
    # 1 January 2011 is a Saturday.
    assert weekdays.data["late_starts"][-1]["first_day"] == "2011-01-03"


def test_a_late_start_is_measured_over_the_same_days() -> None:
    # The price doubles before the late starts and falls after: only the fall may be compared.
    close = np.r_[np.linspace(100, 200, 90), 200 * 0.999 ** np.arange(1, 311)]
    row = luck_check(backtest(flat_bars("2010-01-01", close))).data["late_starts"][0]
    assert row["first_day"] == "2010-04-01"
    worked_out = (0.999 ** (400 - 91)) ** (365.25 / (400 - 91)) - 1
    assert row["pct"] == pytest.approx(worked_out * 100, abs=1e-6)
    assert row["original_pct"] == pytest.approx(worked_out * 100, abs=1e-6)


def test_one_window_starts_in_each_month() -> None:
    days = len(pd.date_range("2020-01-01", "2022-12-31"))
    reading = luck_check(backtest(rising("2020-01-01", days)))
    one, three, five = (reading.data["windows"][years] for years in (1, 3, 5))
    assert len(one["each"]) == 24
    assert (one["each"][0]["from"], one["each"][-1]["from"]) == ("2020-01-01", "2021-12-01")
    assert one["each"][0]["to"] == "2021-01-01"
    assert one["low"] == pytest.approx(one["high"], abs=0.1)
    assert one["low"] == pytest.approx((1.0002**365 - 1) * 100, abs=0.1)
    assert not three["each"] and not five["each"]
    text = str(reading)
    assert "No complete window of 3 or 5 years." in text
    assert "these bars hold only 2 separate windows of 1 year." in text


def test_the_middle_window_and_how_many_gained_by_hand() -> None:
    # One bar a month. The years from January, February and March 2020 gain 0%, 10% and 50%.
    close = np.r_[np.full(13, 100.0), 110.0, 150.0]
    reading = luck_check(backtest(flat_bars("2020-01-01", close, freq="MS")))
    year = reading.data["windows"][1]
    assert [window["pct"] for window in year["each"]] == pytest.approx([0, 10, 50], abs=1e-9)
    assert (year["middle"], year["high"]) == (pytest.approx(10), pytest.approx(50))
    assert year["gained"] == 2


def test_a_run_of_exactly_one_year_holds_one_window() -> None:
    days = len(pd.date_range("2021-01-01", "2022-01-01"))
    reading = luck_check(backtest(rising("2021-01-01", days)))
    assert len(reading.data["windows"][1]["each"]) == 1
    assert "these bars hold only 1 separate window of 1 year." in str(reading)


def test_the_worst_window_is_named_with_its_days() -> None:
    n = len(pd.date_range("2010-01-01", "2016-01-10"))
    close = 100 * 1.0003 ** np.arange(n)
    fall = len(pd.date_range("2010-01-01", "2012-03-15"))
    close[fall:] *= 0.5
    found = luck_check(backtest(flat_bars("2010-01-01", close)))
    worst = found.data["windows"][1]
    assert worst["low"] < -40
    first, last = pd.Timestamp(worst["low_from"]), pd.Timestamp(worst["low_to"])
    assert first < pd.Timestamp("2012-03-16") <= last
    assert f"{worst['low']:+.1f}%, {worst['low_from']} to {worst['low_to']}" in str(found)
    assert (
        "Overlapping windows are not separate proof: these bars hold only 6 separate windows of "
        "1 year, 2 separate windows of 3 years, 1 separate window of 5 years." in str(found)
    )


def test_later_bars_do_not_move_an_earlier_window(walk400: pd.DataFrame) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 9} for i in range(5, len(df) - 9, 11)]'
    frame = pd.concat([walk400, walk400, walk400], ignore_index=True)
    frame["ts"] = walk400["ts"].iloc[0] + np.arange(len(frame)) * 86400
    changed = frame.copy()
    cut = 800
    changed.loc[cut:, ["open", "high", "low", "close"]] *= 1.7
    day = str(pd.Timestamp(frame["ts"][cut], unit="s").date())
    before, after = (
        luck_check(backtest(f, script)).data["windows"][1]["each"] for f in (frame, changed)
    )
    early = [w for w in before if w["to"] < day]
    assert len(early) == 15
    assert after[: len(early)] == early
    assert after != before


def test_a_look_at_the_start_adds_no_try(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    kept = ledger_path().read_bytes()
    text = str(luck_check(run))
    assert ledger_path().read_bytes().startswith(kept)
    rows = read_rows()
    assert len(rows) == 2
    assert (rows[1]["kind"], rows[1]["look"], rows[1]["variants"]) == ("look", "luck_check", 0)
    assert rows[1]["options"] == {"run": 1}
    assert "These starts are not tries, because no start is picked." in text
    other = AlphaEngine().run("trades = []", walk400, "TEST", "1d", {})
    assert other.stats["alphaEarlierLooks"] == 1


def test_what_does_not_fit_in_the_time_is_named(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    ticks = itertools.count()
    text = str(luck_check(run, seconds=8, clock=lambda: next(ticks)))
    assert "Did not fit in the time: 15 of the 21 start days." in text
    assert re.search(r"\d of 6 gained", text)
    late = str(luck_check(run, seconds=0, clock=lambda: next(ticks)))
    assert (
        "Did not fit in the time: 3 months later, 6 months later, 21 of the 21 start days" in late
    )


def test_a_start_that_never_ends_stops_with_the_time(walk400: pd.DataFrame) -> None:
    # Only a run that starts on another day hangs. One rerun alone may take 120 s by default.
    script = f"while df.ts.iloc[0] != {walk400['ts'].iloc[0]}:\n    pass\n{HOLD}"
    run = backtest(walk400, script)
    began = time.monotonic()
    text = str(luck_check(run, seconds=1))
    assert time.monotonic() - began < 20
    assert (
        "Did not fit in the time: 3 months later, 6 months later, 21 of the 21 start days" in text
    )
    assert "Ended with an error" not in text


def test_what_the_script_prints_does_not_bury_the_text(
    walk400: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    run = backtest(walk400, f"print('noise')\n{HOLD}")
    capsys.readouterr()
    luck_check(run)
    assert "noise" not in capsys.readouterr().out


def test_a_start_that_raises_is_counted_and_named(walk400: pd.DataFrame) -> None:
    script = f"if len(df) < 385:\n    raise ValueError('too short')\n{HOLD}"
    text = str(luck_check(backtest(walk400, script)))
    # 385 to 400 bars are left without the first 0 to 15.
    assert "Ended with an error: 3 months later, 6 months later, 5 of the 21 start days." in text
    assert "too short" in text
    assert "of 16 gained" in text
    # The 16 that ran agree, but nobody knows what the other five would have shown.
    assert "The start day does not move this rule." not in text


def test_a_small_effect_of_the_start_day_is_still_one() -> None:
    # Twenty rises of 0.01%: 0.18 percentage points a year between the start days.
    close = 100 * 1.0001 ** np.cumsum(np.arange(430) % 21 == 1)
    reading = luck_check(backtest(flat_bars("2010-01-01", close), EVERY_21))
    assert reading.data["start_days"]["high"] == pytest.approx(0.18, abs=0.005)
    assert "The start day does not move this rule." not in str(reading)


@pytest.mark.parametrize(("days", "measured"), [(150, [3]), (149, [])])
def test_a_start_needs_sixty_bars(days: int, measured: list[int]) -> None:
    # 1 April 2010 is bar 90.
    found = luck_check(backtest(rising("2010-01-01", days))).data["late_starts"]
    assert [row["months"] for row in found] == measured


def test_a_script_that_drops_its_first_rows_is_measured_on_the_same_days(
    walk400: pd.DataFrame,
) -> None:
    script = """df["m"] = df.close.rolling(30).mean()
df.dropna(inplace=True)
trades = [{"entry_i": 0, "exit_i": len(df) - 1}]"""
    run = backtest(walk400, script)
    row = luck_check(run).data["late_starts"][0]
    close = walk400.close.to_numpy()
    # 1 April is bar 90. The late start buys on its 30th bar (119); 309 returns are measured.
    assert row["pct"] == pytest.approx(
        ((close[399] / close[119]) ** (365.25 / 309) - 1) * 100, abs=1.5
    )
    assert row["original_pct"] == pytest.approx(
        ((close[399] / close[90]) ** (365.25 / 309) - 1) * 100, abs=1.5
    )


def test_an_account_that_is_gone_stays_gone() -> None:
    # A short position of the whole account while the price triples.
    close = np.r_[np.full(100, 100.0), np.linspace(100, 300, 100), np.full(400, 300.0)]
    script = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "direction": "short"}]'
    found = luck_check(backtest(flat_bars("2010-01-01", close), script))
    year = found.data["windows"][1]
    assert year["low"] == -100
    # The account is gone on 31 May 2010. A year that starts later has nothing to start with.
    assert [window["from"] for window in year["each"]] == [f"2010-0{k}-01" for k in range(1, 6)]
    assert "nan" not in str(found) and "inf" not in str(found)


def test_a_short_run_says_what_is_missing(f10) -> None:
    text = str(luck_check(backtest(f10())))
    assert "Left out, fewer than 60 bars: 3 months later, 6 months later, 12 months later" in text
    assert "21 of the 21 start days" in text
    assert "No complete window of 1, 3 or 5 years." in text


def test_a_run_that_cannot_be_opened_is_one_sentence() -> None:
    assert "No run is recorded yet" in str(luck_check(1))
    assert not ledger_path().exists()


def test_the_text_is_short_starts_with_the_run_and_grades_nothing() -> None:
    n = 26 * 365
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    run = backtest(flat_bars("2000-01-01", close), EVERY_21, commission_pct=0.1)
    text = str(luck_check(run))
    assert text.startswith(load_run(run).headline())
    assert text.endswith(SURVIVORS)
    assert len(text) < 2950  # with the part of `luck.without`
    assert "The script starts cold: a slow average has no value in its first bars." in text
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "lucky", "robust", "luck"}


def test_the_starts_read_the_stored_bars_only(walk400: pd.DataFrame) -> None:
    rec = load_run(backtest(walk400))
    kept = rec.bars.copy()
    starts(rec, lambda: 100.0)
    pd.testing.assert_frame_equal(rec.bars, kept)
