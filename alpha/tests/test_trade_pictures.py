"""The trades of a run in pictures, its rolling Sharpe, and the known market falls behind them.

Each run is a real one through our engine. `shown_run` reads its page back through the app.
"""

from __future__ import annotations

import pkgutil
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.run_series import returns_by_bar
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.how_bad import how_bad
from alpha_terminal.reports.known_falls import falls_inside, shades
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.reports.svg import Axes
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.terminal_api import TerminalApi

DAY = 86400
FREE = {"commission_pct": 0}
PRICE = "Trades on the price"
DOTS = "Worst point against best point"
ROLLING = "Sharpe of the last 126 bars"


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger and the page index of each test are its own."""


@pytest.fixture
def api() -> TerminalApi:
    """No terminal answers, for a test that reads the figures and not the page."""
    return TerminalApi("http://127.0.0.1:9")


def day(ts: float) -> str:
    return pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d")


def walk(n: int, start: str = "2017-01-02", seed: int = 5) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0004, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ts": int(pd.Timestamp(start, tz="UTC").timestamp()) + np.arange(n) * DAY,
            "open": open_,
            "high": np.maximum(open_, close) * 1.004,
            "low": np.minimum(open_, close) * 0.996,
            "close": close,
            "volume": 1e3,
        }
    )


def backtest(frame: pd.DataFrame, script: str, symbol: str = "TEST", **options) -> int:
    AlphaEngine().run(script, frame, symbol, "1d", {**FREE, **options})
    return len(read_rows())


def every(step: int, held: int = 3) -> str:
    return (
        f'trades = [{{"entry_i": i, "exit_i": i + {held}, '
        '"dir": "long" if k % 2 else "short"} '
        f"for k, i in enumerate(range(2, len(df) - {held + 1}, {step}))]"
    )


def test_the_marks_are_the_stored_trades(shown_run) -> None:
    run = backtest(walk(60), every(5), commission_pct=0.1)
    trades = load_run(run).result["trades"]
    assert [sum(t["direction"] == way for t in trades) for way in ("long", "short")] == [5, 6]
    shown = shown_run(run)
    marks = shown.titles(PRICE, "trade")
    pattern = r"(\w+), in (\S+) at (\S+), out (\S+) at (\S+), (\S+)%"
    found = [re.fullmatch(pattern, mark).groups() for mark in marks]
    for (way, first, entry, last, leave, made), trade in zip(found, trades, strict=True):
        assert (way, first, last) == (
            trade["direction"],
            day(trade["entry_ts"]),
            day(trade["exit_ts"]),
        )
        assert float(entry) == pytest.approx(trade["entry_price"], rel=1e-9)
        assert float(leave) == pytest.approx(trade["exit_price"], rel=1e-9)
        assert float(made) == pytest.approx(trade["pnl_pct"], abs=0.005)
    worst = min(trades, key=lambda t: t["pnl_pct"])
    notes = " | ".join(shown.notes(PRICE))
    assert f"Largest loss: {worst['pnl_pct']:+.1f}% after costs" in notes
    assert day(worst["exit_ts"]) in notes
    assert "11 trades" in notes
    assert "Longest held: 3 days" in notes
    assert f"Largest loss: {worst['pnl_pct']:+.1f}% after costs" in str(shown.said)


def test_each_new_picture_is_drawn_plain_and_with_notes(shown_run) -> None:
    run = backtest(walk(900), every(20, 9), commission_pct=0.1)
    shown = shown_run(run)
    for name in (PRICE, DOTS, ROLLING):
        assert not shown.marks(name, "note")
        assert 4 <= len(shown.notes(name)) <= 7
    whole = re.compile(r"\b(?:" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)
    said = [*shown.prose, *(n for name in (PRICE, DOTS, ROLLING) for n in shown.notes(name))]
    assert not [text for text in said if whole.search(text)]
    assert sum("Windows overlap." in text for text in shown.prose) == 1
    assert read_rows()[-1]["run_index"] == run


def test_five_hundred_trades_keep_the_largest_loss(shown_run) -> None:
    run = backtest(walk(2500), every(4, 2), commission_pct=0.1)
    trades = load_run(run).result["trades"]
    assert len(trades) > 500
    worst = min(trades, key=lambda t: t["pnl_pct"])
    shown = shown_run(run)
    entries, newest = "Every entry on the price", "The newest 40 trades on the price"
    drawn = shown.titles(entries, "trade")
    assert len(drawn) == 2
    assert any(f"in {day(worst['entry_ts'])} at" in title for title in drawn)
    assert len(shown.titles(newest, "trade")) == 40
    assert len(shown.titles(entries, "entries")) == 1
    assert any("Each small mark under the line is an entry" in text for text in shown.prose)
    dots = shown.titles(DOTS, "dot")
    assert len(dots) == 400
    assert any(title.startswith(f"In {day(worst['entry_ts'])}, ") for title in dots)
    assert any("400 trades with the largest results" in text for text in shown.prose)
    assert day(worst["exit_ts"]) in " ".join(shown.notes(entries))
    assert any(day(worst["entry_ts"]) in note for note in shown.notes(DOTS))
    assert shown.size < 2_000_000


@pytest.mark.parametrize(
    ("stop", "expected"),
    [(', "stop": 99', "worst -0.67 R, best +1.33 R"), ("", "worst -1.96%, best +3.92%")],
)
def test_the_dot_of_a_hand_made_trade(shown_run, f10, stop: str, expected: str) -> None:
    run = backtest(f10(), 'trades = [{"entry_i": 2, "exit_i": 5' + stop + "}]")
    shown = shown_run(run)
    (dot,) = shown.titles(DOTS, "dot")
    assert expected in dot
    assert any("needs its own test" in text for text in shown.prose)
    assert len(shown.titles(PRICE, "stop")) == (1 if stop else 0)
    assert any("its planned stop" in text for text in shown.prose) == bool(stop)


def year_2020(start: str = "2020-01-01", symbol: str = "SPY") -> pd.DataFrame:
    """Daily bars of 2020 that fall 30% between the closes of 19 February and 23 March."""
    days = pd.date_range("2020-01-01", "2020-12-31", tz="UTC")
    close = np.full(len(days), 100.0)
    low, high = days.get_loc("2020-03-23"), days.get_loc("2020-02-19")
    close[high : low + 1] = np.linspace(100, 70, low - high + 1)
    close[low:] = np.linspace(70, 110, len(days) - low)
    open_ = np.r_[close[0], close[:-1]]
    frame = pd.DataFrame(
        {
            "ts": (days - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1),
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": 1e3,
        }
    )
    return frame[days >= start].reset_index(drop=True)


HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'


def fall_rows(shown) -> list[list[str]]:
    table = next(text for text in shown.texts if text.startswith("Known market fall"))
    return [re.split(r"\s{2,}", line) for line in table.split("\n")[1:]]


def test_a_known_fall_is_shaded_and_measured(shown_run) -> None:
    run = backtest(year_2020(), HOLD)
    shown = shown_run(run)
    for picture in ("Account beside holding", "Falls from the last peak", PRICE):
        assert shown.titles(picture, "fall") == ["Early 2020"]
        assert shown.titles(f"{picture}, with notes", "fall") == ["Early 2020"]
    ((name, own, market, held),) = fall_rows(shown)
    assert (name, own, market, held) == ("Early 2020", "-30.0%", "-30.0%", "100%")
    assert sum("The dates are known only afterwards." in text for text in shown.prose) == 1
    line = next(one for one in str(how_bad(run)).split("\n") if one.startswith("Early 2020"))
    assert f"market {market}, strategy {own}" in line


def test_a_run_that_was_out_shows_nothing_lost(shown_run) -> None:
    out = 'trades = [{"entry_i": 5, "exit_i": 30}, {"entry_i": 120, "exit_i": 200}]'
    shown = shown_run(backtest(year_2020(), out))
    ((name, own, market, held),) = fall_rows(shown)
    assert (name, own, held) == ("Early 2020", "0.0%", "0%")
    assert market == "-30.0%"


def test_a_shaded_fall_runs_from_close_to_close_at_any_bar_size() -> None:
    """The peak is the last bar of 19 February, the low the last bar of 23 March."""
    spans = []
    for size, frame in (("1d", year_2020()), ("1h", hourly_2020())):
        AlphaEngine().run(HOLD, frame, "SPY", size, FREE)
        rec = load_run(len(read_rows()))
        ts = rec.bars["ts"].to_numpy()
        axes = Axes(float(ts[0]), float(ts[-1]), 0, 1, left=0, right=float(ts[-1] - ts[0]))
        (shade,) = shades(falls_inside(rec), ts, axes)
        box = ElementTree.fromstring(shade).find("rect")
        first = ts[0] + float(box.get("x"))
        spans.append((stamp(first), stamp(first + float(box.get("width")))))
    assert spans == [
        ("2020-02-19 00:00", "2020-03-23 00:00"),
        ("2020-02-19 23:00", "2020-03-23 23:00"),
    ]


def stamp(ts: float) -> str:
    return pd.to_datetime(round(ts), unit="s").strftime("%Y-%m-%d %H:%M")


def hourly_2020() -> pd.DataFrame:
    hours = pd.date_range("2020-02-01", "2020-04-15 23:00", freq="h", tz="UTC")
    close = np.linspace(100, 90, len(hours))
    return pd.DataFrame(
        {
            "ts": (hours - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1e3,
        }
    )


def test_a_run_without_a_loss_names_no_small_gain_the_largest(shown_run, f10) -> None:
    # In at the open of 102 and out at 103; in at 105 and out at 109: +0.98% and +3.81%.
    script = 'trades = [{"entry_i": 2, "exit_i": 3}, {"entry_i": 5, "exit_i": 9}]'
    said = str(shown_run(backtest(f10(), script)).said)
    assert "Largest loss" not in said
    assert "No trade lost. Largest gain: +" in said
    trades = load_run(1).result["trades"]
    best = max(trade["pnl_pct"] for trade in trades)
    assert f"Largest gain: {best:+.1f}% not after costs" in said


def test_a_window_partly_inside_is_marked(shown_run) -> None:
    shown = shown_run(backtest(year_2020("2020-03-02"), HOLD))
    ((name, own, *_),) = fall_rows(shown)
    assert name == "Early 2020 (in part, from 2020-03-02)"
    assert shown.titles(PRICE, "fall") == ["Early 2020 (in part, from 2020-03-02)"]
    # The closes fall in equal steps from 100 on 19 February to 70 on 23 March, 33 days.
    assert own == f"{(70 / (100 - 30 * 12 / 33) - 1) * 100:.1f}%"


def test_no_known_fall_is_said(shown_run) -> None:
    shown = shown_run(backtest(walk(300, "2017-01-02"), HOLD))
    assert "No known market fall lies in this run's dates." in shown.texts
    assert not shown.titles("Account beside holding", "fall")


def test_the_rolling_sharpe_is_that_of_its_window(api: TerminalApi) -> None:
    script = every(5)
    first, later = walk(400), walk(400)
    later.loc[300:, ["open", "high", "low", "close"]] *= 1.3
    runs = [backtest(frame, script) for frame in (first, later)]
    one, two = (show_result(run, api=api).data["rolling"] for run in runs)
    rec = load_run(runs[0])
    newest = returns_by_bar(rec).to_numpy()[-126:]
    expected = newest.mean() / newest.std(ddof=1) * np.sqrt(rec.per_year)
    assert one[-1]["sharpe"] == pytest.approx(expected)
    assert len(one) == 399 - 125
    before = [k for k, window in enumerate(one) if window["ts"] < first["ts"][298]]
    assert len(before) > 100
    assert [one[k]["sharpe"] for k in before] == pytest.approx([two[k]["sharpe"] for k in before])
    assert one[-1]["sharpe"] != pytest.approx(two[-1]["sharpe"])
    # Three bars of five are in a trade; the last bars are out.
    assert one[50]["held"] == pytest.approx(0.6, abs=0.02)


def test_a_script_that_drops_bars_has_a_rolling_picture(shown_run) -> None:
    script = 'df["m"] = df["close"].rolling(50).mean()\ndf.dropna(inplace=True)\n' + every(5)
    shown = shown_run(backtest(walk(400), script))
    assert ROLLING in shown.pictures and DOTS in shown.pictures


def test_a_short_run_and_a_run_without_trades(shown_run) -> None:
    short = shown_run(backtest(walk(100), every(5)))
    assert ROLLING not in short.pictures
    assert any("needs 127 returns" in text for text in short.prose)


def test_a_run_without_trades_keeps_its_account(shown_run) -> None:
    shown = shown_run(backtest(walk(300), "trades = []"))
    assert not {PRICE, DOTS} & set(shown.pictures)
    assert sum("made no trades" in text for text in shown.prose) == 1
    assert "Account beside holding" in shown.pictures


def test_returns_that_do_not_vary_have_no_sharpe(shown_run) -> None:
    """An account that gains the same 0.02% on each bar; rounding alone would show trillions."""
    frame = walk(300)
    close = 100 * 1.0002 ** np.arange(1, 301)
    frame["open"] = frame["low"] = close / 1.0002
    frame["close"] = frame["high"] = close
    shown = shown_run(
        backtest(
            frame,
            'trades = [{"entry_i": 0, "exit_i": 299, "exit_price": float(df["close"].iloc[-1])}]',
        )
    )
    windows = shown.said.data["rolling"]
    assert len(windows) == 299 - 125
    assert all(np.isnan(window["sharpe"]) for window in windows)
    assert ROLLING not in shown.pictures
    assert any("did not vary in any 126 bars" in text for text in shown.prose)


def test_a_time_out_of_the_market_is_a_gap(shown_run) -> None:
    shown = shown_run(
        backtest(
            walk(500), 'trades = [{"entry_i": 0, "exit_i": 150}, {"entry_i": 400, "exit_i": 490}]'
        )
    )
    lines = [p for p in shown.pictures[ROLLING].iter() if p.get("class") == "line"]
    assert len(lines) == 2
    assert any("A gap in the line" in text for text in shown.prose)


def test_a_trade_that_held_nothing_is_left_out(shown_run) -> None:
    """The second one starts while the first uses the whole account."""
    shown = shown_run(
        backtest(walk(60), 'trades = [{"entry_i": 2, "exit_i": 30}, {"entry_i": 10, "exit_i": 20}]')
    )
    assert len(shown.titles(PRICE, "trade")) == len(shown.titles(DOTS, "dot")) == 1
    assert any("1 more trade started while all the money was in use" in t for t in shown.prose)


def test_the_call_has_an_entry() -> None:
    tool = next(t for t in load_tools() if t.id == "trade-pictures")
    assert pkgutil.resolve_name(tool.call) is show_result
    assert "Show me the trades" in tool.prompt
