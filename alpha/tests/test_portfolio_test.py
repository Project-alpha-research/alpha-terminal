"""Portfolio test: trades, shares, the held account and the ledger row. The lab is stood in for."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.ideas.memory_records import is_market
from alpha_terminal.ideas.together import ideas_together
from alpha_terminal.lab import LabError
from alpha_terminal.portfolio_test import portfolio_test, study
from alpha_terminal.portfolio_test.readings import hold_equally
from alpha_terminal.portfolio_test.trades import add_shares, find_trades, risk_shares
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.research import bars_store
from alpha_terminal.research.bars_store import load_panel
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.text import MAX_TEXT

DAYS = pd.bdate_range("2020-01-01", periods=300)
SCRIPT = """trades = [{"entry_i": i, "exit_i": i + 5} for i in range(70, len(df) - 6, 20)]"""


def fill_library(
    starts: dict[str, int],
    days: pd.DatetimeIndex = DAYS,
    heavy: int = 0,
    classes: dict[str, str] | None = None,
) -> None:
    """`heavy`: each so many days, one has three times the volume. A market is a stock unless
    `classes` names another class."""
    rows = {}
    for number, (symbol, start) in enumerate(starts.items()):
        rng = np.random.default_rng(number)
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01 * (number + 1), len(days) - start)))
        opened = close * 1.001
        frame = pd.DataFrame(
            {"open": opened, "high": opened * 1.02, "low": close * 0.98, "close": close,
             "volume": 1e6},
            index=days[start:],
        )  # fmt: skip
        if heavy:
            frame.iloc[::heavy, frame.columns.get_loc("volume")] *= 3
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "rows": len(frame),
            "asset_class": (classes or {}).get(symbol, "stock"),
            "first": f"{days[start]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)


def test_bar_numbers_are_each_markets_own_bars() -> None:
    fill_library({"A": 0, "B": 100})
    panel = load_panel(None, ["A", "B"], min_days=2)
    found, _ = find_trades('trades = [{"entry_i": 3, "exit_i": 4}]', panel, {})
    assert [(t["market"], t["entry_day"], t["exit_day"]) for t in found.trades] == [
        (0, 3, 4),
        (1, 103, 104),
    ]
    assert found.trades[1]["entry_price"] == panel.open["B"].iloc[103]
    assert not found.trades[0]["entry_inside"]


def test_a_price_inside_the_bar_and_a_price_outside_it_are_counted() -> None:
    fill_library({"A": 0})
    panel = load_panel(None, ["A"], min_days=2)
    script = """stop = float(df.low[9])
trades = [{"entry_i": 5, "exit_i": 9, "exit": stop, "qty": 3},
          {"entry_i": 20, "exit_i": 25, "exit": 1.0}]"""
    found, _ = find_trades(script, panel, {})
    assert [t["exit_inside"] for t in found.trades] == [True, True]
    assert found.fills_outside == 1 and found.own_sizes == 1


def test_a_script_that_reads_later_bars_is_flagged_and_not_refused() -> None:
    fill_library({"A": 0})
    panel = load_panel(None, ["A"], min_days=2)
    peek = """up = (df.close.shift(-1) > df.close).to_numpy()
trades = [{"entry_i": i, "exit_i": i + 1} for i in range(1, len(df) - 2) if up[i]]"""
    found, _ = find_trades(peek, panel, {})
    assert found.flagged == ["A"] and found.trades


def test_a_stored_script_with_the_old_name_of_a_moved_module_makes_the_same_trades() -> None:
    fill_library({"A": 0})
    panel = load_panel(None, ["A"], min_days=2)
    script = """from alpha_terminal.ideas.steps import in_out
from alpha_terminal.{}.us_calendar import next_session
trades = in_out(next_session(df).day_of_week == 0)"""
    (old, _), (new, _) = (find_trades(script.format(p), panel, {}) for p in ("research", "markets"))
    assert not old.errors and old.checked and not old.check_errors
    assert len(old.trades) > 50 and old.trades == new.trades


def twelve_walks() -> list[str]:
    """A library of 12 random walks of 700 days; the names of its markets."""
    names = [f"M{n:02}" for n in range(12)]
    days = pd.bdate_range("2020-01-01", periods=700)
    for number, symbol in enumerate(names):
        rng = np.random.default_rng(number)
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        opened = np.r_[50.0, close[:-1]] * (1 + rng.normal(0, 0.002, len(days)))
        high, low = np.maximum(opened, close) * 1.003, np.minimum(opened, close) * 0.997
        columns = {"open": opened, "high": high, "low": low, "close": close, "volume": 1e6}
        bars_store._write_bars(symbol, pd.DataFrame(columns, index=days))
    bars_store._write_index(
        {
            symbol: {
                "symbol": symbol, "asset_class": "stock", "rows": len(days),
                "first": f"{days[0]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}",
                "refreshed_at": "2026-12-08", "findings": 0,
            }
            for symbol in names
        }
    )  # fmt: skip
    return names


def test_an_exit_that_reads_its_own_bar_is_flagged_on_each_of_many_markets() -> None:
    names = twelve_walks()
    script = """o, c = df.open.to_numpy(), df.close.to_numpy()
trades = []; i = 1
while i < len(df) - 1:
    if c[i] < c[i - 1]:
        out = next((j for j in range(i + 1, len(df) - 1) if %s), None)
        if out is None: break
        trades.append({"entry_i": i + 1, "exit_i": %s}); i = out
    i += 1"""
    panel = load_panel(None, names, min_days=2)
    peeks, _ = find_trades(script % ("c[j] < o[j]", "out"), panel, {})
    honest, _ = find_trades(script % ("c[j] < c[j - 1]", "out + 1"), panel, {})
    assert peeks.flagged == names and peeks.checked == 36
    assert honest.flagged == [] and honest.checked == 36


def test_an_exit_that_the_close_decides_is_flagged_and_its_honest_twins_are_not() -> None:
    names = twelve_walks()
    panel = load_panel(None, names, min_days=2)
    script = """o, l, c = df.open.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
mean = df.close.rolling(3).mean().shift(1).to_numpy()
trades = []; i = 3
while i < len(df) - 1:
    if c[i] < c[i - 1]:
        out = next((j for j in range(i + 2, len(df) - 1) if %s), None)
        if out is None: break
        trades.append({"entry_i": i + 1, "exit_i": out, "exit": min(o[out], mean[out])}); i = out
    i += 1"""
    # Sold after the entry day at the mean of the 3 closes before it: on a close under that mean, or
    # when the low touches it.
    peeks, _ = find_trades(script % "c[j] < mean[j] <= o[j]", panel, {})
    honest, _ = find_trades(script % "l[j] <= mean[j]", panel, {})
    whole = """c = df.close.to_numpy()
trades = [{"entry_i": i, "exit_i": i + 1, "entry": c[i], "qty": 5000 // c[i]}
          for i in range(2, len(df) - 1) if c[i - 1] > c[i - 2]]"""
    shares, _ = find_trades(whole, panel, {})
    assert len(peeks.flagged) >= 6
    assert honest.flagged == shares.flagged == []
    assert honest.checked > 0 and shares.checked > 0 and shares.trades


# It decides on the close of bar i and buys at the open of bar i, or of bar i + 1.
SAME_BAR = """trades = [{"entry_i": i, "exit_i": i + 3}
          for i in range(10, len(df) - 6, 5) if df.close[i] < df.open[i]]"""
NEXT_BAR = SAME_BAR.replace('"entry_i": i,', '"entry_i": i + 1,')


@pytest.mark.parametrize(
    ("script", "flags", "labels"),
    [
        (SAME_BAR, 2, ["lookahead-suspected"]),
        (NEXT_BAR, 0, []),
    ],
)
def test_the_row_and_home_hold_the_look_ahead_warning_of_the_answer(
    script: str, flags: int, labels: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_library({"A": 0, "B": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    text = str(portfolio_test(script, ["A", "B"]))
    assert ("Look-ahead suspected on 2 markets" in text) == bool(flags)
    (row,) = read_rows()
    assert row["labels"] == labels
    assert row["readings"]["alphaLookaheadFlags"] == flags
    assert row["readings"]["alphaLookaheadChecked"] > 0
    assert runs_frame([row])["lookahead"].tolist() == [flags]
    said = [line for line in headline_lines(row) if line.startswith("Look-ahead")]
    begins = "Look-ahead suspected on 2 markets: " if flags else "Look-ahead: none found at "
    assert len(said) == 1 and said[0].startswith(begins)


def test_a_test_without_time_for_a_check_is_not_checked_on_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    monkeypatch.setattr("alpha_terminal.portfolio_test.trades.CHECK_PART", 0.0)
    portfolio_test(SAME_BAR, ["A"])
    (row,) = read_rows()
    found = [row["readings"][f"alphaLookahead{name}"] for name in ("Checked", "Flags")]
    assert (found, runs_frame([row])["lookahead"].tolist()) == ([0, 0], [-1])


def test_a_script_that_reads_the_volume_of_its_own_bar_is_named_on_each_market(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0, "B": 0}, heavy=9)
    monkeypatch.setattr(study, "run_lab", stand_in())
    script = """trades = [{"entry_i": i, "exit_i": i + 1}
          for i in range(1, len(df) - 1) if df.volume[i] > 2 * df.volume[i - 1]]"""
    got = portfolio_test(script, ["A", "B"])
    assert "Look-ahead suspected on 2 markets (A, B): trades changed when later bars," in got.text
    assert (
        "a stop or limit order inside the bar, a purchase at the same close that the rule reads, "
        "or unseeded random numbers can also cause this." in got.text
    )


def test_sales_at_the_high_are_counted_over_all_the_markets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0, "B": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    script = """trades = [{"entry_i": i, "exit_i": i + 2, "exit": df.high[i + 2]}
          for i in range(1, 60, 10)]"""
    flagged = find_trades(script, load_panel(None, ["A", "B"], min_days=2), {})[0].flagged
    assert flagged == ["A", "B"]
    # Without time for the reruns, Home and the headline know it from the counted fills alone.
    monkeypatch.setattr("alpha_terminal.portfolio_test.trades.CHECK_PART", 0.0)
    got = portfolio_test(script, ["A", "B"])
    # Six on each market are too few to speak of; the twelve together are not.
    assert "12 of 12 exits are at the best price of their bar." in got.text
    row = read_rows()[-1]
    assert "lookahead-suspected" in row["labels"]
    assert runs_frame([row])["lookahead"].tolist() == [1]
    said = [line for line in headline_lines(row) if line.startswith("Look-ahead")]
    assert len(said) == 1
    assert said[0].startswith("Look-ahead suspected: 12 fills")


def test_risk_shares_add_up_to_one_and_read_no_later_bar() -> None:
    fill_library({"CALM": 0, "WILD": 0})
    close = load_panel(None, ["CALM", "WILD"], min_days=2).close
    shares = risk_shares(close)
    known = shares.dropna()
    assert known.sum(axis=1).to_numpy() == pytest.approx(1)
    assert (known["CALM"] > known["WILD"]).all()
    later = close.copy()
    later.iloc[151:] *= np.linspace(1, 9, len(later) - 151)[:, None]
    pd.testing.assert_frame_equal(risk_shares(later).iloc[:151], shares.iloc[:151])


def test_an_entry_is_sized_by_the_day_before_it() -> None:
    fill_library({"CALM": 0, "WILD": 0})
    close = load_panel(None, ["CALM", "WILD"], min_days=2).close
    trades = [{"market": 1, "entry_day": 5}, {"market": 1, "entry_day": 100}]
    assert add_shares(trades, close, "risk") == 1  # day 5 has no spread yet
    assert trades[0]["share"] == 0.5
    assert trades[1]["share"] == risk_shares(close)["WILD"].iloc[99]
    add_shares(trades, close, "equal")
    assert [t["share"] for t in trades] == [0.5, 0.5]


def test_holding_equally_by_hand() -> None:
    fill_library({"A": 0, "B": 100})
    panel = load_panel(None, ["A", "B"], min_days=2)
    got = hold_equally(panel, 1000.0, 0.001)
    size_a = 500 / 1.001 / panel.open["A"].iloc[0]
    size_b = 500 / 1.001 / panel.open["B"].iloc[100]
    assert got[50] == pytest.approx(size_a * panel.close["A"].iloc[50] + 500)
    last = size_a * panel.close["A"].iloc[-1] + size_b * panel.close["B"].iloc[-1]
    assert got[-1] == pytest.approx(last * 0.999)


def stand_in(change: dict | None = None) -> Callable:
    """Every trade filled with one share, and an account that grows a little each day."""

    def run(program: str, payload: dict, timeout: float) -> dict:
        ts, steps = payload["ts"], np.arange(len(payload["ts"]))
        fills = [
            {"trade": n, "size": 1.0, "entry_price": t["entry_price"],
             "exit_price": t["exit_price"], "entry_ts": int(ts[t["entry_day"]]),
             "exit_ts": int(ts[t["exit_day"]]), "pnl": 1.0, "commission": 0.1}
            for n, t in enumerate(payload["trades"])
        ]  # fmt: skip
        answer = {
            "equity": payload["capital"] * (1 + 0.001 * steps + 0.001 * (steps % 2)),
            "exposure": np.full(len(ts), 0.5),
            "fills": fills, "cut": [], "full": [], "empty": [], "highest_exposure": 0.5,
        }  # fmt: skip
        return answer | (change or {})

    return run


def line(text: object, start: str) -> str:
    return next(x for x in str(text).splitlines() if x.startswith(start))


def test_one_call_gives_a_short_text_and_one_ledger_row(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library({"A": 0, "B": 0, "C": 50})
    monkeypatch.setattr(study, "run_lab", stand_in())
    got = portfolio_test(SCRIPT, ["A", "B", "C", "NONE"], size="risk")
    assert len(got.text) < 3000 and "holding the same markets equally" in got.text
    assert got.text.count("survivors only") == 1 and "0.10% a side (default)" in got.text
    assert "Not in the bars library: NONE." in got.text
    said = (
        "Random dates are not worked out for an account of several markets; sweep shows them for "
        "each market alone."
    )
    assert got.text.splitlines().count(said) == 1
    rows = read_rows()
    assert [(row["kind"], row["variants"]) for row in rows] == [("portfolio_test", 1)]
    assert rows[0]["readings"]["totalTrades"] == len(got.trades)
    assert got.text.endswith("Recorded as run 1, counted as 1 try.")
    assert list(runs_frame(rows)["k_portfolio_test"]) == [1.0]


@pytest.mark.parametrize("commission_pct", [None, 0])
def test_a_short_trade_names_the_borrowing_that_is_not_counted(
    commission_pct: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_library({"A": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    said = "The cost of borrowing the shares for a short trade is not counted."
    one_short = SCRIPT + "\ntrades[2]['dir'] = 'short'"
    assert portfolio_test(one_short, ["A"], commission_pct=commission_pct).text.count(said) == 1
    assert said not in portfolio_test(SCRIPT, ["A"], commission_pct=commission_pct).text


def test_the_account_stands_left_and_holding_right(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library({"A": 0, "B": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    got = portfolio_test(SCRIPT, ["A", "B"])
    own = (got.equity_curve[-1][1] / 100_000 - 1) * 100
    held = (got.hold_curve[-1][1] / 100_000 - 1) * 100
    assert own == pytest.approx(30) and abs(held - own) > 1
    assert line(got, "total return") == f"total return | {own:+.1f}% | {held:+.1f}%"
    assert line(got, "Share of the account").endswith(
        f"Commission paid: {0.1 * len(got.trades):,.0f}. "
        "The rest, 50% on average, was cash and earned nothing."
    )


@pytest.mark.parametrize(
    ("at_closes", "worth", "days_in"),
    [
        # In on Thursday, out on Tuesday: Saturday and Sunday count, the next weekend is cash.
        ([0.5, 0.5, 0.5, 0.0], 100_000.0, 5),
        # Nothing is left from Friday on, so no share is defined and none is carried forward.
        ([0.5, np.nan, np.nan, np.nan], -20_000.0, 1),
    ],
)
def test_a_stock_held_over_a_weekend_stays_in_the_market_beside_a_coin(
    at_closes: list[float], worth: float, days_in: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = pd.date_range("2020-01-01", periods=20)  # a Wednesday
    fill_library({"STOCK": 0, "COIN": 0}, days)
    bars = bars_store._read_bars("STOCK")
    bars_store._write_bars("STOCK", bars[bars.index.day_of_week < 5])

    def lab(program: str, payload: dict, timeout: float) -> dict:
        """Marks only the days on which the held market has a bar, as the lab program does."""
        [trade] = payload["trades"]
        has_bar = np.flatnonzero(np.isfinite(payload["close"][:, trade["market"]]))
        marked = has_bar[(has_bar >= trade["entry_day"]) & (has_bar <= trade["exit_day"])]
        equity, exposure = np.full(len(days), np.nan), np.full(len(days), np.nan)
        equity[marked], exposure[marked] = [100_000.0, worth, worth, worth], at_closes
        return stand_in({"equity": equity, "exposure": exposure})(program, payload, timeout)

    monkeypatch.setattr(study, "run_lab", lab)
    script = 'trades = [] if len(df) == 20 else [{"entry_i": 1, "exit_i": 4}]'
    got = portfolio_test(script, ["STOCK", "COIN"])
    assert got.data["mean_exposure"] == pytest.approx(0.5 * days_in / 20)


def test_an_account_that_lost_everything_shows_no_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parts after the loss have no figures. A worst fall of 0.0% there would be untrue."""
    fill_library({"A": 0})
    worth = np.r_[100_000 + 50.0 * np.arange(100), np.full(200, -20_000.0)]
    gone = {"equity": worth, "empty": [3, 4]}
    monkeypatch.setattr(study, "run_lab", stand_in(gone))
    got = portfolio_test(SCRIPT, ["A"])
    for part in ("earlier", "recent"):
        for figure in ("return a year", "Sharpe", "worst fall"):
            assert line(got, f"{part} {figure}").startswith(f"{part} {figure} | not defined | ")
            assert not line(got, f"{part} {figure}").endswith("not defined")
    assert f"Equity reached zero or below on {DAYS[100]:%Y-%m-%d}." in got.text
    assert "2 more were not taken, because nothing was left in the account." in got.text
    assert "0 not taken, because the account was full" in got.text


def test_a_part_without_a_trade_says_so_and_has_no_sharpe(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library({"A": 0})
    still = np.r_[np.full(230, 100_000.0), 100_000 + 10.0 * np.arange(70) ** 1.5]
    monkeypatch.setattr(study, "run_lab", stand_in({"equity": still}))
    text = str(portfolio_test('trades = [{"entry_i": 235, "exit_i": 260}]', ["A"]))
    assert line(text, "earlier Sharpe").startswith("earlier Sharpe | not defined")
    assert line(text, "earlier worst fall").startswith("earlier worst fall | 0.0%")
    assert "The earlier part has" in text and "0 trades, so its numbers say little." in text
    # Figures the text never shows are not explained either.
    assert "Sortino" not in text and "profit factor" not in text and "shown as 0" not in text


def test_a_name_given_as_text_is_one_market_and_not_its_letters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0, "B": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    assert portfolio_test(SCRIPT, "B").data["symbols"] == ["B"]
    with pytest.raises(ResearchError, match="None of these markets"):
        portfolio_test(SCRIPT, "AB")


@pytest.mark.parametrize(
    ("on_short", "why"),
    [
        ("import sys; sys.exit()", "the script ended itself with sys.exit"),
        ('trades = [{"entry_i": 1, "exit_i": 3, "exit": "close"}]', "cannot be read"),
        ('trades = [{"entry_i": float("nan"), "exit_i": 3}]', "cannot be read"),
        ('df["ts"] += 1', "changed the times of the bars"),
        ("raise ValueError('x ' * 3000)", "ValueError: x x"),
    ],
)
def test_one_market_never_ends_the_test(
    on_short: str, why: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_library({"A": 0, "B": 0, "SHORT": 240})
    monkeypatch.setattr(study, "run_lab", stand_in())
    body = f'trades = [{{"entry_i": 5, "exit_i": 9}}]\nif len(df) < 100:\n    {on_short}'
    got = portfolio_test(body, ["A", "B", "SHORT"])
    assert len(got.trades) == 2 and len(got.text) < 3000
    assert "The script stopped on 1 markets, which stay in cash; the first is SHORT: " in got.text
    assert why in got.text


def test_the_whole_call_keeps_its_time_and_names_what_did_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({f"M{n}": 0 for n in range(9)})
    given: list = []

    def lab(program: str, payload: dict, timeout: float) -> dict:
        given.append(timeout)
        return stand_in()(program, payload, timeout)

    monkeypatch.setattr(study, "run_lab", lab)
    slow = 'import time; time.sleep(0.5); trades = [{"entry_i": 5, "exit_i": 9}]'
    start = time.monotonic()
    got = portfolio_test(slow, [f"M{n}" for n in range(9)], seconds=3)
    assert time.monotonic() - start < 4.4  # nine runs alone take 4.5
    assert 0 < given[0] < 1.2  # the runs may use 60% of the time
    ran = len(got.data["symbols"])
    assert f"{ran} markets not checked for lack of time" in got.text
    assert 1 <= ran <= 4 and len(got.trades) == ran
    assert f"The time ran out before {9 - ran} markets were run" in got.text
    assert "left out of both columns" in got.text and f"1/{ran} of the account" in got.text


def test_an_exit_and_an_entry_inside_one_bar_are_said_to_have_no_known_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    script = """mid = [(h + l) / 2 for h, l in zip(df.high, df.low)]
trades = [{"entry_i": 10, "exit_i": 20, "exit": mid[20]},
          {"entry_i": 20, "entry": mid[20], "exit_i": 30}]"""
    said = "On 1 days an exit and a new entry both fill inside the bar."
    assert said in str(portfolio_test(script, ["A"]))
    assert "both fill inside" not in str(
        portfolio_test(script.replace(', "exit": mid[20]', ""), "A")
    )


def test_no_trade_is_a_result_with_a_row_and_needs_no_lab() -> None:
    fill_library({"A": 0})
    got = portfolio_test("trades = []", ["A"])
    assert "made no trade on any of these markets, so the account is all cash" in got.text
    assert line(got, "total return").startswith("total return | +0.0% | ")
    assert line(got, "Sharpe").startswith("Sharpe | not defined | ")
    assert [(row["variants"], row["error"]) for row in read_rows()] == [(1, None)]


def test_a_test_that_could_not_run_leaves_a_row_that_counts_as_no_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0, "B": 0})
    with pytest.raises(ResearchError, match="stopped on every market: NameError"):
        portfolio_test("trades = nothing", ["A", "B"])

    def broken(program: str, payload: dict, timeout: float) -> dict:
        raise LabError("The lab is not installed.")

    monkeypatch.setattr(study, "run_lab", broken)
    with pytest.raises(LabError, match="not installed"):
        portfolio_test(SCRIPT, ["A"], commission_pct=0)
    first, second = read_rows()
    assert "NameError" in first["error"] and second["error"] == "The lab is not installed."
    assert [row["variants"] for row in (first, second)] == [0, 0]
    assert (first["labels"], second["labels"]) == (["error"], ["costs-off", "error"])


def test_a_commission_that_is_no_number_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library({"A": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    text = str(portfolio_test(SCRIPT, ["A"], commission_pct="free"))
    assert "The option commission_pct was 'free'" in text and "0.10% a side (default)" in text


@pytest.mark.parametrize(
    ("setting", "said"),
    [
        ({"size": "big"}, "equal or risk"),
        ({"capital": 0}, "capital must be a number above 0"),
        ({"capital": "much"}, "capital must be a number above 0"),
        ({"capital": float("nan")}, "capital must be a number above 0"),
        ({"params": [1]}, "params must be a dictionary"),
        ({"symbols": ["NONE"]}, "bars library"),
    ],
)
def test_a_wrong_setting_is_a_plain_sentence(setting: dict, said: str) -> None:
    fill_library({"A": 0})
    with pytest.raises(ResearchError, match=said):
        portfolio_test(SCRIPT, **{"symbols": ["A"], **setting})


def test_the_row_is_no_single_market_and_its_daily_returns_can_be_compared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library({"A": 0, "B": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    portfolio_test(SCRIPT, ["A", "B"])
    portfolio_test(SCRIPT, ["A"])
    assert not any(is_market(row["market"].partition("|")[0]) for row in read_rows())
    assert "2 ideas on 299 common days" in str(ideas_together(runs=[1, 2]))


def test_notes_that_do_not_fit_are_counted_and_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library({"A": 0})
    monkeypatch.setattr(study, "run_lab", stand_in())
    notes = [f"Note {n} " + "x" * 200 + "." for n in range(20)]
    monkeypatch.setattr(study, "facts", lambda found, data: notes)
    got = portfolio_test(SCRIPT, ["A"])
    assert len(got.text) < MAX_TEXT and got.data["notes"][-1] == notes[-1]
    assert "more notes are in .data['notes']." in got.text
    assert got.text.endswith("Recorded as run 1, counted as 1 try.")


CHOSEN = "You chose these markets knowing how they did."
NO_DIVIDENDS = "Prices leave dividends out."
SURVIVORS = tuple(f"{kind} lists hold survivors only" for kind in ("Stock", "Fund", "Coin"))
CONTRACTS = (
    "How LSE joins one contract to the next is not known; a jump at a change of contract can be in "
    "these returns."
)
LIMITS = (*SURVIVORS, NO_DIVIDENDS, CONTRACTS, CHOSEN)


def of_classes(classes: dict[str, str], script: str = SCRIPT) -> study.PortfolioReading:
    fill_library(dict.fromkeys(classes, 0), classes=classes)
    return portfolio_test(script, list(classes))


@pytest.mark.parametrize(
    ("classes", "said"),
    [
        ({"F": "etf", "G": "etf"}, (SURVIVORS[1], NO_DIVIDENDS, CHOSEN)),
        ({"S": "stock", "F": "etf", "C": "crypto"}, (*SURVIVORS, NO_DIVIDENDS, CHOSEN)),
        ({"C": "crypto"}, (SURVIVORS[2], CHOSEN)),
        ({"W05.F": "futures"}, (CONTRACTS, CHOSEN)),
        ({"W05.F": "futures", "W06.F": "futures", "S": "stock"},
         (CONTRACTS, SURVIVORS[0], NO_DIVIDENDS, CHOSEN)),
    ],
)  # fmt: skip
def test_the_text_states_the_limits_of_each_class_once(
    classes: dict[str, str], said: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "run_lab", stand_in())
    text = of_classes(classes).text
    assert {limit: text.count(limit) for limit in LIMITS} == {
        limit: int(limit in said) for limit in LIMITS
    }
    assert ("dividend" in text) == (NO_DIVIDENDS in said)
    assert len(text) < MAX_TEXT


@pytest.mark.parametrize(
    ("exposure", "said"),
    [
        (0.5, "The rest, 50% on average, was cash and earned nothing."),
        (0.65, "The rest, 35% on average, was cash and earned nothing."),
        (0.996, ""),
        (1.0, ""),
        (1.02, ""),  # a short trade that went wrong
    ],
)
def test_the_text_says_that_idle_cash_earned_nothing(
    exposure: float, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_library({"A": 0})
    # The account is marked on each day, so its mean share is this one.
    monkeypatch.setattr(study, "run_lab", stand_in({"exposure": np.full(len(DAYS), exposure)}))
    share = line(portfolio_test(SCRIPT, ["A"]), "Share of the account")
    assert share.endswith(said or "Commission paid: 1.")
    assert ("earned nothing" in share) == bool(said)


def test_an_account_without_a_trade_was_all_cash_that_earned_nothing() -> None:
    share = line(of_classes({"A": "stock"}, "trades = []"), "Share of the account")
    assert share.endswith("The rest, 100% on average, was cash and earned nothing.")


def test_the_limits_stay_when_notes_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "run_lab", stand_in())
    notes = [f"Note {n} " + "x" * 100 + "." for n in range(30)]
    monkeypatch.setattr(study, "facts", lambda found, data: notes)
    kinds = {"S": "stock", "F": "etf", "C": "crypto", "EUR/USD": "forex", "W05.F": "futures"}
    text = of_classes(kinds).text
    assert "more notes are in .data['notes']." in text
    assert [text.count(limit) for limit in LIMITS] == [1] * len(LIMITS)
    assert "The rest, 50% on average, was cash and earned nothing." in text
    assert len(text) < MAX_TEXT


def test_the_terminal_lists_the_call() -> None:
    [tool] = [t for t in load_tools() if t.call == "alpha_terminal.portfolio_test:portfolio_test"]
    assert tool.group == "Test it"
    assert "portfolio_test from alpha_terminal.portfolio_test" in tool.prompt


# --- a repeat of an old test ----------------------------------------------------------------------

ANEW = """found = range(70, len(df) - 6, 20)
trades = [{"entry_i": day, "exit_i": day + 5} for day in found]"""
SAME_TRADES = "A test with the same trades and settings was made before: "
OLDER_BARS = "The same test was made before on older bars: "


@pytest.fixture
def two_markets(monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    """Asks the test on markets of `bars` days, and gives the text. Each size is the share."""
    whole = stand_in()

    def lab(program: str, payload: dict, timeout: float) -> dict:
        answer = whole(program, payload, timeout)
        sizes = [trade["share"] for trade in payload["trades"]]
        fills = [fill | {"size": s} for fill, s in zip(answer["fills"], sizes, strict=True)]
        return answer | {"fills": fills}

    monkeypatch.setattr(study, "run_lab", lab)

    def ask(script: str = SCRIPT, names: str = "AB", bars: int = 300, **more: object) -> str:
        days = pd.bdate_range("2020-01-01", periods=bars)
        fill_library(dict.fromkeys("ABC", 0), days)
        return portfolio_test(script, list(names), **more).text

    return ask


def run_one(last: int = 299) -> str:
    day = pd.bdate_range("2020-01-01", periods=last + 1)[-1]
    return f"run 1 on {datetime.now(UTC):%Y-%m-%d}, on bars to {day:%Y-%m-%d}."


def list_tries() -> int:
    return earlier_looks(read_rows(), "PANEL:LIST|1d", "")[0]


def test_a_script_written_anew_names_the_first_run_and_adds_no_try(two_markets) -> None:
    assert "made before" not in two_markets()
    text = two_markets(ANEW)
    said = f"{SAME_TRADES}{run_one()} The same look as run 1, so no new try (run 2)."
    assert text.count("made before") == 1 and said in text and "counted as" not in text
    first, second = read_rows()
    assert first["result_sha256"] == second["result_sha256"]
    assert first["look_key"] != second["look_key"] and list_tries() == 1


def test_the_same_markets_in_another_order_are_the_same_settings(two_markets) -> None:
    two_markets()
    assert f"{SAME_TRADES}{run_one()}" in two_markets(ANEW, "BA")
    two_markets(bars=301)
    assert f"{OLDER_BARS}run 3 on" in two_markets(names="BA", bars=302)


@pytest.mark.parametrize(
    "other",
    [
        {"script": ANEW.replace("day + 5}", "day + 5 + (day == 90)}")},
        {"names": "ABC"},
        {"size": "risk"},
        {"commission_pct": 0.2},
    ],
    ids=str,
)
def test_another_exit_market_size_or_commission_is_another_test(two_markets, other: dict) -> None:
    two_markets()
    text = two_markets(**{"script": ANEW} | other)
    assert "made before" not in text and "counted as 1 try." in text
    assert list_tries() == 2


def test_the_same_days_at_other_prices_or_sizes_are_another_test(
    two_markets, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_markets()
    at_high = ANEW.replace("day + 5}", 'day + 5, "exit": float(df.high[day + 5])}')
    assert "made before" not in two_markets(at_high)
    whole = stand_in()

    def doubled(program: str, payload: dict, timeout: float) -> dict:
        answer = whole(program, payload, timeout)
        return answer | {"fills": [fill | {"size": 2.0} for fill in answer["fills"]]}

    monkeypatch.setattr(study, "run_lab", doubled)
    assert "made before" not in two_markets(ANEW)


@pytest.mark.parametrize(("script", "said"), [(SCRIPT, OLDER_BARS), (ANEW, SAME_TRADES)])
def test_one_more_bar_names_the_first_run_and_is_a_new_try(two_markets, script, said) -> None:
    two_markets()
    assert list_tries() == 1
    text = two_markets(script, bars=301)
    assert text.count("made before") == 1
    assert f"{said}{run_one()} Recorded as run 2, counted as 1 try." in text
    assert list_tries() == 2


def test_two_scripts_without_a_trade_are_not_called_the_same(two_markets) -> None:
    two_markets("trades = []")
    assert "made before" not in two_markets("trades = list()")
    assert list_tries() == 2
