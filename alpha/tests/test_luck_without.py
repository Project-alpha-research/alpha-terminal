"""The part of `luck_check` that leaves out one year, one trade or one market at a time.

The runs are real runs on planted bars; the figures are worked out by hand. The rows of other
markets are made by hand, because only the ledger is read for them.
"""

from __future__ import annotations

import itertools
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.luck import luck_check
from alpha_terminal.luck.without import without
from alpha_terminal.reports.words import FORBIDDEN_WORDS

PLANTED = """trades = [{"entry_i": i, "exit_i": i + 2} for i in range(5, len(df) - 2, 50)]
trades.append({"entry_i": 530, "exit_i": 532, "entry": 100, "exit": 150})"""
FREE = {"commission_pct": 0, "capital": 1000}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def level(n: int, first: str = "2020-01-01") -> pd.DataFrame:
    days = pd.date_range(first, periods=n, freq="D").as_unit("s").asi8
    return pd.DataFrame(
        {"ts": days, "open": 100.0, "high": 160.0, "low": 99.0, "close": 100.0, "volume": 1e3}
    )


def walk(n: int, first: str = "2020-01-01", seed: int = 5) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0002, 0.01, n)))
    open_ = np.r_[100.0, close[:-1]]
    frame = level(n, first).assign(open=open_, close=close)
    frame["high"], frame["low"] = np.maximum(open_, close), np.minimum(open_, close)
    return frame


def backtest(frame: pd.DataFrame, script: str, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {**FREE, **options})
    return len(read_rows())


def test_one_planted_trade_is_named() -> None:
    run = backtest(level(1096), PLANTED)
    assert read_rows()[0]["readings"]["netProfit"] == pytest.approx(500)
    reading = luck_check(run)
    text, found = str(reading), reading.data["without"]
    assert found["trades"]["count"] == 23
    assert found["years"]["all"] == pytest.approx(14.48, abs=0.005)
    apart = {year["year"]: year for year in found["years"]["each"]}
    assert apart[2021]["without"] == pytest.approx(0, abs=1e-9)
    assert apart[2020]["without"] == pytest.approx(22.49, abs=0.005)
    assert apart[2022]["without"] == pytest.approx(22.49, abs=0.005)
    assert (apart[2021]["own"], apart[2020]["own"]) == (pytest.approx(50), 0)
    assert [apart[y]["bars"] for y in (2020, 2021, 2022)] == [365, 365, 365]
    assert (
        "All years: +14.48% a year. The year whose absence changes it most: 2021 (+0.00%)." in text
    )
    assert (
        "All 23 trades: +14.48% a year. The trade whose absence changes it most: long, "
        "2021-06-14 to 2021-06-16, +50.0%; without it +0.00%." in text
    )
    assert "Only 1 trade gained, so the best 3 or 5 are not left out." in text
    assert "the best 3 of 23 trades made 100% of the net profit" in text


def test_the_rest_is_sized_again_when_a_trade_is_left_out() -> None:
    script = """trades = [{"entry_i": 5, "exit_i": 7, "entry": 100, "exit": 110},
          {"entry_i": 20, "exit_i": 22, "entry": 100, "exit": 120}]"""
    run = backtest(level(400), script)
    each = luck_check(run).data["without"]["trades"]["each"]
    assert read_rows()[0]["readings"]["netProfit"] == pytest.approx(320)
    assert [trade["final"] for trade in each] == pytest.approx([1200, 1100])


def make_row(row: dict, name: str, sharpe: float, pct: float | None = 5.0, **changes) -> None:
    readings = {"sharpeRatio": sharpe}
    if pct is not None:
        readings["alphaReturnPerYearPct"] = pct
    append_row({**row, "market": f"{name}|1d", "symbol": name, "readings": readings, **changes})


def test_each_market_left_out(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, "trades = []", params={"n": 3})
    row = read_rows()[0]
    # The run's own market has an older row too: the newest of each market counts.
    make_row(row, "TEST", 0.1, 1.0)
    make_row(row, "AAA", 9.0, 90.0)
    make_row(row, "AAA", 0.2, None, labels=["lookahead-suspected"])
    make_row(row, "BBB", 1.5, 9.0)
    make_row(row, "CCC", 7.0, options={**row["options"], "params": {"n": 4}})
    make_row(row, "DDD", 7.0, costs={**row["costs"], "pct": 0.5})
    make_row(row, "EEE", 7.0, labels=["error"], error="broken")
    make_row(row, "FFF", 7.0, script_hash="another")
    make_row(row, "GGG", 7.0, kind="montecarlo")
    make_row(row, "HHH", 7.0, options={**row["options"], "from": "2010-06-01"})
    make_row(row, "III", 7.0, market="III|1h", timeframe="1h")
    make_row(row, "JJJ", 7.0, options={**row["options"], "to": "2011-01-01"})
    reading = luck_check(run)
    text, found = str(reading), reading.data["without"]["markets"]
    assert sorted(found["sharpe"]["each"]) == ["AAA", "BBB", "TEST"]
    assert found["sharpe"]["average"] == pytest.approx(0.6)
    assert (found["sharpe"]["name"], found["sharpe"]["without"]) == ("BBB", pytest.approx(0.15))
    assert "Tested on 3 markets: average Sharpe 0.60; without BBB 0.15." in text
    assert "Average return a year (2 markets): +5.0%; without" in text
    assert "Look-ahead suspected on: AAA." in text


def test_a_poor_market_can_be_the_one_that_matters(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, "trades = []")
    row = read_rows()[0]
    for name, sharpe in (("TEST", 1.0), ("AAA", 1.2), ("BBB", -1.6)):
        make_row(row, name, sharpe)
    text = str(luck_check(run))
    assert "Tested on 3 markets: average Sharpe 0.20; without BBB 1.10." in text


def test_few_markets_say_how_to_test_more(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, "trades = []")
    more = "To test it on more, ask: test this rule on many markets."
    assert f"This rule was tested on 1 market. {more}" in str(luck_check(run))
    make_row(read_rows()[0], "AAA", 0.2)
    assert f"This rule was tested on 2 markets. {more}" in str(luck_check(run))


def test_nothing_feeds_back_into_the_run(walk400: pd.DataFrame, state: Path) -> None:
    run = backtest(walk400, PLANTED.replace("530", "130").replace("532", "132"))
    files = [*(state / "results").iterdir(), *(state / "scripts").iterdir()]
    kept, ledger = {f: f.read_bytes() for f in files}, ledger_path().read_bytes()
    luck_check(run)
    assert {f: f.read_bytes() for f in files} == kept
    assert ledger_path().read_bytes().startswith(ledger)
    rows = read_rows()
    assert [(r["kind"], r["variants"]) for r in rows] == [("run", 1), ("look", 0)]


def test_a_years_own_return_does_not_move_when_later_bars_change() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 9} for i in range(5, len(df) - 9, 11)]'
    frame = walk(1096)
    changed = frame.copy()
    changed.loc[731:, ["open", "high", "low", "close"]] *= 1.9
    before, after = (
        luck_check(backtest(f, script)).data["without"]["years"]["each"] for f in (frame, changed)
    )
    assert [y["own"] for y in after[:2]] == [y["own"] for y in before[:2]]
    assert after[2]["own"] != before[2]["own"]


def test_of_many_trades_the_two_hundred_largest_are_left_out() -> None:
    script = """trades = [{"entry_i": i, "exit_i": i + 1, "entry": 100,
           "exit": 99.5 if i == 150 else 100 + i % 7 / 10} for i in range(300)]"""
    reading = luck_check(backtest(level(400), script))
    found = reading.data["without"]["trades"]
    assert (found["count"], len(found["each"])) == (300, 200)
    assert "Left out one by one: the 200 with the largest profit or loss." in str(reading)
    # A large loss is one of the largest too.
    assert any(trade["trade"].endswith("-0.5%") for trade in found["each"])


def test_the_best_trades_are_left_out_only_when_some_remain() -> None:
    script = """trades = [{"entry_i": i, "exit_i": i + 2, "entry": 100, "exit": 110}
          for i in (5, 20, 40)]"""
    reading = luck_check(backtest(level(400), script))
    assert reading.data["without"]["trades"]["without_best"] == {}
    assert "ithout the best" not in str(reading)


def test_the_years_of_an_account_that_is_gone() -> None:
    script = """trades = [{"entry_i": 400, "exit_i": 402, "dir": "short", "entry": 100,
           "exit": 250}]"""
    years = luck_check(backtest(level(1096), script)).data["without"]["years"]["each"]
    assert [(year["year"], year["own"]) for year in years] == [(2020, 0), (2021, -100)]


def test_one_trade_and_no_trade(walk400: pd.DataFrame) -> None:
    one = str(luck_check(backtest(walk400, 'trades = [{"entry_i": 5, "exit_i": 60}]')))
    assert "This run has one trade, so nothing is left without it." in one
    none = str(luck_check(backtest(walk400, "trades = []")))
    assert "This run made no trades." in none


def test_a_run_inside_one_year_says_so() -> None:
    text = str(luck_check(backtest(level(300), PLANTED.replace("53", "13"))))
    assert "This run holds one calendar year, so nothing is left without it." in text


def test_trades_that_do_not_fit_in_the_time_are_counted() -> None:
    rec = load_run(backtest(level(1096), PLANTED))
    ticks = itertools.count()
    found = without(rec, lambda: 10 - next(ticks))
    assert "13 of 23 trades did not fit in the time." in "\n".join(found.lines())
    # One clock for the whole call: the starts have used the time up.
    ticks = itertools.count()
    whole = str(luck_check(rec.run, seconds=30, clock=lambda: next(ticks)))
    assert re.search(r"\d+ of 23 trades did not fit in the time\.", whole)
    nothing = "\n".join(without(rec, lambda: -1).lines())
    assert "The trades left out one by one did not fit in the time." in nothing


def test_a_script_that_hangs_later_stops_with_the_time(tmp_path: Path) -> None:
    # The script reads its second run from a file, so only the run for the trades hangs.
    flag = tmp_path / "again"
    script = f"import os\nwhile os.path.exists({str(flag)!r}):\n    pass\n{PLANTED}"
    rec = load_run(backtest(level(1096), script))
    flag.touch()
    began = time.monotonic()
    text = "\n".join(without(rec, lambda: 1.0).lines())
    assert time.monotonic() - began < 20
    assert "Trades not left out: The script did not finish" in text
    assert "All years: +14.48% a year." in text


def test_what_the_script_prints_is_not_in_front_of_the_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = backtest(level(1096), f"print('noise')\n{PLANTED}")
    capsys.readouterr()
    luck_check(run)
    assert "noise" not in capsys.readouterr().out


def test_each_doubted_market_is_named_and_a_long_text_names_five(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, "trades = []")
    row = read_rows()[0]
    names = [f"MARKET{k:03d}" for k in range(120)]
    for name in names[:7]:
        make_row(row, name, 0.2, labels=["lookahead-suspected"])
    assert f"Look-ahead suspected on: {', '.join(names[:7])}." in str(luck_check(run))
    for name in names[7:]:
        make_row(row, name, 0.2, labels=["lookahead-suspected"])
    text = str(luck_check(run))
    assert f"Look-ahead suspected on: {', '.join(names[:5])} and 115 more." in text


def test_the_trades_are_left_out_at_the_cost_of_the_run() -> None:
    script = """trades = [{"entry_i": 5, "exit_i": 7, "entry": 100, "exit": 110},
          {"entry_i": 20, "exit_i": 22, "entry": 100, "exit": 120}]"""
    run = backtest(level(400), script, commission_pct=1)
    each = luck_check(run).data["without"]["trades"]["each"]
    # The whole account bought at 100 pays 1% on the way in and 1% of the sale on the way out.
    assert each[0]["final"] == pytest.approx(1000 * (1.2 - 0.01 - 0.012))


def test_a_long_run_shows_six_years_and_says_how_many_are_left_out() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 9} for i in range(5, len(df) - 9, 11)]'
    run = backtest(walk(36 * 365, "1990-01-01"), script, commission_pct=0.1)
    reading = luck_check(run)
    text = str(reading)
    assert len(text) < 2950
    assert len(reading.data["without"]["years"]["each"]) == 36
    shown = re.findall(r"^((?:19|20)\d\d) +\d+ ", text, re.MULTILINE)
    assert len(shown) == 6
    each = reading.data["without"]["years"]["each"]
    whole = reading.data["without"]["years"]["all"]
    most = sorted(each, key=lambda y: -abs(y["without"] - whole))[:6]
    assert shown == sorted(str(y["year"]) for y in most)
    assert "The 6 years that change the result most; 30 are not shown." in text
    assert text.startswith(load_run(run).headline()) and text.endswith(SURVIVORS)
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "lucky", "robust"}
    assert (
        "Leaving out the best part always makes a result worse. The size of the change is the "
        "reading." in text
    )


@pytest.mark.parametrize(
    ("gains", "said", "left_out", "figures"),
    [
        # What remains, as a yearly rate over the 399 daily returns: 0.99^7.
        (
            [5, 4, 3],
            "Only 3 trades gained, so the best 5 are not left out.",
            {3},
            "Without the best 3: -6.24%.",
        ),
        ([5], "Only 1 trade gained, so the best 3 or 5 are not left out.", set(), ""),
        ([], "No trade gained, so the best 3 or 5 are not left out.", set(), ""),
        # 1.03 x 1.02 x 1.01 x 0.99^4, and 1.01 x 0.99^4.
        (
            [6, 5, 4, 3, 2, 1],
            "",
            {3, 5},
            "Without the best 3: +1.76%; without the best 5: -2.73%.",
        ),
    ],
)
def test_the_best_trades_left_out_are_never_losing_ones(
    gains: list[int], said: str, left_out: set[int], figures: str
) -> None:
    moves = [*gains, *[-1] * (10 - len(gains))]
    script = f"""trades = [{{"entry_i": 5 + 9 * k, "exit_i": 7 + 9 * k, "entry": 100,
           "exit": 100 + move}} for k, move in enumerate({moves})]"""
    reading = luck_check(backtest(level(400), script))
    text = str(reading)
    assert set(reading.data["without"]["trades"]["without_best"]) == left_out
    assert ("Without the best 3: " in text) == (3 in left_out)
    assert ("without the best 5" in text) == (5 in left_out)
    assert figures in text
    assert said in text
    assert ("not left out." in text) == bool(said)
