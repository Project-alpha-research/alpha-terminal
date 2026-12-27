"""The table of extra numbers: the same on the page and in the call, and words where none exists.

The formulas are tested in `test_report_numbers.py`. Here each case makes a real run through our
engine, so the parts, the captures and the missing figures come from stored files.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.run_store import load_result, store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports import more_numbers as module
from alpha_terminal.reports.more_numbers import (
    BEST_SETTINGS,
    CAPTURE,
    CAPTURE_MEANS,
    CORRECTED,
    IN_LOSSES,
    IN_R,
    MISSING,
    NO_BARS,
    NO_SPLIT,
    OMEGA,
    SHARPE,
    TAIL,
    ULCER,
    more_numbers,
    table_of,
)
from alpha_terminal.reports.numbers import capture, lo_sharpe
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import FORBIDDEN_WORDS

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
MANY = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 390, 7)]'
STOPS = """trades = [{"entry_i": i, "exit_i": i + 5, "stop": df.open[i] * 0.98}
          for i in range(20, 390, 7)]"""


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def backtest(frame: pd.DataFrame, script: str = HOLD, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": 0, **options})
    return len(read_rows())


def page_of(row: dict) -> str:
    return "\n".join(block.get("text", "") for block in idea_document("Idea", [row]))


def line_of(text: str, label: str) -> str:
    return next(line for line in text.split("\n") if line.startswith(label))


def with_bars_changed(frame: pd.DataFrame, chosen: np.ndarray) -> pd.DataFrame:
    """The same days with other moves on the bars `chosen`, and the same moves on the others."""
    columns = ["open", "high", "low", "close"]
    grown = np.cumprod(np.where(chosen, np.random.default_rng(9).normal(1.001, 0.02, 400), 1.0))
    changed = frame.copy()
    changed[columns] = frame[columns].mul(grown, axis=0)
    return changed


def test_holding_the_market_captures_all_of_it(walk400: pd.DataFrame) -> None:
    found = more_numbers(backtest(walk400))
    whole = found.data["Whole run"]
    assert whole[CAPTURE["up"]] == pytest.approx(1.0, abs=0.05)
    assert whole[CAPTURE["down"]] == pytest.approx(1.0, abs=0.05)
    shown = re.findall(r"\d months?", line_of(str(found), CAPTURE["up"]))
    assert len(shown) == 3
    assert "not after costs" in str(found) and CAPTURE_MEANS in str(found)


def test_the_plain_sharpe_is_the_one_of_the_run(walk400: pd.DataFrame) -> None:
    found = more_numbers(backtest(walk400, MANY)).data
    readings = read_rows()[0]["readings"]
    assert found["Whole run"][SHARPE] == pytest.approx(readings["sharpeRatio"], rel=1e-3)
    assert found["Earlier part"][SHARPE] == pytest.approx(readings["alphaEarlierSharpe"], rel=0.01)
    assert found["Recent part"][SHARPE] == pytest.approx(readings["alphaRecentSharpe"], rel=0.01)
    assert found["Whole run"][CORRECTED] is not None


def test_the_parts_hold_the_trades_and_bars_of_the_split_table(walk400: pd.DataFrame) -> None:
    found = more_numbers(backtest(walk400, MANY)).data
    readings = read_rows()[0]["readings"]
    for part in ("Earlier", "Recent"):
        assert found[f"{part} part"]["trades"] == readings[f"alpha{part}Trades"] > 0
        assert found[f"{part} part"]["bars"] == readings[f"alpha{part}Bars"]


def test_one_part_does_not_move_with_the_bars_of_the_other(walk400: pd.DataFrame) -> None:
    backtest(walk400, STOPS)
    split = read_rows()[0]["readings"]["alphaSplitDate"]
    recent = (pd.to_datetime(walk400["ts"], unit="s") >= split).to_numpy()
    backtest(with_bars_changed(walk400, recent), STOPS)
    # The moves up to the bar before the split change; the recent part starts at the split.
    backtest(with_bars_changed(walk400, ~recent), STOPS)
    first, later, before = (table_of(row).figures for row in read_rows())
    assert first["Earlier part"] == pytest.approx(later["Earlier part"], nan_ok=True)
    assert first["Recent part"] != pytest.approx(later["Recent part"], nan_ok=True)
    assert first["Recent part"] == pytest.approx(before["Recent part"], nan_ok=True)
    assert first["Earlier part"] != pytest.approx(before["Earlier part"], nan_ok=True)


def test_a_trade_is_worth_r_with_a_stop_and_average_losses_without(walk400) -> None:
    with_stop = str(more_numbers(backtest(walk400, STOPS)))
    assert "53 of 53" in line_of(with_stop, IN_R)
    some = STOPS + '\nfor t in trades[10:]: del t["stop"]'
    assert "10 of 53" in line_of(str(more_numbers(backtest(walk400, some))), IN_R)
    assert "Recent part: Average trade in R not defined: no trade with a stop" in str(
        more_numbers(len(read_rows()) - 1)
    )
    without = more_numbers(backtest(walk400, MANY))
    assert "53 trades" in line_of(str(without), IN_LOSSES)
    pnl = np.array([t["pnl"] for t in load_result(read_rows()[-2]["result_sha256"])["trades"]])
    assert without.data["Whole run"][IN_LOSSES] == pytest.approx(pnl.mean() / -pnl[pnl < 0].mean())


def test_a_run_without_losing_trades_and_a_run_of_five_bars_get_words(f10) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        won = str(more_numbers(backtest(f10(), 'trades = [{"entry_i": 2, "exit_i": 5}]')))
        five = str(more_numbers(backtest(f10().head(5))))
        none = str(more_numbers(backtest(f10(), "trades = []")))
    assert "Whole run: Average trade in average losses not defined: no losing trade." in won
    assert "Recent part: Average trade in average losses not defined: no trade" in won
    assert line_of(won, CAPTURE["down"]).endswith("not defined: no month in which the market fell")
    assert "not defined: fewer than 20 returns" in five
    assert "Recovery factor" in five and "not defined: no fall" in five
    assert "not defined: no trade" in none
    for text in (won, five, none):
        assert "nan" not in text and "inf" not in text.replace("in ", "")


def test_a_result_stored_without_prices_has_no_r_and_still_a_page(walk400) -> None:
    backtest(walk400, MANY)
    row = read_rows()[0]
    result = load_result(row["result_sha256"])
    new = ("entry_price", "exit_price", "qty", "stop")
    result["trades"] = [{k: v for k, v in t.items() if k not in new} for t in result["trades"]]
    append_row({**row, "result_sha256": store_result(result)})
    old = read_rows()[1]
    page = page_of(old)
    assert "More numbers" in page
    assert line_of(page, IN_R).endswith("not on record for this run")
    assert " months" in line_of(page, CAPTURE["up"])


def test_a_run_whose_bars_are_gone_keeps_every_other_number(walk400, state: Path) -> None:
    backtest(walk400, MANY)
    row = read_rows()[0]
    before = table_of(row).figures["Whole run"]
    (copy,) = (state / "data").iterdir()
    copy.unlink()
    page, after = page_of(row), table_of(row).figures["Whole run"]
    for label in CAPTURE.values():
        assert line_of(page, label).endswith(NO_BARS)
        assert after[label] is None
    assert after[OMEGA] == before[OMEGA] and after[ULCER] == before[ULCER]


@pytest.mark.parametrize("key", ["script_sha256", "data"])
def test_a_row_that_never_kept_its_files_still_has_a_page(walk400, key: str) -> None:
    backtest(walk400, MANY)
    append_row({k: v for k, v in read_rows()[0].items() if k != key})
    page = page_of(read_rows()[1])
    for label in CAPTURE.values():
        assert line_of(page, label).endswith(NO_BARS)
    assert "53 trades" in line_of(page, IN_LOSSES)


def test_a_walk_forward_has_one_column_and_says_what_it_shows(walk400) -> None:
    script = (
        'hold = int(params.get("hold", 5))\n'
        'trades = [{"entry_i": i, "exit_i": i + hold} for i in range(20, len(df) - hold, 25)]'
    )
    AlphaEngine().walkforward(script, walk400, {"hold": "3,5"}, folds=2)
    (row,) = read_rows()
    found = table_of(row)
    assert list(found.figures) == ["Whole run"]
    assert found.remarks[-2:] == [NO_SPLIT, BEST_SETTINGS]
    page = page_of(row)
    assert BEST_SETTINGS in page and NO_BARS in page
    assert "This run tried many settings." in str(more_numbers(1))
    assert len(read_rows()) == 1


def test_a_row_of_another_ledger_gets_no_market_of_a_stranger(walk400) -> None:
    backtest(walk400)
    backtest(walk400, MANY)
    first, second = read_rows()
    mixed = {**second, "run_index": first["run_index"]}
    assert table_of(mixed).figures["Whole run"][CAPTURE["up"]] is None
    assert table_of({"run_index": 1}).remarks == [MISSING]


def test_the_page_and_the_call_show_one_table_and_only_the_call_adds_a_row(walk400) -> None:
    run = backtest(walk400, STOPS, commission_pct=0.2)
    row = read_rows()[0]
    assert page_of(row) == page_of(row)
    assert len(read_rows()) == 1
    text = str(more_numbers(run))
    table = table_of(row).table
    assert table in text and table in page_of(row)
    assert "commission 0.20% a side" in text
    assert "UTC days" in text and "survivors only" in text
    look = read_rows()[-1]
    assert (len(read_rows()), look["kind"], look["look"], look["variants"]) == (
        2,
        "look",
        "more_numbers",
        0,
    )


def test_the_text_is_short_and_grades_nothing(walk400, f10) -> None:
    texts = [
        str(more_numbers(backtest(walk400, script))) for script in (HOLD, MANY, STOPS, "trades=[]")
    ]
    # The widest text: a stop in the earlier part only, and a recent part too short for most lines.
    short = 'trades = [{"entry_i": 0, "exit_i": 2, "stop": 90}, {"entry_i": 3, "exit_i": 4}]'
    texts.append(str(more_numbers(backtest(f10(), short))))
    for text in texts:
        assert len(text) < 2000
        words = set(re.findall(r"[a-z]+", text.lower()))
        assert not words & {*FORBIDDEN_WORDS, "good", "bad"}


def test_a_run_that_cannot_be_read_is_one_sentence(walk400) -> None:
    assert "No run is recorded yet" in str(more_numbers(1))
    append_row({"source": "setup_lab", "kind": "setup_lab", "labels": []})
    assert "is not a backtest" in str(more_numbers(1))
    assert len(read_rows()) == 1


def stored(returns: list[float], per_year: float = 365.0) -> dict:
    """A ledger row whose stored result has these daily returns and no trade."""
    result = {"ts": [86400 * i for i in range(len(returns))], "returns": returns, "trades": []}
    return {"result_sha256": store_result({**result, "capital": 1.0, "bars_per_year": per_year})}


def test_the_numbers_of_an_account_by_hand() -> None:
    # The account goes 100, 110, 99, 104.5, 121: falls of 10% and 5%, a profit of 21, a fall of 11.
    found = table_of(stored([0.10, -0.10, 104.5 / 99 - 1, 121 / 104.5 - 1]))
    assert found.figures["Whole run"][ULCER] == pytest.approx(5.0)
    assert line_of(found.table, ULCER).endswith("5.0%")
    assert line_of(found.table, "Recovery factor").endswith("1.91")


def test_the_corrected_sharpe_is_the_one_of_lo_and_says_why_there_is_none() -> None:
    slow = np.repeat(np.random.default_rng(5).normal(0.002, 0.01, 40), 5).tolist()
    whole = table_of(stored(slow)).figures["Whole run"]
    assert whole[CORRECTED] == pytest.approx(lo_sharpe(np.array(slow), 365.0))
    assert abs(whole[CORRECTED]) < 0.8 * abs(whole[SHARPE])
    waves = (
        0.001 + 0.01 * np.sin(np.arange(280) * 2 * np.pi / 14)
    ).tolist()  # seven up, seven down
    assert "the bars after a move undo it" in table_of(stored(waves)).table
    assert "at most one bar in a year" in table_of(stored(slow, per_year=1.0)).table


def test_a_capture_counts_only_the_bars_the_script_kept(walk400) -> None:
    # The market doubles on 16 February, in the half month that the script leaves out.
    moved = walk400.copy()
    moved.loc[46:, ["open", "high", "low", "close"]] *= 2
    script = 'df["m"] = df["close"].rolling(50).mean()\ndf.dropna(inplace=True)\n' + HOLD
    whole = more_numbers(backtest(moved, script)).data["Whole run"]
    assert whole[CAPTURE["up"]] == pytest.approx(1.0, abs=0.05)
    assert whole[CAPTURE["down"]] == pytest.approx(1.0, abs=0.05)


def test_january_of_one_year_is_not_january_of_the_next() -> None:
    days = [int(pd.Timestamp(day).timestamp()) for day in ("2020-01-06", "2021-01-04")]
    market = pd.Series([0.10, -0.10], index=days)
    found = capture(market / 2, market)
    assert (found["up_months"], found["down_months"]) == (1, 1)


def test_a_result_whose_returns_have_no_times_is_one_sentence() -> None:
    result = {"ts": [], "returns": [0.1, -0.5], "trades": [], "capital": 1.0}
    assert table_of({"result_sha256": store_result(result)}).remarks == [MISSING]


def test_an_account_that_lost_all_is_drawn_without_a_warning() -> None:
    row = {"readings": {}, "result_sha256": None}
    result = {"ts": [0, 86400, 172800], "returns": [0.1, -0.5, -1.4], "trades": []}
    row["result_sha256"] = store_result({**result, "capital": 1.0, "bars_per_year": 365.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        found = module.table_of(row).figures["Whole run"]
    assert found[ULCER] < 100 and found[TAIL] is None
