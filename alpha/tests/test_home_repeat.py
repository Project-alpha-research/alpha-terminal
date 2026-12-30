"""The nightly repeat of one recorded test: `repeat_oldest`, its table and its sentence.

Each case records a run with the real engine, serves bars through the real app, and reads the
sentence and the stored table. The bars are those of `f10`: open 100 + i, close 101 + i.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import ENGINE_VERSION, clean, recording
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.home import repeat as repeat_module
from alpha_terminal.home.board import WIDGETS_DIR
from alpha_terminal.home.repeat import repeat_oldest
from alpha_terminal.launcher import build_app
from alpha_terminal.markets import bars as home_bars
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

HOLD = 'trades = [{"entry_i": 2, "exit_i": 7}]'
SAME = "Repeat check: run 1 gave the same figures"
LISTED = "Runs that gave other figures at their last repeat: "
PRICES = ["open", "high", "low", "close"]


class Served:
    """The `lse` provider: it sends the frame a test put in it, or the one of that market."""

    name = "lse"
    frame: pd.DataFrame

    def __init__(self) -> None:
        self.own: dict[str, pd.DataFrame] = {}
        self.gone = {"GONE"}

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **_kwargs: object) -> pd.DataFrame:
        if symbol in self.gone:
            raise ValueError("no such market")
        return self.own.get(symbol, self.frame).reset_index(drop=True)


@pytest.fixture
def served(state: Path, f10: Callable[..., pd.DataFrame]) -> Served:
    made = Served()
    made.frame = f10()
    return made


@pytest.fixture
def api(served: Served) -> TerminalApi:
    app = build_app()
    app.state.registry.register(served)
    return TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))


def record(frame: pd.DataFrame, script: str = HOLD, symbol: str = "AAA", **options: object) -> int:
    """Test the script as the owner does; the number of its run."""
    return AlphaEngine().run(script, frame, symbol, "1d", options).stats["alphaRunId"]


def repeat_all(api: TerminalApi) -> list[str]:
    return repeat_oldest(api, Pacer(sleep=lambda _s: None))


def repeat(api: TerminalApi) -> str:
    """The sentence of the repeat itself; the one other sentence allowed is the list of runs."""
    said, *more = repeat_all(api)
    assert len(more) <= 1
    assert all(sentence.startswith(LISTED) for sentence in more)
    return said


def rows_of(api: TerminalApi) -> list[dict]:
    return api.get("/api/data/alpha_repeat/rows")["rows"]


def row_of(api: TerminalApi) -> dict:
    (row,) = rows_of(api)
    return row


def corrected(frame: pd.DataFrame) -> pd.DataFrame:
    """The same bars after the source changed one old price, the exit price of `HOLD`."""
    return frame.assign(open=frame["open"].where(frame.index != 7, 109.0))


def test_an_unchanged_run_gives_the_same_figures_and_adds_no_ledger_row(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame)
    before = ledger_path().read_bytes()
    assert repeat(api) == SAME
    assert ledger_path().read_bytes() == before
    row = row_of(api)
    assert (row["run"], row["same"]) == (1, 1)


def test_only_the_bars_of_the_run_and_its_own_settings_are_used(
    served: Served, api: TerminalApi
) -> None:
    script = 'trades = [{"entry_i": params["n"], "exit_i": len(df) - 1}]'
    record(served.frame.iloc[:8], script, params={"n": 1}, commission_pct=0.5, capital=5000)
    served.frame.loc[8:, PRICES] *= 3  # later than the last bar of the run
    assert repeat(api) == SAME


def test_a_run_whose_first_bars_are_gone_gives_the_same_figures(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame)
    served.frame = served.frame.iloc[4:]  # the trade began on bar 2
    assert repeat(api) == SAME


def test_the_stored_first_bars_are_brought_to_the_scale_of_today(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame)
    served.frame = served.frame.iloc[4:].copy()
    served.frame[PRICES] /= 4  # a split since the run
    assert repeat(api) == SAME


def test_a_changed_past_bar_gives_both_values(served: Served, api: TerminalApi) -> None:
    # One unit bought at 102 and sold at 107 makes 5, and the last bar's exit price is changed by 2.
    script = 'trades = [{"entry_i": 2, "exit_i": 7, "qty": 1}]'
    record(served.frame, script, commission_pct=0)
    stored = read_rows()[0]["readings"]
    served.frame.loc[7, "open"] = 109.0
    said = repeat(api)
    row = row_of(api)
    assert (row["same"], row["figure"]) == (0, 1)
    digits = int(row["digits"])
    assert row["stored"] == pytest.approx(stored["sharpeRatio"], abs=10**-digits)
    assert row["now"] != row["stored"]
    assert said == (
        f"Repeat check: run 1 gave other figures (Sharpe {row['now']:.{digits}f}, "
        f"stored {row['stored']:.{digits}f}). The data or the engine changed."
    )


def test_the_first_figure_that_differs_is_named_also_when_it_is_not_defined(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    record(served.frame)
    (row,) = read_rows()
    row["readings"]["profitFactor"] = None  # the ledger keeps a value that is not finite as null
    monkeypatch.setattr(repeat_module, "read_rows", lambda: [row])
    assert "stored not defined)" in repeat(api)
    row["readings"]["totalTrades"] = 7
    assert "(trades 1, stored 7)" in repeat(api)


def test_the_status_widget_has_the_same_words_for_the_figures() -> None:
    words = json.dumps([words for _, words, _ in repeat_module.FIGURES])
    assert f"const FIGURES = {words};" in (WIDGETS_DIR / "status.js").read_text(encoding="utf-8")


def test_a_change_of_the_engine_is_named_as_the_reason(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recording, "ENGINE_VERSION", 7)
    record(served.frame)
    assert repeat(api) == SAME
    served.frame.loc[7, "open"] = 109.0
    said = repeat(api)
    assert said.endswith(f"The engine changed from version 7 to {ENGINE_VERSION}.")
    row = row_of(api)
    assert (row["stored_version"], row["version"]) == (7, ENGINE_VERSION)


def test_bars_of_closed_days_the_run_did_not_have_are_no_change(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "stock")
    served.frame["ts"] -= 2 * 86400  # from 2019-12-30: New Year's Day and a weekend are inside
    record(served.frame, 'trades = [{"entry_i": 0, "exit_i": 5}]')
    monkeypatch.setattr(clean, "lookup", lambda symbol: None)  # the terminal cannot say it today
    assert repeat(api) == SAME


def test_a_run_that_held_a_bar_on_a_closed_day_names_the_engine_as_the_reason(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "stock")
    served.frame["ts"] -= 2 * 86400  # from 2019-12-30, so bar 2 is New Year's Day
    with monkeypatch.context() as before:  # the engine as it was
        for module in (home_bars, clean):
            before.setattr(module, "closed_weekdays", lambda days: np.zeros(len(days), dtype=bool))
        before.setattr(recording, "ENGINE_VERSION", ENGINE_VERSION - 1)
        record(served.frame, 'trades = [{"entry_i": 0, "exit_i": 5}]')
    said = f"The engine changed from version {ENGINE_VERSION - 1} to {ENGINE_VERSION}."
    assert repeat(api).endswith(said)


@pytest.mark.parametrize("later", ["futures", None])
def test_a_market_that_trades_on_a_closed_day_keeps_it_in_the_repeat(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch, later: str | None
) -> None:
    served.frame = served.frame.drop([3, 4])  # no weekend, but New Year's Day
    monkeypatch.setattr(clean, "lookup", lambda symbol: "futures")
    record(served.frame, 'trades = [{"entry_i": 0, "exit_i": 5}]')
    monkeypatch.setattr(clean, "lookup", lambda symbol: later)
    assert repeat(api) == SAME


def test_the_run_repeated_longest_ago_is_next(served: Served, api: TerminalApi) -> None:
    for _ in range(3):
        record(served.frame)
    said = [repeat(api) for _ in range(5)]
    assert [sentence.split()[3] for sentence in said] == ["1", "2", "3", "1", "2"]


def test_a_repeat_that_fails_is_a_sentence_and_the_next_run_follows(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame, symbol="GONE")
    record(served.frame, "assert df.close[3] < 105; trades = []")
    record(served.frame)
    served.frame.loc[3, "close"] = 105.0
    gone, breaks, last = repeat(api), repeat(api), repeat(api)
    assert gone.startswith("Repeat check: run 1 could not be repeated. ")
    assert "no such market" in gone
    assert "run 2 could not be repeated" in breaks and "AssertionError" in breaks
    assert "run 3 gave" in last


def test_a_failed_repeat_leaves_no_older_answer_in_the_table(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame)
    record(served.frame, symbol="GONE")
    repeat(api)
    repeat(api)
    row = row_of(api)
    assert row["run"] == 2
    assert "same" not in row


def reason_of(row: dict) -> str | None:
    """The reason the row carries in the name of a column, as the status widget reads it."""
    names = [name for name in row if name.startswith("x_")]
    assert all(row[name] == 1 for name in names)
    return bytes.fromhex(names[0][2:]).decode() if names else None


def test_the_row_of_a_failed_repeat_carries_the_reason_until_the_next_repeat(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame, symbol="GONE")
    record(served.frame)
    said = repeat(api)
    reason = reason_of(row_of(api))
    assert "no such market" in reason
    assert said == f"Repeat check: run 1 could not be repeated. {reason}"
    repeat(api)
    assert row_of(api)["same"] == 1
    assert reason_of(row_of(api)) is None


def test_a_long_reason_is_cut_and_comes_back_whole_from_the_library(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame, f"assert df.close[3] < 105, '{'ü€' * 200}'; trades = []")
    served.frame.loc[3, "close"] = 105.0
    said = repeat(api)
    assert "ü€" * 200 in said
    reason = reason_of(row_of(api))
    assert len(reason) == 160
    assert reason.endswith("ü€...") or reason.endswith("€ü...")
    assert reason[:-3] in said


def test_bars_that_share_no_day_with_the_run_are_a_sentence(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame.iloc[:4], "trades = []")
    served.frame = served.frame.iloc[5:]
    assert "share no day" in repeat(api)


def test_only_a_plain_daily_test_on_lse_bars_is_repeated(
    served: Served, api: TerminalApi, tmp_path: Path
) -> None:
    frame = served.frame
    side = tmp_path / "side.csv"
    side.write_text("ts,value\n1577836800,4\n")
    engine = AlphaEngine()
    engine.run(HOLD, frame, "AAA", "1h")
    engine.run('data["side"]; trades = []', frame, "AAA", "1d", {}, {"side": str(side)})
    record(frame, alpha_data_source="My Data file 'AAA', a local file")
    record(frame, symbol="SPY_LONG")
    engine.montecarlo(HOLD, frame, 10, 1, {"permutations": 0})
    append_row({"kind": "setup_trade", "market": "AAA|1d", "labels": [], "costs": {}})
    assert repeat_oldest(api) == []
    number = record(frame, alpha_data_source="LSE market data (My Data has no dataset 'AAA')")
    assert f"run {number} gave the same figures" in repeat(api)


def test_a_run_on_another_market_than_its_script_names_is_repeated_on_its_own_market(
    served: Served, api: TerminalApi
) -> None:
    # The provider refuses GONE, so an answer proves that AAA was asked for.
    record(served.frame, f"# run: GONE 1d\n{HOLD}")
    assert repeat(api) == SAME


def test_the_market_the_script_names_is_used_when_the_call_named_none(
    served: Served, api: TerminalApi
) -> None:
    AlphaEngine().run(f"# run: AAA 1d\n{HOLD}", served.frame, "", "")
    assert repeat(api) == SAME


def test_the_bars_of_the_run_and_not_its_script_say_if_it_can_be_repeated(
    served: Served, api: TerminalApi
) -> None:
    AlphaEngine().run(f"# run: AAA 1d\n{HOLD}", served.frame, "AAA", "1h")
    record(served.frame, f"# run: AAA 1d\n{HOLD}", symbol="SPY_LONG")
    assert repeat_oldest(api) == []
    number = record(served.frame, f"# run: SPY_LONG 1h\n{HOLD}")
    assert f"run {number} gave the same figures" in repeat(api)


def test_nothing_recorded_and_a_damaged_ledger_repeat_nothing(
    served: Served, api: TerminalApi
) -> None:
    assert repeat_oldest(api) == []
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    assert repeat_oldest(api) == []


def test_a_damaged_list_of_repeats_starts_again(
    served: Served, api: TerminalApi, state: Path
) -> None:
    record(served.frame)
    (state / "repeats.json").write_text("[")
    assert repeat(api) == SAME


def test_a_changed_run_stays_in_sight_until_it_gives_its_stored_figures(
    served: Served, api: TerminalApi
) -> None:
    record(served.frame)
    record(served.frame, symbol="BBB")
    served.own["AAA"] = corrected(served.frame)
    assert repeat_all(api)[1:] == [f"{LISTED}1."]
    first = row_of(api)
    assert (first["run"], first["same"]) == (1, 0)

    assert repeat_all(api) == ["Repeat check: run 2 gave the same figures", f"{LISTED}1."]
    older, newest = rows_of(api)
    assert (older["run"], older["same"], newest["run"], newest["same"]) == (1, 0, 2, 1)
    shown = ("figure", "digits", "now", "stored", "version", "stored_version")
    assert [older[key] for key in shown] == [first[key] for key in shown]
    assert newest["time"] == first["time"]  # the day of today; the older row sits on a key

    repeat(api)
    assert (row_of(api)["run"], row_of(api)["same"]) == (1, 0)

    del served.own["AAA"]
    repeat(api)
    assert repeat_all(api) == [SAME]
    assert (row_of(api)["run"], row_of(api)["same"]) == (1, 1)


def test_the_five_changed_runs_repeated_last_are_shown_and_the_rest_counted(
    served: Served, api: TerminalApi
) -> None:
    for _ in range(7):
        record(served.frame)
    record(served.frame, symbol="BBB")
    served.own["AAA"] = corrected(served.frame)
    said = [repeat_all(api) for _ in range(8)][-1]
    rows = rows_of(api)
    assert [row["run"] for row in rows] == [3, 4, 5, 6, 7, 8]
    assert [row["same"] for row in rows] == [0, 0, 0, 0, 0, 1]
    assert {row["more"] for row in rows} == {2}
    assert said[1:] == [f"{LISTED}1, 2, 3, 4, 5, 6, 7."]


def test_a_repeat_that_could_not_run_changes_nothing_in_the_list(
    served: Served, api: TerminalApi
) -> None:
    for _ in range(6):
        record(served.frame)
    served.own["AAA"] = corrected(served.frame)
    for _ in range(6):
        repeat(api)
    served.gone.add("AAA")
    said = repeat_all(api)
    assert said[0].startswith("Repeat check: run 1 could not be repeated. ")
    assert said[1:] == [f"{LISTED}1, 2, 3, 4, 5, 6."]
    *older, newest = rows_of(api)
    # Run 1 has the oldest finding, so it is still the one left out.
    assert [row["run"] for row in older] == [2, 3, 4, 5, 6]
    assert (newest["run"], newest["same"], newest["more"]) == (1, None, 1)


def test_a_list_with_only_times_keeps_the_order_of_the_repeats(
    served: Served, api: TerminalApi, state: Path
) -> None:
    for _ in range(3):
        record(served.frame)
    times = {"1": "2026-12-03T06:00:00+00:00", "2": "2026-12-01T06:00:00+00:00"}
    times["3"] = "2026-12-02T06:00:00+00:00"
    (state / "repeats.json").write_text(json.dumps(times))
    said = [repeat(api) for _ in range(4)]
    assert [sentence.split()[3] for sentence in said] == ["2", "3", "1", "2"]


def test_a_finding_that_cannot_be_kept_is_said_and_still_shown(
    served: Served, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    record(served.frame)
    served.frame = corrected(served.frame)
    write = repeat_module.write_whole

    def full(path: Path, content: bytes) -> None:
        if b"stored" in content:
            raise OSError("no space left")
        write(path, content)

    monkeypatch.setattr(repeat_module, "write_whole", full)
    said = repeat_all(api)
    assert "run 1 gave other figures" in said[0]
    assert said[1].startswith("Repeat check: the finding on run 1 was not kept")
    assert "no space left" in said[1]
    assert row_of(api)["same"] == 0
