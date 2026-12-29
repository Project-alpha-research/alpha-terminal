"""A recorded run opened again: the rerun equals the original, nothing is fetched or recorded.

Each case makes one real run through our engine on the seeded bars of `walk400` and reads it back.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.accounting import account
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import (
    RecordedError,
    find_row,
    load_run,
    raw_trades,
    record_look,
    rerun,
    sizes_used,
)
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks

SCRIPT = """# run: TEST 1d
hold = int(params.get("hold", 5))
trades = [{"entry_i": i, "exit_i": i + hold} for i in range(20, len(df) - hold, 25)]
"""
OPTIONS = {"params": {"hold": 7}, "commission_pct": 0.2, "capital": 5000.0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def backtest(frame: pd.DataFrame, script: str = SCRIPT, **kwargs):
    return AlphaEngine().run(script, frame, "TEST", "1d", dict(OPTIONS), **kwargs)


def test_a_rerun_equals_the_run_and_writes_no_row(walk400) -> None:
    original = backtest(walk400)
    before = ledger_path().read_bytes()
    rec = load_run(1)
    again = rerun(rec)
    np.testing.assert_allclose(again.equity, [e for _, e in original.equity_curve], rtol=1e-12)
    np.testing.assert_allclose(again.returns, rec.result["returns"], rtol=0, atol=1e-12)
    assert [t.pnl for t in again.trades] == pytest.approx([t.pnl for t in original.trades])
    assert (rec.market, rec.params, rec.capital, rec.cost_pct) == (
        ("TEST", "1d"),
        {"hold": 7},
        5000.0,
        0.2,
    )
    assert ledger_path().read_bytes() == before


def test_the_dates_of_the_run_are_kept_and_another_setting_or_cost_is_used(walk400) -> None:
    day = "2010-07-01"
    AlphaEngine().run(SCRIPT, walk400, "TEST", "1d", {**OPTIONS, "from": day})
    rec = load_run(1)
    assert pd.to_datetime(rec.bars["ts"].iloc[0], unit="s") == pd.Timestamp(day)
    assert {t.bars_held for t in rerun(rec, params={"hold": 3}).trades} == {3}
    assert rerun(rec, cost_pct=0.0).equity[-1] > rerun(rec).equity[-1]


def test_raw_trades_have_no_size_yet(walk400) -> None:
    backtest(walk400)
    trades, bars = raw_trades(load_run(1))
    assert len(trades) == 15 and all(np.isnan(t.qty) and t.pnl == 0.0 for t in trades)
    assert len(bars) == 400


def test_trades_of_a_script_that_drops_rows_come_with_the_bars_they_count(walk400) -> None:
    script = (
        'df["m"] = df.close.rolling(20).mean()\ndf.dropna(inplace=True)\n'
        'trades = [{"entry_i": 0, "exit_i": 10}]'
    )
    original = backtest(walk400, script)
    rec = load_run(1)
    trades, bars = raw_trades(rec)
    assert (len(rec.bars), len(bars)) == (400, 381)
    assert bars["ts"].iloc[trades[0]._entry_i] == trades[0].entry_ts == rec.bars["ts"].iloc[19]
    booked = account(trades, bars, rec.capital, rec.cost_pct / 100)
    assert booked.final_equity == pytest.approx(original.final_equity)
    assert list(rerun(rec).ts) == [t for t, _ in original.equity_curve]


def test_a_side_dataset_is_read_from_its_stored_copy(walk400, tmp_path: Path) -> None:
    path = tmp_path / "side.csv"
    pd.DataFrame({"time": walk400["ts"] * 1000, "value": np.arange(400.0)}).to_csv(
        path, index=False
    )
    script = 'v = data["SIDE"]["value"]\ntrades = [{"entry_i": 5, "exit_i": int(v[9])}]'
    backtest(walk400, script, data_files={"SIDE": str(path)})
    path.unlink()
    assert [t.bars_held for t in rerun(load_run(1)).trades] == [4]


def test_the_bars_equal_the_fed_frame_bit_for_bit(walk400, tmp_path: Path) -> None:
    fed = tmp_path / "fed.pkl"
    backtest(walk400, f"df.to_pickle({str(fed)!r})\ntrades = []")
    want, bars = pd.read_pickle(fed), load_run(1).bars
    assert max(len(repr(price).replace(".", "")) for price in want["close"].tolist()) >= 17
    assert list(bars.columns) == list(want.columns)
    for name in ("ts", "open", "high", "low", "close"):
        assert bars[name].dtype == want[name].dtype
        assert bars[name].to_numpy().tobytes() == want[name].to_numpy().tobytes(), name
    # The copy holds no column types: a volume of whole numbers comes back as integers.
    assert (bars["volume"] == want["volume"]).all()


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_a_damaged_side_copy_is_one_plain_sentence(
    walk400, tmp_path: Path, state: Path, damage: str
) -> None:
    path = tmp_path / "side.csv"
    path.write_text("ts,value\n1,2\n")
    script = 'v = data["SIDE"]["value"]\ntrades = [{"entry_i": 5, "exit_i": 9}]'
    backtest(walk400, script, data_files={"SIDE": str(path)})
    (sha,) = [d["sha256"] for d in read_rows()[0]["data"] if d["name"] == "SIDE"]
    copy = state / "data" / f"{sha}.csv.gz"
    if damage == "changed":
        copy.write_bytes(gzip.compress(b"ts,value\n1,3\n"))
    else:
        copy.unlink()
    with pytest.raises(RecordedError, match=f"^The stored data {sha[:12]} is damaged or missing"):
        load_run(1)


# `mtime`: the bytes are in the test's name, and parallel workers must all collect the same name.
@pytest.mark.parametrize("payload", [b"not a copy", gzip.compress(b"ts,open\n1,2\n", mtime=0)])
def test_a_damaged_bars_copy_is_one_plain_sentence(walk400, state: Path, payload: bytes) -> None:
    backtest(walk400)
    (copy,) = (state / "data").iterdir()
    copy.write_bytes(payload)
    with pytest.raises(RecordedError) as caught:
        load_run(1)
    assert str(caught.value) == (
        "The stored bars of run 1 are missing or damaged. "
        "Run the test again, then use the new run's number."
    )


def test_a_script_that_does_not_finish_is_one_plain_sentence(walk400) -> None:
    backtest(walk400, "if len(df) < 300:\n    raise SystemExit('too short')\ntrades = []")
    rec = load_run(1)
    with pytest.raises(RecordedError, match="did not finish: too short"):
        rerun(rec, bars=rec.bars.iloc[:100])


def test_what_cannot_be_looked_at_says_why(walk400, state: Path) -> None:
    with pytest.raises(RecordedError, match="No run is recorded yet"):
        load_run(1)
    AlphaEngine().walkforward(SCRIPT, walk400, {"hold": "3,5"}, folds=2, options={})
    with pytest.raises(RecordedError, match="This run tried many settings"):
        load_run(1)
    with pytest.raises(RecordedError, match="There is no run 2. The newest run is 1."):
        load_run(2)
    backtest(walk400)
    record_look(load_run(2).row, "test", {})
    with pytest.raises(RecordedError, match="Run 3 is not a backtest"):
        load_run(3)
    copy = next((state / "data").glob("*.csv.gz"))
    copy.write_bytes(b"not a copy")
    with pytest.raises(RecordedError, match="missing or damaged"):
        load_run(2)


def test_a_look_writes_one_row_with_its_tries(walk400) -> None:
    backtest(walk400)
    row = load_run(1).row
    assert "adds no try" in record_look(row, "costs", {"account": 5000})
    assert "adds 2 tries" in record_look(row, "settings", {"n": 2}, variants=2, sharpes=[0.1, 0.2])
    record_look(row, "settings", {"n": 2}, variants=2, sharpes=[0.1, 0.2])
    rows = read_rows()
    assert [r["kind"] for r in rows] == ["run", "look", "look", "look"]
    assert rows[1]["look_key"] != rows[2]["look_key"] == rows[3]["look_key"]
    # The run itself is one try and the two settings are two; the same look again adds none.
    assert earlier_looks(rows, "TEST|1d", "none")[0] == 3


def test_an_equal_look_says_that_it_adds_no_try() -> None:
    row = {"run_index": 1, "market": "TEST|1d", "look_key": "run", "labels": []}
    said, tries = [], []
    for n in (1, 1, 2, 2):
        said.append(record_look(row, "settings", {"n": n}, variants=4))
        tries.append(earlier_looks(read_rows(), "TEST|1d", "none")[0])
    assert said == [
        "Recorded as run 1; it adds 4 tries on this market.",
        "Recorded as run 2; the same look was made before, so it adds no try.",
        "Recorded as run 3; it adds 4 tries on this market.",
        "Recorded as run 4; the same look was made before, so it adds no try.",
    ]
    assert tries == [4, 4, 8, 8]
    assert [r["variants"] for r in read_rows()] == [4, 4, 4, 4]
    other = record_look({**row, "market": "OTHER|1d"}, "settings", {"n": 1}, variants=4)
    assert "adds 4 tries" in other
    for _ in range(2):
        said = record_look(row, "costs", {})
        assert said.endswith("; it adds no try, because it chooses nothing.")


def test_a_ledger_that_cannot_be_written_is_said_and_never_raised(walk400) -> None:
    backtest(walk400)
    row = load_run(1).row
    ledger_path().write_text("damaged")
    assert record_look(row, "costs", {}).startswith("Not recorded; not in the try count.")


def test_the_sizes_used_are_read_from_the_stored_trades(walk400) -> None:
    backtest(walk400)
    assert sizes_used(load_run(1).result) == pytest.approx(np.ones(15), rel=1e-9)
    # Half of the closed equity each time, two trades open at once from the second one on.
    half = (
        "trades = [{'entry_i': i, 'exit_i': i + 30, 'qty': 0.5 * 5000 / df.open[i]} "
        "for i in (10, 20)]"
    )
    backtest(walk400, half)
    assert sizes_used(load_run(2).result) == pytest.approx([0.5, 0.5], rel=1e-9)
    # A trade that ended on the bar where the next one starts is closed equity already.
    backtest(
        walk400,
        "trades = [{'entry_i': 10, 'exit_i': 20, 'qty': 25.0}, {'entry_i': 20, 'exit_i': 30}]",
    )
    result = load_run(3).result
    assert sizes_used(result)[1] == pytest.approx(1.0, rel=1e-9)


def test_a_doubt_about_the_run_is_repeated_in_its_first_line(walk400, lookahead_scripts) -> None:
    backtest(walk400)
    assert load_run(1).headline().endswith("commission 0.20% a side.")
    backtest(walk400, lookahead_scripts["SHIFT"])
    assert "Look-ahead suspected in this run" in load_run(2).headline()


def test_a_run_number_is_read_in_any_form(walk400) -> None:
    backtest(walk400)
    backtest(walk400)
    for given in (2, "2", 2.0, np.int64(2), np.float64(2)):
        assert find_row(given)["run_index"] == 2, repr(given)
        assert load_run(given).run == 2
    for given in (2.5, True, "two", None, "", "2.0", float("nan"), float("inf")):
        with pytest.raises(RecordedError) as caught:
            find_row(given)
        assert str(caught.value) == "run= takes the number of a run, such as 2.", repr(given)
    for given in (99, "99", 99.0):
        with pytest.raises(RecordedError, match=r"^There is no run 99\. The newest run is 2\.$"):
            find_row(given)
