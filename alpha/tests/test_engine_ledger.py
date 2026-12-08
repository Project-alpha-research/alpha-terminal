"""The run ledger: every outside call of our engine writes one row, with a hashed copy of its data.

Each case calls the engine (or the HTTP routes) and reads back through `read_rows()` and the files
under the state folder. The expected hash is computed here from the frame, with the rule written
out in the test, so the engine's own hashing never grades itself.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import filelock
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import paths
from alpha_terminal.engine import ledger
from alpha_terminal.engine.ledger import LedgerError, append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from fastapi.testclient import TestClient
from lse_terminal.backtest.contract import BacktestError, run_pin_hash
from lse_terminal.engine.server import create_app

S = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}]'
WALK = 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
NOT_RECORDED = "Not recorded; not in the try count"


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def csv_sha(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    ).hexdigest()


def strict_rows(path: Path) -> list[dict]:
    def refuse(token: str) -> None:
        raise AssertionError(f"{token} in the ledger")

    return [json.loads(line, parse_constant=refuse) for line in path.read_text().splitlines()]


def test_a_run_writes_one_row(f10, state: Path) -> None:
    result = AlphaEngine().run("# run: AAPL 1d\n" + S, f10(), "T", "1d")
    (row,) = read_rows()
    assert row["schema"] == "AlphaRunV1"
    assert (row["run_index"], row["kind"], row["source"]) == (1, "run", "engine")
    assert row["script_hash"] == run_pin_hash(S)
    assert row["pin"] == {"symbol": "AAPL", "timeframe": "1d"}
    assert row["market"] == "AAPL|1d"
    assert (row["bar_count"], row["variants"], row["labels"], row["family"]) == (10, 1, [], None)
    assert result.stats["alphaRunId"] == 1
    assert result.stats["alphaScriptHash"] == row["script_hash"]
    assert result.stats["alphaDataHash"] == row["data"][0]["sha256"][:16]
    assert row["readings"]["alphaScriptHash"] == row["script_hash"]
    assert "alphaRunId" not in row["readings"]
    assert row["readings"]["totalTrades"] == 2
    assert row["costs"]["on"] is True
    equity = np.array([e for _, e in result.equity_curve])
    bar_returns = np.diff(equity) / equity[:-1]
    expected = bar_returns.mean() / bar_returns.std(ddof=1)
    assert row["variant_sharpes"] == [pytest.approx(expected, rel=1e-9)]


def test_the_row_names_a_market_from_the_pin_or_the_arguments(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "btc", "1h")
    engine.run(S, f10(), "", "")
    assert [r["market"] for r in read_rows()] == ["BTC|1h", "UNKNOWN|"]


def test_the_data_copy_is_stored_under_its_hash(f10, state: Path) -> None:
    AlphaEngine().run("# run: AAPL 1d\n" + S, f10(), "T", "1d")
    entry = read_rows()[0]["data"][0]
    expected = csv_sha(f10())
    assert entry == {
        "name": "candles",
        "sha256": expected,
        "rows": 10,
        "first_ts": 1577836800,
        "last_ts": 1577836800 + 9 * 86400,
    }
    stored = state / "data" / f"{expected}.csv.gz"
    assert hashlib.sha256(gzip.decompress(stored.read_bytes())).hexdigest() == expected


def test_the_same_data_is_stored_once(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "T", "1d")
    engine.run(S, f10(), "T", "1d")
    assert [r["run_index"] for r in read_rows()] == [1, 2]
    assert len(list((state / "data").iterdir())) == 1


def test_changed_history_changes_the_hash(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "T", "1d")
    engine.run(S, f10(bar9={"close": 150.0}), "T", "1d")
    first, second = (r["data"][0]["sha256"] for r in read_rows())
    assert first != second


def test_the_copy_is_what_the_script_saw_not_what_it_left(f10, state: Path) -> None:
    AlphaEngine().run('df["close"] = 1.0\ntrades = []', f10(), "T", "1d")
    assert read_rows()[0]["data"][0]["sha256"] == csv_sha(f10())


def test_the_copy_is_the_windowed_frame(f10, state: Path) -> None:
    script = 'trades = [{"entry_i": 0, "exit_i": 3}]'
    AlphaEngine().run(script, f10(), "T", "1d", {"from": 1577836800 + 2 * 86400})
    row = read_rows()[0]
    assert row["bar_count"] == 8
    assert row["data"][0]["rows"] == 8
    assert row["options"] == {"from": 1577836800 + 2 * 86400}


def test_montecarlo_writes_one_row(f10, state: Path) -> None:
    result = AlphaEngine().montecarlo(S, f10(), runs=20, seed=1)
    (row,) = read_rows()
    assert (row["kind"], row["variants"]) == ("montecarlo", 1)
    assert result["alphaRunId"] == 1
    assert row["options"] == {"runs": 20, "seed": 1}
    assert len(row["variant_sharpes"]) == 1


def test_a_walkforward_writes_one_row_with_its_variants_as_trials(f10, state: Path) -> None:
    # Variant k=1 holds the whole window and k=2 never trades, so its Sharpe is 0.
    hold = (
        'k = int(params.get("k", 1))\n'
        'trades = [{"entry_i": 0, "exit_i": len(df) - 1}] if k == 1 else []'
    )
    result = AlphaEngine().walkforward(hold, f10(), {"k": "1,2"}, folds=1, train=0.6)
    (row,) = read_rows()
    equity = np.array([e for _, e in AlphaEngine().run(hold, f10(), "T", "1d").equity_curve])
    bar_returns = np.diff(equity) / equity[:-1]
    s1 = bar_returns.mean() / bar_returns.std(ddof=1)
    assert (row["kind"], row["variants"]) == ("walkforward", 2)
    assert row["variant_sharpes"] == [pytest.approx(s1, rel=1e-9), 0.0]
    assert row["options"]["params"] == {"k": "1,2"}
    assert (row["options"]["folds"], row["options"]["train"]) == (1, 0.6)
    assert result["alphaRunId"] == 1


def test_a_failed_run_writes_an_error_row_and_raises(f10, state: Path) -> None:
    with pytest.raises(BacktestError, match="ZeroDivisionError") as raised:
        AlphaEngine().run("trades = [1/0]", f10(), "T", "1d")
    assert NOT_RECORDED not in str(raised.value)
    (row,) = read_rows()
    assert row["labels"] == ["error"]
    assert (row["variants"], row["variant_sharpes"]) == (0, [])
    assert "ZeroDivisionError" in row["error"]
    assert row["data"][0]["name"] == "candles"


def test_an_error_before_any_data_still_writes_a_row(state: Path) -> None:
    with pytest.raises(BacktestError, match="no candles"):
        AlphaEngine().run(S, pd.DataFrame(), "T", "1d")
    (row,) = read_rows()
    assert row["labels"] == ["error"]
    assert row["data"] == []
    assert row["bar_count"] == 0


def test_a_failed_montecarlo_and_walkforward_write_one_error_row_each(f10, state: Path) -> None:
    engine = AlphaEngine()
    with pytest.raises(BacktestError):
        engine.montecarlo("trades = []", f10(), runs=20, seed=1)  # no closed trades to resample
    with pytest.raises(BacktestError):
        engine.walkforward("trades = [1/0]", f10(), {"k": "1,2"}, folds=2)
    rows = read_rows()
    assert [(r["kind"], r["labels"], r["variants"]) for r in rows] == [
        ("montecarlo", ["error"], 0),
        ("walkforward", ["error"], 0),
    ]


def side_file(tmp_path: Path, columns: dict) -> dict:
    path = tmp_path / "side.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return {"SIDE": str(path)}


def test_a_side_dataset_is_recorded_after_the_candles(tmp_path: Path, f10, state: Path) -> None:
    times = [(1577836800 + i * 86400) * 1000 for i in range(10)]
    files = side_file(tmp_path, {"time": times, "value": list(range(10))})
    script = 'x = data["SIDE"]\n' + S
    AlphaEngine().run(script, f10(), "T", "1d", data_files=files)
    names = [d["name"] for d in read_rows()[0]["data"]]
    assert names == ["candles", "SIDE"]
    side = read_rows()[0]["data"][1]
    assert (side["rows"], side["first_ts"], side["last_ts"]) == (
        10,
        1577836800,
        1577836800 + 9 * 86400,
    )
    assert len(list((state / "data").iterdir())) == 2


def test_a_side_dataset_without_time_has_no_first_or_last(tmp_path: Path, f10, state: Path) -> None:
    files = side_file(tmp_path, {"value": [1.0, 2.0]})
    AlphaEngine().run('x = data["SIDE"]\n' + S, f10(), "T", "1d", data_files=files)
    side = read_rows()[0]["data"][1]
    assert (side["name"], side["rows"], side["first_ts"], side["last_ts"]) == (
        "SIDE",
        2,
        None,
        None,
    )


def test_a_side_dataset_the_script_edits_is_recorded_as_it_was_read(
    tmp_path: Path, f10, state: Path
) -> None:
    times = [1577836800 + i * 86400 for i in range(3)]
    files = side_file(tmp_path, {"ts": times, "value": [1.0, 2.0, 3.0]})
    plain = 'x = data["SIDE"]\n' + S
    edit = 'import pandas as pd\nx = data["SIDE"]\nx["ts"] = pd.to_datetime(x["ts"], unit="s")\n'
    edited = edit + S
    engine = AlphaEngine()
    engine.run(plain, f10(), "T", "1d", data_files=files)
    result = engine.run(edited, f10(), "T", "1d", data_files=files)
    first, second = (r["data"][1] for r in read_rows())
    assert result.stats["alphaRunId"] == 2
    assert second["sha256"] == first["sha256"]
    assert (second["first_ts"], second["last_ts"]) == (times[0], times[-1])


@pytest.mark.parametrize(
    ("ts", "last"),
    [(["2020-01-01", "2020-01-02"], None), (["", "1577923200"], 1577923200)],
    ids=["dates-as-text", "empty-first"],
)
def test_a_side_dataset_with_an_unreadable_time_is_still_recorded(
    tmp_path: Path, f10, state: Path, ts: list, last: int | None
) -> None:
    files = side_file(tmp_path, {"ts": ts, "value": [1.0, 2.0]})
    result = AlphaEngine().run('x = data["SIDE"]\n' + S, f10(), "T", "1d", data_files=files)
    side = read_rows()[0]["data"][1]
    assert result.stats["alphaRunId"] == 1
    assert (side["name"], side["rows"], side["first_ts"], side["last_ts"]) == (
        "SIDE",
        2,
        None,
        last,
    )


def test_a_side_dataset_the_script_does_not_read_is_not_recorded(
    tmp_path: Path, f10, state: Path
) -> None:
    files = side_file(tmp_path, {"value": [1.0, 2.0]})
    AlphaEngine().run(S, f10(), "T", "1d", data_files=files)
    assert [d["name"] for d in read_rows()[0]["data"]] == ["candles"]


def test_explicit_zero_commission_is_labelled_costs_off(f10, state: Path) -> None:
    AlphaEngine().run(S, f10(), "T", "1d", {"commission_pct": 0})
    row = read_rows()[0]
    assert "costs-off" in row["labels"]
    assert row["costs"]["on"] is False
    assert row["costs"]["from"] == "caller"
    assert row["options"] == {"commission_pct": 0}


def test_fills_outside_the_bar_are_labelled(f10, state: Path) -> None:
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5, "entry": 500.0}]', f10(), "T", "1d")
    assert "fills-outside-bar" in read_rows()[0]["labels"]


def test_a_walkforward_with_one_outside_fill_in_a_fold_is_labelled(f10, state: Path) -> None:
    script = 'trades = [{"entry_i": 0, "exit_i": int(params.get("k", 1)), "entry": 500.0}]'
    AlphaEngine().walkforward(script, f10(), {"k": "1,2"}, folds=1, train=0.6)
    assert "fills-outside-bar" in read_rows()[0]["labels"]


def test_eight_threads_write_eight_rows(f10, state: Path) -> None:
    engine = AlphaEngine()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: engine.run(S, f10(), "T", "1d"), range(8)))
    lines = ledger_path().read_text().splitlines()
    assert len(lines) == 8
    assert sorted(json.loads(line)["run_index"] for line in lines) == list(range(1, 9))


def test_a_damaged_ledger_still_returns_the_result_and_says_so(f10, state: Path) -> None:
    append_row({"kind": "run"})
    with ledger_path().open("ab") as fh:
        fh.write(b"not json\n")
    result = AlphaEngine().run(S, f10(), "T", "1d")
    assert result.stats["totalTrades"] == 2
    assert result.stats["alphaRunId"] == 0
    assert result.stats["alphaNotes"].startswith(f"{NOT_RECORDED}. The run ledger could not be")
    assert "is damaged at line 2" in result.stats["alphaNotes"]
    assert len(ledger_path().read_text().splitlines()) == 2


def test_a_ledger_that_is_fixed_records_again(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "T", "1d")
    ledger_path().write_text("not json\n")
    assert engine.run(S, f10(), "T", "1d").stats["alphaRunId"] == 0
    ledger_path().unlink()
    assert engine.run(S, f10(), "T", "1d").stats["alphaRunId"] == 1


def test_without_an_override_the_ledger_is_under_the_config_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "cfg"))
    assert "ALPHA_TERMINAL_STATE_DIR" not in os.environ
    assert ledger_path() == tmp_path / "cfg" / "alpha" / "ledger" / "runs.jsonl"


def test_an_empty_override_counts_as_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", "")
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "cfg"))
    assert paths.state_dir() == tmp_path / "cfg" / "alpha"


def test_the_routes_write_one_row_each(tmp_path: Path, state: Path) -> None:
    http = TestClient(create_app(), base_url="http://127.0.0.1")
    body = {
        "provider": "demo",
        "symbol": "DEMO:BTC",
        "timeframe": "1h",
        "script": S,
        "options": {},
    }
    assert http.post("/api/backtest", json=body).status_code == 200
    assert http.post("/api/backtest/montecarlo", json=body).status_code == 200
    walk = {**body, "script": WALK, "params": {"k": "1,2"}}
    assert http.post("/api/backtest/walkforward", json=walk).status_code == 200
    rows = read_rows()
    assert [r["kind"] for r in rows] == ["run", "montecarlo", "walkforward"]
    assert [(r["symbol"], r["timeframe"]) for r in rows] == [("DEMO:BTC", "1h"), ("", ""), ("", "")]
    strict_rows(ledger_path())


def test_a_test_that_sets_nothing_never_sees_the_real_state_folder(tmp_path: Path) -> None:
    # No `state` fixture here: this is what conftest leaves, also when the shell had the name set.
    assert "ALPHA_TERMINAL_STATE_DIR" not in os.environ
    assert ledger_path().is_relative_to(tmp_path / "config")


def test_no_row_holds_nan_or_infinity(f10, state: Path) -> None:
    engine = AlphaEngine()
    engine.run(S, f10(), "T", "1d")
    engine.run("trades = []", f10(), "T", "1d")  # no trades: undefined statistics
    with pytest.raises(BacktestError):
        engine.run("trades = [1/0]", f10(), "T", "1d")
    append_row({"x": float("nan"), "y": [float("inf"), 1.5], "z": {"a": float("-inf")}})
    rows = strict_rows(ledger_path())
    assert len(rows) == 4
    assert (rows[3]["x"], rows[3]["y"], rows[3]["z"]) == (None, [None, 1.5], {"a": None})


def test_a_ledger_that_cannot_be_written_never_blocks_a_result(f10, state: Path) -> None:
    state.mkdir(parents=True)
    (state / "ledger").write_text("a file where the folder should be")
    engine = AlphaEngine()
    run = engine.run(S, f10(), "T", "1d")
    carlo = engine.montecarlo(S, f10(), runs=20, seed=1)
    for stats in (run.stats, carlo):
        assert stats["alphaRunId"] == 0
        assert NOT_RECORDED in stats["alphaNotes"]
    with pytest.raises(BacktestError, match="ZeroDivisionError") as raised:
        engine.run("trades = [1/0]", f10(), "T", "1d")
    assert "Not recorded" not in str(raised.value)


def test_reading_a_ledger_that_cannot_be_used_says_so(state: Path) -> None:
    state.mkdir(parents=True)
    (state / "ledger").write_text("a file")
    with pytest.raises(LedgerError, match="cannot be used"):
        read_rows()


def test_a_missing_ledger_reads_as_empty(state: Path) -> None:
    assert read_rows() == []


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('{"schema":"AlphaRunV1","run_index":1}', "newline"),
        ("[1]\n", "object"),
        ('{"schema":"Other","run_index":1}\n', "schema"),
        ('{"schema":"AlphaRunV1","run_index":2}\n', "run_index"),
    ],
)
def test_each_kind_of_damage_names_its_line(text: str, reason: str, state: Path) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text(text)
    with pytest.raises(LedgerError, match=f"is damaged at line 1: .*{reason}"):
        append_row({})
    assert ledger_path().read_text() == text


def test_a_lock_that_stays_held_is_reported(monkeypatch: pytest.MonkeyPatch, state: Path) -> None:
    monkeypatch.setattr(ledger, "LOCK_TIMEOUT", 0.2)
    ledger_path().parent.mkdir(parents=True)
    held = "held by another program for more than 30 seconds"
    with filelock.FileLock(str(ledger_path()) + ".lock"), pytest.raises(LedgerError, match=held):
        append_row({})
