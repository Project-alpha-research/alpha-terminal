"""The stored script and result of a run: what a report draws and a check reads.

Each case calls the engine, then reads the row, the files under the state folder and the report
page. Expected values are computed here from the engine's own answer with the rule written out,
never by the code under test.
"""

from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.engine import ENGINE_VERSION, run_store
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_result, load_script, store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.page import idea_document
from lse_terminal.backtest.contract import BacktestError

S = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}]'
PIN = "# run: AAPL 1d\n"
WALK = PIN + 'k = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
EQUITY_TITLE = "Equity line after costs"
NO_LINE = (
    "No equity line: this run was recorded before results were stored, "
    "or its stored result is damaged."
)


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def strict(text: str) -> dict:
    def refuse(token: str) -> None:
        raise AssertionError(f"{token} in a stored result")

    return json.loads(text, parse_constant=refuse)


def test_the_script_is_stored_as_given(f10, state: Path) -> None:  # 1
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    (row,) = read_rows()
    assert row["script_sha256"] == sha256((PIN + S).encode()).hexdigest()
    assert load_script(row["script_sha256"]) == PIN + S


def test_the_result_holds_the_per_bar_returns_and_the_trades(f10, state: Path) -> None:  # 2
    result = AlphaEngine().run(PIN + S, f10(), "T", "1d")
    (row,) = read_rows()
    stored = load_result(row["result_sha256"])
    equity = np.array([e for _, e in result.equity_curve])
    assert stored["schema"] == "AlphaResultV1"
    assert stored["returns"] == pytest.approx(np.diff(equity) / equity[:-1], rel=1e-12)
    assert stored["ts"] == [int(t) for t, _ in result.equity_curve][1:]
    assert len(stored["trades"]) == 2
    assert stored["trades"][0]["pnl"] == result.trades[0].pnl
    assert stored["capital"] == 100_000.0


def test_the_same_run_twice_stores_one_copy(f10, state: Path) -> None:  # 3
    engine = AlphaEngine()
    engine.run(PIN + S, f10(), "T", "1d")
    engine.run(PIN + S, f10(), "T", "1d")
    first, second = read_rows()
    assert first["script_sha256"] == second["script_sha256"]
    assert first["result_sha256"] == second["result_sha256"]
    assert len(list((state / "scripts").iterdir())) == 1
    assert len(list((state / "results").iterdir())) == 1


def test_the_bytes_of_a_result_file_do_not_depend_on_when_it_is_written(
    state: Path,
) -> None:  # 4
    payload = {"returns": [0.1, -0.2], "ts": [1, 2], "trades": [], "capital": 1.0}
    sha = store_result(payload)
    path = state / "results" / f"{sha}.json.gz"
    first = path.read_bytes()
    path.unlink()
    assert store_result(payload) == sha
    assert path.read_bytes() == first
    assert sha256(gzip.decompress(first)).hexdigest() == sha


def test_a_monte_carlo_stores_its_base_run(f10, state: Path) -> None:  # 5
    engine = AlphaEngine()
    engine.run(PIN + S, f10(), "T", "1d")
    engine.montecarlo(PIN + S, f10(), runs=20, seed=1)
    plain, carlo = read_rows()
    assert carlo["kind"] == "montecarlo"
    assert (
        load_result(carlo["result_sha256"])["returns"]
        == load_result(plain["result_sha256"])["returns"]
    )


def test_a_walk_forward_stores_its_best_variant(f10, state: Path) -> None:  # 6
    engine = AlphaEngine()
    answer = engine.walkforward(WALK, f10(), {"k": "1,2"}, folds=1, train=0.6)
    best = answer["alphaBestParams"].removeprefix("k=")
    engine.run(WALK, f10(), "T", "1d", {"params": {"k": int(best)}})
    walked, plain = read_rows()
    assert load_result(walked["result_sha256"])["returns"] == pytest.approx(
        load_result(plain["result_sha256"])["returns"], rel=1e-12
    )


def test_an_error_row_stores_the_script_and_no_result(f10, state: Path) -> None:  # 7
    with pytest.raises(BacktestError):
        AlphaEngine().run(PIN + "trades = [1/0]", f10(), "T", "1d")
    (row,) = read_rows()
    assert row["result_sha256"] is None
    assert load_script(row["script_sha256"]) == PIN + "trades = [1/0]"


def test_a_changed_byte_is_refused_in_plain_words(f10, state: Path) -> None:  # 8
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    sha = read_rows()[0]["result_sha256"]
    path = state / "results" / f"{sha}.json.gz"
    raw = bytearray(gzip.decompress(path.read_bytes()))
    raw[3] ^= 1
    path.write_bytes(gzip.compress(bytes(raw), mtime=0))
    with pytest.raises(RunStoreError, match=r"^The stored result .* is damaged or missing"):
        load_result(sha)
    with pytest.raises(RunStoreError, match="is damaged or missing"):
        load_script("0" * 64)


def test_a_store_that_fails_still_returns_the_result(
    f10, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # 9
    def broken(text: str) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(run_store, "store_script", broken)
    result = AlphaEngine().run(PIN + S, f10(), "T", "1d")
    assert result.stats["totalTrades"] == 2
    assert result.stats["alphaRunId"] == 0
    assert "Not recorded; not in the try count" in result.stats["alphaNotes"]
    assert "could not be stored" in result.stats["alphaNotes"]
    assert read_rows() == []


def ink_after_title(blocks: list[dict]) -> tuple[str, dict]:
    (ink,) = [b for b in blocks if b["type"] == "ink"]
    title = blocks[blocks.index(ink) - 1]
    return title["text"], ink


def test_the_report_draws_the_equity_line(f10, state: Path) -> None:  # 10
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    (row,) = read_rows()
    text, ink = ink_after_title(idea_document("AAPL 1d", [row]))
    assert text.startswith(EQUITY_TITLE)
    assert 2 <= len(ink["points"]) <= 200
    off = {**row, "costs": {**row["costs"], "on": False}}
    text, _ = ink_after_title(idea_document("AAPL 1d", [off]))
    assert text.startswith("Equity line, not after costs")


def test_a_row_without_a_stored_result_says_so(f10, state: Path) -> None:  # 11
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    (row,) = read_rows()
    old = {k: v for k, v in row.items() if k != "result_sha256"}
    blocks = idea_document("AAPL 1d", [old])
    assert NO_LINE in [b.get("text") for b in blocks]
    assert not [b for b in blocks if b["type"] == "ink"]
    gone = {**row, "result_sha256": "0" * 64}
    assert NO_LINE in [b.get("text") for b in idea_document("AAPL 1d", [gone])]


def test_the_row_names_the_engine_and_stores_finite_numbers(f10, state: Path) -> None:  # 12
    AlphaEngine().run(PIN + S, f10(), "T", "1d")
    (row,) = read_rows()
    assert row["engine_version"] == ENGINE_VERSION
    path = state / "results" / f"{row['result_sha256']}.json.gz"
    strict(gzip.decompress(path.read_bytes()).decode())
