"""Ledger rows for values that are awkward to record: side data read in a thread, odd options.

Kept apart from `test_engine_ledger.py` to keep that file under its size guide. The rule under test
is that nothing about recording withholds a result.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine

S = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}]'


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def test_a_script_that_reads_side_data_in_a_thread_is_still_recorded(
    tmp_path: Path, f10, state: Path
) -> None:
    side = tmp_path / "side.csv"
    pd.DataFrame({"value": [1.0, 2.0]}).to_csv(side, index=False)
    script = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        'with ThreadPoolExecutor(1) as pool:\n    x = pool.submit(lambda: data["SIDE"]).result()\n'
    ) + S
    result = AlphaEngine().run(script, f10(), "T", "1d", data_files={"SIDE": str(side)})
    assert result.stats["alphaRunId"] == 1
    assert [d["name"] for d in read_rows()[0]["data"]] == ["candles", "SIDE"]


@pytest.mark.parametrize("when", [datetime.date(2020, 1, 1), pd.Timestamp("2020-01-01")])
def test_an_option_json_cannot_hold_is_written_as_text(f10, state: Path, when: object) -> None:
    result = AlphaEngine().run(S, f10(), "T", "1d", {"from": when})
    assert result.stats["alphaRunId"] == 1
    assert read_rows()[0]["options"]["from"].startswith("2020-01-01")
