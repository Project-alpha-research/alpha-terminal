"""Ledger rows for values that are awkward to record: side data read in a thread, odd options.

Kept apart from `test_engine_ledger.py`, which is already long. The rule under test is that nothing
about recording withholds a result.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import LedgerError, read_rows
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


def test_a_state_folder_that_cannot_be_read_is_a_ledger_error(state: Path) -> None:
    state.mkdir()
    state.chmod(0o000)
    try:
        if os.access(state, os.R_OK | os.X_OK):
            pytest.skip("this account ignores folder permissions")
        with pytest.raises(LedgerError, match="cannot be used"):
            read_rows()
    finally:
        state.chmod(0o700)


def test_a_side_frame_read_many_times_is_copied_once(tmp_path: Path, f10, state: Path) -> None:
    side = tmp_path / "side.csv"
    pd.DataFrame({"value": [1.0, 2.0]}).to_csv(side, index=False)
    copies = []
    original = pd.DataFrame.copy

    def counting_copy(self, *args, **kwargs):
        copies.append(len(self))
        return original(self, *args, **kwargs)

    script = 'for _ in range(50):\n    data["SIDE"]\n' + S
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pd.DataFrame, "copy", counting_copy)
        AlphaEngine().run(script, f10(), "T", "1d", data_files={"SIDE": str(side)})
    assert copies.count(2) == 1
