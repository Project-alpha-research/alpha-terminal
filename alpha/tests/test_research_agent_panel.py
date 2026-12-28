"""The research agent's judge with the real panel test, on made-up bars: nothing is faked here.

The other tests of the agent use a stand-in for `panel_test`, so only this file notices when the
panel test's arguments, its answer or the names of its readings change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.research import agent, agent_judge, bars_store, panel_stats
from alpha_terminal.research import agent_files as files

DAYS = pd.date_range("2022-01-01", periods=400)
MARKETS = [f"M{number:02d}" for number in range(25)]


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    steps = np.random.default_rng(5).normal(0, 0.01, (len(DAYS), len(MARKETS)))
    close = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=DAYS, columns=MARKETS)
    frames = dict.fromkeys(agent_judge.FIELDS, close)
    panel = bars_store.ResearchPanel(**frames, markets=(), missing=(), short=())
    monkeypatch.setattr(agent_judge, "load_panel", lambda asset_class: panel)
    asked = {"theme": "calm", "asset_class": "stock", "horizon": 5, "runs": 1, "rounds": 1}
    folder = files.new_job(asked)
    agent_judge.freeze(folder)
    return folder


def offer(job: Path, name: str, values: pd.DataFrame, lookahead: list[int], unsure: int) -> None:
    folder = job / "factors" / name
    asked = {"name": name, "lookahead": lookahead, "unsure": unsure}
    files.write_json(folder / "request.json", asked)
    (folder / "factor.py").write_text(f"code of {name}")
    values.to_parquet(folder / "values.parquet")


def test_each_factor_gets_a_real_reading_one_ledger_row_and_a_line(job):
    close = pd.read_parquet(job / "panel" / "close.parquet")
    offer(job, "past", close.pct_change(20), [5, 0, 0], 0)
    offer(job, "peek", close.shift(-6) / close - 1, [5, 5, 0], 0)
    offer(job, "noise", close.pct_change(3), [0, 0, 0], 5)
    assert agent_judge.main(["judge", str(job), "past", "peek", "noise"]) == 0
    found = {
        name: json.loads((job / "factors" / name / "reading.json").read_text())
        for name in ("past", "peek", "noise")
    }
    assert [row["options"]["name"] for row in read_rows()] == ["past", "peek", "noise"]
    assert all(reading["runId"] for reading in found.values())
    assert found["peek"]["readings"]["alphaPanelIcMean"] > 0.5
    assert "Look-ahead suspected" in found["peek"]["text"]
    assert "Look-ahead" not in found["past"]["text"]
    assert "Look-ahead could not be ruled out" in found["noise"]["text"]

    entry = {"round": 1, "hypothesis": "h", "why": "w", "names": list(found), "built_on": False}
    entry |= {"factors": list(found), "observations": "o", "next_idea": "n"}
    files.write_json(job / "rounds" / "0000.json", entry)
    lines = {
        line.split(", ")[1].split(":")[0]: line
        for line in agent.short_text(job).splitlines()
        if line.startswith("Round 1, ")
    }
    mean = found["peek"]["readings"]["alphaPanelIcMean"]
    assert f"rank correlation {mean:+.3f}" in lines["peek"]
    assert lines["peek"].endswith("Look-ahead suspected.")
    assert lines["noise"].endswith("Look-ahead could not be ruled out.")
    assert lines["past"].endswith("a year after costs.")


def judged_line(job: Path, name: str, values: pd.DataFrame) -> str:
    """The line of the short text for one factor that the real panel test has read."""
    offer(job, name, values, [5, 0, 0], 0)
    assert agent_judge.main(["judge", str(job), name]) == 0
    entry = {"round": 1, "hypothesis": "h", "why": "w", "names": [name], "built_on": False}
    entry |= {"factors": [name], "observations": "o", "next_idea": "n"}
    files.write_json(job / "rounds" / "0000.json", entry)
    text = agent.short_text(job)
    assert "Each recorded factor counted as one try." in text
    return next(line for line in text.splitlines() if line.startswith(f"Round 1, {name}: "))


def test_a_factor_the_ledger_could_not_take_says_so_in_the_short_text(job, monkeypatch):
    def broken(values: dict) -> dict:
        raise LedgerError("the disk is full")

    monkeypatch.setattr(looks, "append_row", broken)
    close = pd.read_parquet(job / "panel" / "close.parquet")
    line = judged_line(job, "past", close.pct_change(20))
    assert read_rows() == []
    assert "rank correlation" in line  # the reading itself is not withheld
    assert line.endswith("a year after costs. Not recorded; not counted as a try.")


def test_a_factor_without_usable_days_shows_no_figure(job):
    close = pd.read_parquet(job / "panel" / "close.parquet")
    line = judged_line(job, "empty", close * np.nan)
    assert line == "Round 1, empty: no usable days."
    kept = json.loads((job / "factors" / "empty" / "reading.json").read_text())
    assert "no reading was made" in kept["text"]


def test_a_yearly_figure_too_large_for_a_number_is_said_in_words(job, monkeypatch):
    monkeypatch.setattr(panel_stats, "annual_return", lambda *facts: float("inf"))
    close = pd.read_parquet(job / "panel" / "close.parquet")
    line = judged_line(job, "past", close.pct_change(20))
    assert line.endswith("top third minus all markets no yearly figure.")
