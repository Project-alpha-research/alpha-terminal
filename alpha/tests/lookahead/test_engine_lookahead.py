"""Planted look-ahead: a script that reads the future must be flagged, and a clean one must not.

Each case runs the engine on 400 seeded bars with no commission and reads the answer a user sees
and, for the label, the ledger row. The scripts come from the `lookahead_scripts` fixture.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.runner import TEMPLATE

OPTIONS = {"commission_pct": 0}


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def run(script: str, frame) -> dict:
    return AlphaEngine().run(script, frame, "T", "1d", dict(OPTIONS)).stats


def test_a_clean_moving_average_script_is_not_flagged(walk400, lookahead_scripts) -> None:
    stats = run(lookahead_scripts["CLEAN"], walk400)
    assert stats["alphaLookaheadChecked"] == 8
    assert stats["alphaLookaheadFlags"] == 0
    assert stats["alphaLookaheadFirstBar"] == ""
    assert "Look-ahead suspected" not in stats["alphaNotes"]


def test_their_starter_template_is_not_flagged(walk400) -> None:
    assert run(TEMPLATE, walk400)["alphaLookaheadFlags"] == 0


def test_a_script_that_reads_the_next_bar_is_flagged_and_labelled(
    walk400, lookahead_scripts
) -> None:
    stats = run(lookahead_scripts["SHIFT"], walk400)
    assert stats["alphaLookaheadFlags"] >= 1
    assert "Look-ahead suspected" in stats["alphaNotes"]
    assert stats["alphaLookaheadFirstBar"].startswith("20")
    rows = read_rows()
    assert "lookahead-suspected" in rows[-1]["labels"]


def test_a_clean_script_has_no_look_ahead_label(walk400, lookahead_scripts) -> None:
    run(lookahead_scripts["CLEAN"], walk400)
    assert "lookahead-suspected" not in read_rows()[-1]["labels"]


def test_a_decision_on_the_close_that_fills_at_the_same_bars_open_is_flagged(
    walk400, lookahead_scripts
) -> None:
    assert run(lookahead_scripts["SAME_BAR"], walk400)["alphaLookaheadFlags"] >= 1


def test_a_centred_window_is_flagged(walk400, lookahead_scripts) -> None:
    assert run(lookahead_scripts["CENTRED"], walk400)["alphaLookaheadFlags"] >= 1


def test_a_full_sample_median_is_flagged(walk400, lookahead_scripts) -> None:
    assert run(lookahead_scripts["FULL_MEDIAN"], walk400)["alphaLookaheadFlags"] >= 1
