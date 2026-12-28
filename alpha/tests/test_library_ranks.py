"""Every ranking record of the library through `panel_test` itself, on a made-up panel.

The records are read from the library, so one that is added later is tested without a new test.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import ranks
from alpha_terminal.ideas.find import find_ideas
from alpha_terminal.ideas.library import Record, load_records
from alpha_terminal.research import bars_store
from alpha_terminal.research.panel_report import notes_of
from alpha_terminal.research.panel_test import panel_test

MARKETS, DAYS = 80, 1000
RANKED = [r for r in load_records() if r.run is not None and r.run.run_with == "panel_test"]
CALL = {
    "asset_class": "stock",
    "first_list_day": "",
    "first": "2019-01-01",
    "last": "2022-10-31",
}
MIDDLE = "The middle third earned the most, so the return does not rise with the rank."


def made_up(names: list[str], seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    size = (DAYS, len(names))
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, size), axis=0))
    open_ = np.vstack([np.full(len(names), 100.0), close[:-1]]) * np.exp(rng.normal(0, 0.005, size))
    prices = {
        "open": open_,
        "high": np.maximum(open_, close) * 1.004,
        "low": np.minimum(open_, close) * 0.996,
        "close": close,
        "volume": rng.lognormal(12, 0.5, size) * np.linspace(1, 9, len(names)),
    }
    days = pd.bdate_range("2019-01-01", periods=DAYS)
    return {name: pd.DataFrame(made, index=days, columns=names) for name, made in prices.items()}


@pytest.fixture(autouse=True)
def _made_up_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    funds = SimpleNamespace(close=made_up(["XLE", "XLF", "XLK", "XLV"], 2)["close"])
    monkeypatch.setattr(ranks.bars_store, "load_panel", lambda **asked: funds)


@pytest.fixture(scope="module")
def panel() -> bars_store.ResearchPanel:
    frames = made_up([f"S{i:02d}" for i in range(MARKETS)], 1)
    return bars_store.ResearchPanel(**frames, markets=(), missing=(), short=())


@pytest.mark.parametrize("record", RANKED, ids=lambda r: r.id)
def test_a_ranking_record_reads_no_later_day(
    record: Record, panel: bars_store.ResearchPanel
) -> None:
    space = {"pd": pd, "np": np}
    exec(compile(record.run.code, record.id, "exec"), space)
    readings = panel_test(
        space["factor"],
        name=record.id,
        horizon=record.run.horizon or 5,
        panel=panel,
        source=record.run.code,
    )["readings"]
    assert readings["alphaPanelLookaheadChecked"] == 5
    assert readings["alphaPanelLookaheadFlags"] == readings["alphaPanelLookaheadErrors"] == 0
    assert readings["alphaPanelPeriods"] >= 5
    assert len(read_rows()) == 1


def test_three_records_against_a_plain_formula(panel: bars_store.ResearchPanel) -> None:
    def last(name: str) -> pd.Series:
        space = {"pd": pd, "np": np}
        exec(next(r for r in RANKED if r.id == name).run.code, space)
        return space["factor"](panel).iloc[-1]

    closes = panel.close.groupby(panel.close.index.strftime("%Y-%m")).last()
    monthly = closes / closes.shift(1) - 1
    # The last row is the month t itself, so t-2 is the third row from the end.
    gain = closes.iloc[-3] / closes.iloc[-14] - 1
    risk = last("momentum-for-its-risk")
    assert risk.to_numpy() == pytest.approx((gain / monthly.iloc[-13:-2].std()).to_numpy())
    # The best 40% of 80 stocks, and the calmer half over the 36 months before t.
    smooth = last("smooth-path-momentum").dropna()
    assert set(smooth.index) == set(gain.nlargest(32).index)
    calm = last("calm-stocks-with-momentum").dropna()
    assert set(calm.index) == set(monthly.iloc[-37:-1].std().nsmallest(40).index)
    assert calm.to_numpy() == pytest.approx(gain[calm.index].to_numpy())


def test_a_rank_by_tomorrow_is_flagged(panel: bars_store.ResearchPanel) -> None:
    told = panel_test(lambda p: p.close.shift(-1), name="tomorrow", panel=panel)
    assert told["readings"]["alphaPanelLookaheadFlags"] > 0
    assert "Look-ahead suspected" in told["text"]


def thirds(top: float, mid: float, bottom: float) -> list[str]:
    whole = {"periods": 40, "ic_days": 40, "top": top, "mid": mid, "bottom": bottom}
    return notes_of(CALL, whole, 0, {}, [])


def test_a_middle_third_that_earned_the_most_is_said_once() -> None:
    assert thirds(0.5, 0.9, 0.1).count(MIDDLE) == 1
    for others in ((0.9, 0.5, 0.1), (0.5, 0.5, 0.1), (0.1, 0.5, 0.9), (0.1, 0.5, 0.5)):
        assert MIDDLE not in thirds(*others)
    # Without a period there are no thirds to compare.
    empty = {"periods": 0, "ic_days": 0, "top": 0.0, "mid": 0.0, "bottom": 0.0}
    assert MIDDLE not in notes_of(CALL, empty, 0, {}, [])


def test_the_sentence_stands_in_the_text_of_a_reading(panel: bars_store.ResearchPanel) -> None:
    # Drawn with the future on purpose: the stocks that earn the most get the middle rank.
    earned = (panel.open.shift(-6) / panel.open.shift(-1)).rank(axis=1, pct=True)
    place = np.select([earned > 2 / 3, earned > 1 / 3], [2.0, 3.0], 1.0)
    told = panel_test(place + earned / 10, name="drawn", panel=panel)
    assert told["text"].count(MIDDLE) == 1


def test_the_ranking_ideas_with_code_are_listed() -> None:
    text = find_ideas("ranking", with_code=True, limit=50)
    listed = set(re.findall(r"^([a-z0-9-]+) \| ", text, re.MULTILINE))
    assert listed >= {
        "cross-sectional-momentum",
        "momentum-for-its-risk",
        "intermediate-momentum",
        "residual-momentum",
        "smooth-path-momentum",
        "calm-stocks-with-momentum",
        "52-week-high",
        "short-term-reversal",
        "max-daily-return",
    }
