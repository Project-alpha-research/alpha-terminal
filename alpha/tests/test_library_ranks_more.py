"""Volume, reversal and season as rankings: values by hand, and the ideas that wait for filings."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import company as company_package
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import find_record
from alpha_terminal.research import bars_store
from alpha_terminal.research.panel_test import panel_test

FLATTERS = "flatters a rule that buys losers"


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def factor(name: str, panel: object) -> pd.DataFrame:
    space = {"pd": pd, "np": np}
    exec(compile(find_record(name).run.code, name, "exec"), space)
    return space["factor"](panel)


def test_only_the_most_traded_third_is_ranked_and_the_largest_loser_is_first() -> None:
    names = [f"S{i:02d}" for i in range(30)]
    days = pd.bdate_range("2024-01-01", periods=40)
    close = pd.DataFrame(100.0, index=days, columns=names)
    # Over the last 5 bars S25 falls 10% and S22 falls 4%; S03 falls most, and few trade it.
    for name, fall in (("S25", 0.10), ("S22", 0.04), ("S03", 0.50)):
        close.loc[days[-3] :, name] = 100 * (1 - fall)
    volume = close * 0 + 1000.0 * np.arange(1, 31)
    last = factor("weekly-reversal-most-traded", SimpleNamespace(close=close, volume=volume))
    last = last.iloc[-1]
    assert last.dropna().index.tolist() == names[20:]
    assert last.idxmax() == "S25"
    assert last["S25"] == pytest.approx(0.10, abs=1e-12)
    assert last["S22"] == pytest.approx(0.04, abs=1e-12)


def test_the_largest_volume_of_50_bars_has_the_highest_value() -> None:
    days = pd.bdate_range("2024-01-01", periods=50)
    volume = pd.DataFrame({"A": [100.0] * 49 + [500.0], "B": [100.0] * 49 + [50.0]}, index=days)
    last = factor("volume-shock", SimpleNamespace(volume=volume)).iloc[-1]
    assert last["A"] == 1.0
    assert last["B"] == 1 / 50


def test_quiet_stocks_alone_are_ranked_by_their_volume() -> None:
    days = pd.bdate_range("2024-01-01", periods=60)
    rows = np.arange(60)
    # Each stock moves 1% a day, up and down in turn; on the last day A and B move far less.
    close = pd.DataFrame({name: 100 * 1.01 ** (rows % 2) for name in "ABCD"}, index=days)
    close.iloc[-1] = close.iloc[-2] * [1.001, 1.002, 1.03, 1.04]
    volume = pd.DataFrame({name: 1000.0 + rows for name in "ABCD"}, index=days)
    volume.loc[days[-1], "B"] = 1.0
    last = factor("volume-shock-quiet-price", SimpleNamespace(close=close, volume=volume)).iloc[-1]
    assert last.dropna().to_dict() == {"A": 1.0, "B": 1 / 50}


def test_the_largest_loser_of_three_years_and_the_month_that_was_good() -> None:
    days = pd.bdate_range("2016-01-01", "2020-04-10")
    months = days.to_period("M")
    # A falls from 100 to 50 in 2018. B rises 10% each April and gives it back in May.
    a = np.where(days < "2018-01-01", 100.0, 50.0)
    b = np.where(months.month == 4, 110.0, 100.0)
    panel = SimpleNamespace(close=pd.DataFrame({"A": a, "B": b}, index=days))
    lost = factor("long-loser-rebound", panel)
    # Held in January 2020: from the close of December 2016 to that of December 2019.
    assert lost.loc["2020-01-15"].to_dict() == pytest.approx({"A": 0.5, "B": 0.0})
    season = factor("same-month-stocks", panel)
    # Fifteen days after 20 March lies April.
    assert season.loc["2020-03-20"].to_dict() == pytest.approx({"A": 0.0, "B": 0.10})


# --- ideas that need company filings ---------------------------------------------------------


@pytest.fixture
def company(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A module `alpha_terminal.company.ranks` that may be found and never imported."""
    folder = tmp_path / "more"
    folder.mkdir()
    (folder / "ranks.py").write_text('raise RuntimeError("imported")\n', encoding="utf-8")
    places = [str(folder), *company_package.__path__]
    monkeypatch.setattr(company_package, "__path__", places)


@pytest.mark.parametrize(
    ("name", "way"), [("value-book-to-market", "value"), ("f-score", "nine parts")]
)
def test_the_way_on_is_named_when_it_is_there(name: str, way: str, company: None) -> None:
    text = run_idea(name)
    assert text.startswith("This idea has no code yet.")
    assert text.count(f'Try rank_companies("{way}").') == 1
    assert read_rows() == []


@pytest.mark.parametrize("name", ["value-book-to-market", "f-score"])
def test_without_the_way_on_there_is_no_line(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda wanted, *more: None if ".company" in wanted else whole(wanted, *more),
    )
    text = run_idea(name)
    assert text.startswith("This idea has no code yet.")
    assert find_record(name).can_test_today in text
    assert "rank_companies" not in text
    assert read_rows() == []
    assert not (tmp_path / "state" / "idea-runs.json").exists()


def test_other_ideas_without_code_name_no_company_test(company: None) -> None:
    assert "rank_companies" not in run_idea("accruals")


def test_value_waits_for_filings() -> None:
    said = "no - waits for company filings by their filing date."
    assert find_record("value-book-to-market").can_test_today == said


# --- survivors -------------------------------------------------------------------------------


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Four years of 66 made-up stocks, which `panel_test` reads in place of the bars library."""
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2019-01-01", periods=1000)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, (1000, 66)), axis=0)),
        index=days,
        columns=[f"S{i:02d}" for i in range(66)],
    )
    frames = {"open": close.shift(1).fillna(100.0), "high": close * 1.01, "low": close * 0.99}
    volume = close * 0 + rng.lognormal(12, 0.5, close.shape)
    made = SimpleNamespace(**frames, close=close, volume=volume)
    monkeypatch.setattr(bars_store, "load_panel", lambda **asked: made)
    return made


@pytest.mark.parametrize(
    "name", ["long-loser-rebound", "short-term-reversal", "weekly-reversal-most-traded"]
)
def test_a_rule_that_buys_losers_says_once_what_flatters_it(
    name: str, panel: SimpleNamespace
) -> None:
    text = run_idea(name)
    assert "Panel test: " in text
    assert text.count(FLATTERS) == 1
    assert text.count("Stock lists hold survivors only") == 1
    assert len(read_rows()) == 1
    assert len(text) < 3000


# --- the words of the rule -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("horizon", "said"),
    [
        (1, "Every bar, so"),
        (2, "Every 2 bars, so"),
        (3, "Every 3 bars, so"),
        (21, "Every 21 bars, so"),
    ],
)
def test_the_text_says_how_often_it_ranks_in_plain_words(
    horizon: int, said: str, panel: SimpleNamespace
) -> None:
    text = panel_test(lambda p: p.close.pct_change(5), name="made up", horizon=horizon)["text"]
    assert said in text
    assert not any(wrong in text for wrong in ("1th", "2th", "3th"))
