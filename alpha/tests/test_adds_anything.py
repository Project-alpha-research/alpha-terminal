"""`adds_anything`: does a new ranking say anything that the old one does not, through the call.

The panel is the made-up one of `test_two_factors`: the old factor moves the next days by 0.002,
the new one holds the old one and moves them by `own`. The ledger is in a temporary state folder.
"""

from __future__ import annotations

import math
import re
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.reports.words import FORBIDDEN_WORDS, kind_words
from alpha_terminal.research.adds_anything import adds_anything
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from scipy.stats import spearmanr

# Run by its path: a test file is not a module that another one can import.
made = runpy.run_path(str(Path(__file__).with_name("test_two_factors.py")))["made"]
NOTHING_LEFT = "The new ranking orders the markets as the old one does"
ZERO = "This cannot be told apart from nothing."


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def panel_of(opened: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        open=opened,
        high=opened * 1.01,
        low=opened * 0.99,
        close=opened.copy(),
        volume=opened * 0 + 1000,
    )


def known(values: pd.DataFrame):
    """A factor that knows each day's values on that day, on a cut panel too."""
    return lambda panel: values.loc[: panel.close.index[-1]]


def tomorrow(panel: SimpleNamespace) -> pd.DataFrame:
    return panel.close.pct_change().shift(-1)


def ask(new, old, opened: pd.DataFrame, **more: object):
    """The call as the assistant makes it: the code goes with it as text."""
    given = {
        "name": "the new",
        "old_name": "the old",
        "new_source": "new code",
        "old_source": "old code",
        **more,
    }
    return adds_anything(new, old, panel=panel_of(opened), **given)


def rows_of(text: str) -> dict[str, list[str]]:
    """The cells of the table of the four rankings, by the name of the ranking."""
    names = ("Old alone", "New alone", "Both averaged", "New without old")
    lines = text.split("\n")
    return {
        name: re.split(r"\s{2,}", next(line for line in lines if line.startswith(f"{name}  ")))[1:]
        for name in names
    }


def raising(panel: SimpleNamespace) -> pd.DataFrame:
    raise ValueError("boom")


def test_an_effect_of_its_own_is_seen_beyond_the_old_ranking() -> None:
    new, old, opened = made(1, own=0.002)
    found = ask(known(new), known(old), opened)
    first = str(found).split("\n")[0]
    said = re.fullmatch(
        r"What the new ranking says beyond the old one: rank correlation (\S+) on average, "
        r"95% range (\S+) to (\S+)\.",
        first,
    )
    assert said, first
    mean, low, high = map(float, said.groups())
    assert 0 < low < mean < high
    assert mean > 0.05
    # The periods are nearly independent here, so the plain error of a mean is a fair yardstick.
    assert (high - low) / 2 == pytest.approx(
        1.96 * found.data["tables"]["New without old"]["ic_std"] / math.sqrt(199), rel=0.3
    )


def test_a_borrowed_effect_looks_good_alone_and_leaves_little() -> None:
    new, old, opened = made(1, own=0.0)
    found = ask(known(new), known(old), opened)
    rows = rows_of(str(found))
    assert float(rows["New alone"][0]) > 0.04
    assert abs(float(rows["New without old"][0])) < 0.03
    assert str(found).split("\n")[0].endswith(ZERO)


def test_a_copy_leaves_nothing_and_changes_nothing() -> None:
    _, old, opened = made(1, own=0.0)
    text = str(ask(known(old), known(old), opened))
    assert text.split("\n")[0] == f"{NOTHING_LEFT}. Nothing is left to test."
    assert "alone, 0.0% a year, 95% range 0.0% to 0.0%" in text
    rows = rows_of(text)
    assert rows["Old alone"] == rows["New alone"] == rows["Both averaged"]
    assert rows["New without old"][-1] == "0"
    assert "correlation of the two is 1.00." in text


def test_what_both_averaged_would_change_is_the_figure_worked_out_by_hand() -> None:
    new, old, opened = made(1, own=0.002)
    found = ask(known(new), known(old), opened)
    opens = opened.to_numpy()
    # Whole places and not shares of 1: equal sums stay equal, and the stable sort orders them.
    places = {"old": old.rank(axis=1).to_numpy()}
    places["both"] = places["old"] + new.rank(axis=1).to_numpy()
    held: dict[str, set[int]] = {"old": set(), "both": set()}
    differences = []
    for day in range(0, 994, 5):
        gains = opens[day + 6] / opens[day + 1] - 1
        net = {}
        for which, place in places.items():
            top = np.argsort(place[day], kind="stable")[-20:]
            replaced = len(set(top) - held[which]) / 20
            held[which] = set(top)
            net[which] = gains[top].mean() - 0.002 * replaced  # 0.1% to sell and 0.1% to buy
        differences.append(net["both"] - net["old"])
    # The made-up panel has a bar on every day of the calendar; periods of 5 days, in percent.
    expected = np.mean(differences) * 365.25 / 5 * 100
    change = found.data["change"]
    assert change["n"] == len(differences) == 199
    assert change["mean"] == pytest.approx(expected)
    assert 0 < change["low"] < expected < change["high"]
    said = re.search(r"alone, (\S+)% a year, 95% range (\S+)% to (\S+)% ", str(found))
    assert said
    assert said.groups() == tuple(f"{change[key]:.1f}" for key in ("mean", "low", "high"))


def test_how_alike_is_the_middle_daily_correlation_of_the_two() -> None:
    new, old, opened = made(1, own=0.002)
    expected = np.median([spearmanr(new.loc[day], old.loc[day]).statistic for day in new.index])
    assert 0.6 < expected < 0.8
    text = str(ask(known(new), known(old), opened))
    assert f"correlation of the two is {expected:.2f}." in text


def test_the_ranking_turned_round_is_named_and_its_average_is_no_rule() -> None:
    _, old, opened = made(1, own=0.0)
    text = str(ask(known(-old), known(old), opened))
    assert text.split("\n")[0] == f"{NOTHING_LEFT}, turned round. Nothing is left to test."
    assert "Both averaged: all markets have the same rank" in text


def test_a_ranking_that_does_not_vary_is_not_called_a_copy() -> None:
    _, old, opened = made(1, own=0.0)
    text = str(ask(known(old * 0 + 1), known(old), opened))
    assert text.startswith("The two rankings cannot be compared")


@pytest.mark.parametrize("which", ["new", "old"])
def test_the_factor_that_reads_tomorrow_is_named(which: str) -> None:
    new, old, opened = made(1, own=0.002)
    pair = (tomorrow, known(old)) if which == "new" else (known(new), tomorrow)
    text = str(ask(*pair, opened))
    (line,) = (line for line in text.split("\n") if "Look-ahead suspected" in line)
    assert line.startswith(f'The {which} ranking "the {which}": ')
    (row,) = read_rows()
    assert row["readings"]["alphaLookaheadFlags"] >= 1
    assert row["labels"] == ["lookahead-suspected"]


def test_clean_factors_have_no_look_ahead_sentence() -> None:
    new, old, opened = made(1, own=0.002)
    assert "Look-ahead" not in str(ask(known(new), known(old), opened))
    assert read_rows()[0]["readings"] == {"alphaTrialCount": 3, "alphaLookaheadFlags": 0}
    assert read_rows()[0]["labels"] == []


@pytest.mark.parametrize("which", [0, 1])
def test_a_market_with_one_value_missing_is_in_no_row(which: int) -> None:
    pair = made(1, own=0.002)
    opened = pair[2]
    whole = ask(known(pair[0]), known(pair[1]), opened).data
    pair[which].iloc[::3, 7:20] = np.nan
    one = ask(known(pair[0]), known(pair[1]), opened).data
    pair[1 - which].iloc[::3, 7:20] = np.nan
    both = ask(known(pair[0]), known(pair[1]), opened).data
    for key in ("tables", "beyond", "change", "grid"):
        assert one[key] == both[key]
    for name, figures in one["tables"].items():
        assert figures != whole["tables"][name]


def test_later_days_do_not_move_the_earlier_part() -> None:
    new, old, opened = made(1, own=0.002)
    first = ask(known(new), known(old), opened).data["tables"]
    rng = np.random.default_rng(5)
    for frame in (new, old):
        frame.iloc[900:] = rng.normal(size=frame.iloc[900:].shape)
    opened.iloc[900:] *= rng.uniform(0.5, 2, opened.iloc[900:].shape)
    later = ask(known(new), known(old), opened).data["tables"]
    for name, figures in first.items():
        assert later[name]["earlier"] == figures["earlier"]
        assert later[name]["recent"] != figures["recent"]


@pytest.mark.parametrize("asset_class", ["stock", "crypto-wide"])
def test_the_old_ranking_alone_reads_as_in_its_own_panel_test(asset_class: str) -> None:
    new, old, opened = made(1, own=0.002)
    days = opened.index
    opened.iloc[500:, 5] = np.nan  # a market that ended
    panel = panel_of(opened)
    panel.coins = {
        market: SimpleNamespace(
            state="left" if market == 5 else "trading", last=days[499 if market == 5 else -1]
        )
        for market in opened.columns
    }
    more = {"panel": panel, "asset_class": asset_class}
    alone = panel_test(known(old), name="the old", **more)["readings"]
    found = adds_anything(known(new), known(old), name="the new", old_name="the old", **more)
    figures = found.data["tables"]["Old alone"]
    assert figures["ic_mean"] == pytest.approx(alone["alphaPanelIcMean"], abs=1e-12)
    assert figures["top_year"] == pytest.approx(alone["alphaPanelTopReturnPerYearPct"])
    assert figures["turnover"] == pytest.approx(alone["alphaPanelTurnover"])
    assert read_rows()[-1]["market"] == f"PANEL:{asset_class}|1d"
    assert len(str(found)) < 3000


def test_the_row_counts_what_a_person_can_keep() -> None:
    new, old, opened = made(1, own=0.002)
    found = ask(known(new), known(old), opened)
    (row,) = read_rows()
    assert (row["kind"], row["market"]) == ("adds_anything", "PANEL:stock|1d")
    assert (row["variants"], len(row["variant_sharpes"])) == (3, 3)
    assert row["options"]["name"] == "the new"
    assert row["options"]["old_name"] == "the old"
    assert row["costs"]["pct"] == 0.1
    assert "Counted as 3 tries at PANEL:stock|1d (run 1; 3 tries so far)." in str(found)
    again = ask(known(new), known(old), opened)
    keys = [each["look_key"] for each in read_rows()]
    assert keys[0] == keys[1]
    assert "(run 2; 3 tries so far)" in str(again)
    assert again.data["beyond"] == found.data["beyond"]
    ask(known(new), known(old), opened, horizon=10)
    ask(known(-new), known(old), opened)
    ask(known(new), known(-old), opened)
    assert len({each["look_key"] for each in read_rows()}) == 4
    # The code is not the ranking: the same values from other code are the same look.
    ask(known(new), known(old), opened, new_source="other code", old_source="more code")
    assert read_rows()[-1]["look_key"] == keys[0]
    assert read_rows()[-1]["script_hash"] != read_rows()[0]["script_hash"]


@pytest.mark.parametrize(("horizon", "variants"), [(5, 2), (10, 3)])
def test_a_ranking_with_its_own_panel_test_counts_once(horizon: int, variants: int) -> None:
    new, old, opened = made(1, own=0.002)
    panel_test(
        known(old), name="the old", panel=panel_of(opened), horizon=horizon, source="old code"
    )
    found = ask(known(new), known(old), opened)
    row = read_rows()[-1]
    assert (row["variants"], len(row["variant_sharpes"])) == (variants, variants)
    assert found.data["tries"] == 1 + variants


def change(days: int):
    """One function that makes many rankings: its code is the same for each number of days."""
    return lambda panel: panel.close.pct_change(days)


@pytest.mark.parametrize(("tested", "variants", "tries"), [(10, 3, 4), (30, 2, 3)])
def test_the_rankings_of_one_function_are_a_try_each(
    tested: int, variants: int, tries: int
) -> None:
    panel = panel_of(made(1, own=0.002)[2])
    panel_test(change(tested), name=f"{tested} days", panel=panel)
    found = adds_anything(change(30), change(60), name="30 days", old_name="60 days", panel=panel)
    assert (found.data["variants"], found.data["tries"]) == (variants, tries)
    assert read_rows()[-1]["variants"] == variants


def test_the_sharpe_of_each_ranking_is_the_one_of_its_own_panel_test() -> None:
    new, old, opened = made(1, own=0.002)
    ask(known(new), known(old), opened)
    for factor, name in ((new, "the new"), (old, "the old")):
        panel_test(known(factor), name=name, panel=panel_of(opened))
    row, *own = read_rows()
    # Both averaged comes first and has no panel test of its own.
    assert row["variant_sharpes"][1:] == pytest.approx([each["variant_sharpes"][0] for each in own])


def test_an_error_of_the_panel_test_counted_nothing() -> None:
    new, old, opened = made(1, own=0.002)
    with pytest.raises(PanelTestError):
        panel_test(raising, name="the old", panel=panel_of(opened), source="old code")
    assert ask(known(new), known(old), opened).data["variants"] == 3


def test_one_ranking_given_twice_is_one_try() -> None:
    _, old, opened = made(1, own=0.0)
    same = known(old)
    assert ask(same, same, opened, new_source="old code").data["variants"] == 2


@pytest.mark.parametrize("which", ["new", "old"])
def test_a_factor_that_raises_is_one_error_row_and_one_sentence(which: str) -> None:
    new, old, opened = made(1, own=0.002)
    pair = (raising, known(old)) if which == "new" else (known(new), raising)
    sentence = f'The {which} ranking "the {which}": The factor function failed: ValueError: boom.'
    with pytest.raises(PanelTestError, match=f"^{re.escape(sentence)}$"):
        ask(*pair, opened)
    (row,) = read_rows()
    assert (row["kind"], row["labels"], row["variants"]) == ("adds_anything", ["error"], 0)
    assert row["error"] == sentence


def test_a_row_that_cannot_be_written_is_said_and_withholds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(values: dict) -> dict:
        raise LedgerError("x" * 5000)

    monkeypatch.setattr(looks, "append_row", broken)
    _, old, opened = made(1, own=0.002)
    long = {"name": "n" * 500, "old_name": "o" * 500}
    text = str(ask(tomorrow, tomorrow, opened, **long))
    assert "Not recorded; not in the try count." in text
    assert "Counted as" not in text
    assert "Look-ahead suspected" in text
    assert len(text) < 3000


def test_few_markets_have_no_nine_groups() -> None:
    new, old, opened = made(1, own=0.002)
    text = str(ask(known(new.iloc[:, :26]), known(old), opened))
    assert "The nine groups are left out: no used day had 27 markets" in text
    assert "old middle" not in text
    fewer = str(ask(known(new.iloc[:, :19]), known(old), opened))
    assert fewer.startswith("What the new ranking says beyond the old one cannot be read")


def test_bad_names_and_horizons_write_no_row() -> None:
    new, old, opened = made(1, own=0.002)
    with pytest.raises(PanelTestError, match="Give both rankings a name"):
        ask(known(new), known(old), opened, old_name="")
    with pytest.raises(PanelTestError, match="from 1 to 60"):
        ask(known(new), known(old), opened, horizon=0)
    assert read_rows() == []


def test_the_text_says_what_it_rests_on() -> None:
    new, old, opened = made(1, own=0.002)
    text = str(ask(known(new), known(old), opened))
    for words in (
        "survivors only",
        "not the list that existed on each past day",
        "Bars are UTC days.",
        "no order fills were simulated",
        "commission of 0.10% a side",
        "Read along a line: does the new ranking still sort markets that the old one ranks alike?",
    ):
        assert text.count(words) == 1, words
    assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)
    assert len(text) < 3000


def test_the_nine_groups_stand_with_the_old_third_down() -> None:
    new, old, opened = made(1, own=0.0)
    text = str(ask(known(new), known(old), opened))
    lines = [line for line in text.split("\n") if re.match(r"old (low|middle|high) ", line)]
    cells = np.array([[float(c) for c in re.findall(r"(-?[\d.]+)%", line)] for line in lines])
    # Only the old ranking moves the markets here, so the figures grow from line to line. Its
    # move is about 0.002 a day for each spread, over five days: some percent between the ends.
    assert (cells[2] > cells[0]).all()
    assert 0.5 < cells[2].mean() - cells[0].mean() < 5


def test_the_run_has_its_name() -> None:
    new, old, opened = made(1, own=0.002)
    ask(known(new), known(old), opened)
    assert list(runs_frame(read_rows())["k_adds_anything"]) == [1.0]
    assert kind_words("adds_anything") == "Adds anything"
