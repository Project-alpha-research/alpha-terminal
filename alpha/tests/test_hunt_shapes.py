"""Shapes that the machine found and the leaders of a sector as ideas. All prices are made up."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import leaders, makers, page, shapes, summary, work
from alpha_terminal.hunt.makers import GROUNDS, make_ideas
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.signals import Scores, code_of
from alpha_terminal.hunt.store import Store
from alpha_terminal.hunt.tried import table_of
from alpha_terminal.kept.store import keep_rows, screener_folder
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import BarsStoreError
from hunt_world import DAYS, moves, no_skill, panel_of, put_in_place

NOTHING_LOOKED = pd.DataFrame()


def tried() -> int:
    return earlier_looks(read_rows(), "PANEL:stock|1d", "another look")[0]


# --- shapes ----------------------------------------------------------------------------------


def vees(seed: int = 0, markets: int = 80):
    """Markets that fall for 12 days and rise for 12, and then go on rising for 20 more."""
    rng = np.random.default_rng(seed)
    made = moves(rng, DAYS, markets) * 0.5
    for market in range(markets):
        at = int(rng.integers(0, 60))
        while at + 44 < DAYS:
            made[at : at + 12, market] -= 0.02
            made[at + 12 : at + 24, market] += 0.02
            made[at + 24 : at + 44, market] += 0.004
            made[at + 44 : at + 60, market] -= 0.005
            at += int(rng.integers(90, 160))
    close = 50 * np.exp(np.cumsum(np.clip(made, -0.5, 0.5), 0))
    return panel_of(close, np.exp(rng.normal(13, 1, made.shape)))


def test_a_shape_after_which_prices_rise(monkeypatch: pytest.MonkeyPatch) -> None:
    put_in_place(monkeypatch, state_dir(), vees(), keep=[shapes.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["shapes"])
    work.step()
    ideas = summary.ranked(Store().ideas())
    assert ideas["error"].eq("").all() and set(ideas["kind"]) == {"when"}
    looked = ideas[ideas["look_p"].notna() & ideas["name"].str.contains("down, then up")]
    assert (looked["look_low_cost"] > 0).any()
    assert ideas["why"].eq(shapes.WHY).all()
    # The code for the Setup Lab marks the same days.
    row = ideas.iloc[0]
    space: dict = {}
    exec(code_of(row), space)
    panel = part(vees(), "search", True)
    table = table_of(row, Scores(panel))
    name = panel.close.columns[0]
    assert space["rule"](panel.close[[name]].set_axis(["close"], axis=1)).tolist() == (
        table[name].tolist()
    )


def test_later_bars_change_no_centre_and_no_match(monkeypatch: pytest.MonkeyPatch) -> None:
    whole, changed = no_skill(seed=4), no_skill(seed=4)
    later = changed.close.index > "2022-12-31"
    rng = np.random.default_rng(1)
    changed.close.loc[later] *= np.exp(rng.normal(0, 0.2, changed.close.loc[later].shape))
    found = []
    for panel in (whole, changed):
        with pytest.MonkeyPatch.context() as patch:
            put_in_place(patch, state_dir(), panel, keep=[shapes.MAKER])
            found.append(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED, ("shapes",)))
    ideas = [idea for idea in found[0] if idea.maker == shapes.MAKER]
    assert ideas == [idea for idea in found[1] if idea.maker == shapes.MAKER]
    tables = [table_of(ideas[0], Scores(panel)) for panel in (whole, changed)]
    pd.testing.assert_frame_equal(tables[0].loc[~later], tables[1].loc[~later])
    assert not tables[0].equals(tables[1])


def test_a_match_is_the_first_day_of_its_run() -> None:
    """A day without a window (-1) neither ends a run nor starts one."""
    labels = pd.Series([-1, 1, 0, 0, -1, 0, 1, 0])
    assert shapes._first_days(labels, 0).tolist() == [
        *(False, False, True, False),
        *(False, False, False, True),
    ]


def test_the_shapes_of_an_earlier_hunt_are_used_again(monkeypatch: pytest.MonkeyPatch) -> None:
    put_in_place(monkeypatch, state_dir(), no_skill(seed=4), keep=[shapes.MAKER])
    hunt.start("stocks", ["shapes"])
    before = set(Store().ideas()["key"])
    monkeypatch.setattr(makers.Ground, "load", lambda ground: no_skill(seed=5))
    hunt.start("stocks", ["shapes"])
    assert set(Store().ideas()["key"]) == before


def test_bars_that_cannot_be_read_are_a_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    put_in_place(monkeypatch, state_dir(), no_skill(days=300, markets=60), keep=[shapes.MAKER])

    def damaged(ground: object) -> object:
        raise BarsStoreError("The bars of M001 are damaged. Run a scan again.")

    monkeypatch.setattr(makers.Ground, "load", damaged)
    assert hunt.start("stocks") == "The bars of M001 are damaged. Run a scan again."


def test_too_few_different_shapes_make_no_idea(monkeypatch: pytest.MonkeyPatch) -> None:
    """Markets that all go up and down in the same two steps have fewer shapes than groups."""
    close = np.tile(50.0 + np.arange(1200) % 2, (60, 1)).T
    put_in_place(monkeypatch, state_dir(), panel_of(close, close * 0 + 1e6), keep=[shapes.MAKER])
    made = make_ideas(GROUNDS["stocks"], NOTHING_LOOKED, ("shapes",))
    assert not [idea for idea in made if idea.maker == shapes.MAKER]


def test_shapes_in_words_and_a_market_that_stood_still() -> None:
    assert shapes.words_of(np.array([1.5, -1.2, 1.0, 1.1, 0.9])) == "down, then up"
    assert shapes.words_of(np.zeros(5)) == "flat"
    path = pd.Series(np.r_[np.full(30, 5.0), 5 + np.arange(30) % 7], dtype=float)
    rows, ends = shapes.turning_points(path)
    assert list(ends) == list(range(31, 60)) and rows.shape == (29, 5)
    assert shapes.turning_points(path.iloc[:10])[0].shape == (0, 5)


# --- leaders ---------------------------------------------------------------------------------


def keep_sectors(sectors: dict[str, str | None]) -> None:
    screener_folder().mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"symbol": list(sectors), "sector": list(sectors.values())})
    table.to_parquet(screener_folder() / "2026-12-01.parquet", index=False)


def with_funds(monkeypatch: pytest.MonkeyPatch, stocks: object, funds: object) -> None:
    put_in_place(monkeypatch, state_dir(), stocks, keep=[leaders.MAKER])
    monkeypatch.setattr(
        makers.Ground, "load", lambda ground: funds if ground.name == "funds" else stocks
    )


def test_the_leaders_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    stocks, funds = no_skill(seed=6, days=200, markets=30), no_skill(seed=7, days=200, markets=2)
    funds = panel_of(funds.close.to_numpy(), funds.volume.to_numpy(), ["XLE", "SPY"])
    with_funds(monkeypatch, stocks, funds)
    names = list(stocks.close)
    keep_sectors(
        dict.fromkeys(names[:10], "Energy") | dict.fromkeys(names[10:28], "Utilities") | {"X": None}
    )
    found = leaders.values(stocks, 5)
    fund = funds.close["XLE"]
    assert found[names[3]].iloc[100] == pytest.approx(fund.iloc[100] / fund.iloc[95] - 1)
    # No fund for the other sector: the ten largest of the others, by hand.
    moves_of = stocks.close.iloc[100] / stocks.close.iloc[95] - 1
    money = (stocks.close * stocks.volume).iloc[41:101].mean()
    for name in names[10:28]:
        others = money[names[10:28]].drop(name).nlargest(10).index
        assert found[name].iloc[100] == pytest.approx(moves_of[others].mean()), name
    assert found[names[28:]].isna().all(axis=None)
    for side, sign in (("high", 1), ("low", -1)):
        table = leaders.idea_table(SimpleNamespace(body=f"5|{side}\n"), Scores(stocks))
        pd.testing.assert_frame_equal(table, sign * found)
    # The day of the fund is used from the next open on: a later day moves no earlier value.
    funds.close.iloc[150:] *= 3
    again = leaders.values(stocks, 5)
    pd.testing.assert_frame_equal(again.iloc[:150], found.iloc[:150])
    assert again[names[3]].iloc[150] != found[names[3]].iloc[150]


def test_a_fund_that_begins_later_changes_no_earlier_day(monkeypatch: pytest.MonkeyPatch) -> None:
    stocks, late = no_skill(seed=6, days=200, markets=30), no_skill(seed=7, days=200, markets=1)
    late = panel_of(late.close.to_numpy(), late.volume.to_numpy(), ["XLC"])
    late.close.iloc[:120] = np.nan
    keep_sectors(dict.fromkeys(stocks.close, "Communication Services"))
    with_funds(monkeypatch, stocks, late)
    found = leaders.values(stocks, 5)
    # Its first return over 5 days is that of day 125.
    before = SimpleNamespace(close=stocks.close.iloc[:125], volume=stocks.volume.iloc[:125])
    pd.testing.assert_frame_equal(leaders.values(before, 5), found.iloc[:125])
    fund = late.close["XLC"]
    for name in stocks.close:
        assert found[name].iloc[125] == pytest.approx(fund.iloc[125] / fund.iloc[120] - 1)
    # Without any fund every day is the mean of the ten names.
    with_funds(monkeypatch, stocks, panel_of(np.ones((200, 1)), np.ones((200, 1)), ["SPY"]))
    ten = leaders.values(stocks, 5)
    assert ten.iloc[5:].notna().all(axis=None)
    pd.testing.assert_frame_equal(found.iloc[:125], ten.iloc[:125])


def test_a_stock_without_a_sector_has_no_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    stocks = no_skill(seed=6, markets=60)
    with_funds(monkeypatch, stocks, no_skill(seed=7, markets=18))
    monkeypatch.setattr(makers, "TOSSES", 0)
    assert not leaders_of("stocks")
    assert page.the_map(Store().ideas()).loc["leaders", "stocks"].startswith("no data yet: sectors")
    names = list(stocks.close)
    keep_sectors(dict.fromkeys(names[:55], "Technology"))
    assert len(leaders_of("stocks")) == 12 and not leaders_of("funds")
    hunt.start("stocks", ["leaders"])
    work.step()
    assert tried() == 12 and Store().ideas()["error"].isna().all()
    cells = page.the_map(Store().ideas()).loc["leaders"]
    assert cells["stocks"].startswith("12 tries, last day ")
    assert cells["stocks"].endswith("This leaves out 5 stocks without a known sector")
    assert cells["funds"] == "only for stocks"
    said = hunt.idea(1)
    assert "The sectors are those of today, also for past days." in said


@pytest.mark.parametrize("empty", [None, ""])
def test_a_day_without_sector_words_leaves_the_older_words(
    monkeypatch: pytest.MonkeyPatch, empty: str | None
) -> None:
    stocks = no_skill(seed=6, markets=60)
    with_funds(monkeypatch, stocks, no_skill(seed=7, markets=18))
    monkeypatch.setattr(makers, "TOSSES", 0)
    names = list(stocks.close)
    markets = [Market(name, "stock") for name in names]
    # The newest day has no word at all; the day before misses five names that the first day has.
    older = dict.fromkeys(names, "Energy")
    newer = dict.fromkeys(names[5:], "Technology")
    for day, words in ((1, older), (2, newer), (3, dict.fromkeys(names, empty))):
        rows = [{"symbol": name, "sector": word} for name, word in words.items()]
        assert keep_rows({"data": rows}, markets, datetime(2026, 12, day, tzinfo=UTC)) == []
    assert len(list(screener_folder().glob("*.parquet"))) == 3
    assert "I have 12 ideas for stocks" in hunt.start("stocks", ["leaders"])
    work.step()
    assert tried() == 12 and Store().ideas()["error"].isna().all()
    cell = page.the_map(Store().ideas()).loc["leaders", "stocks"]
    assert cell.startswith("12 tries, last day ") and "leaves out" not in cell
    assert leaders.values(stocks, 5)[names].iloc[5:].notna().all(axis=None)


def leaders_of(ground: str) -> list:
    return [i for i in make_ideas(GROUNDS[ground], NOTHING_LOOKED) if i.maker == leaders.MAKER]
