"""Coins with those that left, and small stocks, as grounds of the edge hunt. All made up."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import ask, grounds, makers, page, summary, work
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.hunt.makers import make_ideas
from alpha_terminal.hunt.reading import part, rank_money, read
from alpha_terminal.hunt.signals import Scores, score
from alpha_terminal.hunt.store import Idea, Store
from alpha_terminal.hunt.tried import table_of
from alpha_terminal.paths import state_dir
from alpha_terminal.research import bars_store
from alpha_terminal.research.crypto_wide import TRADES, wide_panel
from hunt_coins import coin_table, many_coins, store_coins
from hunt_world import money_leads, put_in_place

NOTHING_LOOKED = pd.DataFrame()
IMPATIENT = "impatient buying, 5 days"


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(ask, "_start_program", lambda: None)
    monkeypatch.setattr(work, "free_memory", lambda: None)
    monkeypatch.setattr(work.os, "nice", lambda more: 10)
    return tmp_path / "data"


def of(ideas: list[Idea], maker: str) -> list[Idea]:
    return [idea for idea in ideas if idea.maker == maker]


# --- coins -----------------------------------------------------------------------------------


def test_the_last_fall_of_a_coin_that_left_counts(data: Path) -> None:
    flat = {f"C{i}USDT": coin_table(np.full(300, 10.0)) for i in range(8)}
    fallen = coin_table(np.r_[np.full(199, 10.0), 2.0], taker_buy_quote_volume=90.0)
    store_coins(data, flat | {"GONEUSDT": fallen})
    panel = GROUNDS["coins"].load()
    values = score(panel, IMPATIENT, "high", "rank")
    assert values["GONEUSDT"].iloc[150] == values.iloc[150].max()
    money = rank_money(values, 5, 0, panel.close)
    found = read(money, panel.open, panel.close, 5, 0.0, "day").gross
    # A third of the account is in the coin, bought at 10. Its last open is 10 and its last close is
    # 2, so a third of 80% is lost. The group holds a ninth of its account in the same coin.
    assert found.min() == pytest.approx(-0.8 / 3 + 0.8 / 9)
    assert found.idxmin() == panel.close.index[198]


def test_impatient_buying_by_hand_through_a_new_name_and_unit(data: Path) -> None:
    old = coin_table(np.full(40, 0.5), taker_buy_quote_volume=30.0)
    new = coin_table(np.full(40, 50.0), start="2019-06-08", taker_buy_quote_volume=30.0)
    others = {f"C{i}USDT": coin_table(np.full(80, 3.0)) for i in range(3)}
    store_coins(data, others | {"VENUSDT": old, "VETUSDT": new}, links={"VETUSDT": "VEN"})
    panel = wide_panel()
    assert panel.close["VETUSDT"].notna().sum() == 80
    share = panel.taker_buy_quote_volume["VETUSDT"] / panel.quote_volume["VETUSDT"]
    assert share.tolist() == pytest.approx([0.30] * 80)
    assert score(panel, IMPATIENT, "high", "rank")["VETUSDT"].dropna().tolist() == pytest.approx(
        [0.30] * 76
    )
    size = score(panel, "size of a trade", "high", "rank")["VETUSDT"].dropna()
    assert size.tolist() == pytest.approx([1.0] * 21)


def test_120_coins_without_skill(data: Path) -> None:
    store_coins(data, many_coins(seed=5))
    said = hunt.start("coins", ["coin trades", "calm", "volume"])
    assert "for coins, and" in said
    about = GROUNDS["coins"].about()
    assert about.startswith("40 of these 120 coins left Binance, and their last fall counts.")
    assert "coins born later are missing" in about and "no measured spread" in about
    assert said.endswith(f"{about} {summary.KNOWN_YEARS}\nThe page: ALPHA panel, Edge hunt.")
    assert "survivors only" not in said
    work.step()
    ideas = summary.ranked(Store().ideas())
    assert Store().ideas()["error"].isna().all() and ideas["look_p"].notna().any()
    assert ideas["corrected"].min() > 0.10
    assert {row["market"] for row in read_rows()} == {"PANEL:crypto-wide|1d"}
    html = page.page_html(Store())
    assert f"Coins: {about}" in html and "survivors only" not in html
    assert "Known effects on the days of the second look (coins" in html
    assert "list flatters" not in html and "2005" not in html


def test_a_planted_rise_after_impatient_buying(data: Path) -> None:
    store_coins(data, many_coins(seed=1, gain=0.003))
    hunt.start("coins", ["coin trades", "calm"])
    work.step()
    ideas = summary.ranked(Store().ideas())
    best = ideas.loc[ideas["corrected"].idxmin()]
    assert best["family"] == "coin trades" and "impatient buying" in best["name"]
    assert best["corrected"] < 0.05
    said = hunt.idea(int(best["number"]))
    assert GROUNDS["coins"].about() in said


def test_coins_without_the_new_columns(data: Path) -> None:
    whole = many_coins(seed=1)
    store_coins(data, {pair: t.drop(columns=list(TRADES)) for pair, t in whole.items()})
    panel = wide_panel()
    assert [getattr(panel, name) for name in TRADES] == [None, None, None]
    assert panel.close.shape == (2200, 120)
    assert not of(make_ideas(GROUNDS["coins"], NOTHING_LOOKED), "coin trades")
    cell = page.the_map(Store().ideas()).loc["coin trades", "coins"]
    assert cell == "no data yet: impatient buying, dollars traded, number of trades"
    with pytest.raises(ValueError, match="impatient buying"):
        table_of(_coin_idea(), Scores(panel))


@pytest.mark.parametrize(
    ("column", "words", "made"),
    [
        ("quote_volume", "dollars traded", {"number of trades"}),
        ("taker_buy_quote_volume", "impatient buying", {"size of a trade", "number of trades"}),
        ("trade_count", "number of trades", {IMPATIENT, "impatient buying, 20 days"}),
    ],
)
def test_coins_without_one_new_column(data: Path, column: str, words: str, made: set) -> None:
    store_coins(data, {p: t.drop(columns=column) for p, t in many_coins(seed=1).items()})
    ideas = of(make_ideas(GROUNDS["coins"], NOTHING_LOOKED), "coin trades")
    assert {idea.body.split("|")[0] for idea in ideas} == made
    assert page.the_map(Store().ideas()).loc["coin trades", "coins"] == f"no data yet: {words}"
    scores = Scores(wide_panel())
    for name in makers.COIN_SIGNALS:
        if name in made:
            assert scores.raw(name).notna().any(axis=None)
        else:
            with pytest.raises(ValueError, match=f"The files have no {words}, so {name}"):
                scores.raw(name)


def _coin_idea() -> Idea:
    signal = makers.COIN_SIGNALS[IMPATIENT]
    return makers._from_signal(GROUNDS["coins"], IMPATIENT, signal, ("rank", "high", 5))


def test_the_five_old_frames_do_not_move(data: Path) -> None:
    whole = many_coins(seed=1)
    store_coins(data / "new", whole)
    store_coins(data / "old", {p: t.drop(columns=list(TRADES)) for p, t in whole.items()})
    found = []
    for folder in ("new", "old"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("ALPHA_DATA_DIR", str(data / folder))
            patch.setenv("ALPHA_TERMINAL_STATE_DIR", str(data / folder / "state"))
            found.append(wide_panel())
    for name in ("open", "high", "low", "close", "volume"):
        pd.testing.assert_frame_equal(*(getattr(panel, name) for panel in found), check_exact=True)


def test_an_older_joined_file_is_not_taken_for_the_new_one(data: Path) -> None:
    (state_dir() / "bars").mkdir(parents=True)
    (state_dir() / "bars" / "crypto-wide.parquet").write_bytes(b"made before the new columns")
    store_coins(data, {f"C{i}USDT": coin_table(np.full(20, 3.0)) for i in range(3)})
    assert wide_panel().trade_count.shape == (20, 3)


def test_a_part_of_the_coins_holds_all_their_frames(data: Path) -> None:
    store_coins(data, many_coins(seed=1))
    panel = wide_panel()
    search = part(panel, "search", True)
    for name in ("close", *TRADES):
        assert getattr(search, name).shape == search.close.shape
        assert getattr(search, name).index[-1] == pd.Timestamp("2022-12-31")


# --- small stocks ----------------------------------------------------------------------------


def test_small_stocks_begin_with_what_flatters_them(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put_in_place(monkeypatch, state_dir(), money_leads())
    said = hunt.start("small", ["volume"])
    assert said.startswith(grounds.SMALL_FIRST)
    assert "Costs: 0.50% a side" in said and "for small stocks" in said
    work.step()
    row = summary.ranked(Store().ideas()).iloc[0]
    assert row["cost"] == 0.50
    one = hunt.idea(int(row["number"]))
    assert one.startswith(grounds.SMALL_FIRST)
    assert "after 0.10% a side" in one and "after 0.50% a side" in one
    assert "money traded" in row["look_known"]
    assert {found["market"] for found in read_rows()} == {"PANEL:small|1d"}
    told = hunt.status()
    assert told.startswith(grounds.SMALL_FIRST)
    assert f"search {summary.percent(row['search_high_cost'])} a year" in told


def test_a_ground_nobody_knows() -> None:
    assert "stocks, funds, coins, small" in hunt.start("moon")


# --- each ground reads its own list ----------------------------------------------------------

# For each group of the bars library: its markets with enough days, and how many days they have.
HELD = {
    "small": (["TINY1", "TINY2", "TINY3"], 300),
    "stocks": (["BIG1", "BIG2"], 400),
    "funds": (["FUND1", "FUND2", "FUND3", "FUND4"], 350),
}
TOO_SHORT = {"small": "TINYNEW", "stocks": "BIGNEW", "funds": "FUNDNEW"}


@pytest.fixture
def library(data: Path) -> None:
    """A bars library with all three groups on disk, each with one market under `MIN_DAYS`."""
    rows = {}
    for ground, (names, days) in HELD.items():
        counts = dict.fromkeys(names, days) | {TOO_SHORT[ground]: bars_store.MIN_DAYS - 1}
        for name, count in counts.items():
            index = pd.bdate_range(end="2024-06-28", periods=count)
            prices = dict.fromkeys(("open", "high", "low", "close"), 10.0)
            bars_store._write_bars(name, pd.DataFrame({**prices, "volume": 1e6}, index=index))
            # A small stock is a stock too: only its group tells it from one of the daily list.
            kind = "etf" if ground == "funds" else "stock"
            rows[name] = {"symbol": name, "asset_class": kind, "rows": count, "last": "2024-06-28"}
            if ground == "small":
                rows[name]["group"] = "small"
    bars_store._write_index(rows)


@pytest.mark.parametrize("ground", list(HELD))
def test_a_ground_of_the_library_reads_its_own_list(library: None, ground: str) -> None:
    names, days = HELD[ground]
    assert sorted(GROUNDS[ground].symbols()) == names
    close = GROUNDS[ground].load().close
    assert sorted(close.columns) == names
    assert len(GROUNDS[ground].days()) == len(close) == days


def test_the_coins_ground_reads_the_files_of_the_coins(library: None, data: Path) -> None:
    """The coins of `test_crypto_wide.py`: OCEAN, which went into FET, keeps its column."""
    lengths = {"BTCUSDT": 5, "XMRUSDT": 2, "OCEANUSDT": 4, "FETUSDT": 5}
    coins = {pair: coin_table(np.full(days, 2.0), "2024-06-28") for pair, days in lengths.items()}
    store_coins(data, coins)
    names = ["BTCUSDT", "FETUSDT", "OCEANUSDT", "XMRUSDT"]
    assert sorted(GROUNDS["coins"].symbols()) == names
    close = GROUNDS["coins"].load().close
    assert sorted(close.columns) == names
    assert len(GROUNDS["coins"].days()) == len(close) == 5
