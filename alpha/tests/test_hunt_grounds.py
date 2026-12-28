"""Coins with those that left, small stocks, and numbers from outside the price. All made up."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import ask, grounds, makers, outside, page, summary, work
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.hunt.makers import make_ideas
from alpha_terminal.hunt.reading import part, rank_money, read
from alpha_terminal.hunt.signals import Scores, score
from alpha_terminal.hunt.store import Idea, Store
from alpha_terminal.hunt.tried import table_of
from alpha_terminal.paths import state_dir
from alpha_terminal.research.crypto_wide import TRADES, wide_panel
from hunt_coins import (
    COIN_START,
    coin_table,
    many_coins,
    store_coins,
    store_crowd,
    store_fred,
    store_funding,
)
from hunt_world import fear, money_leads, no_skill, put_in_place, store_fear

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


# --- numbers from outside --------------------------------------------------------------------


def all_files(data: Path, days: int = 2200) -> None:
    index = pd.date_range(COIN_START, periods=days, freq="D")
    wave = pd.Series(np.sin(np.arange(days) / 40), index=index)
    for series in ("T10Y2Y", "NFCI", "VIXCLS"):
        store_fred(data, series, wave)
    for market in ("sp500", "gold", "bitcoin"):
        store_crowd(data, market)
    store_funding(data, "binance", 0.0001, "2020-01-01", "2025-12-31")
    store_funding(data, "bybit", 0.0003, "2022-01-01", "2025-12-31")


def test_hundreds_of_ideas_and_not_thousands(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    all_files(data)
    put_in_place(monkeypatch, state_dir(), no_skill(markets=30), whole=True)
    stocks = of(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED), makers.OUTSIDE_MAKER)
    # Four numbers with two sides and the end of the month, 12 signals, two sides, two kinds.
    assert len(stocks) == len({idea.key for idea in stocks}) == (4 * 2 + 1) * 48
    assert {idea.hold for idea in stocks} == {20}
    coins = of(make_ideas(GROUNDS["coins"], NOTHING_LOOKED), makers.OUTSIDE_MAKER)
    assert len(coins) == (6 * 2 + 1) * 48
    assert {idea.family for idea in coins} == set(outside.FAMILIES)
    assert len(of(make_ideas(GROUNDS["funds"], NOTHING_LOOKED), makers.OUTSIDE_MAKER)) == 432
    said = hunt.start("coins", list(outside.FAMILIES))
    assert "I have 624 ideas for coins" in said and outside.SEAM in said


def test_a_file_that_is_missing_is_named_and_its_ideas_are_not_made(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_crowd(data, "gold")
    put_in_place(monkeypatch, state_dir(), no_skill(markets=30), whole=True)
    ideas = of(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED), makers.OUTSIDE_MAKER)
    assert {idea.family for idea in ideas} == {"crowd in gold futures", "end of the month"}
    said = hunt.start("stocks", ["end of the month"])
    left = "yield curve, financial conditions, crowd in S&P 500 futures."
    assert f"Left out, because their files are not on this computer: {left}" in said
    found = page.the_map(Store().ideas())
    assert found.loc["yield curve", "stocks"] == "no data yet: yield curve"
    assert found.loc["funding of bitcoin", "stocks"] == "only for coins"
    assert found.loc["funding of bitcoin", "coins"] == "no data yet: funding of bitcoin"


def test_an_edge_of_some_days_stands_higher_with_its_outside_number(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = fear()
    store_fred(data, "NFCI", value)
    put_in_place(monkeypatch, state_dir(), money_leads(on=value > 20), whole=True)
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["volume", "financial conditions"])
    work.step()
    ideas = summary.ranked(Store().ideas()).set_index("name")
    plain = "money traded against its year, highest third, 20 days"
    tight, easy = f"{plain}, when money is tight", f"{plain}, when money is easy"
    found = ideas["search_t"]
    assert found[tight] > found[plain] > found[easy]
    assert ideas.loc[tight, "place"] < ideas.loc[plain, "place"]


# The median needs 126 values, so the last 80 of 205 days before the cut have one.
# After the cut each of the 60 has one, and the last stands some 15 days more until it is too old.
@pytest.mark.parametrize(
    ("before", "after", "side"), [(205, 640, "to search"), (800, 60, "for the second look")]
)
def test_an_input_with_few_days_on_one_side_of_the_cut(
    data: Path, monkeypatch: pytest.MonkeyPatch, before: int, after: int, side: str
) -> None:
    index = pd.bdate_range(end="2022-12-30", periods=before).union(
        pd.bdate_range("2023-01-02", periods=after)
    )
    store_fred(data, "NFCI", pd.Series(np.sin(np.arange(len(index)) / 9), index=index))
    put_in_place(monkeypatch, state_dir(), no_skill(markets=60), whole=True)
    monkeypatch.setattr(makers, "TOSSES", 0)
    told = f"This input has 0.3 years {side}."
    hunt.start("stocks", ["financial conditions"])
    assert page.the_map(Store().ideas()).loc["financial conditions", "stocks"].endswith(told)
    work.step()
    ideas = Store().ideas()
    assert len(ideas) == 96 and ideas["search_days"].notna().all() and ideas["error"].isna().all()
    assert ideas["why"].str.endswith(told).all()
    assert told in hunt.idea(int(ideas["number"].iloc[0]))


def test_a_vix_with_few_days_before_the_cut_says_it_too(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put_in_place(monkeypatch, state_dir(), no_skill(markets=30), whole=True)
    vix = fear()
    store_fear(data, vix[vix.index >= vix[:"2022-12-31"].index[-205]])
    ideas = of(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED), makers.SIGNAL_MAKER)
    short = {idea.body.split("|")[-1] for idea in ideas if "0.3 years to search" in idea.why}
    assert short == {"fear high", "fear low"}


def test_the_seam_of_the_funding(data: Path) -> None:
    store_funding(data, "binance", 0.0001, "2020-01-01", "2025-12-31")
    store_funding(data, "bybit", 0.0009, "2022-01-01", "2025-12-31")
    days = pd.date_range("2022-12-30", "2023-01-02", freq="D")
    value, said = outside._joined(outside.INPUTS["funding"], days)
    # Three settlements a day: about 0.03% from the first file and 0.27% from the second.
    assert value.tolist() == pytest.approx([0.03, 0.03, 0.27, 0.27], rel=0.11)
    assert said == ""
    assert outside.SEAM in outside.usable(coins=True)[1]


@pytest.mark.parametrize(("there", "value"), [("binance", 0.03), ("bybit", 0.27)])
def test_one_file_of_the_funding_is_missing(data: Path, there: str, value: float) -> None:
    rate = {"binance": 0.0001, "bybit": 0.0009}[there]
    store_funding(data, there, rate, "2020-01-01", "2025-12-31")
    days = pd.date_range("2022-12-30", "2023-01-02", freq="D")
    found, said = outside._joined(outside.INPUTS["funding"], days)
    assert found.tolist() == pytest.approx([value] * 4, rel=0.11)
    assert said.startswith("One of the two files of bitcoin funding is missing. ")
    there_now, told = outside.usable(coins=True)
    assert "funding" in there_now and said in told and outside.SEAM not in told


# --- no look-ahead ---------------------------------------------------------------------------


def switch_names() -> list[str]:
    return [f"{name} {end}" for name in outside.INPUTS for end in ("high", "low")]


def test_later_values_turn_no_earlier_switch(data: Path) -> None:
    all_files(data)
    index = pd.date_range(COIN_START, periods=2200, freq="D")
    cut = 1500
    names = [*switch_names(), outside.MONTH_END]
    before = {name: outside.on_days(name, index) for name in names}
    assert all(0 < found.iloc[:cut].sum() < cut for found in before.values())
    for name, found in before.items():
        pd.testing.assert_series_equal(outside.on_days(name, index[:cut]), found.iloc[:cut])
    wave = pd.Series(np.sin(np.arange(2200) / 40), index=index)
    wave.iloc[cut:] = 50.0
    for series in ("T10Y2Y", "NFCI"):
        store_fred(data, series, wave)
    for name in ("curve high", "conditions low"):
        again = outside.on_days(name, index)
        pd.testing.assert_series_equal(again.iloc[:cut], before[name].iloc[:cut])
        assert not again.equals(before[name])


def test_a_number_on_its_own_median_turns_no_switch_on(data: Path) -> None:
    index = pd.bdate_range("2021-01-04", periods=400)
    store_fred(data, "NFCI", pd.Series(0.5, index=index))
    assert outside._joined(outside.INPUTS["conditions"], index)[0].notna().sum() > 300
    for name in ("conditions high", "conditions low"):
        assert not outside.on_days(name, index).any()


def test_a_corrected_number_counts_from_the_day_of_its_correction(data: Path) -> None:
    index = pd.bdate_range("2021-01-04", periods=400)
    weekly = pd.Series(np.arange(80) % 10 / 10, index=index[1::5])  # each Tuesday
    store_fred(data, "NFCI", weekly)
    before = outside._joined(outside.INPUTS["conditions"], index)[0]
    tuesday, thursday, next_tuesday = 301, 303, 306
    whole = pd.concat([weekly, pd.Series([99.0], index=[index[tuesday]])])
    store_fred(data, "NFCI", whole, known=[*weekly.index, index[thursday]])
    after = outside._joined(outside.INPUTS["conditions"], index)[0]
    expected = before.copy()
    expected.iloc[thursday:next_tuesday] = 99.0  # until the number of the next week is there
    assert before.iloc[thursday - 1] == weekly[index[tuesday]]
    pd.testing.assert_series_equal(after, expected)


def test_the_end_of_the_month_by_hand(data: Path) -> None:
    index = pd.bdate_range("2023-01-02", "2023-04-28")
    on = outside.on_days(outside.MONTH_END, index)
    march = [f"{day:%d}" for day in index[on.to_numpy() & (index.month == 3)]]
    assert march == ["01", "02", "03", "29", "30", "31"]
    every = pd.date_range("2023-01-01", "2023-04-30", freq="D")
    coins = outside.on_days(outside.MONTH_END, every)
    april = [f"{day:%d}" for day in every[coins.to_numpy() & (every.month == 4)]]
    assert april == ["01", "02", "03", "28", "29", "30"]


@pytest.mark.parametrize("freq", ["B", "D"])
def test_the_end_of_the_month_reads_no_later_day(freq: str) -> None:
    index = pd.date_range("2022-01-03", periods=200, freq=freq)
    whole = outside.on_days(outside.MONTH_END, index)
    for last in range(1, 200):
        cut = outside.on_days(outside.MONTH_END, index[:last])
        assert cut.tolist() == whole.iloc[:last].tolist(), last
