"""The strongest names in one paper account, through the call the owner's request reaches.

Every panel is made up here, and the ledger and the bars library are in a temporary state folder.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.rank_markets import rank_markets
from alpha_terminal.reports.words import FORBIDDEN_WORDS, run_line
from alpha_terminal.research import bars_store
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.rank_account import rank_account
from alpha_terminal.research.rank_book import (
    rank_order,
    run_book,
    schedule,
    seats,
    swap_names,
)
from alpha_terminal.research.reading import ResearchError
from lse_terminal.providers import userdata

pytestmark = pytest.mark.usefixtures("state")

SETTINGS = {"buy": 5, "hold": 15, "every": 20}
FRAMES = ("open", "high", "low", "close", "volume")


def made_up(seed: int = 1, gain: float = 0.003, days: int = 600, markets: int = 30):
    """A panel, and a slow factor whose five highest names gain `gain` more on the next day."""
    rng = np.random.default_rng(seed)
    slow = np.cumsum(rng.normal(0, 1, (days, markets)), axis=0)
    moves = rng.normal(0, 0.01, (days, markets))
    best = np.argsort(-slow[:-1], axis=1)[:, :5]
    np.put_along_axis(moves[1:], best, np.take_along_axis(moves[1:], best, axis=1) + gain, axis=1)
    opens = 100 * np.exp(np.vstack([np.zeros(markets), np.cumsum(moves, axis=0)]))
    index = pd.date_range("2021-01-04", periods=days, freq="D")
    names = [f"M{i:02d}" for i in range(markets)]
    opened, close, table = (
        pd.DataFrame(x, index=index, columns=names) for x in (opens[:-1], opens[1:], slow)
    )
    panel = SimpleNamespace(open=opened, high=close, low=opened, close=close, volume=close * 0 + 1)
    return panel, lambda p: table.reindex(p.close.index)


def held(panel, factor, **more):
    return rank_account(factor, **{"name": "made up", "panel": panel, **SETTINGS, **more})


def fill_library(markets: Mapping[Market, pd.DatetimeIndex]) -> None:
    """The bars library with a flat market for each entry, on its own days."""
    known = {}
    for market, days in markets.items():
        frame = pd.DataFrame({name: np.full(len(days), 100.0) for name in FRAMES}, index=days)
        known[market] = CleanBars(frame, 0, {})
    bars_store.refresh(None, list(markets), Pacer(), today=date(2026, 12, 1), known=known)


def by_name(panel) -> pd.DataFrame:
    """A factor that changes the best market every day, so that a ranking always trades."""
    days, markets = panel.close.shape
    turn = (np.arange(days)[:, None] + np.arange(markets)) % markets
    return pd.DataFrame(turn, index=panel.close.index, columns=panel.close.columns)


def test_a_planted_gain_shows_beside_all_names_and_chance() -> None:
    result = held(*made_up())
    rows = result.data["rows"]
    assert rows["rule"]["year_pct"] > rows["all"]["year_pct"]
    assert result.data["more_than"] > 190
    # Chance pays for as many names as the rule, so that costs do not make the difference.
    assert rows["chance"]["bought_a_year"] == pytest.approx(rows["rule"]["bought_a_year"])
    assert f"The rule made more than {result.data['more_than']} of 200 accounts" in str(result)


def test_without_a_gain_the_rule_stands_among_the_accounts_by_chance() -> None:
    found = [held(*made_up(seed, 0.0)).data["more_than"] for seed in range(10)]
    assert sum(not 10 <= count <= 190 for count in found) <= 2, found


def test_a_part_of_the_names_and_a_band_below_the_seats() -> None:
    panel, factor = made_up(days=200)
    part = held(panel, factor, buy="10%", hold="30%")
    assert (part.data["seats"], part.data["band"]) == (3, 9)
    assert len(part.data["holds"]) == 3
    assert "10% of the ranked names (3 at the last ranking)" in str(part)
    low = held(panel, factor, buy=5, hold=2)
    assert "hold (2) is below buy (5), so it is read as 5." in str(low)
    assert (low.data["band"], low.data["variants"]) == (5, 1)
    mixed = held(panel, factor, buy=5, hold="10%")
    assert "On some days hold (10%) was below buy (5)" in str(mixed)


@pytest.mark.parametrize(
    ("buy", "hold", "said"),
    [
        ("25%", 2, "below 4 (hold 2 is read as buy); "),
        (3, 5, "below 5; "),
        ("25%", "30%", "below 30% of the ranked names (5 at the last ranking); "),
    ],
)
def test_the_first_line_names_the_band_that_was_used(buy, hold, said: str) -> None:
    panel, factor = made_up(days=200, markets=16)
    own = list(panel.close.columns)
    text = str(held(panel, factor, buy=buy, hold=hold, symbols=own))
    first = text.split("\n")[0]
    assert f"a name leaves when its place is {said}" in first
    assert ("is read as buy" in first) == ("On some days hold (2) was below buy (25%)" in text)


def test_every_row_begins_on_the_day_of_the_first_ranking() -> None:
    panel, factor = made_up()

    def late(p):
        values = factor(p).copy()
        values.iloc[:120] = np.nan
        return values

    result = held(panel, late)
    assert (result.data["first"], result.data["days"]) == ("2021-05-04", 480)
    # The same panel without those days gives the same figures: nothing thins them out.
    short = SimpleNamespace(**{name: getattr(panel, name).iloc[120:] for name in FRAMES})
    again = held(short, factor)
    for name in ("rule", "no_band", "all"):
        assert result.data["rows"][name] == again.data["rows"][name]


def test_the_band_is_a_second_try_only_when_there_is_one() -> None:
    panel, factor = made_up(days=200)
    wide, same = held(panel, factor), held(panel, factor, hold=5)
    assert list(wide.data["rows"]) == ["rule", "no_band", "all", "chance"]
    assert list(same.data["rows"]) == ["rule", "all", "chance"]
    assert [row["variants"] for row in read_rows()] == [2, 1]
    assert "Without a band" not in str(same)
    assert wide.data["rows"]["no_band"] == same.data["rows"]["rule"]
    assert same.data["tries"] == 3


def test_a_short_list_of_own_funds() -> None:
    days = pd.bdate_range("2024-01-01", "2025-06-30")
    fill_library({Market(name, "etf"): days for name in ("CCC", "AAA", "BBB")})
    asked = {"name": "funds", "symbols": ["CCC", "AAA", "BBB", "ZZZ"], "every": 5}
    result = rank_account(by_name, buy=1, hold=2, **asked)
    text = str(result)
    assert "Not in the bars library: ZZZ." in text
    assert "You chose these markets knowing how they did." in text
    assert "Fund lists hold survivors only" in text
    assert "Stock lists" not in text
    (row,) = read_rows()
    assert row["market"] == "PANEL:AAA+BBB+CCC|1d"
    rank_account(by_name, buy=1, hold=2, **{**asked, "symbols": ["BBB", "CCC", "AAA"]})
    assert read_rows()[1]["look_key"] == row["look_key"]  # another order is the same look

    full = rank_account(by_name, buy=3, hold=3, **asked)
    assert str(full).startswith("There are 3 markets for 3 seats; give more markets than seats")
    assert "\n" not in str(full)
    assert len(read_rows()) == 2


WINNERS = (
    "The markets are today's list. This flatters a rule that buys past winners, because many names "
    "are on the list because they rose.",
    "The accounts by chance use the same list, so they do not take this out.",
)
PLAIN = "The markets are those of today's list, not of the list of each past day."
CHOSEN = "You chose these markets knowing how they did."


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ({}, WINNERS),
        ({"asset_class": "crypto"}, WINNERS),
        ({"asset_class": "etf"}, (PLAIN,)),
        ({"asset_class": "small"}, (PLAIN,)),
        ({"asset_class": "forex"}, (PLAIN,)),
        ({"asset_class": "futures"}, (PLAIN,)),
        ({"symbols": [f"M{i:02d}" for i in range(30)]}, (CHOSEN,)),
    ],
)
def test_the_list_of_today_flatters_past_winners_and_chance_does_not_take_it_out(
    more: dict, said: tuple[str, ...]
) -> None:
    text = str(held(*made_up(days=100), **more))
    for sentence in (*WINNERS, PLAIN, CHOSEN):
        assert text.count(sentence) == (sentence in said)
    assert len(text) < 3000


def test_the_small_stocks_say_what_their_list_leaves_out() -> None:
    panel, factor = made_up(days=100)
    text = str(held(panel, factor, asset_class="small"))
    assert "Stocks that failed earlier are missing" in text
    days = pd.bdate_range("2025-01-01", "2026-11-30")
    fill_library({Market("TINY", "stock", "small"): days})
    text = str(held(panel, factor, asset_class="small"))
    assert "Stocks that failed before 2026-12-01 are missing" in text
    assert {row["market"] for row in read_rows()} == {"PANEL:small|1d"}


def test_a_long_list_is_named_by_its_hash() -> None:
    panel, factor = made_up(days=100)
    names = list(panel.close.columns)[:13]
    held(panel, factor, symbols=names)
    code = hashlib.sha256("+".join(names).encode()).hexdigest()[:8]
    assert read_rows()[0]["market"] == f"PANEL:list-{code}|1d"


def test_no_order_is_lost_to_the_weekend_of_a_coin() -> None:
    week, every_day = (f("2024-01-01", "2025-06-30") for f in (pd.bdate_range, pd.date_range))
    fill_library(
        {
            Market("AAA", "stock"): week,
            Market("BTC/USD", "crypto"): every_day,
            Market("ETH/USD", "crypto"): every_day,
        }
    )
    symbols = ["AAA", "BTC/USD", "ETH/USD"]
    result = rank_account(by_name, name="mixed", symbols=symbols, buy=1, hold=1, every=1)
    assert result.data["no_price"] == 0
    assert result.data["days"] == len(week)
    # Two coins alone keep their weekends.
    coins = rank_account(by_name, name="coins", symbols=symbols[1:], buy=1, hold=1, every=1)
    assert coins.data["days"] == len(every_day)


def test_a_factor_that_reads_tomorrow_is_flagged() -> None:
    panel, _ = made_up(days=200)
    result = held(panel, lambda p: p.close.shift(-1))
    assert "Look-ahead suspected: factor values up to" in str(result)
    (row,) = read_rows()
    assert row["labels"] == ["lookahead-suspected"]
    assert row["readings"]["alphaLookaheadFlags"] > 0


def test_later_bars_do_not_change_the_account_before_them() -> None:
    panel, factor = made_up()
    later = SimpleNamespace(**{name: getattr(panel, name).copy() for name in FRAMES})
    for name in FRAMES:
        getattr(later, name).iloc[400:] *= np.linspace(0.5, 2, 30)

    def turned(p):
        values = factor(p).copy()
        values.iloc[400:] = values.iloc[400:, ::-1].to_numpy()
        return values

    held(panel, factor, sleeves=4)
    held(later, turned, sleeves=4)
    first, second = (load_result(row["result_sha256"])["returns"] for row in read_rows())
    assert first[:399] == second[:399]
    assert first[399:] != second[399:]


def test_the_one_row_and_the_stored_account() -> None:
    panel, factor = made_up()
    result = held(panel, factor, commission_pct=0.2, no_trade=20)
    (row,) = read_rows()
    assert (row["kind"], row["market"], row["variants"]) == ("rank_account", "PANEL:stock|1d", 2)
    assert (row["variant_sharpes"], row["labels"], row["error"]) == ([], [], None)
    assert set(row["readings"]) == {"sharpeRatio", "alphaTrialCount", "alphaLookaheadFlags"}
    assert row["readings"]["sharpeRatio"] == result.data["rows"]["rule"]["sharpe"]
    assert row["options"] == {
        "buy": "5",
        "hold": "15",
        "every": 20,
        "sleeves": 1,
        "no_trade": 20.0,
        "commission_pct": 0.2,
        "capital": 100000.0,
        "symbols": None,
        "name": "made up",
    }
    assert row["costs"]["pct"] == 0.2
    assert row["costs"]["total"] > 0
    stored = load_result(row["result_sha256"])
    assert len(stored["returns"]) == len(panel.close) - 1
    growth = float(np.prod(1 + np.array(stored["returns"])))
    # The printed return a year is that of the stored account.
    year = (growth ** (365.25 * 599 / 599 / 600) - 1) * 100
    assert result.data["rows"]["rule"]["year_pct"] == pytest.approx(year, rel=1e-6)
    assert list(runs_frame([row])["k_rank_account"]) == [1.0]
    assert run_line(row, "Last run") == "Last run: run 1, Rank account, PANEL:stock 1d."


def test_the_same_call_twice_is_one_look_beside_the_panel_tests(without_repeat) -> None:
    panel, factor = made_up(days=200)
    panel_test(factor, name="made up", panel=panel)
    texts = [str(held(panel, factor)) for _ in range(2)]
    assert "(run 2; 3 tries so far)" in texts[0]
    fresh = "Counted as 2 tries at PANEL:stock|1d (run 2;"
    no_new = "The same look as run 2, so no new try (run 3;"
    assert texts[0].replace(fresh, no_new) == without_repeat(texts[1]) != texts[0]
    keys = [row["look_key"] for row in read_rows()[1:]]
    assert keys[0] == keys[1]
    held(panel, factor, sleeves=2)
    assert read_rows()[-1]["look_key"] != keys[0]


def test_the_rankings_of_one_function_are_a_look_each_whatever_their_name() -> None:
    panel, _ = made_up(days=200)

    def change(days: int):
        return lambda p: p.close.pct_change(days)

    found = [held(panel, change(n)).data["tries"] for n in (10, 30)]
    found.append(held(panel, change(10)(panel), name="a table").data["tries"])
    assert found == [2, 4, 4]


def test_a_factor_that_raises_is_an_error_row_of_this_kind() -> None:
    panel, _ = made_up(days=100)
    said = "The factor function failed: ValueError: boom."

    def broken(p):
        raise ValueError("boom")

    assert str(held(panel, broken)) == said
    (row,) = read_rows()
    assert (row["kind"], row["labels"], row["variants"]) == ("rank_account", ["error"], 0)
    assert row["error"] == said


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        ({"name": ""}, "Give the test a name"),
        ({"buy": 0}, "Give buy as a whole number of names"),
        ({"hold": "120%"}, "Give hold as a whole number of names"),
        ({"every": 0}, "Give every as a whole number"),
        ({"sleeves": 21}, "from 1 to every (20)"),
        ({"no_trade": -1}, "Give no_trade as a percentage"),
        ({"capital": 0}, "Give capital as an amount"),
        ({"symbols": "M01"}, "Give symbols as a list"),
        ({"buy": 30}, "There are 30 markets for 30 seats"),
        ({"asset_class": "crypto-wide"}, 'use asset_class="crypto"'),
    ],
)
def test_a_wrong_request_is_one_sentence_and_no_row(wrong: dict, said: str) -> None:
    result = held(*made_up(days=50), **wrong)
    assert said in str(result)
    assert "\n" not in str(result)
    assert read_rows() == []


def test_too_few_names_with_a_factor_is_one_sentence_and_no_row() -> None:
    panel, factor = made_up(days=50)
    result = held(panel, lambda p: factor(p).iloc[:, :19])
    assert "a ranking needs at least 20 names" in str(result)
    assert read_rows() == []


def test_the_text_is_short_and_holds_what_the_owner_must_know() -> None:
    panel, factor = made_up(markets=60)
    renamed = {name: f"LONGNAME{i:02d}.F" for i, name in enumerate(panel.close.columns)}
    for name in FRAMES:
        setattr(panel, name, getattr(panel, name).rename(columns=renamed))
    symbols = [*renamed.values(), *(f"MISSING{i:02d}.F" for i in range(60))]
    result = held(
        panel,
        lambda p: factor(p).rename(columns=renamed),
        name="a long name " * 30,
        symbols=symbols,
        buy=25,
        hold=26,
        sleeves=4,
        no_trade=20,
        commission_pct=0,
    )
    text = str(result)
    assert len(text) < 3000
    assert "commission 0, so not after costs" in text
    assert re.search(r"Holds now: (LONGNAME\d\d\.F, ){19}LONGNAME\d\d\.F and \d+ more; last", text)
    for sentence in (
        "earlier part (2021-01-04 to 2022-02-08) beside recent part",
        "Orders fill at the first price of the UTC day. For stocks that is a trade outside New",
        "Look-ahead: none found on 5 shorter panels.",
        "accounts by chance: the same rule, seats and days with the names swapped at random",
        "so sleeves share names as often.",
        "they are not best values",
    ):
        assert text.count(sentence) == 1
    assert " trades" not in text
    assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))
    assert read_rows()[0]["labels"] == ["costs-off"]
    json.dumps(result.data, allow_nan=False)


def test_a_ledger_that_cannot_be_written_never_withholds_the_result() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("damaged\n")
    result = held(*made_up(days=100))
    assert str(result).splitlines()[1].startswith("Not recorded; not in the try count.")
    assert "By chance, middle" in str(result)
    assert "Counted as" not in str(result)


def rows_of(**more) -> dict:
    return held(*made_up(), commission_pct=0.1, **more).data["rows"]


def test_no_trade_leaves_kept_names_alone_and_saves_commission() -> None:
    often, seldom = rows_of(no_trade=0), rows_of(no_trade=90)
    assert seldom["rule"]["cost_pct_a_year"] < often["rule"]["cost_pct_a_year"]


def test_four_sleeves_buy_more_names_than_one() -> None:
    one, four = rows_of(sleeves=1), rows_of(sleeves=4)
    assert four["rule"]["bought_a_year"] > one["rule"]["bought_a_year"]


def test_a_shorter_time_between_rankings_buys_more_names() -> None:
    slow, fast = rows_of(every=20), rows_of(every=5)
    assert fast["no_band"]["bought_a_year"] > slow["no_band"]["bought_a_year"]


def test_the_band_buys_fewer_names_than_no_band() -> None:
    rows = rows_of()
    assert rows["rule"]["bought_a_year"] < rows["no_band"]["bought_a_year"]


def test_all_ranked_names_is_the_equal_weight_account_by_hand() -> None:
    panel, factor = made_up()
    found = held(panel, factor, commission_pct=0).data["rows"]["all"]
    # Ranked at the close of days 0, 20, 40, ..., so all 30 names are made equal at the next open.
    opened, last = panel.open.to_numpy(), panel.close.to_numpy()[-1]
    prices = [*opened[1::20], last]
    growth = np.prod([np.mean(b / a) for a, b in zip(prices[:-1], prices[1:], strict=True)])
    year = (growth ** (365.25 / len(opened)) - 1) * 100
    assert found["year_pct"] == pytest.approx(year, rel=1e-6)


def by_chance(panel, table: pd.DataFrame, look_key: str, rate: float) -> list[float]:
    """The return a year of 200 accounts drawn from the seed that the order gives."""
    opened, close = panel.open.to_numpy(), panel.close.to_numpy()
    dates = schedule(0, len(close), 20, 1)

    def end(partners: np.ndarray) -> float:
        return run_book(
            opened,
            close,
            [lambda ranked, names: seats(ranked, names, 5, 15)],
            lambda at: swap_names(
                rank_order(table.to_numpy()[at], np.isfinite(close[at])), partners
            ),
            dates,
            count=5,
            capital=100_000,
            rate=rate,
        ).equity[-1]

    seed = int.from_bytes(hashlib.sha256(f"rank-account:{look_key}".encode()).digest()[:8], "big")
    markets = close.shape[1]
    ends = [end(np.random.default_rng([seed, i]).permutation(markets)) for i in range(200)]
    return [((end / 100_000) ** (365.25 / len(close)) - 1) * 100 for end in ends]


def test_the_accounts_by_chance_follow_the_look_key() -> None:
    panel, factor = made_up(days=200)
    first = held(panel, factor, commission_pct=0.1).data["rows"]
    years = by_chance(panel, factor(panel), read_rows()[0]["look_key"], 0.001)
    chance = first["chance"]
    assert chance["year_pct"] == pytest.approx(np.median(years), rel=1e-6)
    assert [chance["low_pct"], chance["high_pct"]] == pytest.approx(
        np.percentile(years, [5, 95]).tolist(), rel=1e-6
    )
    again = held(panel, factor, commission_pct=0.1).data["rows"]
    assert again["chance"] == chance
    # Twice the money is another look key and the same rule, so only the draw can differ.
    second = held(panel, factor, commission_pct=0.1, capital=200_000).data["rows"]
    assert second["rule"]["year_pct"] == pytest.approx(first["rule"]["year_pct"])
    assert second["chance"]["low_pct"] != pytest.approx(chance["low_pct"])


@pytest.fixture
def booked(monkeypatch: pytest.MonkeyPatch) -> list[SimpleNamespace]:
    """Every account that a call books: the rule first, the 200 by chance last."""
    made = []

    def seen(opened, close, choose, ranked, dates, **more):
        book = run_book(opened, close, choose, ranked, dates, **more)
        orders = [ranked(at).tolist() for at in sorted({d for days in dates for d in days})]
        made.append(SimpleNamespace(book=book, orders=orders))
        return book

    monkeypatch.setattr("alpha_terminal.research.rank_account.run_book", seen)
    return made


def test_both_sleeves_of_an_account_by_chance_hold_the_same_name(booked: list) -> None:
    days = pd.date_range("2024-01-01", periods=12, freq="D")
    prices = np.full((12, 4), 100.0)
    prices[6:] = [100, 110, 120, 130]
    close = pd.DataFrame(prices, index=days, columns=list("ABCD"))
    panel = SimpleNamespace(**dict.fromkeys(FRAMES, close))
    ranking = pd.DataFrame(np.tile([4.0, 3, 2, 1], (12, 1)), index=days, columns=close.columns)
    settings = {"buy": 1, "hold": 1, "every": 2, "sleeves": 2, "commission_pct": 0}
    held(panel, ranking, symbols=list("ABCD"), **settings)
    chance = [made.book for made in booked[-200:]]
    ends = {round(float(book.equity[-1]), 6) for book in chance}
    assert ends == {100_000, 110_000, 120_000, 130_000}
    assert max(book.names.max() for book in chance) == 1


def test_accounts_by_chance_share_names_as_often_as_the_rule(booked: list) -> None:
    held(*made_up(days=300), sleeves=4)
    rule, chance = booked[0].book, [made.book for made in booked[-200:]]
    assert rule.names.max() > 5  # the sleeves share most names, not all
    for book in chance:
        assert book.names.tolist() == rule.names.tolist()
        assert book.bought == rule.bought
    assert len({float(book.equity[-1]) for book in chance}) == 200


def test_accounts_by_chance_when_half_of_the_markets_start_late(booked: list) -> None:
    panel, factor = made_up(days=300, markets=34)
    for name in FRAMES:
        frame = getattr(panel, name).copy()
        for at in range(17):
            frame.iloc[: 20 + 10 * at, 2 * at] = np.nan
        setattr(panel, name, frame)
    held(panel, factor, sleeves=4)
    rule, chance = booked[0], booked[-200:]
    assert len(rule.orders[0]) < len(rule.orders[-1]) == 34
    for made in chance:
        assert [sorted(order) for order in made.orders] == [sorted(o) for o in rule.orders]
    middle = np.median([made.book.bought for made in chance])
    assert middle == pytest.approx(rule.book.bought, rel=0.1)


def test_the_markets_of_an_own_list_stand_in_the_order_of_the_prices() -> None:
    days = pd.bdate_range("2024-01-01", "2025-06-30")
    kinds = {"CCC": "stock", "AAA": "etf", "BBB": "stock"}
    fill_library({Market(name, kind): days for name, kind in kinds.items()})
    seen = []

    def factor(p):
        seen.append(([(m.symbol, m.asset_class) for m in p.markets], list(p.close.columns)))
        return by_name(p)

    rank_account(factor, name="own", symbols=["CCC", "AAA", "BBB"], buy=1, hold=2)
    assert seen
    for markets, columns in seen:
        assert columns == ["AAA", "BBB", "CCC"]
        assert markets == [(name, kinds[name]) for name in columns]


def test_a_symbol_with_one_bar_has_too_few_bars_and_is_not_missing() -> None:
    days = pd.bdate_range("2024-01-01", "2025-06-30")
    fill_library(
        {Market(name, "etf"): days for name in ("AAA", "BBB", "CCC")}
        | {Market("NEW", "etf"): days[-1:]}
    )
    asked = {"name": "own", "symbols": ["AAA", "BBB", "CCC", "NEW", "ZZZ"], "hold": 3}
    result = rank_account(by_name, buy=1, **asked)
    full = rank_account(by_name, buy=3, **asked)
    for text in (str(result), str(full)):
        assert "Not in the bars library: ZZZ." in text
        assert "Too few bars (fewer than 2): NEW." in text
    assert (result.data["missing"], result.data["short"]) == (["ZZZ"], ["NEW"])


def test_a_named_market_that_only_my_data_has_is_said_and_not_read() -> None:
    days = pd.bdate_range("2024-01-01", "2025-06-30")
    fill_library({Market(name, "etf"): days for name in ("AAA", "BBB", "CCC")})
    said = "My Data has a file named RIVER, but a ranking reads the bars library only."

    def texts() -> list[str]:
        asked = {"name": "own", "symbols": ["AAA", "BBB", "CCC", "RIVER"], "hold": 3}
        with pytest.raises(ResearchError) as few:
            rank_markets(symbols=["AAA", "RIVER"])
        return [*(str(rank_account(by_name, buy=n, **asked)) for n in (1, 3)), str(few.value)]

    assert not any("My Data" in text for text in texts())
    flat = dict.fromkeys(("open", "high", "low", "close", "volume"), 1.0)
    userdata.import_csv("RIVER", pd.DataFrame({"time": days, **flat}).to_csv(index=False))
    assert all(text.count(said) == 1 for text in texts())
