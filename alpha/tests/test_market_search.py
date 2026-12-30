"""The search of single markets: known answers by hand, a planted edge, noise, no look-ahead."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks, own_rows
from alpha_terminal.hunt.signals import SIGNALS
from alpha_terminal.ideas.know_parts import Research, tries_words
from alpha_terminal.market_search import search
from alpha_terminal.market_search.effects import every_rule, last_of, one_rule
from alpha_terminal.market_search.luck import best_rule, next_returns, paid
from alpha_terminal.market_search.report import script_of, write_page
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.terminal_api import TerminalApi

DAYS = sessions("2016-01-04", "2025-12-30")


def market(seed: int, tuesday: float = 0.0, link: float = 0.0) -> pd.DataFrame:
    """Made-up bars; `tuesday` is added to the move from each Tuesday's open to the next open, and
    `link` is the part of each move that the next one repeats."""
    rng = np.random.default_rng(seed)
    moves = rng.normal(0, 0.012, len(DAYS))
    for i in range(1, len(moves) if link else 0):
        moves[i] += link * moves[i - 1]
    moves += tuesday * ((DAYS.day_of_week == 1) - 0.2)
    opens = 100 * np.exp(np.r_[0, np.cumsum(moves)[:-1]])
    close = opens * np.exp(moves * 0.6)
    top, low = np.maximum(opens, close), np.minimum(opens, close)
    return pd.DataFrame(
        {
            "ts": DAYS.as_unit("s").asi8,
            "open": opens,
            "high": top * (1 + rng.uniform(0, 0.005, len(DAYS))),
            "low": low * (1 - rng.uniform(0, 0.005, len(DAYS))),
            "close": close,
            "volume": rng.lognormal(12, 0.3, len(DAYS)),
        }
    )


@pytest.fixture
def ask(monkeypatch: pytest.MonkeyPatch):
    """`search_markets` on made-up bars; the ledger row is kept in `ask.rows`."""

    def go(frames: dict[str, pd.DataFrame], **options: object):
        monkeypatch.setattr(search, "market_bars", lambda name, my_data=False: frames[name])
        monkeypatch.setattr(
            search, "write_look", lambda row: go.rows.append(row) or (1, "", Same())
        )
        monkeypatch.setattr("alpha_terminal.market_search.report.write_page", lambda data: "")
        return search.search_markets(list(frames), **options)

    go.rows = []
    return go


class Page:
    name = "Search of single markets"


class Same:
    def counted(self, run: int, line: str) -> str:
        return line


def test_a_hold_counts_from_the_last_signal() -> None:
    on = np.array([False, True, False, False, True, False])
    assert last_of(on, 2).tolist() == [False, True, True, False, True, True]
    assert last_of(on, 3).tolist() == [False, True, True, True, True, True]
    assert last_of(on, 0).tolist() == on.tolist()


def test_a_bar_that_says_in_earns_from_the_next_open_to_the_one_after() -> None:
    assert next_returns(pd.Series([100, 110, 121, 60.5])) == pytest.approx([0.1, -0.5])


def test_the_figures_of_a_rule_by_hand() -> None:
    moves = np.array([0.02, 0.0, 0.01, -0.01])
    got = paid(np.array([True, False, True, True]), moves, 1, 0.001)
    # Mean of 2%, 1%, -1% is 0.6667%; three sides of 0.1% over three days; a usual day is 0.5%.
    assert (got["days"], got["trades"]) == (3, 2)
    assert got["a_day"] == pytest.approx(0.6667 - 0.1, abs=1e-4)
    assert got["over"] == pytest.approx(0.0667, abs=1e-4)
    # The first two days are out of the market: nothing to say, and no 0.
    assert paid(np.zeros(4, bool), moves, 1, 0.001)["over"] is None


def test_no_rule_reads_a_later_bar_or_a_price_level() -> None:
    df = market(3)
    rules, columns = every_rule(df)
    for cut in (700, 1501, 2222):
        changed = df.copy()
        changed.loc[cut:, ["open", "high", "low", "close"]] *= 3
        assert np.array_equal(every_rule(changed)[1][:cut], columns[:cut])
        assert np.array_equal(every_rule(df[:cut].reset_index(drop=True))[1], columns[:cut])
    split = df.assign(**{name: df[name] / 7 for name in ("open", "high", "low", "close")})
    # Rounding can turn a tie, such as a close equal to an average.
    assert (every_rule(split)[1] != columns).mean() < 1e-4
    assert len({(rule.words, rule.hold) for rule in rules}) == len(rules) == 1139


def test_the_list_reads_the_signals_of_the_hunt() -> None:
    words = {rule.words for rule in every_rule(market(3))[0] if rule.family == "own year"}
    assert len(SIGNALS) == 12
    assert words == {
        f"{name} enters the {end} tenth of its own year"
        for name in SIGNALS
        for end in ("highest", "lowest")
    }


def test_later_bars_do_not_choose_another_calendar_for_the_earlier_ones() -> None:
    # US sessions for 700 bars, then every weekday: read as a whole it is no US market.
    days = DAYS[:700].append(pd.bdate_range(DAYS[699] + pd.Timedelta(days=1), periods=1800))
    df = market(3)[:2500].assign(ts=days.as_unit("s").asi8)
    cut = every_rule(df[:800].reset_index(drop=True))[1]
    assert np.array_equal(every_rule(df)[1][:800], cut)


def test_a_planted_tuesday_is_found_with_its_own_holding_time(ask) -> None:
    frames = {f"N{n}": market(n) for n in range(5)} | {"EDGE": market(99, tuesday=0.006)}
    found = ask(frames)
    best = found.data["markets"][0]
    assert (best["symbol"], best["words"], best["hold"]) == ("EDGE", "every Tuesday", 1)
    assert best["corrected"] < 0.01
    assert best["earlier"]["over"] > 0 < best["recent"]["over"]
    assert "EDGE: every Tuesday; in at its open, hold 1 day." in found.text
    assert "Nothing found is not nothing there." in found.text
    held = one_rule(frames["EDGE"], "every Tuesday", 1)
    assert set(DAYS[np.flatnonzero(held) + 1].day_of_week) == {1}
    assert "one_rule(df, 'every Tuesday', 1)" in script_of(best)


def test_an_edge_smaller_than_its_costs_is_no_find(ask) -> None:
    best = ask({"SMALL": market(99, tuesday=0.0015)}).data["markets"][0]
    assert best["corrected"] > 0.05


def test_a_short_edge_needs_shorts(ask) -> None:
    frames = {"DOWN": market(99, tuesday=-0.006)}
    assert ask(frames, shorts=True).data["markets"][0]["side"] == -1
    assert "sell short, in at its open, hold 1 day" in ask(frames, shorts=True).text
    assert ask(frames).data["markets"][0]["side"] == 1


def test_the_answer_says_what_the_figures_leave_out(ask) -> None:
    frames = {"DOWN": market(99, tuesday=-0.006)}
    free = ask(frames, shorts=True, commission_pct=0)
    assert "over a usual day" in free.text and ", not after costs; earlier" in free.text
    assert ", after costs;" not in free.text
    # 2 x 5.6 x the spread of a day / root of the bars, for a rule in on one day of five.
    (row,) = free.data["markets"]
    assert f"when it pays {11.2 * row['swing'] / row['bars'] ** 0.5:.2f}% a day" in free.text
    assert "The cost of borrowing the shares for a short trade is not counted." in free.text
    assert "UTC days with extended hours" in free.text and "last third of the bars" in free.text
    files = ask(frames, my_data=True)
    assert "UTC days with extended hours" not in files.text
    assert ask.rows[-1]["bars_note"].startswith("Data: My Data file 'DOWN'")
    assert ask.rows[0]["bars_note"] == "" and "borrowing" not in files.text


def test_the_page_holds_every_market_and_what_the_figures_leave_out(
    ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = []
    monkeypatch.setattr(
        "alpha_terminal.market_search.report.write_named_page",
        lambda key, name, blocks: kept.extend(b["text"] for b in blocks) or Page(),
    )
    data = ask({"A": market(1), "B": market(2)}).data
    assert write_page(data).startswith("Every market has its line on the page")
    page = " ".join(kept)
    assert "A: " in page and "B: " in page and "hold survivors only" in page


def test_the_small_stocks_are_no_market(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SetupLabError, match="does not read the small stocks"):
        search.search_markets("small")


def test_a_price_that_never_moves_has_no_best_rule(ask) -> None:
    flat = market(1).assign(open=50.0, high=50.0, low=50.0, close=50.0)
    found = ask({"A": market(1), "FLAT": flat})
    assert found.data["markets"][-1]["words"] == "" and found.data["markets"][-1]["p"] == 1.0
    assert "No rule stands apart from luck in 2: A, FLAT." in found.text


def test_noise_gives_even_luck_numbers() -> None:
    p = []
    for seed in range(60):
        df = market(1000 + seed)
        rules, columns = every_rule(df)
        families = np.array([rule.family for rule in rules])
        p.append(best_rule(columns[:-2], families, next_returns(df["open"]), cost=0.001).p)
    p = np.array(p)
    assert 0.3 < p.mean() < 0.7
    assert (p <= 0.05).sum() <= 8  # 3 are expected; more than 8 come once in 300 times


def test_the_tries_and_the_ledger_row(ask) -> None:
    found = ask({"A": market(1), "B": market(2)})
    (row,) = ask.rows
    assert (row["kind"], sorted(row["symbols"]), row["variants"]) == (
        "market_search",
        ["A", "B"],
        1139,
    )
    assert "1,139 rules on each (2,278 tries)" in found.text
    assert 0 < len(row["variant_sharpes"]) <= 200


def test_a_market_whose_days_follow_each_other_says_so_in_its_line(ask) -> None:
    said = "Its days follow each other a little, so its luck number is too good."
    linked = market(99, tuesday=0.006, link=0.2)
    turning = market(99, tuesday=0.006, link=-0.2)
    text = ask({"LINKED": linked, "TURNS": turning, "EDGE": market(99, tuesday=0.006)}).text
    told = {line.split(":")[0]: said in line for line in text.replace("\n  ", " ").split("\n")}
    assert (told["LINKED"], told["TURNS"], told["EDGE"]) == (True, True, False)


def test_every_market_that_was_not_read_is_named(ask, monkeypatch: pytest.MonkeyPatch) -> None:
    short = {f"T{n}": market(n)[:300] for n in range(8)}
    kept = []
    monkeypatch.setattr(
        "alpha_terminal.market_search.report.write_named_page",
        lambda key, name, blocks: kept.extend(b["text"] for b in blocks) or Page(),
    )
    found = ask({"A": market(1)} | short)
    assert all(name in found.text for name in short)
    write_page(found.data)
    assert all(f"{name} was not read. 300 daily bars" in " ".join(kept) for name in short)
    none = ask(short).text
    assert "No market was read" in none and all(name in none for name in short)


def test_a_short_file_is_named_and_does_not_stop_the_others(ask) -> None:
    found = ask({"A": market(1), "TINY": market(2)[:300]})
    assert "TINY was not read. 300 daily bars; the search needs 500." in found.text
    assert [row["symbol"] for row in found.data["markets"]] == ["A"]


def test_the_markets_left_when_the_time_is_up_are_named(ask, monkeypatch) -> None:
    clock = iter([0, 0, 9, 9])  # the start, before A, before B
    monkeypatch.setattr(search, "monotonic", lambda: next(clock))
    found = ask({"A": market(1), "B": market(2), "C": market(3)}, seconds=5)
    assert [row["symbol"] for row in found.data["markets"]] == ["A"]
    assert "The 5 seconds were used up. Not read yet: B, C." in found.text
    clock = iter([0, 9])
    text = ask({"A": market(1)}, seconds=5).text
    assert "No market was read" in text and "Not read yet: A." in text


def test_all_markets_left_are_named(ask, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0, 0, 9])
    monkeypatch.setattr(search, "monotonic", lambda: next(clock))
    text = ask({"A": market(1)} | {f"L{n}": market(2) for n in range(9)}, seconds=5).text
    assert "Not read yet: L0, L1, L2, L3, L4, L5, L6, L7, L8." in text


def test_every_price_file_is_read_when_no_name_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    held = {"A": {"kind": "ohlcv"}, "MACRO": {"kind": "series"}, "B": {}}
    monkeypatch.setattr(search.userdata, "load_manifest", lambda: held)
    assert search._names(None, True) == ["A", "B"]
    with pytest.raises(SetupLabError, match="Name markets or a group"):
        search.search_markets()
    with pytest.raises(SetupLabError, match="Name markets or a group"):
        search.search_markets([])
    monkeypatch.setattr(search.userdata, "load_manifest", dict)
    with pytest.raises(SetupLabError, match="there is none"):
        search._names(None, True)


@pytest.mark.usefixtures("state")
def test_a_group_of_the_library_and_the_tries_at_its_markets() -> None:
    frames = {Market("X01", "etf"): market(1), Market("X02", "etf"): market(2)}
    known = {
        one: CleanBars(df.drop(columns="ts").set_axis(DAYS), 0, {}) for one, df in frames.items()
    }
    refresh(TerminalApi(), list(known), Pacer(), today=date(2025, 12, 31), known=known)
    found = search.search_markets("ETFs")
    assert sorted(row["symbol"] for row in found.data["markets"]) == ["X01", "X02"]
    assert "hold survivors only" in found.text and "Prices leave dividends out" in found.text
    assert "The page was not written." in found.text  # no terminal answers in a test
    rows = read_rows()
    assert len(rows) == 1
    assert "(0 your own, the others by ALPHA's own searches)" in tries_words(rows, ["X01|1d"])
    assert sorted(Research(rows=rows).hunted()) == ["X01", "X02"]
    assert earlier_looks(rows, "X01|1d", "")[0] == 1139
    assert earlier_looks(own_rows(rows), "X01|1d", "")[0] == 0
    assert "so no new try" in search.search_markets("ETFs").text
    assert earlier_looks(read_rows(), "X01|1d", "")[0] == 1139


def test_the_printed_script_makes_the_same_trades_in_the_engine(ask) -> None:
    df = market(99, tuesday=0.006)
    best = ask({"EDGE": df}).data["markets"][0]
    result = AlphaEngine().run(script_of(best), df, "EDGE", "1d", {})
    assert result.stats["totalTrades"] == best["whole"]["trades"]
    assert result.stats["alphaLookaheadFlags"] == 0


@pytest.mark.usefixtures("state")
def test_a_backtest_of_a_find_counts_the_tries_of_the_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = market(99, tuesday=0.006)
    monkeypatch.setattr(search, "market_bars", lambda name, my_data=False: df)
    best = search.search_markets(["EDGE"]).data["markets"][0]
    stats = AlphaEngine().run(script_of(best), df, "EDGE", "1d", {}).stats
    assert (stats["alphaTrialCount"], stats["alphaOwnTrialCount"]) == (1140, 1)
    assert "ALPHA's own searches also tried 1139 ideas" in stats["alphaNotes"]
    assert stats["alphaDeflatedSharpe"] > 0.5  # a planted edge is not lost among the tries


@pytest.mark.usefixtures("state")
def test_the_same_search_with_one_new_bar_names_the_first_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = {"A": market(1), "B": market(2), "C": market(3)}
    bars = 599

    def bars_of(name: str, my_data: object = False) -> pd.DataFrame:
        return frames[name][:bars]

    monkeypatch.setattr(search, "market_bars", bars_of)
    older = "The same test was made before on older bars: run 1 on "
    assert "made before" not in search.search_markets(["A", "B"]).text
    bars = 600
    for markets, other in (
        (["A", "C"], {}),
        (["A", "B"], {"shorts": True}),
        (["A", "B"], {"commission_pct": 0.2}),
    ):
        assert "made before" not in search.search_markets(markets, **other).text
    text = search.search_markets(["B", "A"]).text  # the order of the markets says nothing
    assert text.count("made before") == 1 and older in text
    assert f"on bars to {DAYS[598]:%Y-%m-%d}." in text and "no new try" not in text
    bars = 601
    assert "made before" not in search.search_markets(["A", "B"], my_data=["B"]).text


def test_the_calendar_follows_the_days_on_which_a_market_trades() -> None:
    every = pd.date_range("2016-01-03", periods=2500)
    abroad = pd.bdate_range("2016-01-04", periods=2500).delete([31, 800])
    for days, count, has, has_not in (
        (every, 1147, {"every Saturday", "every Sunday"}, set()),
        (every[every.day_of_week != 5], 1143, {"every Sunday"}, {"every Saturday"}),
        (abroad, 1139, {"every Friday"}, {"every Saturday", "every Sunday"}),
    ):
        df = market(5)[: len(days)].assign(ts=days.as_unit("s").asi8)
        rules, columns = every_rule(df)
        words = [rule.words for rule in rules]
        assert len(rules) == count
        assert has <= set(words) and not has_not & set(words)
        if "every Sunday" in has:
            held = columns[:-1, words.index("every Sunday")]
            assert set(days[np.flatnonzero(held) + 1].day_of_week) == {6}


def test_bad_data_and_joined_contracts_are_said_once(ask) -> None:
    fallen = market(1)
    fallen.loc[1200:, ["open", "high", "low", "close"]] *= 0.4
    said = "How LSE joins one contract to the next is not known"
    text = ask({"W05.F": fallen, "B": market(2)}).text
    assert text.count(said) == 1 and "1 of 2 markets has a one-day move over 50% up" in text
    assert said not in ask({"W05.F": fallen}, my_data=True).text
    assert said not in ask({"W05": fallen}).text


def test_many_finds_stay_short_enough_to_quote(ask) -> None:
    text = ask({f"M{n:02d}": market(n, tuesday=0.008) for n in range(30)}).text
    assert len(text) < 9000
    assert "more with a corrected number to 20% are on the page" in text
    assert text.count("every Tuesday; in at its open, hold 1 day") > 15
