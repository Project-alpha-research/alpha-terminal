"""A repeat of an old test is named also after new bars, by its settings or by what its rule said.

Seams: the printed answers and the ledger rows. The markets are made up. A call is made on bars 0 to
398 and again on bars 0 to 399, as a new day brings it. `test_repeats.py` holds the repeats on equal
bars; this file is its second half, because a rule on many markets needs a library of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.rank_markets import rank_markets
from alpha_terminal.rank_markets import study as rank_study
from alpha_terminal.research import bars_store
from alpha_terminal.research.adds_anything import adds_anything
from alpha_terminal.research.character import character, character_table
from alpha_terminal.research.correlations import correlations
from alpha_terminal.research.pair_trade import pair_trade
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.rank_account import rank_account
from alpha_terminal.research.two_markets import two_markets
from alpha_terminal.research.volatility_ahead import volatility_ahead
from alpha_terminal.setup_lab import candle_table, scan_setup, setup_many, take_apart
from alpha_terminal.shapes import lookalike, mine_shapes
from alpha_terminal.trade_filter import study as filter_study
from alpha_terminal.trade_filter.study import trade_filter

FIRST_DAY = pd.Timestamp("2021-01-01")
TODAY = f"{datetime.now(UTC):%Y-%m-%d}"
BEFORE = "was made before"
OLDER = "The same test was made before on older bars: run "
SIX = (50, 100, 150, 200, 250, 300)

pytestmark = pytest.mark.usefixtures("state")


def market(number: int, bars: int) -> pd.DataFrame:
    """A random walk; a longer one of the same number begins with the same bars."""
    steps = np.random.default_rng([5, number]).normal(0, 0.01, 2000)[:bars]
    close = 100 * np.exp(np.cumsum(steps))
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close) * 1.005, np.minimum(opened, close) * 0.995
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=pd.date_range(FIRST_DAY, periods=bars))


def fill(bars: int, numbers: range | tuple[int, ...] = range(3)) -> None:
    """The library with the markets M00, M01 and so on, each of `bars` daily bars."""
    rows = {}
    for number in numbers:
        name, frame = f"M{number:02d}", market(number, bars)
        bars_store._write_bars(name, frame)
        rows[name] = {
            "symbol": name, "asset_class": "stock", "rows": bars,
            "first": f"{frame.index[0]:%Y-%m-%d}", "last": f"{frame.index[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)


def older(run: int, bars: int) -> str:
    last = FIRST_DAY + pd.Timedelta(days=bars - 1)
    return f"{OLDER}{run} on {TODAY}, on bars to {last:%Y-%m-%d}."


def text_of(answer: object) -> str:
    text = answer["text"] if isinstance(answer, dict) else str(answer)
    return text.replace("yearly choice was made before", "")  # a sentence of the pair trade


def lab_scores(program: str, question: dict, seconds: float) -> dict:
    """A stand-in for the models: the same scores for the same days, whatever comes later."""
    shape = question["bars"]["close"].shape
    scores = np.random.default_rng(3).normal(size=(2000, shape[1]))[: shape[0]]
    scores[: question["folds"][0]["read"][0]] = np.nan
    return {"scores": scores, "shuffled": scores[None], "today": scores[-1], "fits": 1}


@pytest.fixture(autouse=True)
def lab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rank_study, "run_lab", lab_scores)


# --- a call that is known by its settings ---------------------------------------------------------


def candles(horizon: int = 5) -> object:
    return candle_table(bars_store.stored_bars("M00"), symbol="M00", horizon=horizon)


# Each call, the same call with one other argument, and the bars of the first ask.
SETTINGS: dict[str, tuple[Callable, Callable, int]] = {
    "pair_trade": (
        lambda: pair_trade("M00", "M01"),
        lambda: pair_trade("M00", "M01", borrow_pct=2.0),
        399,
    ),
    "candle_table": (candles, lambda: candles(4), 399),
    "rank_markets": (rank_markets, lambda: rank_markets(4), 799),
    "two_markets": (
        lambda: two_markets("M00", "M01"),
        lambda: two_markets("M00", "M02"),
        399,
    ),
    "correlations": (
        lambda: correlations(["M00", "M01"]),
        lambda: correlations(["M00", "M02"]),
        399,
    ),
    "character": (lambda: character("M00"), lambda: character("M01"), 399),
    "character_table": (character_table, lambda: character_table("stock"), 399),
    "volatility_ahead": (
        lambda: volatility_ahead("M00", 10),
        lambda: volatility_ahead("M00", 9),
        1099,
    ),
    "mine_shapes": (mine_shapes, lambda: mine_shapes(horizon=9), 399),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_the_same_call_with_one_new_bar_names_the_first_run(name: str) -> None:
    call, _, bars = SETTINGS[name]
    fill(bars, range(12))
    assert BEFORE not in text_of(call())
    fill(bars + 1, range(12))
    text = text_of(call())
    assert text.count(BEFORE) == 1 and older(1, bars) in text
    assert "no new try" not in text
    first, second = read_rows()
    assert first["settings_key"] == second["settings_key"]
    counted = earlier_looks([first, second], first["market"], "")[0]
    assert counted == first["variants"] + second["variants"]  # new bars are a new look


@pytest.mark.parametrize("name", SETTINGS)
def test_another_argument_with_one_new_bar_names_no_run(name: str) -> None:
    call, other, bars = SETTINGS[name]
    fill(bars, range(12))
    call()
    fill(bars + 1, range(12))
    assert BEFORE not in text_of(other())
    assert len(read_rows()) == 2


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (lambda: two_markets("M00", "M01"), lambda: correlations(["M00", "M01"])),
        (lambda: pair_trade("M00", "M01"), lambda: pair_trade("M01", "M00")),
        (lambda: mine_shapes(unseen_from="2021-09-01"), mine_shapes),
    ],
    ids=["another call", "another order", "a day that was given"],
)
def test_equal_options_of_another_question_name_no_run(first: Callable, second: Callable) -> None:
    fill(399, range(8))
    first()
    fill(400, range(8))
    assert BEFORE not in text_of(second())


def test_the_newest_earlier_run_is_named_and_later_bars_are_not_older() -> None:
    for bars in (398, 399):
        fill(bars)
        character("M00")
    fill(400)
    assert older(2, 399) in text_of(character("M00"))
    fill(397)
    assert BEFORE not in text_of(character("M00"))


def without(*names: str, **more: object) -> None:
    """The one row of the ledger again, without these fields."""
    (row,) = read_rows()
    drop = {"run_index", "recorded_at", *names}
    ledger_path().write_text("")
    append_row({k: v for k, v in row.items() if k not in drop} | more)


ERROR = {"labels": ["error"], "error": "it failed"}


@pytest.mark.parametrize("change", [((), ERROR), (("settings_key",), {})], ids=["error", "old"])
def test_an_error_row_and_a_row_without_the_key_name_no_run(change: tuple) -> None:
    fill(399)
    character("M00")
    names, more = change
    without(*names, **more)
    fill(400)
    assert BEFORE not in text_of(character("M00"))


def test_a_question_about_today_is_no_repeat_on_another_day() -> None:
    for bars in (399, 400):
        fill(bars)
        assert BEFORE not in str(scan_setup(rule_on(SIX), within=200))
        assert BEFORE not in str(lookalike("M00", df=bars_store.stored_bars("M00")))
    assert not any("settings_key" in row or "marks" in row for row in read_rows())
    lookalike("M00", as_of="2021-12-01", df=bars_store.stored_bars("M00"))
    assert read_rows()[-1]["settings_key"]


# --- a call that takes a rule or a ranking as a function ------------------------------------------


def rule_on(places: tuple[int, ...]) -> Callable:
    """A rule that is true on these bars. It is made from text, so its source cannot be read."""
    made: dict = {}
    exec(f"def rule(df):\n    return df.index.isin({places!r})", made)
    return made["rule"]


def change_of(days: int) -> Callable:
    made: dict = {}
    text = f"def rank(panel):\n    return panel.close.pct_change({days}, fill_method=None)"
    exec(text, made)
    return made["rank"]


def written_anew(days: int) -> Callable:
    """Another function with equal answers: only the values say which ranking it is."""
    made: dict = {"past": days}
    text = "def other(p):\n    c = p.close\n    return c.pct_change(past, fill_method=None)"
    exec(text, made)
    return made["other"]


def apart(places: tuple[int, ...] = SIX, **more: object) -> object:
    parts = {"on the day": rule_on(places), "always": rule_on(tuple(range(400)))}
    return take_apart(parts, bars_store.stored_bars("M00"), symbol="M00", **more)


def many(places: tuple[int, ...] = SIX, **more: object) -> object:
    return setup_many(rule_on(places), **{"horizons": 5} | more)


def filtered(places: tuple[int, ...] = SIX, **more: object) -> object:
    return trade_filter(rule=rule_on(places), **more)


def ranked(ask: Callable) -> Callable:
    return lambda rank=None, name="mine", **more: ask(rank or change_of(20), name=name, **more)


def added(rank: Callable, name: str, **more: object) -> object:
    return adds_anything(rank, change_of(60), name=name, old_name=f"beside {name}", **more)


RULES = {"take_apart": apart, "setup_many": many, "trade_filter": filtered}
RANKINGS = {
    "panel_test": ranked(panel_test),
    "rank_account": ranked(rank_account),
    "adds_anything": ranked(added),
}
MARKETS = {name: range(3) for name in RULES} | {name: range(20) for name in RANKINGS}


@pytest.fixture(autouse=True)
def forest(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for the model of `trade_filter`, which reads 18 trades and keeps them all."""
    monkeypatch.setattr(filter_study, "_asked", lambda *_a: {"headline": [], "recorded": ""})
    monkeypatch.setattr(filter_study, "rule_line", lambda _data: [])
    monkeypatch.setattr(filter_study, "render", lambda data: data["recorded"])


def twice(called: str, first: tuple = (), second: tuple = (), **more: object) -> str:
    """The call on bars 0 to 398, and the text of the second one on bars 0 to 399."""
    call = (RULES | RANKINGS)[called]
    fill(399, MARKETS[called])
    assert BEFORE not in text_of(call(*first))
    fill(400, MARKETS[called])
    return text_of(call(*second, **more))


@pytest.mark.parametrize("name", RULES | RANKINGS)
def test_the_same_rule_with_one_new_bar_names_the_first_run(name: str) -> None:
    text = twice(name)
    assert text.count(BEFORE) == 1 and older(1, 399) in text
    assert "no new try" not in text
    assert [len(row["marks"]) for row in read_rows()] == [
        1 if name == "take_apart" else len(MARKETS[name])
    ] * 2


@pytest.mark.parametrize("name", RANKINGS)
def test_the_same_ranking_under_another_name_is_known(name: str) -> None:
    assert older(1, 399) in twice(name, (), (written_anew(20), "another"))


def test_the_same_rule_under_another_name_is_known() -> None:
    assert older(1, 399) in twice("setup_many", name="another")


@pytest.mark.parametrize("name", RULES)
def test_a_match_one_day_later_is_another_rule(name: str) -> None:
    assert BEFORE not in twice(name, second=((50, 100, 151, 200, 250, 300),))


@pytest.mark.parametrize("name", RANKINGS)
def test_a_change_of_one_day_more_is_another_ranking(name: str) -> None:
    assert BEFORE not in twice(name, second=(change_of(21),))


@pytest.mark.parametrize("name", RULES)
def test_a_match_on_the_new_bar_is_left_out(name: str) -> None:
    assert older(1, 399) in twice(name, second=((*SIX, 399),))


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("take_apart", {"horizon": 6}),
        ("take_apart", {"commission_pct": 0.2}),
        ("setup_many", {"horizons": 6}),
        ("setup_many", {"commission_pct": 0.2}),
        ("trade_filter", {"max_bars": 11}),
        ("trade_filter", {"commission_pct": 0.2}),
        ("panel_test", {"horizon": 6}),
        ("rank_account", {"every": 21}),
        ("rank_account", {"commission_pct": 0.2}),
        ("adds_anything", {"horizon": 6}),
    ],
    ids=str,
)
def test_another_horizon_or_commission_is_another_test(name: str, other: dict) -> None:
    assert BEFORE not in twice(name, **other)


@pytest.mark.parametrize("name", [name for name in MARKETS if name != "take_apart"])
def test_a_market_that_left_or_joined_stops_nothing(name: str) -> None:
    call, numbers = (RULES | RANKINGS)[name], MARKETS[name]
    fill(399, numbers)
    call()
    fill(400, range(1, len(numbers) + 1))
    assert older(1, 399) in text_of(call())


def test_lists_without_a_shared_market_are_not_compared() -> None:
    fill(399, range(3))
    many()
    fill(400, range(3, 6))
    assert BEFORE not in text_of(many())


@pytest.mark.parametrize(("places", "known"), [((50,), True), ((50, 100), False)], ids=str)
def test_fewer_than_three_matches_in_all_name_no_run(places: tuple, known: bool) -> None:
    """One match on each of three markets is enough; two on one market are not."""
    numbers = range(3) if known else range(1)
    fill(399, numbers)
    many(places)
    fill(400, numbers)
    assert (older(1, 399) in text_of(many(places))) == known


def test_a_ranking_with_values_on_two_days_names_no_run() -> None:
    def on_days(count: int) -> Callable:
        days = pd.date_range(FIRST_DAY + pd.Timedelta(days=300), periods=count)
        return lambda panel: panel.close[panel.close.index.isin(days)]

    for bars, count, known in ((398, 2, 0), (399, 2, 0), (400, 3, 0), (401, 3, 3)):
        fill(bars, range(20))
        text = text_of(panel_test(on_days(count), name="few"))
        assert (older(known, 400) in text) == bool(known) == (BEFORE in text)


def test_only_the_first_fifty_markets_leave_a_mark() -> None:
    fill(399, range(52))
    many()
    marks = read_rows()[0]["marks"]
    assert list(marks) == [f"M{number:02d}" for number in range(50)]
    assert all(len(mark) == 16 for mark in marks.values())


@pytest.mark.parametrize("change", [((), ERROR), (("marks",), {})], ids=["error", "old"])
@pytest.mark.parametrize("name", RULES | RANKINGS)
def test_an_error_row_and_a_row_without_marks_name_no_run(name: str, change: tuple) -> None:
    call = (RULES | RANKINGS)[name]
    fill(399, MARKETS[name])
    call()
    names, more = change
    without(*names, **more)
    fill(400, MARKETS[name])
    assert BEFORE not in text_of(call())


def test_a_backtest_after_a_ranking_of_a_group_is_recorded() -> None:
    """The row of a group holds no list of markets, and each later test reads that row."""
    fill(399, MARKETS["rank_account"])
    RANKINGS["rank_account"]()
    assert read_rows()[0]["options"]["symbols"] is None
    script = 'trades = [{"entry_i": 2, "exit_i": 5}]'
    stats = AlphaEngine().run(script, bars_store.stored_bars("M00"), "M00", "1d", {}).stats
    assert stats["alphaRunId"] == 2
