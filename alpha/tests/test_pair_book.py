"""The pair trade: money by hand, a planted pull earns, a random ratio does not, no later day.

Below these, the call `pair_trade` on the same made-up pairs, written into the library by its own
`refresh`: the two rules beside holding, where the money went, the one ledger row.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.kinds import kind_words
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.ideas.together import ideas_together
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.pair_book import YEAR, Costs, Prices, distance, run, trade
from alpha_terminal.research.pair_trade import CHOSEN, FIXED, pair_trade
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

END = "2026-12-07"
FREE = Costs(side=0.0, borrow=0.0)
USUAL = Costs(side=0.001, borrow=0.01)


def pair(seed: int, half_life: int | None = 20, days: int = 2500) -> Prices:
    """A shared walk, and a ratio that loses half of its distance in `half_life` days (or none)."""
    rng = np.random.default_rng(seed)
    shared, shocks = np.cumsum(rng.normal(0, 0.01, days)), rng.normal(0, 0.01, days)
    keep, ratio = 0.5 ** (1 / half_life) if half_life else 1.0, np.zeros(days)
    for i in range(1, days):
        ratio[i] = keep * ratio[i - 1] + shocks[i]
    first, second = np.exp(shared + ratio), np.exp(shared)
    return Prices(
        np.r_[first[0], first[:-1]], first, np.r_[second[0], second[:-1]], second, np.arange(days)
    )


def test_one_trade_by_hand():
    flat = np.full(6, 100.0)
    opened = np.array([100, 100, 100, 100, 110, 110.0])
    prices = Prices(opened, opened, flat, flat, np.array([0, 1, 4, 5, 6, 7]))
    far = np.array([0, -2.5, -1, 0.1, 0, 0])
    (made,) = trade(prices, far, 0, 6, 2.0, Costs(side=0.001, borrow=0.0365))
    # seen on day 1, in at the open of day 2, back over 0 on day 3, out at the open of day 4
    assert (made.entry, made.exit, made.long_first) == (2, 4, True)
    assert made.gross == pytest.approx(0.05)
    assert made.costs == pytest.approx(0.5 * 0.001 * (2 + 1.1 + 1.0))
    assert made.borrow == pytest.approx(0.5 * 0.0365 * 2 / 365)
    (other,) = trade(prices, -far, 0, 6, 2.0, FREE)
    assert other.gross == pytest.approx(-0.05)


def test_a_trade_ends_with_its_year():
    prices = pair(1, days=300)
    far = np.full(300, -3.0)
    (made,) = trade(prices, far, 0, 252, 2.0, FREE)
    assert (made.entry, made.exit) == (1, 251)
    assert trade(prices, far, 250, 252, 2.0, FREE) == []


def test_a_ratio_with_a_pull_earns_and_a_random_one_does_not():
    pulled = [run(pair(seed), USUAL).equity[-1] - 1 for seed in range(10)]
    assert min(pulled) > 0.2
    random = [run(pair(seed, None), USUAL).equity[-1] - 1 for seed in range(30)]
    assert np.mean(random) < 0


def test_the_line_ends_at_the_product_of_the_trades():
    made = run(pair(2), USUAL)
    assert made.equity[-1] == pytest.approx(np.prod([1 + t.net for t in made.trades]))
    assert len(made.equity) == 2500 - YEAR
    assert made.starts == list(range(YEAR, 2499, YEAR))
    dearer = run(pair(2), Costs(side=0.002, borrow=0.03), level=2.0)
    assert dearer.equity[-1] < run(pair(2), USUAL, level=2.0).equity[-1]


@pytest.mark.parametrize("cut", [600, 1300, 2000])
def test_later_days_change_no_earlier_level_trade_or_worth(cut):
    prices, names = pair(3), ("first_open", "first_close", "second_open", "second_close")
    rng, later = np.random.default_rng(9), {}
    for name in names:
        later[name] = getattr(prices, name).copy()
        later[name][cut:] *= np.exp(rng.normal(0, 0.1, 2500 - cut))
    whole, again = run(prices, USUAL), run(replace(prices, **later), USUAL)
    assert np.array_equal(again.equity[: cut - YEAR], whole.equity[: cut - YEAR])
    years = (cut - YEAR) // YEAR + 1
    assert again.levels[:years] == whole.levels[:years]
    assert [t for t in again.trades if t.exit < cut] == [t for t in whole.trades if t.exit < cut]


def test_a_longer_history_changes_only_the_trade_that_was_open():
    whole, names = pair(3), ("first_open", "first_close", "second_open", "second_close", "day")
    for size in (1010, 1500, 2290):
        short = Prices(**{name: getattr(whole, name)[:size] for name in names})
        closed = [t for t in run(short, USUAL).trades if t.exit < size - 1]
        assert closed == [t for t in run(whole, USUAL).trades if t.exit < size - 1]


def test_a_ratio_that_never_moves_gives_no_trade_and_a_short_past_no_answer():
    same = np.linspace(100, 200, 600)
    prices = Prices(same, same, same, same, np.arange(600))
    assert not distance(prices, slice(0, 252)).any()
    assert run(prices, USUAL).trades == []
    assert run(pair(1, days=272), USUAL) is None


def test_an_account_that_is_gone_makes_no_more_trades():
    """The market sold short goes to five times its price and back: the account ends on the way."""
    days = 700
    ratio = 0.01 * (-1.0) ** np.arange(days)
    ratio[260:262] = 0.05  # far above its spread of 0.01: sold on day 261
    ratio[262:265] = np.log(5)
    first, flat = np.exp(ratio), np.ones(days)
    made = run(Prices(first, first, flat, flat, np.arange(days)), FREE, level=2.0)
    (only,) = made.trades
    assert (only.entry, only.exit, only.long_first) == (261, 263, False)
    assert only.net == pytest.approx(0.5 * (1 - 5 / np.exp(0.05)))
    assert made.equity[261 - YEAR] == pytest.approx(1)
    assert not made.equity[262 - YEAR :].any()


def test_the_farthest_distance_is_one_that_an_order_could_follow():
    prices = pair(5)
    farthest = run(prices, USUAL).farthest
    assert run(prices, USUAL, level=farthest).trades
    assert run(prices, USUAL, level=np.nextafter(farthest, np.inf)).trades == []


# --- the call ---


def frame(opened: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close}
    days = pd.bdate_range(end=END, periods=len(close))
    return pd.DataFrame(prices, index=days).assign(volume=1000.0)


def fill(frames: Mapping[str, pd.DataFrame], asset_class: str = "etf") -> None:
    known = {Market(name, asset_class): CleanBars(bars, 0, {}) for name, bars in frames.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


def fill_pair(days: int = 2500, names: tuple[str, str] = ("GLD", "SLV"), **more: str) -> None:
    made = pair(4, days=days)
    first = frame(100 * made.first_open, 100 * made.first_close)
    fill({names[0]: first, names[1]: frame(20 * made.second_open, 20 * made.second_close)}, **more)


def without_run(text: str) -> str:
    """The text without its last line, which holds the run number."""
    return text.rpartition("\n")[0]


def test_the_parts_of_the_money_add_up_and_without_costs_nothing_is_lost() -> None:
    fill_pair()
    paid = pair_trade("GLD", "SLV").data["money"]
    assert paid["commission"] > 0
    assert paid["borrow"] > 0
    left = paid["before"] - paid["commission"] - paid["borrow"]
    assert paid["after"] == pytest.approx(left, abs=1e-9)
    result = pair_trade("GLD", "SLV", commission_pct=0, borrow_pct=0)
    free = result.data["money"]
    assert free["after"] == free["before"] != 0
    assert "not after costs" in str(result)


def test_a_dearer_borrow_changes_only_the_borrow_and_what_follows_from_it() -> None:
    fill_pair()
    usual, dear = (pair_trade("GLD", "SLV", borrow_pct=pct).data for pct in (1.0, 10))
    for one, other in zip(usual["trades"][FIXED], dear["trades"][FIXED], strict=True):
        assert other["borrow_pct"] == pytest.approx(10 * one["borrow_pct"])
        assert other["after_pct"] < one["after_pct"]
        for key in one.keys() - {"borrow_pct", "after_pct"}:
            assert other[key] == one[key]
    before, after = usual["rows"][FIXED], dear["rows"][FIXED]
    assert after["trades"] == before["trades"] > 5
    assert after["days"] == before["days"]
    assert after["year_pct"] < before["year_pct"]


def test_the_pair_asked_the_other_way_round_is_the_same_look() -> None:
    fill_pair()
    one, other = pair_trade("GLD", "SLV").data, pair_trade("SLV", "GLD").data
    assert len(one["trades"][FIXED]) > 5
    for a, b in zip(one["trades"][FIXED], other["trades"][FIXED], strict=True):
        assert (a["entry"], a["exit"], a["bought"]) == (b["entry"], b["exit"], b["bought"])
        assert a["side"] == {"first": "second", "second": "first"}[b["side"]]
        assert a["after_pct"] == pytest.approx(b["after_pct"])
    rows = read_rows()
    assert [row["market"] for row in rows] == ["GLD+SLV|1d"] * 2
    assert rows[0]["look_key"] == rows[1]["look_key"]


def test_the_text_says_what_was_done_and_what_is_not_in_it() -> None:
    fill_pair()
    result = pair_trade("GLD", "SLV")
    text = str(result)
    for said in (
        "The borrow cost of 1.0% a year is an assumption. Your broker sets it, and some shares "
        "cannot be borrowed.",
        "Dividends that a short seller must pay are not in it.",
        "You chose these two markets knowing how they moved.",
        "The distance chosen each year used only the year before.",
        "Each trade has four orders: two in, two out.",
        "the sum is not the compounded return",
        "The yearly choice was made before the year it is judged on, so it counts as one rule.",
        "Costs: 0.10% of traded value a side",
        "UTC days",
        "survivors only",
        "holding GLD",
        "holding SLV",
        "earlier part",
        "recent part",
    ):
        assert said in text, said
    # 2,500 days: the first year is only read, and the last one is not full.
    assert len(result.data["levels"]) == 9
    assert ", ".join(f"{level:.1f}" for level in result.data["levels"]) in text
    assert "0 trades" not in text
    assert "nan" not in text
    assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())


def test_the_longest_text_stays_short() -> None:
    # 60 years, two long names, futures, and a borrow cost of its own
    names = ("AVERYLONGFUTURENAME1.F", "AVERYLONGFUTURENAME2.F")
    fill_pair(15_120, names, asset_class="futures")
    text = str(pair_trade(*names, borrow_pct=12.25))
    assert "How LSE joins one contract to the next is not known" in text
    assert len(text) < 2500


def test_one_row_with_two_tries_and_the_daily_account() -> None:
    fill_pair()
    first = pair_trade("GLD", "SLV", capital=50_000)
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["symbol"]) == ("pair_trade", 2, "GLD+SLV")
    assert row["options"]["borrow_pct"] == 1.0
    assert row["options"]["commission_pct"] == 0.1
    assert row["options"]["capital"] == 50_000
    chosen, fixed = (first.data["rows"][name]["sharpe"] for name in (CHOSEN, FIXED))
    stored = load_result(row["result_sha256"])
    root = stored["bars_per_year"] ** 0.5
    assert [s * root for s in row["variant_sharpes"]] == pytest.approx([chosen, fixed])
    assert row["readings"] == {"sharpeRatio": chosen}
    assert len(stored["returns"]) == 2500 - 252 - 1
    assert stored["capital"] == 50_000
    assert np.prod(1 + np.array(stored["returns"])) == pytest.approx(
        np.prod([1 + t["after_pct"] / 100 for t in first.data["trades"][CHOSEN]])
    )
    again = pair_trade("GLD", "SLV", capital=50_000)
    keys = [r["look_key"] for r in read_rows()]
    assert keys[0] == keys[1]
    assert str(again) != str(first)
    assert without_run(str(again)) == without_run(str(first))
    assert str(again).endswith("The same look as run 1, so no new try (run 2).")
    assert "2 ideas on" in str(ideas_together(runs=[1, 2]))


def test_its_row_is_named_on_home_and_in_the_printed_text() -> None:
    fill_pair()
    pair_trade("GLD", "SLV")
    table = runs_frame(read_rows())
    assert table["k_pair_trade"].tolist() == [1.0]
    assert kind_words("pair_trade") == "Pair trade"


def test_a_ratio_that_never_moves_makes_no_trade_and_one_row() -> None:
    made = pair(1)
    bars = frame(100 * made.first_open, 100 * made.first_close)
    fill({"A": bars, "B": bars})
    result = pair_trade("A", "B")
    text = str(result)
    assert "no trade was made; the largest distance seen was 0.0" in text
    assert "not defined" in text
    assert "nan" not in text
    (row,) = read_rows()
    assert (row["variants"], row["variant_sharpes"]) == (2, [])
    assert row["readings"] == {"sharpeRatio": None}


@pytest.mark.parametrize(
    ("asked", "more", "said"),
    [
        (("GLD", "SLV"), {}, "272 days in common"),
        (("GLD", "GLD"), {}, "two different markets"),
        (("GLD", "GLD_LONG"), {}, "two different markets"),
        (("GLD", "GONE"), {}, "GONE"),
        (("GLD", "SLV"), {"borrow_pct": -1}, "borrow_pct"),
        (("GLD", "SLV"), {"borrow_pct": "1"}, "borrow_pct"),
        (("GLD", "SLV"), {"capital": 0}, "capital"),
    ],
)
def test_nothing_to_test_is_one_sentence_and_no_row(asked, more, said: str) -> None:
    fill_pair(272)
    text = str(pair_trade(*asked, **more))
    assert said in text
    assert "\n" not in text
    assert text.endswith(".")
    assert read_rows() == []


def test_a_day_more_is_enough() -> None:
    fill_pair(273)
    assert "273 common days" in str(pair_trade("GLD", "SLV"))


def test_a_ledger_that_cannot_be_written_still_gives_the_answer() -> None:
    fill_pair()
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    text = str(pair_trade("GLD", "SLV"))
    assert "Not recorded; not in the try count." in text
    assert "Recorded as run" not in text
    assert CHOSEN in text
