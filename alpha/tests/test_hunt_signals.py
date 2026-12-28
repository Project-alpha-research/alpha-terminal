"""The 12 signals, the coin tosses and the ideas made from them. All prices are made up."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.hunt import signals
from alpha_terminal.hunt.makers import GROUNDS, TOSS, TOSSES, make_ideas, toss_table
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.signals import COIN_SIGNALS, SIGNALS, Scores, begins, code_of, score
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from hunt_world import no_skill

NOTHING_LOOKED = pd.DataFrame()


@pytest.fixture(scope="module")
def world():
    return no_skill(seed=4, days=700, markets=30)


@pytest.fixture(scope="module")
def trades(world) -> dict[str, pd.DataFrame]:
    """Who traded each day, all of it uneven: dollars, a count and the dollars of the impatient."""
    rng = np.random.default_rng(8)

    def table(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=world.close.index, columns=world.close.columns)

    shape = world.close.shape
    money = np.exp(rng.normal(12, 0.5, shape))
    return {
        "quote_volume": table(money),
        "trade_count": table(np.exp(rng.normal(6, 0.5, shape)).round()),
        "taker_buy_quote_volume": table(money * rng.uniform(0.2, 0.8, shape)),
    }


@pytest.fixture(scope="module")
def ideas():
    """The coin tosses and the ideas without a switch; the others have a test file of their own."""
    made = make_ideas(GROUNDS["stocks"], NOTHING_LOOKED)
    return [idea for idea in made if idea.maker == TOSS or is_plain(idea)]


def is_plain(idea) -> bool:
    return idea.maker == "signals" and idea.body.count("|") == 1


def test_144_ideas_and_100_coin_tosses(ideas) -> None:
    real = [idea for idea in ideas if idea.maker != TOSS]
    assert (len(real), len(ideas) - len(real)) == (144, TOSSES)
    assert len({idea.key for idea in ideas}) == len({idea.name for idea in ideas}) == 244
    assert (
        {idea.family for idea in real}
        == set(signals.FAMILIES)
        == set(("trend", "falls", "calm", "volume"))
    )
    assert {idea.hold for idea in real} == {5, 20, 60}
    tossed = [idea.kind for idea in ideas if idea.maker == TOSS]
    assert (tossed.count("rank"), tossed.count("when")) == (50, 50)
    for idea in ideas:
        assert idea.why.count(".") == 1
        assert idea.other_side in signals.OTHER_SIDES
        words = f" {idea.name} {idea.why} {idea.other_side} ".lower()
        assert not [word for word in FORBIDDEN_WORDS if f" {word} " in words]


def test_the_reason_why_nobody_takes_it_belongs_to_its_end(ideas) -> None:
    said = {idea.body: idea.other_side for idea in ideas if idea.maker != TOSS}
    assert said["money traded|low"] == "too small for funds"
    assert said["money traded|high"] == "none of these"
    assert said["last month|low"] == "a forced seller" != said["last month|high"]
    assert said["60-day swings|low"] == "too slow or dull" != said["60-day swings|high"]
    assert said["12-month momentum|high"] == said["12-month momentum|low"] == "too slow or dull"
    assert set(signals._ONE_END) <= set(SIGNALS)


def test_what_an_idea_is_read_against(ideas) -> None:
    assert {idea.against for idea in ideas} == {"day"}
    funds = make_ideas(GROUNDS["funds"], NOTHING_LOOKED, ("falls",))
    assert {idea.family for idea in funds} == {"falls", "coin toss"}
    assert {(idea.kind, idea.against) for idea in funds} == {("rank", "day"), ("when", "average")}
    assert not {idea.key for idea in funds} & {idea.key for idea in ideas}


def test_every_signal_by_its_formula(world) -> None:
    day, name = 600, "M007"
    c = world.close[name].to_numpy()[: day + 1]
    high, low = (getattr(world, side)[name].to_numpy()[: day + 1] for side in ("high", "low"))
    money = c * world.volume[name].to_numpy()[: day + 1]
    moves = c[1:] / c[:-1] - 1
    by_hand = {
        "12-month momentum": c[-22] / c[-253] - 1,
        "half-year move": c[-1] / c[-127] - 1,
        "distance from the year's high": c[-1] / c[-252:].max() - 1,
        "last month": c[-1] / c[-22] - 1,
        "two-year move": c[-1] / c[-505] - 1,
        "distance from the year's low": c[-1] / c[-252:].min() - 1,
        "worst day of the month": moves[-21:].min(),
        "60-day swings": moves[-60:].std(ddof=1),
        "largest day of the month": moves[-21:].max(),
        "daily range": ((high - low) / c)[-20:].mean(),
        "money traded": np.log(money[-20:]).mean(),
        "money traded against its year": money[-20:].mean() / money[-250:].mean(),
    }
    assert list(by_hand) == list(SIGNALS)
    for signal, value in by_hand.items():
        found = score(world, signal, "high", "rank")
        assert found[name].iloc[day] == pytest.approx(value, rel=1e-9), signal
        assert score(world, signal, "low", "rank")[name].iloc[day] == -found[name].iloc[day]


def test_every_coin_signal_by_its_formula(world, trades) -> None:
    day, name = 600, "M007"
    money, count, haste = (table[name].to_numpy()[: day + 1] for table in trades.values())
    by_hand = {
        "impatient buying, 5 days": (haste / money)[-5:].mean(),
        "impatient buying, 20 days": (haste / money)[-20:].mean(),
        "size of a trade": (money / count)[-1] / (money / count)[-60:].mean(),
        "number of trades": count[-1] / count[-60:].mean(),
    }
    assert list(by_hand) == list(COIN_SIGNALS)
    panel = SimpleNamespace(close=world.close, **trades)
    for signal, value in by_hand.items():
        found = score(panel, signal, "high", "rank")[name]
        assert found.iloc[day] == pytest.approx(value, rel=1e-9), signal
        assert score(panel, signal, "low", "rank")[name].iloc[day] == -found.iloc[day]


def test_a_moment_is_the_first_day_in_the_own_top_tenth(world) -> None:
    raw = score(world, "last month", "high", "rank")["M003"]
    high = score(world, "last month", "high", "when")["M003"]
    low = score(world, "last month", "low", "when")["M003"]
    for day in range(300, 700):
        for found, values in ((high, raw), (low, -raw)):
            places = [
                (values.iloc[end - 251 : end + 1] <= values.iloc[end]).mean()
                for end in (day - 1, day)
            ]
            # Prices from a continuous draw have no equal values, so this place is the rank.
            assert bool(found.iloc[day]) == (places[1] > 0.9 >= places[0]), day


def test_an_unknown_day_neither_ends_a_run_nor_starts_one() -> None:
    inside = pd.DataFrame({"a": [True, True, False, True, False, True, False, True]})
    known = pd.DataFrame({"a": [True, True, True, True, False, True, True, True]})
    assert begins(inside, known)["a"].tolist() == [False] * 3 + [True] + [False] * 3 + [True]


@pytest.mark.parametrize("kind", ["rank", "when"])
def test_later_bars_change_no_earlier_score(world, kind: str, ideas) -> None:
    later = part(world, "look", False)
    for name in ("open", "high", "low", "close", "volume"):
        changed = getattr(world, name).copy()
        changed.iloc[500:] *= np.linspace(0.2, 5, 30)
        setattr(later, name, changed)
    for name in SIGNALS:
        for side in signals.SIDES:
            first, second = (score(p, name, side, kind) for p in (world, later))
            pd.testing.assert_frame_equal(first.iloc[:500], second.iloc[:500])
    toss = next(idea for idea in ideas if idea.maker == TOSS and idea.kind == kind)
    first, second = (toss_table(toss, p.close) for p in (world, later))
    pd.testing.assert_frame_equal(first.iloc[:500], second.iloc[:500])


@pytest.mark.parametrize("kind", ["rank", "when"])
def test_later_trades_change_no_earlier_coin_score(world, trades, kind: str) -> None:
    rng = np.random.default_rng(9)
    changed = {name: table.copy() for name, table in trades.items()}
    for table in changed.values():  # each by other factors, so that every ratio moves too
        table.iloc[500:] *= rng.uniform(0.2, 5, table.iloc[500:].shape)
    before, after = (SimpleNamespace(close=world.close, **t) for t in (trades, changed))
    for name in COIN_SIGNALS:
        for side in signals.SIDES:
            first, second = (score(p, name, side, kind) for p in (before, after))
            pd.testing.assert_frame_equal(first.iloc[:500], second.iloc[:500])
            assert not first.iloc[500:].equals(second.iloc[500:])


def test_a_coin_toss_is_the_same_on_any_days_and_markets(world, ideas) -> None:
    tosses = [idea for idea in ideas if idea.maker == TOSS]
    whole = toss_table(tosses[0], world.close)
    piece = toss_table(tosses[0], world.close.iloc[200:400, 5:9])
    pd.testing.assert_frame_equal(whole.iloc[200:400, 5:9], piece, check_freq=False)
    assert whole.stack().std() == pytest.approx(1, abs=0.15)
    assert abs(whole.stack().corr(toss_table(tosses[2], world.close).stack())) < 0.1


def test_the_code_of_an_idea_gives_the_same_table(world, ideas) -> None:
    for idea in ideas[:144:7]:
        space: dict = {}
        exec(code_of(idea), space)
        name, side = idea.body.split("|")
        table = score(world, name, side, idea.kind)
        if idea.kind == "rank":
            pd.testing.assert_frame_equal(space["factor"](world), table)
        else:
            bars = pd.DataFrame(
                {n: getattr(world, n)["M002"] for n in ("open", "high", "low", "close", "volume")}
            ).reset_index(drop=True)
            assert space["rule"](bars).tolist() == table["M002"].tolist()


def test_a_wrong_name_is_an_error_and_a_signal_is_worked_out_once(world) -> None:
    with pytest.raises(ValueError, match="No signal luck"):
        score(world, "luck", "high", "rank")
    scores = Scores(world)
    assert scores.raw("last month") is scores.raw("last month")
    assert math.isnan(scores.raw("last month").iloc[0, 0])
