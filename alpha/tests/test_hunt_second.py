"""The second look, worked out again from its parts: which bars, which columns, which costs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.hunt import correct, makers, second, work
from alpha_terminal.hunt.reading import (
    CUT,
    days_a_year,
    half,
    match_money,
    rank_money,
    read,
)
from alpha_terminal.hunt.signals import score
from alpha_terminal.hunt.store import Idea, Store
from hunt_world import no_skill, put_in_place

KNOWN = {
    "12-month momentum": "12-month momentum",
    "one-month move": "last month",
    "60-day swings": "60-day swings",
    "money traded": "money traded",
}


def look_at(ground: str, family: str, name: str) -> dict:
    """The stored row of one idea after its second look."""
    hunt.start(ground, families=[family])
    work.step()
    ideas = Store().ideas().set_index("name")
    hunt.look(int(ideas.loc[name, "number"]))
    return Store().ideas().set_index("name").loc[name].to_dict()


def known_after(panel: object, days: pd.Index, hold: int) -> pd.DataFrame:
    """The four known effects by the words of the order: both ends, at the hold that is asked."""
    values = {words: score(panel, name, "high", "rank") for words, name in KNOWN.items()}
    return correct.known_effects(values, panel.open, panel.close, hold).loc[days]


def constant_of(series: pd.Series, columns: pd.DataFrame) -> float:
    x = np.column_stack([np.ones(len(series)), columns.to_numpy()])
    return float(np.linalg.lstsq(x, series.to_numpy(), rcond=None)[0][0])


@pytest.fixture
def alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(makers, "TOSSES", 0)


def test_a_ranking_is_read_on_the_other_half_and_the_later_days(
    alone, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = no_skill(seed=1, markets=60)
    put_in_place(monkeypatch, tmp_path / "state", world)
    row = look_at("stocks", "calm", "daily range, highest third, 5 days")

    names = [name for name in world.close if half(name) == 1]
    for frame in ("open", "high", "low", "close", "volume"):
        setattr(world, frame, getattr(world, frame)[names])
    values = score(world, "daily range", "high", "rank")
    money = rank_money(values, 5, int(row["key"][:8], 16), world.close)
    found = read(money, world.open, world.close, 5, 0.10, "day")
    net = found.net[found.net.index > CUT]
    known = known_after(world, net.index, 5)
    assert row["look_days"] == len(net)
    assert row["look_low_cost"] == pytest.approx(net.mean() * days_a_year(net.index), rel=1e-9)
    assert row["look_left"] == pytest.approx(constant_of(net, known), rel=1e-6)
    assert row["look_p"] == pytest.approx(correct.line(net, known).p, rel=1e-6)
    assert json.loads(row["look_known"]) == [
        f"{words}, {end}" for words in KNOWN for end in ("top third", "bottom third")
    ]
    # The range is that of the sum beside the group, so the sum stands in its middle.
    assert (row["look_from"] + row["look_to"]) / 2 == pytest.approx(row["look_low_cost"])


def test_a_moment_of_funds_has_the_group_as_one_more_column(
    alone, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = no_skill(seed=2, markets=18)
    put_in_place(monkeypatch, tmp_path / "state", world)
    row = look_at("funds", "falls", "last month enters its own lowest tenth of a year, 5 days")

    money = match_money(score(world, "last month", "low", "when"), 5, world.close)
    found = read(money, world.open, world.close, 5, 0.10, "average")
    net = found.net[found.net.index > CUT]
    known = known_after(world, net.index, 5).assign(group=found.beside[net.index])
    assert json.loads(row["look_known"])[-1] == "the group"
    assert len(json.loads(row["look_known"])) == 9
    assert row["look_left"] == pytest.approx(constant_of(net, known), rel=1e-6)


def test_a_coin_toss_is_read_before_costs_and_beside_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(makers, "TOSSES", 1)
    world = no_skill(seed=1, markets=60)
    put_in_place(monkeypatch, tmp_path / "state", world)
    hunt.start("stocks", families=["calm"])
    work.step()
    row = Store().ideas().set_index("maker").loc[makers.TOSS]
    close = world.close[[name for name in world.close if half(name) == 1]]
    table = makers.toss_table(row, close)
    money = rank_money(table, 5, int(row["key"][:8], 16), close)
    gross = read(money, world.open[close.columns], close, 5, 0.10, "day").gross
    gross = gross[gross.index > CUT]
    assert row["look_left"] == pytest.approx(gross.mean(), rel=1e-9)
    assert row["look_known"] == "[]"


def test_4_in_100_groups_get_a_look_the_best_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """150 ideas like no other: 4% are 6 looks. With 50 ideas 4% are 2, and 4 is the least."""
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=30))
    rng = np.random.default_rng(0)
    for number, (count, looks) in enumerate(((150, 6), (50, 4)), start=1):
        store = Store()
        store.new_hunt(ground="stocks", state="searching", cut="2022-12-31", night=0)
        fixed = {"kind": "rank", "ground": "stocks", "family": "calm", "hold": 5, "cost": 0.1}
        words = {"against": "day", "why": "x", "other_side": "x", "maker": "signals"}
        made = [Idea(name=f"{i}", body=f"{number} {i}", **fixed, **words) for i in range(count)]
        store.put(made, number)
        ideas = store.ideas(number)["number"].tolist()
        t = rng.permutation(count) + 1.0
        store.write_search(
            [
                {"number": n, "search_t": at, "search_sharpe": at / 30}
                for n, at in zip(ideas, t, strict=True)
            ]
        )
        series = pd.DataFrame(rng.normal(size=(400, count)), columns=ideas)
        groups, chosen = second.choose(store, number, "stocks", series)
        assert groups == count
        assert chosen == [ideas[place] for place in np.argsort(-t)[:looks]]
