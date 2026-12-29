"""One step of a hunt: known sums, no look past the cut, and the same count after any kill."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import makers, second, tries, work
from alpha_terminal.hunt.reading import CUT, days_a_year, half, match_money, part, read
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Store, hunt_folder
from hunt_world import no_skill, panel_of, put_in_place

NUMBERS = ["search_t", "search_low_cost", "search_group", "look_p", "look_low_cost", "look_last"]


class Kill(BaseException):
    """A program that ends at this place; no `except Exception` can catch it."""


@pytest.fixture(scope="module")
def world():
    return no_skill(seed=1, markets=60)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world):
    """A small hunt: 36 ideas about calm and 6 coin tosses."""
    monkeypatch.setattr(makers, "TOSSES", 6)
    put_in_place(monkeypatch, tmp_path / "state", world)
    return world


@pytest.fixture(scope="module")
def ended(tmp_path_factory: pytest.TempPathFactory, world) -> Path:
    """The folder of one small hunt that ran to its end, for the tests that only read it."""
    folder = tmp_path_factory.mktemp("ended") / "state"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(makers, "TOSSES", 6)
        put_in_place(patch, folder, world)
        small()
        assert work.step().endswith("The hunt is at its end.")
    return folder


@pytest.fixture
def ended_hunt(library, ended: Path, monkeypatch: pytest.MonkeyPatch):
    put_in_place(monkeypatch, ended, library)
    return library


def small() -> str:
    return hunt.start("stocks", families=["calm"])


def tried() -> int:
    return earlier_looks(read_rows(), "PANEL:stock|1d", "another look")[0]


def test_the_search_sum_of_a_ranking_by_hand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """12 funds that rise by 0.1% to 1.2% a day: the top third is always the same four."""
    monkeypatch.setattr(makers, "TOSSES", 0)
    days, steps, hold = 900, 0.001 * np.arange(1, 13), 5
    close = 10 * np.cumprod(np.full((days, 12), 1 + steps), axis=0)
    put_in_place(monkeypatch, tmp_path / "state", panel_of(close, close * 0 + 1e6))
    hunt.start("funds", families=["trend"])
    work.step()
    found = Store().ideas().set_index("name").loc["half-year move, highest third, 5 days"]
    index = pd.bdate_range("2019-04-29", periods=days)
    first, last = 126, days - 3  # the first day with a value; the last with two more opens
    assert (found["search_days"], found["search_last"]) == (last - first + 1, "2022-10-05")

    def day_sum(number: int, names: np.ndarray) -> tuple[float, float]:
        """Gain and trading on the `number`-th day of an account that buys 1/5 in all each day."""
        part, held = 1 / hold / len(names), min(number + 1, hold)
        gain = sum(part * ((1 + g) ** held - 1) for g in names)
        # From the sixth day on the part of five days ago is sold for more than the new one costs.
        grown = [(1 + g) ** hold - 1 if number >= hold else 1.0 for g in names]
        return gain, sum(part * share for share in grown)

    net = []
    for number in range(last - first + 1):
        gain, traded = day_sum(number, steps[-4:])
        net.append(gain - day_sum(number, steps)[0] - traded * 0.001)
    year = days_a_year(index[first : last + 1])
    assert found["search_low_cost"] == pytest.approx(np.mean(net) * year, rel=1e-6)


def test_a_moment_of_funds_against_their_average_by_hand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The group's own gain goes off by its slope: what is left are the days that were chosen."""
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, tmp_path / "state", world := no_skill(seed=2, markets=18))
    hunt.start("funds", families=["falls"])
    work.step()
    found = Store().ideas().set_index("name")
    found = found.loc["last month enters its own lowest tenth of a year, 20 days"]
    assert found["against"] == "average"

    scores = Scores(part(world, "search", False))
    money = match_money(scores.score("last month", "low", "when"), 20, scores.panel.close)
    series = read(money, scores.panel.open, scores.panel.close, 20, 0.10, "average")
    first = money.index[money.sum(axis=1) > 0][0]
    days = series.net.index[series.net.index >= first]
    own, group = series.net[days].to_numpy(), series.beside[days].to_numpy()
    slope = np.cov(own, group)[0, 1] / group.var(ddof=1)
    left = own - slope * group
    year = days_a_year(days)
    assert slope > 0.05
    assert found["search_low_cost"] == pytest.approx(left.mean() * year, rel=1e-9)
    costs = series.traded[days].mean() * year / 100
    assert found["search_before"] == pytest.approx(left.mean() * year + 0.10 * costs, rel=1e-9)
    assert found["search_high_cost"] == pytest.approx(left.mean() * year - 0.40 * costs, rel=1e-9)
    assert found["search_sharpe"] == pytest.approx(left.mean() / left.std(), rel=2e-3)


def test_the_search_never_holds_a_later_day_or_a_market_of_the_other_half(
    library, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    small()
    work.step()
    clean = Store().ideas()[NUMBERS[:3]]

    trap = no_skill(seed=1, markets=60)
    for name in ("open", "high", "low", "close", "volume"):
        frame = getattr(trap, name)
        frame.loc[frame.index > CUT] = -1e9
        frame.loc[:, [column for column in frame if half(column) == 1]] = -1e9
    put_in_place(monkeypatch, tmp_path / "trap", trap)
    seen = []

    def watched(idea, scores, **more):
        for name in ("open", "high", "low", "close", "volume"):
            seen.append(float(getattr(scores.panel, name).min().min()))
        return read_one(idea, scores, **more)

    read_one = work.try_idea
    monkeypatch.setattr(work, "try_idea", watched)
    small()
    work.step()
    assert len(seen) == 5 * 42
    assert min(seen) > 0
    pd.testing.assert_frame_equal(Store().ideas()[NUMBERS[:3]], clean)


@pytest.mark.parametrize("place", ["before the row", "after the row", "between two looks"])
def test_a_kill_changes_no_idea_no_number_and_no_count(
    ended_hunt, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, place: str
) -> None:
    whole, tries_whole = Store().ideas(), tried()
    assert tries_whole == 36
    assert [row["kind"] for row in read_rows()] == ["hunt", "hunt_look"]

    put_in_place(monkeypatch, tmp_path / "killed", ended_hunt)
    small()
    with monkeypatch.context() as patch:
        if place == "between two looks":
            looks = []

            def look(self, row, asked=False):
                looks.append(row["number"])
                if len(looks) == 2:
                    raise Kill
                return first_look(self, row, asked)

            first_look = second.Looker.look
            patch.setattr(second.Looker, "look", look)
        else:

            def write(row):
                if place == "after the row":
                    first_write(row)
                raise Kill

            first_write = tries.write_look
            patch.setattr(tries, "write_look", write)
        with pytest.raises(Kill):
            work.step()
    assert Store().hunts()[0]["state"] == "searching"
    work.step()
    again = Store().ideas()
    pd.testing.assert_frame_equal(again.drop(columns="hunt"), whole.drop(columns="hunt"))
    assert tried() == tries_whole
    assert [row["kind"] for row in read_rows()] == ["hunt", "hunt_look"]
    assert Store().hunts()[0]["state"] == "done"


def test_the_row_in_the_ledger(ended_hunt) -> None:
    search, look = read_rows()
    ideas = Store().ideas()
    assert (search["market"], search["options"]["horizon"]) == ("PANEL:stock|1d", 1)
    ideas = ideas[ideas["maker"] != makers.TOSS]
    # The 6 coin tosses are named and are no tries: none of them can ever be chosen.
    assert (search["variants"], search["coin_tosses"]) == (len(search["variant_sharpes"]), 6)
    assert search["variants"] == 36
    assert search["variant_sharpes"] == pytest.approx(ideas["search_sharpe"].tolist())
    assert search["symbols"] == [name for name in ended_hunt.close if half(name) == 0]
    assert search["options"]["cut"] == "2022-12-31"
    assert search["bars_to"] <= CUT.timestamp()
    assert (look["variants"], look["labels"], look["variant_sharpes"]) == (0, ["second-look"], [])
    # The row of the second looks speaks of the bars they read, not of those of the search.
    assert look["symbols"] == [name for name in ended_hunt.close if half(name) == 1]
    assert look["bars_from"] > CUT.timestamp()
    assert look["bar_count"] == (ended_hunt.close.index > CUT).sum()
    assert look["data_hash"] != search["data_hash"]
    assert look["looks"]["ideas"] == json.loads(Store().hunts()[0]["chosen"])
    assert search["look_key"] != look["look_key"]


def test_a_hunt_ends_clean_and_leaves_a_copy(ended_hunt) -> None:
    names = {path.name for path in hunt_folder().iterdir()}
    assert {"hunt.db", "hunt-copy.db", "looks.parquet"} <= names
    assert not [name for name in names if name.startswith("search-")]
    ideas = Store().ideas().set_index("number")
    looked = ideas[ideas["look_p"].notna() & (ideas["maker"] != makers.TOSS)]
    kept = second.read_series("looks.parquet")
    assert set(kept) == set(looked.index)
    assert kept.index[0] <= CUT < kept.index[-1]
    assert work.step() == work.NOTHING


def test_the_looks_go_to_the_best_of_each_group(ended_hunt) -> None:
    ideas = Store().ideas()
    real = ideas[ideas["maker"] != makers.TOSS].sort_values("search_t", ascending=False)
    best = real.drop_duplicates("search_group")
    best = best[best["search_t"] > 0]["number"].tolist()
    assert json.loads(Store().hunts()[0]["chosen"]) == best[:4]
    assert real["look_p"].notna().sum() == min(4, len(best))
    assert ideas.loc[ideas["maker"] == makers.TOSS, "look_p"].notna().all()
    assert Store().hunts()[0]["alike"] == real["search_group"].nunique()


def test_a_group_with_an_earlier_look_gets_no_other_one(library) -> None:
    small()
    work.step()
    before = Store().ideas()
    looked = before[before["look_p"].notna() & (before["maker"] != makers.TOSS)]
    # The same tables under a new name of the other cost: every idea is a look-alike of an old one.
    twins = [
        makers.Idea(**{**tries_idea(row), "cost": 0.11, "name": f"twin of {row['number']}"})
        for row in looked.to_dict("records")
    ]
    store = Store()
    number = store.new_hunt(ground="stocks", state="searching", cut="2022-12-31", night=0)
    store.set_hunt(number, split_markets=1)
    store.put(twins, number)
    work.step()
    after = Store().ideas()
    assert after[after["hunt"] == number]["look_p"].isna().all()
    assert json.loads(Store().hunt(number)["chosen"]) == []
    # A new hunt moves no number of an old one.
    pd.testing.assert_frame_equal(after[after["hunt"] == 1][NUMBERS], before[NUMBERS])


def tries_idea(row: dict) -> dict:
    from dataclasses import asdict

    from alpha_terminal.hunt.tried import idea_of

    return asdict(idea_of(row))


def test_an_error_in_an_idea_is_its_text_and_no_try(
    library, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(idea, scores, **more):
        if idea.hold == 60:
            raise ZeroDivisionError("division by zero")
        return read_one(idea, scores, **more)

    read_one = work.try_idea
    monkeypatch.setattr(work, "try_idea", broken)
    small()
    work.step()
    ideas = Store().ideas()
    assert set(ideas.loc[ideas["hold"] == 60, "error"]) == {"ZeroDivisionError: division by zero"}
    assert tried() == ((ideas["hold"] != 60) & (ideas["maker"] != makers.TOSS)).sum() == 24
    number = ideas.loc[ideas["hold"] == 60, "number"].iloc[0]
    assert "Its code raised an error, so there is no number" in hunt.idea(int(number))
    assert hunt.look(int(number)).startswith("Its code raised an error, so there is no second look")
    assert "an error in its code" not in hunt.status()  # the first ten are ideas with a number


def test_time_memory_the_owner_and_the_night_end_a_step(
    library, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(work, "BATCH", 10)
    small()
    assert work.step(seconds=0) == work.GOES_ON
    free = iter([80, 80, 80, 24])
    monkeypatch.setattr(work, "free_memory", lambda: next(free))
    assert "20 ideas read. Only 24% of the memory is free" in work.step()
    monkeypatch.setattr(work, "free_memory", lambda: 40)
    assert "it starts above 40%" in work.step()
    assert "it starts above 40%" in hunt.status()
    monkeypatch.setattr(work, "free_memory", lambda: 90)
    assert "stocks stops" in hunt.stop()
    assert work.step() == work.NOTHING
    assert hunt.stop() == "No edge hunt is going on."
    assert "goes on where it was: 22 of them are left" in small()
    Store().set_hunt(1, night=1)
    monkeypatch.setattr(work, "is_night", lambda: False)
    assert work.step() == "The edge hunt works only from 22:00 to 06:30."
    monkeypatch.setattr(work, "is_night", lambda: True)
    assert [said.endswith(work.AT_ITS_END) for said in work.steps()] == [True, False]
    assert tried() == 36
    assert [row["variants"] for row in read_rows()] == [20, 16, 0]


def test_the_night_is_from_22_00_to_06_30() -> None:
    hours = {22: True, 23: True, 0: True, 6: True, 7: False, 21: False}
    for hour, night in hours.items():
        assert work.is_night(datetime(2026, 1, 1, hour, 0)) is night
    assert not work.is_night(datetime(2026, 1, 1, 6, 30))


def test_a_system_that_keeps_the_priority_does_not_stop_the_hunt(
    library, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(more: int) -> int:
        raise PermissionError(1, "Operation not permitted")

    small()
    monkeypatch.setattr(work.os, "nice", refuse)
    assert work.step().endswith(work.AT_ITS_END)


def test_two_steps_never_work_at_once(library) -> None:
    import filelock

    small()
    with filelock.FileLock(str(hunt_folder() / "step.lock")):
        assert work.step() == work.BUSY


def test_after_its_last_day_a_hunt_looks_at_what_it_has(library) -> None:
    small()
    Store().set_hunt(1, until="2020-01-01")
    work.step()
    assert Store().hunts()[0]["state"] == "done"
    assert "goes on" not in hunt.status().split("\n")[0]
    # The ideas it never read are a hunt of their own when the owner asks again.
    assert "I have 36 ideas for stocks" in small()
    work.step()
    assert set(Store().ideas()["hunt"]) == {2}
    assert tried() == 36


def test_a_ledger_that_cannot_be_written_is_said_loudly_and_counted_later(
    library, monkeypatch: pytest.MonkeyPatch
) -> None:
    trouble = "Not recorded; not in the try count. The run ledger could not be written: x"
    small()
    with monkeypatch.context() as patch:
        patch.setattr(tries, "write_look", lambda row: (0, trouble))
        assert work.step().count(trouble) == 1
    assert trouble in hunt.status()
    assert tried() == 0
    assert Store().ideas()["search_t"].notna().all()
    work.step()
    assert tried() == 36
    # Both rows are there now, and no text goes on saying that they are missing.
    assert [row["kind"] for row in read_rows()] == ["hunt", "hunt_look"]
    assert "Not recorded" not in hunt.status()


def test_a_missing_row_of_the_second_looks_is_said_and_written_later(
    library, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(row):
        return first_write(row) if row["kind"] == "hunt" else (0, "Not recorded; the disk is full.")

    small()
    with monkeypatch.context() as patch:
        first_write = tries.write_look
        patch.setattr(tries, "write_look", write)
        assert "Not recorded; the disk is full." in work.step()
    assert "Not recorded; the disk is full." in hunt.status()
    work.step()
    assert [row["kind"] for row in read_rows()] == ["hunt", "hunt_look"]
    assert "Not recorded" not in hunt.status()
