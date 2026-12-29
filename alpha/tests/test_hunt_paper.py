"""Paper days of an idea of the hunt: `hunt.pick`, then one more day of the library at a time."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import followed, unfollow
from alpha_terminal.follow.book import _differs, journal
from alpha_terminal.follow.replay import Seen
from alpha_terminal.follow.table import follows_frame
from alpha_terminal.follow_health import health
from alpha_terminal.follow_rival import _followed_line, pause_and_rival
from alpha_terminal.hunt import makers, paper, picked, work
from alpha_terminal.hunt.reading import book, prices
from alpha_terminal.hunt.store import Store
from alpha_terminal.hunt.tried import idea_of
from alpha_terminal.ideas.mix import mix_ideas
from alpha_terminal.ideas.shelf import load_shelf
from alpha_terminal.ideas.together import joined_returns
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.why_losing import why_losing
from hunt_world import Library, money_leads, moves, no_skill, panel_of

RISING = "def factor(p):\n    return p.close / p.close.shift(1)\n"


class Everything:
    """Every day counts as written: only the newest reading of the days is made."""

    def __contains__(self, day: object) -> bool:
        return True


def three_rise(days: int = 1100):
    """9 names: three rise 1% a day, the others stand still."""
    close = np.full((days, 9), 100.0)
    close[:, [1, 4, 7]] = 100 * 1.01 ** np.arange(days)[:, None]
    return panel_of(close, np.full((days, 9), 1e6))


def searched(name: str, code: str, ground: str = "funds", hold: int = 1, **more: object) -> int:
    """Add an idea and let the hunt read it; its number."""
    hunt.add(name, code, ground, hold, "Because.", "none of these", **more)
    hunt.start(ground, families=["your own"])
    work.step()
    return int(Store().ideas().set_index("body").loc[f"written|0\n{code}", "number"])


def lines(kind: str = "day") -> list[dict]:
    return [row for row in journal().read()[0] if row["type"] == kind]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path / "state"


def test_a_paper_day_is_the_gain_of_its_names_less_the_group_and_the_costs(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    library = Library(monkeypatch, folder, three_rise(), hidden=3)
    number = searched("the last day", RISING)
    said = hunt.pick(number, name="Three names")
    assert (
        "At the next open it buys (part of the money): M001 33.3%, M004 33.3%, M007 33.3%" in said
    )
    assert "Paper only. No order is sent." in said
    library.add_days()
    (line,) = lines()
    # A third of the money in each: +1%. All nine hold the three as well: a third of 1%. Money is
    # set again each day to a third a name, so 1% of the account changes hands at 0.10%.
    assert line["return"] == pytest.approx(0.01 - 0.01 / 3 - 0.01 * 0.001, abs=1e-12)
    assert line["names"] == ["M001", "M004", "M007"]
    assert line["position"] == "3 names"
    assert line["day"] == f"{library.panel.close.index[-3]:%Y-%m-%d}"
    (on_home,) = follows_frame(journal().read()[0]).to_dict("records")
    assert on_home["position"] == 1.0


def test_an_idea_without_a_second_look_has_no_range_beside_its_days(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    library = Library(monkeypatch, folder, three_rise(), hidden=3)
    monkeypatch.setattr(work, "choose", lambda *args: (1, []))
    assert "It had no second look" in hunt.pick(searched("no look", RISING))
    library.add_days()
    said = "There is no range beside it: the idea had no second look when it was picked."
    assert said in followed()


@pytest.mark.parametrize(
    ("asks", "hold"),
    [("p.close / p.close.shift(5)", 5), ("p.close.shift(-1) / p.close", 2)],
    ids=["five days back", "a rule that reads tomorrow"],
)
def test_a_missed_day_equals_the_line_it_would_have_had(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, asks: str, hold: int
) -> None:
    """Also for a rule that reads tomorrow: a day filled in late must not see the days after it."""

    def followed_by(name: str, steps: list[int]) -> list[dict]:
        library = Library(monkeypatch, tmp_path / name, no_skill(seed=4, markets=24), hidden=4)
        hunt.pick(searched("an idea", f"def factor(p):\n    return {asks}", hold=hold))
        for count in steps:
            assert "No order" not in " ".join(library.add_days(count))
        kept = ("day", "position", "return", "names", "equity")
        return [{key: line.get(key) for key in kept} for line in lines()]

    one_by_one = followed_by("each", [1, 1, 1])
    assert len(one_by_one) == 3
    assert followed_by("late", [1, 2]) == one_by_one  # two days filled in by one scan, in order
    assert [line["day"] for line in one_by_one] == sorted(line["day"] for line in one_by_one)


def test_later_bars_change_no_written_day(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=5, markets=24), hidden=6)
    hunt.pick(searched("a week", "def factor(p):\n    return -p.close / p.close.shift(5)", hold=5))
    library.add_days(2)
    before = lines()
    for name in ("open", "high", "low", "close"):
        getattr(library.panel, name).iloc[-library.hidden :] *= 3.0
    library.add_days(3)
    assert lines()[:2] == before and len(lines()) == 5
    assert lines("changed") == []


def test_a_corrected_open_is_counted_once(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=5, markets=24), hidden=4)
    hunt.pick(searched("a week", "def factor(p):\n    return -p.close / p.close.shift(5)", hold=5))
    library.add_days()
    held = lines()[0]["names"]
    newest = library.panel.open.index[-library.hidden - 1]
    right = library.panel.open.loc[newest, held].copy()
    library.panel.open.loc[newest, held] = right * 1.05
    library.add_days()
    library.panel.open.loc[newest, held] = right
    library.add_days()
    assert lines("changed")
    (plan,) = lines("start")
    fresh, _ = paper.read_days(plan, set())
    made = math.prod(1 + day.ret for day in fresh.values())
    assert len(fresh) == 3 and lines()[-1]["equity"] == pytest.approx(made, abs=1e-12)
    (on_home,) = follows_frame(journal().read()[0]).to_dict("records")
    assert on_home["paper_pct"] == pytest.approx((made - 1) * 100, abs=1e-9)


def test_a_rule_that_reads_later_bars_and_a_changed_line_are_reported(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=6, markets=24), hidden=5)
    code = "def factor(p):\n    return p.close.shift(-1) / p.close\n"
    hunt.pick(searched("tomorrow", code), name="Reads tomorrow")
    library.add_days()
    said = " ".join(library.add_days(2))
    assert "written days now read differently" in said
    path = journal().path
    text = path.read_text().replace('"position":"8 names"', '"position":"9 names"', 1)
    assert text != path.read_text()
    path.write_text(text)
    assert "was changed or cut short" in followed()


def test_another_name_in_the_same_number_of_names_is_a_change() -> None:
    was = Seen.of_names(("M001", "M002"), 0.01)
    assert not _differs(was, Seen.of_names(("M001", "M002"), 0.01))
    assert _differs(was, Seen.of_names(("M001", "M003"), 0.01))


def test_a_coin_toss_goes_nowhere_over_250_days(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    panel = no_skill(seed=7, markets=40)
    library = Library(monkeypatch, folder, panel, hidden=250)
    monkeypatch.setattr(makers, "TOSSES", 1)
    (toss,) = makers.coin_tosses(makers.GROUNDS["funds"], pd.DataFrame())
    signal = next(makers.signal_ideas(makers.GROUNDS["funds"], pd.DataFrame()))
    plan = paper.plan_of(signal, 1, "toss", library.shown(), 0.0, None)
    plan["of_hunt"] = {**asdict(toss), "cost": 0.0}
    library.hidden = 0
    fresh, latest = paper.read_days(plan, Everything())
    returns = np.array([day.ret for day in latest.values()])
    assert fresh == {} and len(returns) == 250
    assert abs(returns.mean()) < 2 * returns.std(ddof=1) / math.sqrt(250)


def test_a_planted_edge_that_goes_on_stays_above_zero(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    panel = money_leads(seed=1, days=1300, markets=30, gain=0.003)
    library = Library(monkeypatch, folder, panel, hidden=250)
    code = (
        "def factor(p):\n"
        "    money = p.close * p.volume\n"
        "    return money.rolling(5).mean() / money.rolling(250).mean()\n"
    )
    number = searched("new money", code, hold=5)
    hunt.look(number)
    hunt.pick(number, name="New money")
    tries = len(read_rows())
    library.add_days(250)
    returns = [line["return"] for line in lines()]
    assert len(returns) == 250 and np.mean(returns) > 0
    said = followed()
    assert f"New money: idea {number} of the edge hunt, 30 funds, commission 0.10% a side" in said
    assert "250 days followed." in said and "beside the same money in its whole group" in said
    assert "Its second look's own range for 250 days: +" in said
    assert len(read_rows()) == tries  # a paper day is no try
    assert not any(word in said.lower() for word in FORBIDDEN_WORDS)


def test_a_timing_idea_is_read_less_its_own_part_of_the_group(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    rng = np.random.default_rng(8)
    close = 50 * np.exp(np.cumsum(moves(rng, 1300, 12) + 0.001, 0))
    library = Library(monkeypatch, folder, panel_of(close, np.full_like(close, 1e6)), hidden=2)
    code = "def rule(df):\n    return (df.close < df.close.shift(3)).to_numpy()\n"
    number = searched("a dip", code, hold=5, kind="when")
    said = hunt.pick(number)
    (plan,) = lines("start")
    assert 0.1 < plan["slope"] < 1.5
    less = f"less {plan['slope']:.2f} times what"
    assert f"Each daily scan adds the new days, {less} the whole group earned: so much" in said
    library.add_days()
    assert f"after costs, {less} its whole group earned." in followed()
    idea, shown = idea_of(Store().idea(number)), library.shown()
    whole = paper._run(idea, shown)
    gross, traded = book(whole.money, shown.open, prices(shown.open, shown.close), 5)
    own = gross.iloc[-1] - traded.iloc[-1] * 0.001
    assert lines()[0]["return"] == pytest.approx(own - plan["slope"] * whole.group.iloc[-1])


def test_a_follow_ends_and_can_begin_again(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    library = Library(monkeypatch, folder, three_rise(), hidden=3)
    number = searched("the last day", RISING)
    hunt.pick(number, name="Three")
    start = lines("start")[0]["start"]
    assert f'Idea {number} is followed on paper since {start} as "Three"' in hunt.pick(number)
    assert "no longer followed" in unfollow("Three")
    library.add_days()
    assert lines() == []
    hunt.pick(number, name="Three again")
    assert len(lines("start")) == 2


def one_name_on_two_grounds() -> tuple[int, int]:
    """The same idea in funds and in stocks: both have the name "up, 1 days"."""
    for ground in ("funds", "stocks"):
        hunt.add("up", RISING, ground, 1, "Because.", "none of these")
        hunt.start(ground, families=["your own"])
        work.step()
    ideas = Store().ideas().set_index("ground")
    assert set(ideas["name"]) == {"up, 1 days"}
    return int(ideas.loc["funds", "number"]), int(ideas.loc["stocks", "number"])


def test_two_ideas_of_one_name_are_followed_and_ended_apart(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=10, days=1100, markets=40), hidden=3)
    funds, stocks = one_name_on_two_grounds()
    hunt.pick(funds)
    own = f"up, 1 days (idea {stocks})"
    assert f'"{own}" (idea {stocks}) is followed on paper after' in hunt.pick(stocks)
    assert {page.name for page in load_shelf().ideas} == {"up, 1 days", own}
    assert "no longer followed" in unfollow("up, 1 days")
    library.add_days()
    of_stocks = next(row["follow"] for row in lines("start") if row["number"] == stocks)
    assert [line["follow"] for line in lines()] == [of_stocks]
    assert f"{own}: idea {stocks} of the edge hunt" in followed()
    assert "no longer followed" in unfollow(own)


@pytest.mark.parametrize("same", [False, True], ids=["another idea", "the same idea"])
def test_a_pick_of_another_chat_while_the_bars_are_read_is_seen(
    monkeypatch: pytest.MonkeyPatch, folder: Path, same: bool
) -> None:
    Library(monkeypatch, folder, no_skill(seed=10, days=1100, markets=40), hidden=3)
    funds, stocks = one_name_on_two_grounds()
    reads = picked.account_lines

    def meanwhile(*args: object) -> list[str]:
        monkeypatch.setattr(picked, "account_lines", reads)
        hunt.pick(funds if same else stocks, name="Up")
        return reads(*args)

    monkeypatch.setattr(picked, "account_lines", meanwhile)
    said = hunt.pick(funds, name="Mine" if same else "Up")
    names = ["Up"] if same else ["Up", f"Up (idea {funds})"]
    assert [row["name"] for row in lines("start")] == names
    assert sorted(page.name for page in load_shelf().ideas) == names
    assert f'"{names[-1]}"' in said and "Mine" not in said


def test_the_other_questions_about_a_followed_idea_know_a_find_of_the_hunt(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    library = Library(monkeypatch, folder, no_skill(seed=9, days=1100, markets=12), hidden=5)
    for days in (5, 9):
        code = f"def factor(p):\n    return p.close / p.close.shift({days})\n"
        hunt.pick(searched(f"{days} days", code), name=f"Up {days}")
    library.add_days(4)
    paused = str(pause_and_rival("Up 5", fall=0.01, back=0))
    assert "funds 1d, idea 1 of the edge hunt, followed since" in paused
    assert "the edge hunt stores no positions" in paused and "None" not in paused
    # The names it holds count as a position, so days after a fall can be left out.
    assert _followed_line(journal().read()[0], lines("start")[0]["follow"]).held.tolist() == [
        False, True, True, True,
    ]  # fmt: skip
    joined = joined_returns(paper=True)
    assert joined.returns.shape == (4, 2)
    assert "idea 2 of the edge hunt" in joined.ideas[1].about
    for said in (health("Up 5", api=object()), why_losing("Up 5", api=object())):
        assert '"Up 5" is an idea of the edge hunt.' in str(said)


def test_a_find_of_the_hunt_can_be_mixed_with_a_followed_run(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    """A find has no run number, and the other idea has one."""

    def no_bars(symbol: str, **_: object) -> pd.DataFrame:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr("alpha_terminal.research.correlations.load_bars", no_bars)
    library = Library(monkeypatch, folder, no_skill(seed=9, days=1100, markets=12), hidden=150)
    code = "def factor(p):\n    return p.close / p.close.shift(5)\n"
    hunt.pick(searched("5 days", code), name="A find")
    library.add_days(150)
    gains = np.random.default_rng(1).normal(0.0005, 0.01, len(lines()))
    start = {"type": "start", "follow": "x", "idea": "x", "name": "A run", "run": 7}
    start |= {"symbol": "SPY", "kind": "run", "start": lines("start")[0]["start"]}
    days = [
        {"type": "day", "follow": "x", "day": line["day"], "position": "long", "return": gain}
        for line, gain in zip(lines(), gains.tolist(), strict=True)
    ]
    journal().add(lambda _rows: [{**start, "options": {"commission_pct": 0.1}}, *days])
    found = mix_ideas(paper=True)
    assert "A find" in found.text and "A run" in found.text
    assert list(found.data["days"].columns) == ["A find", "A run"]
    assert read_rows()[-1]["options"]["runs"] == [None, 7]


def test_a_journal_that_cannot_be_read_stops_no_program(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    Library(monkeypatch, folder, three_rise(), hidden=3)
    hunt.add("the last day", RISING, "funds", 1, "Because.", "none of these")
    hunt.start("funds", families=["your own"])
    journal().path.mkdir(parents=True)
    assert "journal" in work.step()
    assert Store().hunts()[0]["state"] == "searching"  # the looks come when it can be read
    journal().path.rmdir()
    assert "The hunt is at its end." in work.step()


def test_the_hunt_imports_nothing_that_could_send_an_order() -> None:
    code = (
        "import json, sys\n"
        "from alpha_terminal import hunt\n"
        "from alpha_terminal.follow import book\n"
        "from alpha_terminal.hunt import paper, picked, work\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    names = json.loads(done.stdout.splitlines()[-1])
    assert [n for n in names if "broker" in n.lower() or "brueconnect" in n.lower()] == []
