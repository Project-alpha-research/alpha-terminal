"""The four switches and the ideas of the library. The VIX here is made up."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.hunt import makers, published, summary, work
from alpha_terminal.hunt.makers import GROUNDS, make_ideas
from alpha_terminal.hunt.signals import code_of, one_market, score
from alpha_terminal.hunt.store import Store
from alpha_terminal.hunt.switches import SWITCHES, on_days, usable
from alpha_terminal.ideas.library import Record, load_records
from hunt_world import fear, money_leads, no_skill, put_in_place, store_fear

NOTHING_LOOKED = pd.DataFrame()


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def of(ideas: list, maker: str) -> list:
    return [idea for idea in ideas if idea.maker == maker]


def test_720_ideas_from_the_signals(data: Path) -> None:
    store_fear(data, fear())
    found = make_ideas(GROUNDS["stocks"], NOTHING_LOOKED)
    signals = of(found, "signals")
    assert len(signals) == len({idea.key for idea in signals}) == 720
    assert len({idea.name for idea in signals}) == 720
    # The ideas without a switch come first and keep the body, and so the key, they always had.
    assert all(idea.body.count("|") == 1 for idea in signals[:144])
    assert {idea.body.split("|")[2] for idea in signals[144:]} == set(SWITCHES)
    assert usable() == (list(SWITCHES), "")


def test_a_switch_without_its_file_is_left_out_and_named(data: Path) -> None:
    kept, said = usable()
    assert kept == ["group rising", "group falling"]
    assert said.startswith("Left out: the two switches on the VIX. This computer has no file ")
    assert len(of(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED), "signals")) == 432


def test_an_effect_of_wild_days_stands_higher_with_its_switch(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vix = fear()
    store_fear(data, vix)
    world = money_leads(on=vix > 20)
    put_in_place(monkeypatch, tmp_path / "state", world)
    monkeypatch.setattr(makers, "usable", lambda: (["fear high", "fear low"], ""))
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["volume"])
    work.step()
    ideas = summary.ranked(Store().ideas()).set_index("name")
    plain = "money traded against its year, highest third, 5 days"
    high, always, low = (
        ideas.loc[plain + more, "search_t"]
        for more in (", when the VIX is high", "", ", when the VIX is low")
    )
    assert high > always > low
    assert ideas.loc[plain + ", when the VIX is high", "place"] < ideas.loc[plain, "place"]


def test_the_days_of_a_switch_by_hand(data: Path) -> None:
    close = no_skill(seed=3, days=600, markets=8).close
    vix = fear(600)
    store_fear(data, vix)
    group = (1 + (close / close.shift(1) - 1).mean(axis=1).fillna(0)).cumprod()
    found = {name: on_days(name, close) for name in SWITCHES}
    for day in range(120, 600):
        past = vix.iloc[max(0, day - 251) : day + 1]
        usual = past.median() if len(past) >= 126 else np.nan
        assert found["fear high"].iloc[day] == (vix.iloc[day] > usual), day
        assert found["fear low"].iloc[day] == (vix.iloc[day] < usual), day
        long = group.iloc[day - 199 : day + 1].mean() if day >= 199 else np.nan
        assert found["group rising"].iloc[day] == (group.iloc[day] > long), day
        assert found["group falling"].iloc[day] == (group.iloc[day] < long), day
    with pytest.raises(ValueError, match="No switch moon"):
        on_days("moon", close)


def test_later_days_turn_no_earlier_switch(data: Path) -> None:
    world, vix = no_skill(seed=3, days=600, markets=8), fear(600)
    store_fear(data, vix)
    before = {name: score(world, "last month", "high", "rank", name) for name in SWITCHES}
    vix.iloc[400:] = 90.0
    store_fear(data, vix)
    world.close.iloc[400:] *= np.linspace(0.3, 4, 8)
    for name, table in before.items():
        again = score(world, "last month", "high", "rank", name)
        pd.testing.assert_frame_equal(again.iloc[:400], table.iloc[:400])
        assert table.iloc[:400].isna().all(axis=1).sum() > 21  # the switch was off on some days


def test_the_code_of_an_idea_with_a_switch(data: Path) -> None:
    world = no_skill(seed=3, days=600, markets=8)
    store_fear(data, fear(600))
    for idea in of(make_ideas(GROUNDS["stocks"], NOTHING_LOOKED), "signals")[144::97]:
        space: dict = {}
        exec(code_of(idea), space)
        if idea.kind == "rank":
            table = score(world, *idea.body.split("|")[:2], "rank", idea.body.split("|")[2])
            pd.testing.assert_frame_equal(space["factor"](world), table)
        else:
            names = ("open", "high", "low", "close", "volume")
            bars = pd.DataFrame({name: getattr(world, name)["M002"] for name in names})
            name, side, switch = idea.body.split("|")
            wanted = score(one_market(bars), name, side, "when", switch)["it"]
            assert space["rule"](bars).tolist() == wanted.tolist()


# --- the library -----------------------------------------------------------------------------


def test_the_library_ideas_are_its_records_with_code() -> None:
    found = {idea.body.partition("|")[0]: idea for idea in of(all_ideas("stocks"), "library")}
    wanted = {
        record.id: record
        for record in load_records("checked")
        if record.run
        and record.run.run_with in ("panel_test", "setup_lab")
        and record.market in ("us-equities", "multi")
        and record.direction != "short"
    }
    assert found
    assert set(found) == set(wanted)
    for name, idea in found.items():
        record = wanted[name]
        assert idea.hold == (record.run.horizon or 5)
        assert idea.kind == {"panel_test": "rank", "setup_lab": "when"}[record.run.run_with]
        assert idea.why.startswith(record.mechanism_claimed)
        assert "were known when it was published." in idea.why
        assert idea.family == "published"
        assert code_of(idea) == record.run.code


def all_ideas(ground: str) -> list:
    return make_ideas(GROUNDS[ground], NOTHING_LOOKED)


def made_up(run_with: str, code: str, **more: object) -> Record:
    text = {"idea": "x", "holding_clock": "days", "decay_evidence": "x", "can_test_today": "yes"}
    return Record.model_validate(
        {
            "id": "made-up",
            "name": "Made up",
            "source": {"authors": "A", "title": "T", "venue": "V", "url": "u"},
            "year_published": 2001,
            "market": "multi",
            "mechanism_claimed": "Nobody knows.",
            "data_needed": ["prices"],
            "direction": "long",
            **text,
            "run": {
                "rule": "x",
                "differs": "x",
                "run_with": run_with,
                "code": code,
                "data_held": "yes",
                "data_note": "x",
                **more,
            },
        }
    )


def test_the_code_of_a_record_gets_only_the_part_that_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule that marks its last bar and a factor that counts what it was given."""
    rule = "def rule(df):\n    return [i == len(df) - 9 for i in range(len(df))]\n"
    factor = "def factor(p):\n    assert p.close.shape[1] < 60\n    return p.close * len(p.close)\n"
    records = [made_up("setup_lab", rule, warmup=30), made_up("panel_test", factor, horizon=7)]
    monkeypatch.setattr(published, "load_records", lambda tier: records)
    monkeypatch.setattr(makers, "TOSSES", 0)
    world = no_skill(seed=1, markets=60)
    put_in_place(monkeypatch, tmp_path / "state", world, whole=True)
    said = hunt.start("stocks", ["published"])
    assert "I have 2 ideas for stocks" in said
    work.step()
    ideas = Store().ideas().set_index("kind")
    assert ideas["error"].isna().all()
    assert (ideas.loc["when", "hold"], ideas.loc["rank", "hold"]) == (5, 7)
    # The rule marks one day near the end of what it reads; that end is the cut, not today.
    last = world.close.index[world.close.index <= "2022-12-31"]
    assert ideas.loc["when", "search_days"] == 9 - 2
    assert ideas.loc["when", "search_last"] == f"{last[-3]:%Y-%m-%d}"


def test_the_first_bars_of_a_record_and_a_short_one_are_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    always = "def rule(df):\n    return df['close'] > 0\n"
    record = made_up("setup_lab", always, warmup=50)
    short = record.model_copy(update={"direction": "short"})
    monkeypatch.setattr(published, "load_records", lambda tier: [record, short])
    (idea,) = of(all_ideas("funds"), "library")
    panel = no_skill(seed=1, days=120, markets=3)
    panel.close.iloc[:10, 1] = np.nan  # this market came later: its 50 first bars end later
    table = published.library_table(idea, panel)
    assert table.sum().tolist() == [70, 60, 70]
    assert not table.iloc[:50].any(axis=None)


@pytest.mark.parametrize("folder", ["research", "markets"])
def test_a_stored_idea_runs_with_the_old_and_the_new_place_of_the_calendar(folder: str) -> None:
    """The store and the follow journal keep the code of an idea as it was when it was made."""
    code = (
        f"from alpha_terminal.{folder}.us_calendar import sessions_left\n\n"
        "def rule(df):\n    return pd.Series(sessions_left(df) == 3, index=df.index)\n"
    )
    row = SimpleNamespace(body=f"month-end-bonds|0\n{code}", kind="when")
    days = pd.DatetimeIndex(["2024-03-21", "2024-03-22", "2024-03-25", "2024-03-26", "2024-03-27"])
    bars = pd.DataFrame({"TLT": 90.0}, index=days)
    panel = SimpleNamespace(open=bars, high=bars, low=bars, close=bars, volume=bars)
    table = published.library_table(row, panel)
    # Good Friday, 2024-03-29, has no session, so three are left after the close of the 25th.
    assert table["TLT"].tolist() == [False, False, True, False, False]
    assert code_of(row) == code
