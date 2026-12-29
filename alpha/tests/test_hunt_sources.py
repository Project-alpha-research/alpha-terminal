"""Known formulas as ideas, and a very large hunt. The lab is played by our own Python here."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt, lab
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import (
    correct,
    formulas,
    makers,
    page,
    second,
    summary,
    work,
)
from alpha_terminal.hunt.makers import GROUNDS, make_ideas
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.signals import Scores, code_of
from alpha_terminal.hunt.store import Store, hunt_folder
from alpha_terminal.paths import state_dir
from hunt_world import money_leads, no_skill, panel_of, put_in_place

NOTHING_LOOKED = pd.DataFrame()
REAL_LAB = lab.LAB_FOLDER
ORDER = list(makers.MAKERS)  # read before a test takes a maker away and gives it back
# It counts how often it is asked, and keeps the largest price it saw and the days it was given.
PLAYED = """
import json, sys, zlib
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from lab_io import serve

NAMES = {names!r}
LOG = Path({log!r})

def one(name, bars):
    days, markets = bars["close"].shape
    if name == {leads!r}:
        volume = np.log(bars["volume"])
        return (volume - volume[:126].mean(axis=0)).astype("float32")
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return lfilter([1.0], [1.0, -0.97], rng.standard_normal((days, markets)), axis=0).astype("f4")

def main(request):
    if "bars" not in request:
        return {{"names": NAMES, "prices": {prices!r}}}
    bars, wanted = request["bars"], [NAMES[n] for n in request["numbers"]]
    seen = [len(wanted), len(bars["close"]), float(np.nanmax(bars["close"]))]
    with LOG.open("a") as log:
        log.write(json.dumps(seen) + "\\n")
    whole = np.stack([one(name, bars) for name in wanted], axis=2)
    return {{"blocks": [whole[:, :, :2], whole[:, :, 2:]] if len(wanted) > 2 else [whole]}}

serve(main)
"""


@pytest.fixture
def play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Put a made-up `hunt_features` in the place of the lab; the answer reads its log."""
    folder, log = tmp_path / "lab", tmp_path / "asked"
    folder.mkdir()
    shutil.copy(REAL_LAB / "lab_io.py", folder)
    monkeypatch.setattr(lab, "LAB_FOLDER", folder)
    monkeypatch.setattr(lab, "lab_python", lambda: Path(sys.executable))
    formulas._asked.cache_clear()

    def write(names: list[str], leads: str = "", prices: tuple = ()):
        code = PLAYED.format(names=names, log=str(log), leads=leads, prices=list(prices))
        (folder / "hunt_features.py").write_text(code)
        return lambda: [eval(line) for line in log.read_text().splitlines()]

    yield write
    formulas._asked.cache_clear()


def all_names() -> list[str]:
    """158 names with the fronts that Qlib uses."""
    fronts = [front for fronts, _ in formulas._FAMILIES.values() for front in fronts]
    return [f"{front}{days}" for days in (5, 10, 20, 30, 60) for front in fronts][:158]


def tried() -> int:
    return earlier_looks(read_rows(), "PANEL:stock|1d", "another look")[0]


# --- known formulas --------------------------------------------------------------------------


def test_three_formulas_are_18_ideas(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play(["KMID", "ROC5", "VMA10", "CLOSE"], prices=("CLOSE",))
    put_in_place(monkeypatch, state_dir(), no_skill(days=300), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    ideas = make_ideas(GROUNDS["stocks"], NOTHING_LOOKED, formulas.FAMILIES)
    assert len(ideas) == len({idea.key for idea in ideas}) == 18
    assert [idea.name for idea in ideas[:4]] == [
        "KMID, highest third, 5 days",
        "KMID, highest third, 20 days",
        "KMID, highest third, 60 days",
        "KMID, lowest third, 5 days",
    ]
    families = {idea.name.partition(",")[0]: idea.family for idea in ideas}
    assert families == {
        "KMID": "bar shape",
        "ROC5": "price against its past",
        "VMA10": "volume formulas",
    }
    said = hunt.start("stocks", list(formulas.FAMILIES))
    assert "I have 18 ideas for stocks" in said
    assert "1 known formula is left out: a ranking by the price itself knows" in said
    assert "Left out: CLOSE." in said


def test_the_names_of_qlib_all_have_a_family() -> None:
    windows = (5, 10, 20, 30, 60)
    rolling = "ROC MA STD BETA RSQR RESI MAX MIN QTLU QTLD RANK RSV IMAX IMIN IMXD CORR CORD CNTP"
    rolling += " CNTN CNTD SUMP SUMN SUMD VMA VSTD WVMA VSUMP VSUMN VSUMD"
    bar = "KMID KLEN KMID2 KUP KUP2 KLOW KLOW2 KSFT KSFT2 OPEN0 HIGH0 LOW0 VWAP0"
    names = bar.split() + [f"{front}{days}" for front in rolling.split() for days in windows]
    assert len(names) == 158
    found = {name: formulas.family_of(name)[0] for name in names}
    assert {*found.values(), formulas.family_of("alpha006")[0]} == set(formulas.FAMILIES)
    assert (found["KMID2"], found["RSV5"], found["CORD60"]) == (
        "bar shape",
        "price against its past",
        "price with volume",
    )


def test_948_random_formulas_name_nothing(play, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(all_names())
    put_in_place(monkeypatch, state_dir(), no_skill(seed=2), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", list(formulas.FAMILIES))
    work.step()
    ideas = summary.ranked(Store().ideas())
    assert len(ideas) == tried() == 948
    assert ideas["corrected"].min() > 0.10
    # Once for the search, and once for the second part of the ideas that went on.
    first, *rest = asked()
    assert first[0] == 158 and len(rest) == 1
    assert not list(hunt_folder().glob("search-*"))


def test_a_formula_that_leads(play, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(["KMID", "ROC5", "VMA10", "STD20"], leads="VMA10")
    panel = money_leads()
    trap = panel.close.index > "2022-12-31"
    look = [c for c in panel.close if c not in part(panel, "search", True).close]
    for name in ("open", "high", "low", "close"):
        frame = getattr(panel, name)
        frame.loc[trap, [c for c in frame if c not in look]] *= 1e6
    put_in_place(monkeypatch, state_dir(), panel, keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", list(formulas.FAMILIES))
    work.step()
    ideas = summary.ranked(Store().ideas())
    best = ideas.loc[ideas["corrected"].idxmin()]
    assert best["corrected"] < 0.05 and best["name"].startswith("VMA10, highest third")
    count, days, highest = asked()[0]
    assert count == 4 and days == int((~trap).sum())
    assert highest == part(panel, "search", True).close.max().max() < 1e6
    record = code_of(SimpleNamespace(body=best["body"], kind="rank"))
    space: dict = {}
    exec(record, space)
    name = best["name"].partition(",")[0]
    small = part(panel, "search", True)
    pd.testing.assert_frame_equal(space["factor"](small), formulas.table(small, name, "high"))


def test_the_lowest_third_is_the_value_turned_round(play) -> None:
    play(["KMID", "ROC5"])
    panel = no_skill(days=300, markets=60)
    high, low = (
        formulas.idea_table(SimpleNamespace(body=f"ROC5|{side}\n"), Scores(panel))
        for side in ("high", "low")
    )
    assert high.notna().any(axis=None)
    pd.testing.assert_frame_equal(low, -high)
    pd.testing.assert_frame_equal(formulas.table(panel, "ROC5", "low"), low)


def test_corrected_prices_are_asked_for_again(play, tmp_path: Path) -> None:
    asked = play(["KMID", "ROC5"])
    file = tmp_path / "tables"
    formulas.Tables(no_skill(days=300, markets=60), file).want(["KMID"])
    formulas.Tables(no_skill(days=300, markets=60), file).want(["KMID"])
    assert len(asked()) == 1
    changed = no_skill(days=300, markets=60)
    changed.close.iloc[-1, 0] *= 1.5
    formulas.Tables(changed, file).want(["KMID"])
    assert len(asked()) == 2


def test_a_kill_during_the_lab_call(play, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(["KMID", "ROC5"])
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 2)
    hunt.start("stocks", ["bar shape", "price against its past"])
    before = Store().ideas()["key"].tolist()

    def killed(*args: object) -> dict:
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(formulas, "run_lab", killed)
        with pytest.raises(KeyboardInterrupt):
            work.step()
    assert set(Store().ideas()["state"]) == {"waiting"} and read_rows() == []
    work.step()
    assert Store().ideas()["key"].tolist() == before
    assert Store().hunts()[0]["state"] == "done"
    assert tried() == 12 and asked()[0][0] == 2


def test_a_second_step_reads_the_kept_tables(play, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(["KMID", "ROC5"])
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    monkeypatch.setattr(work, "BATCH", 5)
    hunt.start("stocks", ["bar shape", "price against its past"])
    memory = iter([90, 90, 10])
    monkeypatch.setattr(work, "free_memory", lambda: next(memory, 90))
    work.step()
    assert (Store().ideas()["state"] == "waiting").sum() == 7
    assert len(list(hunt_folder().glob("search-1-formulas-*.npz"))) == 1
    work.step()
    search_days = int((no_skill(markets=60).close.index <= "2022-12-31").sum())
    assert [days for _, days, _ in asked()].count(search_days) == 1
    assert Store().hunts()[0]["state"] == "done"


def test_without_the_lab_the_hunt_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    formulas._asked.cache_clear()
    monkeypatch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    said = hunt.start("stocks")
    assert "The known formulas are left out. The lab is not installed on this computer" in said
    assert "I have 144 ideas for stocks" in said
    work.step()
    assert tried() == 144


def test_a_lab_that_goes_away_leaves_its_ideas_waiting(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play(["KMID"])
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["bar shape", "calm"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
        said = work.step()
    assert "The formulas wait. The lab is not installed" in said
    ideas = Store().ideas()
    assert set(ideas.loc[ideas["family"] == "bar shape", "state"]) == {"waiting"}
    assert tried() == 36 and Store().hunts()[0]["state"] == "searching"
    work.step()
    assert tried() == 42 and Store().hunts()[0]["state"] == "done"


def test_a_second_look_without_the_lab_is_not_counted(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play(["KMID", "ROC5"])
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["bar shape", "price against its past"])
    work.step()
    ideas = Store().ideas()
    number = int(ideas.loc[ideas["look_p"].isna(), "number"].iloc[0])
    before = read_rows()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
        assert hunt.look(number).startswith("The lab is not installed on this computer")
        # All ideas are searched, and more formulas may be missing: the text says why.
        formulas._asked.cache_clear()
        assert "The known formulas are left out. The lab is not" in hunt.start("stocks", ["slope"])
    assert read_rows() == before and pd.isna(Store().idea(number)["look_p"])
    assert "Second look (" in hunt.look(number)
    assert len(read_rows()) == len(before) + 1


def test_a_followed_formula_needs_the_lab_too(play, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(["KMID", "ROC5"])
    put_in_place(monkeypatch, state_dir(), no_skill(seed=3, markets=60), keep=[formulas.MAKER])
    monkeypatch.setattr(makers, "TOSSES", 0)
    hunt.start("stocks", ["bar shape", "calm"])
    work.step()
    ideas = Store().ideas()
    formula = int(ideas.loc[ideas["family"] == "bar shape", "number"].iloc[0])
    calm = ideas[(ideas["family"] == "calm") & ideas["look_p"].isna()]
    number, before = int(calm["number"].iloc[0]), read_rows()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
        assert hunt.pick(formula).startswith("Nothing is followed. The lab is not installed")
        said = hunt.idea(formula)
        assert "The lab is not installed" in said and "its code raised" not in said
    assert "is followed on paper after" in hunt.pick(formula, name="A formula")
    # Without its table the followed idea would be a column of nothing, for ever.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
        assert hunt.look(number).startswith("The lab is not installed on this computer")
    assert read_rows() == before and pd.isna(Store().idea(number)["look_p"])
    calls = len(asked())
    assert "Second look (" in hunt.look(number)
    assert f"A formula (idea {formula}, followed)" in Store().idea(number)["look_known"]
    assert len(asked()) == calls + 1


def test_a_ground_of_few_markets_has_no_formulas(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play(["KMID"])
    put_in_place(monkeypatch, state_dir(), no_skill(days=300, markets=18), keep=[formulas.MAKER])
    said = hunt.start("funds", ["calm", "bar shape"])
    assert "The known formulas are left out: they need 60 markets, and here are 18." in said
    found = page.the_map(Store().ideas())
    assert found.loc["bar shape", "funds"] == "only with 60 markets or more"


@pytest.mark.skipif(not lab.lab_installed(), reason="the lab is not installed on this computer")
def test_the_formulas_of_the_lab_itself() -> None:
    formulas._asked.cache_clear()
    names, prices = formulas._asked()
    # All 158 of Qlib, and those of 2015 whose order of the markets does not know later splits.
    assert len(names) == 158 + 71 and len(formulas.in_use()) == len(names) - len(prices)
    assert all(name.startswith("alpha") for name in prices)
    assert {"alpha003", "alpha101"} - set(prices) == {"alpha101"}
    assert set(formulas.FAMILIES) == {formulas.family_of(name)[0] for name in formulas.names()}
    rise = np.cumprod(np.full((80, 3), 1.01), axis=0) * 20
    panel = panel_of(rise, np.full((80, 3), 1e6))
    found = formulas.Tables(panel)
    found.want(["ROC5", "KMID"])
    assert found.of("ROC5").iloc[5:].to_numpy() == pytest.approx(1 / 1.01**5, rel=1e-5)
    # It reads no later day.
    cut = formulas.Tables(part(panel, "search", False, panel.close.index[59]))
    pd.testing.assert_frame_equal(cut.of("KMID"), found.of("KMID").iloc[:60])


# --- a very large hunt -----------------------------------------------------------------------


def test_a_very_large_hunt_compares_its_best_ideas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(correct, "COMPARED", 50)
    monkeypatch.setattr(summary, "COMPARED", 50)
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, state_dir(), no_skill(seed=1, markets=60))
    sizes = []
    whole = correct.alike
    monkeypatch.setattr(second.correct, "alike", lambda s: sizes.append(s.shape[1]) or whole(s))
    hunt.start("stocks")
    work.step()
    assert sizes == [50]
    ideas = Store().ideas()
    grouped = ideas["search_group"].notna()
    assert grouped.sum() == 50
    assert ideas.loc[grouped, "search_t"].min() >= ideas.loc[~grouped, "search_t"].max()
    assert "Look-alikes were found among the 50 ideas of hunt 1 that stand highest" in hunt.status()
    # An idea below them is told that it was not among them, not that its look is still to come.
    lowest = summary.ranked(ideas[~grouped & ideas["maker"].eq("signals")])
    said = {summary.standing(row, len(ideas)) for row in lowest.to_dict("records")}
    assert not any("are given out when all ideas are searched" in line for line in said)
    assert any("only the 50 ideas that stand highest in its search" in line for line in said)


def test_the_order_of_a_hunt() -> None:
    order = ["signals", "library", "known formulas", "shapes", "leaders", "coin tosses"]
    assert [name for name in ORDER if name in order] == order
