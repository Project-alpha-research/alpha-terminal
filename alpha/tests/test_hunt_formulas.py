"""The formula search as a part of the hunt. The lab is played by our own Python here."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt, lab
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import bred, formulas, makers, page, summary, tries, work
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.signals import code_of
from alpha_terminal.hunt.store import Store, hunt_folder
from alpha_terminal.hunt.tried import idea_of
from alpha_terminal.paths import state_dir
from hunt_world import money_leads, no_skill, put_in_place

REAL_LAB = lab.LAB_FOLDER
# Each generation holds 30 formulas, 10 of them new to the search, and every tenth has no score.
PLAYED = """
import json, zlib
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from lab_io import serve

LOG = Path({log!r})

def breed(request):
    state = request["state"] or {{"generation": 0, "cache": {{}}}}
    done, cache = state["generation"] + 1, dict(state["cache"])
    first = request["seed"] * 1000 + (done - 1) * 10
    many = 30 if request["size"] == 200 else 200
    texts = [f"Mean($close_ret,{{n}}d)" for n in range(first, first + many)]
    for n, text in enumerate(texts):
        cache.setdefault(text, None if n % 10 == 0 else zlib.crc32(text.encode()) / 2**32 / 20)
    if {lead!r} and done == 3:
        cache[{lead!r}] = 0.2
    fitness = [cache[text] or -1.0 for text in texts]
    return {{"generation": done, "programs": [[0]] * many, "fitness": fitness, "cache": cache}}

def tables(request):
    days, markets = request["inputs"]["close_ret"].shape
    found = []
    for text in request["texts"]:
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        noise = lfilter([1.0], [1.0, -0.97], rng.standard_normal((days, markets)), axis=0)
        found.append(request["inputs"]["volume_rel"] if text == {lead!r} else noise)
    return {{"tables": [table.astype("float32") for table in found]}}

def main(request):
    ret = request["inputs"]["close_ret"]
    with LOG.open("a") as log:
        log.write(json.dumps([request["ask"], len(ret), float(np.nanmax(ret))]) + "\\n")
    return {{"breed": breed, "tables": tables}}[request["ask"]](request)

serve(main)
"""


@pytest.fixture
def play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    folder, log = tmp_path / "lab", tmp_path / "asked"
    folder.mkdir()
    shutil.copy(REAL_LAB / "lab_io.py", folder)
    monkeypatch.setattr(lab, "LAB_FOLDER", folder)
    monkeypatch.setattr(lab, "lab_python", lambda: Path(sys.executable))
    monkeypatch.setattr(makers, "TOSSES", 0)

    def write(lead: str = ""):
        (folder / "hunt_formulas.py").write_text(PLAYED.format(log=str(log), lead=lead))
        return lambda: [json.loads(line) for line in log.read_text().splitlines()]

    return write


def small(
    monkeypatch: pytest.MonkeyPatch, panel: object, name: str = "state", calls: int = 5
) -> None:
    """A hunt that keeps few formulas and asks the lab `calls` times for new ones."""
    put_in_place(monkeypatch, state_dir() / name, panel)
    monkeypatch.setattr(bred, "GENERATIONS", calls - 1)
    monkeypatch.setattr(bred, "KEPT", 20)
    monkeypatch.setattr(bred, "KEPT_RANDOM", 5)


def test_the_search_makes_ideas_and_counts_every_formula(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = play()
    small(monkeypatch, no_skill(seed=1, markets=60), calls=11)
    said = hunt.start("stocks", families=["formula search"])
    assert "The machine first breeds 2,000 formulas and makes as many at random." in said
    assert work.step().endswith("The hunt is at its end.")
    kinds = [ask for ask, *_ in asked()]
    assert kinds[:11] == ["breed"] * 11 and set(kinds[11:]) == {"tables"}
    ideas = Store().ideas()
    assert len(ideas) == 25 * 3 and ideas["error"].isna().all()
    assert set(ideas["hold"]) == {5, 20, 60} and set(ideas["family"]) == {"formula search"}
    assert (ideas["why"] == bred.WHY_RANDOM).sum() == 15
    state = bred.load(1)
    both = state["search"]["cache"] | state["random"]
    scored = sum(score is not None for score in both.values())
    first, second, *_ = read_rows()
    assert (first["variants"], first["formulas_without_a_score"]) == (scored, len(both) - scored)
    assert first["market"] == "PANEL:stock|1d" and second["variants"] == 75
    # The highest of both kinds, by their own score.
    highest = sorted(state["search"]["cache"].items(), key=lambda p: -(p[1] or -1))[:20]
    taken = {body.partition("\n")[0] for body in ideas.loc[ideas["why"] == bred.WHY, "body"]}
    assert taken == {text for text, _ in highest}


def test_the_page_shows_the_search_beside_chance(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["formula search"])
    work.step()
    html = (hunt_folder() / "page.html").read_text()
    assert "The formula search on stocks." in html
    assert "different formulas that got a score" in html
    assert "The two are alike: luck alone moves the score" in html
    assert "best 20 beside the best 20 of as many random formulas." in html
    assert "The search beats chance only a little." in html
    assert "scored 0.169, the best of as many random ones 0.164" in html
    assert "75 tries" in page.the_map(Store().ideas()).loc["formula search", "stocks"]


def test_two_that_are_far_apart_are_said_to_be_so() -> None:
    facts = {"scored": 3000, "failed": 40, "bred": 1500, "random": 1600, "best": 0.09}
    facts |= {"best_random": 0.04, "luck": 0.03, "rest": 0, "rest_best": None}
    said = " ".join(bred.words(facts))
    assert "The search's best 20: 0.090. The best 20 of the random formulas: 0.040." in said
    assert "They are further apart than the 0.030" in said and "alike" not in said
    # A little higher is no more than luck gives, and the page does not call it a find.
    said = " ".join(bred.words(facts | {"best": 0.06}))
    assert "The two are alike" in said and "further apart" not in said


def test_the_page_counts_the_formulas_that_are_no_ideas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bred, "KEPT", 2)
    monkeypatch.setattr(bred, "KEPT_RANDOM", 1)
    cache = {"a": 0.09, "b": 0.08, "c": 0.07, "d": 0.01, "too long": None}
    # "b" is an idea by breeding and "c" was made twice: neither may be counted once more.
    state = {"search": {"cache": cache}, "random": {"e": 0.085, "b": 0.08, "c": 0.07, "f": None}}
    facts = bred.facts_of(state, no_skill(seed=1, days=60, markets=5))
    assert (facts["scored"], facts["failed"], facts["rest"]) == (5, 2, 2)
    said = " ".join(bred.words(facts))
    assert "the other 2 had 0.070 at best" in said
    assert "2 more had no score, because they are too long, look too far back" in said
    assert "the other 1,234 had 0.081" in " ".join(
        bred.words(facts | {"rest": 1234, "rest_best": 0.081})
    )
    assert "the other" not in " ".join(bred.words(facts | {"rest": 0, "rest_best": None}))


def test_a_formula_that_leads_and_no_later_bar_in_the_search(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = play("$volume_rel")
    panel = money_leads()
    trap = panel.close.index > "2022-12-31"
    kept = list(part(panel, "search", True).close)
    for name in ("open", "high", "low", "close"):
        getattr(panel, name).loc[trap, kept] *= 1e6
    small(monkeypatch, panel)
    hunt.start("stocks", families=["formula search"])
    work.step()
    ideas = summary.ranked(Store().ideas())
    best = ideas.loc[ideas["corrected"].idxmin()]
    assert best["name"].startswith("$volume_rel, highest third") and best["corrected"] < 0.05
    calls = asked()
    days = int((~trap).sum())
    assert all(rows == days and highest < 1 for ask, rows, highest in calls if ask == "breed")
    space: dict = {}
    exec(code_of(idea_of(best)), space)
    search = part(panel, "search", True)
    values = space["factor"](search).to_numpy()
    volume = search.volume / search.volume.rolling(20).mean()
    np.testing.assert_allclose(values, volume.to_numpy(), rtol=1e-6)


@pytest.mark.parametrize("at", [3, 5])
def test_a_kill_changes_nothing(play, monkeypatch: pytest.MonkeyPatch, at: int) -> None:
    play()
    panel, real = no_skill(seed=1, markets=60), bred.run_lab
    found = []
    for name in ("whole", "killed"):
        small(monkeypatch, panel, name)
        hunt.start("stocks", families=["formula search"])
        calls = iter(range(1, 1000))

        def lab_once(*args: object, calls=calls, name=name) -> dict:
            if name == "killed" and next(calls) == at:
                raise KeyboardInterrupt
            return real(*args)

        monkeypatch.setattr(bred, "run_lab", lab_once)
        if name == "killed":
            with pytest.raises(KeyboardInterrupt):
                work.step()
            assert read_rows() == [] and Store().ideas().empty
        work.step()
        found.append((Store().ideas()["key"].tolist(), [row["variants"] for row in read_rows()]))
    assert found[0] == found[1]


def test_a_kill_after_the_ideas_counts_the_search_once(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["formula search"])
    whole = Store.set_hunt

    def killed(self: Store, number: int, **facts: object) -> None:
        if "formulas" in str(facts.get("facts")):
            raise KeyboardInterrupt
        whole(self, number, **facts)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Store, "set_hunt", killed)
        with pytest.raises(KeyboardInterrupt):
            work.step()
    assert len(read_rows()) == 1
    work.step()
    assert [row["variants"] for row in read_rows()][1:] == [75, 0]
    assert Store().hunts()[0]["state"] == "done"


def test_a_ledger_that_cannot_be_written_counts_the_search_later(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["formula search"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tries, "write_look", lambda row: (0, "Not recorded; the disk is full."))
        said = work.step()
    # The result is there all the same, and it says loudly that it is not counted.
    assert "Not recorded; the disk is full." in said and said.endswith("The hunt is at its end.")
    assert read_rows() == []
    work.step()
    scored = bred.facts_of(bred.load(1), no_skill(seed=1, markets=60))["scored"]
    assert [row["variants"] for row in read_rows()] == [scored, 75, 0]
    assert "Not recorded" not in hunt.status()


def test_every_night_is_a_new_search(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    for _ in range(2):
        hunt.start("stocks", families=["formula search"])
        work.step()
    ideas = Store().ideas()
    assert ideas.groupby("hunt").size().tolist() == [75, 75]
    assert "say " in hunt.start("stocks") or "I have" in hunt.start("stocks")


def stopped_at_the_looks(monkeypatch: pytest.MonkeyPatch, **more: object) -> list[int]:
    """A formula hunt that finds too little memory once its looks are chosen; its ledger counts."""
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["formula search"], **more)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(work, "free_memory", lambda: 24 if Store().hunts()[0]["chosen"] else 90)
        assert "Only 24% of the memory is free" in work.step()
    return [row["variants"] for row in read_rows()]


def test_the_words_to_go_on_start_no_second_search(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play()
    counted = stopped_at_the_looks(monkeypatch)
    words = "Go on with the edge hunt on stocks now, only the kinds formula search."
    assert f'To go on, say: "{words}"' in hunt.status()
    said = hunt.start("stocks", ["formula search"], now=True)
    assert "I have 75 ideas for stocks" in said and "starts now" in said
    assert "The hunt goes on with its second looks." in said and "first breeds" not in said
    # What is left is short, so it does not wait for the night as a new search would.
    monkeypatch.setattr(bred, "minutes", lambda *args: 100.0)
    assert "starts now" in hunt.start("stocks", ["formula search"])
    assert work.step().endswith("The hunt is at its end.")
    assert [row["state"] for row in Store().hunts()] == ["done"]
    assert len(Store().ideas()) == 75
    assert [row["variants"] for row in read_rows()] == counted


def test_other_kinds_beside_an_open_search_breed_nothing(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play()
    counted = stopped_at_the_looks(monkeypatch)
    hunt.stop()
    said = hunt.start("stocks", ["calm", "formula search"], now=True)
    assert "I have 36 ideas for stocks" in said and "first breeds" not in said
    assert "comes after hunt 1" in said
    assert [json.loads(row["families"]) for row in Store().hunts()] == [
        ["formula search"],
        ["calm"],
    ]
    for _ in range(2):
        assert work.step().endswith("The hunt is at its end.")
    assert [row["variants"] for row in read_rows()] == [*counted, 36, 0]


def test_a_later_last_day_waits_for_the_end_of_the_looks(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ideas read after the looks are chosen would never have a chance of one."""
    play()
    counted = stopped_at_the_looks(monkeypatch, until="2999-01-01")
    Store().set_hunt(1, until="2020-01-01")
    Store().set_idea(1, state="waiting")
    said = hunt.start("stocks", ["formula search"], until="2999-01-01", now=True)
    assert "1 idea that its last day left behind waits: start again after its end." in said
    assert Store().hunts()[0]["until"] == "2020-01-01" and len(Store().hunts()) == 1
    work.step()
    assert Store().idea(1)["state"] == "waiting"
    assert [row["variants"] for row in read_rows()] == counted


def test_a_last_day_that_passed_before_the_breeding_promises_no_search(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second looks are all that is left: the step breeds nothing once the last day is over."""
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    monkeypatch.setattr(bred, "minutes", lambda *args: 100.0)
    kinds = ["calm", "formula search"]
    hunt.start("stocks", kinds, until="2999-01-01", now=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(work, "free_memory", lambda: 90 if Store().waiting(1, 1) else 24)
        assert "36 ideas read." in work.step()
        Store().set_hunt(1, until="2020-01-01")
        patch.setattr(work, "free_memory", lambda: 24 if Store().hunts()[0]["chosen"] else 90)
        assert "Only 24% of the memory is free" in work.step()
    counted = [row["variants"] for row in read_rows()]
    words = "now, only the kinds calm, formula search, until 2020-01-01."
    assert words in hunt.status()
    for now in (True, False):
        said = hunt.start("stocks", kinds, until="2020-01-01", now=now)
        assert "The hunt goes on with its second looks." in said and "starts now" in said
        assert "first breeds" not in said and "about 100 minutes" not in said
        assert [row["night"] for row in Store().hunts()] == [0]
    assert work.step().endswith("The hunt is at its end.")
    assert not bred.path_of(1).exists() and len(Store().ideas()) == 36
    assert [row["variants"] for row in read_rows()] == counted


def test_an_open_hunt_takes_the_search_in(play, monkeypatch: pytest.MonkeyPatch) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["calm"])
    hunt.start("stocks", families=["formula search"])
    assert len(Store().hunts()) == 1
    work.step()
    assert Store().ideas()["family"].value_counts().to_dict() == {"formula search": 75, "calm": 36}


def test_without_the_lab_or_with_few_markets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(makers, "TOSSES", 0)
    monkeypatch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["calm", "formula search"])
    assert "The lab is not installed" in work.step()
    assert (Store().ideas()["state"] == "searched").sum() == 36
    small(monkeypatch, no_skill(seed=1, markets=18), "funds")
    said = hunt.start("funds", families=["calm", "formula search"])
    assert "The formula search needs 60 markets, and here are 18." in said
    assert "at its end" in work.step()


def test_what_is_left_out_is_said_for_both_kinds_of_formula(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    put_in_place(
        monkeypatch, state_dir(), no_skill(seed=1, days=60, markets=18), keep=[formulas.MAKER]
    )
    said = makers.left_out(makers.GROUNDS["funds"], ("formula search", "bar shape"))
    assert "The formula search needs 60 markets, and here are 18." in said
    assert "The known formulas are left out: they need 60 markets, and here are 18." in said
    found = page.the_map(Store().ideas())
    assert found.loc["formula search", "funds"] == "only with 60 markets or more"


def test_a_second_look_at_a_bred_formula_needs_the_lab(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play()
    small(monkeypatch, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["formula search"])
    work.step()
    ideas, before = Store().ideas(), read_rows()
    number = int(ideas.loc[ideas["look_p"].isna(), "number"].iloc[0])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
        assert hunt.look(number).startswith("The lab is not installed on this computer")
    assert read_rows() == before and pd.isna(Store().idea(number)["look_p"])
    assert "Second look (" in hunt.look(number)


def test_the_inputs_hold_no_price_level() -> None:
    """A later split changes no input: it moves all older prices and volumes of a market."""
    panel = no_skill(seed=1, days=60, markets=5)
    whole = bred.inputs_of(panel)
    for name in ("open", "high", "low", "close"):
        getattr(panel, name).iloc[:, 2] /= 10
    panel.volume.iloc[:, 2] *= 10
    for name, table in bred.inputs_of(panel).items():
        np.testing.assert_allclose(table, whole[name], rtol=1e-9, err_msg=name)
    assert list(whole) == ["high_close", "low_close", "open_close", "close_ret", "volume_rel"]
    for name in ("quote_volume", "trade_count", "taker_buy_quote_volume"):
        setattr(panel, name, panel.volume * 2)
    more = list(bred.inputs_of(panel))[5:]
    assert more == ["money_rel", "trades_rel", "impatient_share"]


def test_the_copied_files_are_those_of_the_source() -> None:
    folder = REAL_LAB / "vendor"
    lines = (folder / "SOURCE.md").read_text().splitlines()
    rows = [line.strip("| ").split(" | ") for line in lines if ".py" in line and "`" not in line]
    there = {str(path.relative_to(folder)) for path in folder.rglob("*.py")}
    assert {place for place, *_ in rows} == there and len(rows) == 23
    for place, _, wanted in rows:
        assert hashlib.sha256((folder / place).read_bytes()).hexdigest() == wanted, place


def of_2015(panel: object) -> object:
    """The copied file itself: it needs pandas only, so it runs without the lab."""
    place = REAL_LAB / "vendor" / "methods" / "alpha101" / "alpha101.py"
    spec = importlib.util.spec_from_file_location("copied_alpha101", place)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = ("open", "high", "low", "close", "volume")
    return module.Alpha101(*(getattr(panel, name) for name in names))


@pytest.mark.filterwarnings("ignore")
def test_later_bars_change_no_formula_of_2015() -> None:
    panel = no_skill(seed=4, days=330, markets=12)
    made = of_2015(panel)
    names = made.alpha_names()
    before = {name: getattr(made, name)().iloc[:300] for name in names}
    for name in ("open", "high", "low", "close", "volume"):
        getattr(panel, name).iloc[300:] *= 7
    after = of_2015(panel)
    assert len(names) == 71
    for name in names:
        pd.testing.assert_frame_equal(getattr(after, name)().iloc[:300], before[name], obj=name)


def test_a_formula_of_2015_by_hand_without_the_lab() -> None:
    """Number 12: the sign of the volume's change times the change of the price turned round."""
    panel = no_skill(seed=6, days=30, markets=5)
    volume, close = panel.volume.to_numpy(), panel.close.to_numpy()
    wanted = [
        [-np.sign(volume[t, m] - volume[t - 1, m]) * (close[t, m] - close[t - 1, m])]
        for t in range(1, 30)
        for m in range(5)
    ]
    found = of_2015(panel).alpha012().to_numpy()[1:].reshape(-1, 1)
    np.testing.assert_allclose(found, wanted, rtol=1e-9)


def test_the_ground_of_an_idea_with_a_long_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where the work is long it waits for the night."""
    small(monkeypatch, no_skill(seed=1, markets=60))
    monkeypatch.setattr(makers.Ground, "days", lambda ground: pd.RangeIndex(900_000))
    said = hunt.start("stocks", families=["formula search"])
    assert "may start from 22:00, because the work is long" in said
    assert "starts now" in hunt.start("stocks", families=["formula search"], now=True)
