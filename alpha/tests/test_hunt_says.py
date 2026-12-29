"""What the hunt's texts say: every second look, and whether the hunt really goes on now."""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime, timedelta
from html import unescape
from pathlib import Path

import filelock
import pytest
from alpha_terminal import hunt
from alpha_terminal.hunt import going, makers, page, tries, work
from alpha_terminal.hunt.store import Idea, Store, hunt_folder
from hunt_world import no_skill, put_in_place

LOOKS = "second looks, the smallest corrected number first:"
REST = "Without a second look, the best of the search:"
JOB = "A job of this computer goes on with it by itself."
NO_JOB = "Nothing here is known to go on with it by itself."
SAY = 'To go on, say: "Go on with the edge hunt on stocks now, only the kinds calm'
HOURS = "It works only from 22:00 to 06:30."


@pytest.fixture(scope="module")
def world():
    return no_skill(seed=1, markets=60)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world) -> None:
    monkeypatch.delenv("ALPHA_SYSTEM_STATUS", raising=False)
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, tmp_path / "state", world)


def ideas_named(names: list[str]) -> list[Idea]:
    fixed = {"kind": "rank", "ground": "stocks", "family": "calm", "hold": 5, "cost": 0.1}
    words = {"against": "day", "why": "x", "other_side": "x", "maker": "signals"}
    return [Idea(name=name, body=name, **fixed, **words) for name in names]


def sums(stage: str, **more: object) -> dict:
    found = {"before": 0.1, "low_cost": 0.08, "high_cost": 0.05, "trips": 3.0, "days": 700}
    return {f"{stage}_{name}": value for name, value in {**found, **more}.items()}


def give_look(store: Store, number: int, p: float) -> None:
    more = {"p": p, "t": 1.0, "explained": 0.1, "by": "calm", "from": -0.1, "to": 0.2}
    assert store.write_look(number, sums("look", **more))


# --- the ideas -------------------------------------------------------------------------------


@pytest.fixture
def ended(library) -> Store:
    """29 ideas, the first the best of the search, and four second looks."""
    store = Store()
    number = store.new_hunt(ground="stocks", state="done", cut="2022-12-31", night=0)
    store.put(ideas_named([f"idea {n}" for n in range(1, 30)]), number)
    store.write_search(
        [{"number": n, **sums("search", t=30.0 - n, sharpe=0.05)} for n in range(1, 29)]
        + [{"number": 29, "error": "KeyError: 'x'"}]
    )
    groups = dict.fromkeys(range(1, 13), 1) | {13: 2, 14: 2, 15: 3, 16: 4, 28: 4}
    store.write_groups(groups | {n: n for n in range(17, 28)})
    for idea, p in {1: 0.001, 2: 0.50, 13: 0.008, 15: 0.30}.items():
        give_look(store, idea, p)
    return store


def numbered(lines: list[str]) -> list[int]:
    return [int(line.split(".")[0]) for line in lines if re.match(r"\d+\. ", line)]


def test_every_second_look_has_a_line(ended: Store) -> None:
    said = hunt.status()
    lines = said.splitlines()
    first, second = lines.index(f"All 4 {LOOKS}"), lines.index(REST)
    assert numbered(lines[first:second]) == [1, 13, 15, 2]
    ends = ("0.4%; 10 look-alikes stand behind it.", "1.6%; 1 look-alike stands behind it.")
    ends = (*ends, "40%.", "50%; a look-alike of idea 1.")
    for line, end in zip(lines[first + 1 : second], ends, strict=True):
        assert line.endswith(f"corrected number {end}")
    assert numbered(lines[second:]) == list(range(16, 26))
    assert lines[second + 1].endswith("a year; 1 look-alike stands behind it.")
    assert lines[second + 2].endswith("a year.")
    assert said.count("Idea 29 has an error in its code.") == 1
    assert lines.index("Idea 29 has an error in its code.") < first


def test_an_idea_with_an_error_is_none_of_the_best(ended: Store) -> None:
    # Eight good groups are left: the limit of ten lines hides no idea with an error.
    for number in range(16, 21):
        ended.set_idea(number, error="KeyError: 'x'", search_t=None)
    said = hunt.status()
    assert "6 ideas have an error in their code; they are at the end of the page." in said
    lines = said.splitlines()
    assert numbered(lines[lines.index(REST) :]) == list(range(21, 29))
    assert "has an error" not in said


def test_without_a_second_look_there_is_no_heading_for_one(library) -> None:
    hunt.start("stocks", families=["calm"])
    said = hunt.status()
    for words in (LOOKS, REST, "nan"):
        assert words not in said
    Store().write_search([{"number": n, **sums("search", t=1.0)} for n in (1, 2, 3)])
    said = hunt.status()
    assert LOOKS not in said
    assert "nan" not in said
    lines = said.splitlines()
    assert numbered(lines[lines.index(REST) :]) == [1, 2, 3]


def test_many_second_looks_keep_their_lines(ended: Store) -> None:
    ended.put(ideas_named([f"{n} {'long name ' * 11}" for n in range(62)]), 1)
    ended.write_search([{"number": n, **sums("search", t=0.5)} for n in range(30, 92)])
    for number in range(30, 92):
        give_look(ended, number, 0.90)
    said = hunt.status()
    assert f"All 66 {LOOKS}" in said
    assert len(numbered(said.splitlines())) == 60
    left = "6 more second looks have a corrected number of 90% or more; they are on the page."
    assert left in said
    assert REST not in said
    assert 3000 < len(said) < 20_000


# --- whether it goes on ----------------------------------------------------------------------


def both() -> tuple[str, str]:
    return hunt.status(), page.not_yet()


def small(**more: object) -> str:
    return hunt.start("stocks", families=["calm"], **more)


def test_a_hunt_that_waits_for_memory(library, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(work, "free_memory", lambda: 31)
    said = small()
    assert "takes about 1 minute and waits for memory. The edge hunt waits: 31% of" in said
    assert f'{NO_JOB} {SAY}."' in said
    assert "starts now" not in said
    work.step()
    for said in both():
        assert "It does not work at this moment." in said
        assert f'{SAY}."' in said
        assert "It goes on by itself" not in said
        assert re.search(r"Last step \(\d{4}-\d\d-\d\d \d\d:\d\d\): The edge hunt waits: 31%", said)


def test_the_words_to_go_on_name_the_last_day(library, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(work, "free_memory", lambda: 31)
    assert f'{SAY}, until 2027-01-05."' in small(until="2027-01-05")
    assert f'{SAY}, until 2027-01-05."' in hunt.status()
    before = len(Store().ideas())
    small(until="2027-01-05", now=True)
    assert (len(Store().ideas()), Store().hunts()[0]["until"]) == (before, "2027-01-05")


def test_without_kinds_or_a_day_the_words_to_go_on_are_short(library) -> None:
    store = Store()
    store.put(ideas_named(["A"]), store.new_hunt(ground="small", state="searching", night=0))
    assert 'say: "Go on with the edge hunt on small stocks now."' in hunt.status()


@pytest.mark.parametrize(
    ("state", "minutes", "known"),
    [
        ("waiting", 0, True),
        ("running", 19, True),
        ("missing", 0, False),
        ("failed", 0, False),
        ("waiting", 21, False),
        ("waiting", None, False),  # it does not say when it was written
        (None, 0, False),  # a damaged file
    ],
)
def test_a_job_is_said_only_when_its_file_says_so(
    library,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    state: str | None,
    minutes: int | None,
    known: bool,
) -> None:
    status = {"jobs": {"hunt": state}}
    if minutes is not None:
        status["written"] = (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat()
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status) if state else "{")
    monkeypatch.setenv("ALPHA_SYSTEM_STATUS", str(path))
    small()
    for said in both():
        assert (JOB in said) is known
        assert (f"{NO_JOB} {SAY}" in said) is not known


def test_the_lock_says_if_a_step_works(library, monkeypatch: pytest.MonkeyPatch) -> None:
    small()
    with filelock.FileLock(str(hunt_folder() / "step.lock")):
        status, address = both()
    assert "It works now." in status
    assert address.startswith("The first hunt is at work: 0 of 36 ideas.")
    for said in both():
        assert "no step has ended yet; in a minute this says more." in said
        assert "at work" not in said
    monkeypatch.setattr(work, "free_memory", lambda: 31)
    work.step()
    assert "It does not work at this moment." in hunt.status()
    monkeypatch.setattr(work, "free_memory", lambda: 90)
    assert "starts now" in small()
    assert "no step has ended yet" in hunt.status()
    assert "31%" not in hunt.status()


def test_a_look_at_the_lock_ends_no_step(library) -> None:
    small()
    lock = filelock.FileLock(str(hunt_folder() / "step.lock"), thread_local=False)
    lock.acquire()
    timer = threading.Timer(0.2, lock.release)
    timer.start()
    said = work.step()
    timer.join()
    assert said.endswith(work.AT_ITS_END)


def test_the_night_and_the_order_of_the_hunts(library, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alpha_terminal.hunt.ask._SECONDS_TO_BEGIN", 31 * 60)
    assert f"may start from 22:00, because the work is long. {NO_JOB} {SAY}" in small()
    monkeypatch.setattr(going, "is_night", lambda: False)
    assert f"{HOURS} {NO_JOB} {SAY}" in hunt.status()
    monkeypatch.setattr("alpha_terminal.hunt.ask._SECONDS_TO_BEGIN", 20)
    # By day the first hunt cannot work, so the second one is not behind it.
    assert "takes about 1 minute and starts now." in hunt.start("funds", ["calm"])
    monkeypatch.setattr(going, "is_night", lambda: True)
    first, second = hunt.status().splitlines()[:2]
    assert "no step has ended yet" in first
    assert "It comes after hunt 1." in second


def test_a_start_behind_an_older_hunt_says_so(library) -> None:
    small()
    said = hunt.start("funds", ["calm"])
    assert "takes about 1 minute and comes after hunt 1." in said
    assert "starts now" not in said


def test_the_stop_says_what_ends(library) -> None:
    small()
    assert hunt.stop() == (
        "The hunt on stocks stops; a step that works now ends after the ideas it has. "
        "Start it again to go on."
    )


def end_early(monkeypatch: pytest.MonkeyPatch) -> str:
    """A step that reads ten ideas and then finds too little memory."""
    free = iter([80, 80, 24])
    with monkeypatch.context() as patch:
        patch.setattr(work, "BATCH", 10)
        patch.setattr(work, "free_memory", lambda: next(free))
        return work.step()


def test_what_is_not_recorded_stays_said(library, monkeypatch: pytest.MonkeyPatch) -> None:
    small()
    with monkeypatch.context() as patch:
        patch.setattr(tries, "write_look", lambda row: (0, "Not recorded; the disk is full."))
        assert "Not recorded; the disk is full. Only 24%" in end_early(monkeypatch)
    small()
    assert "Not recorded" in hunt.status()
    work.step()
    assert "Not recorded" not in hunt.status()


def test_the_page_says_when_it_was_written(library, monkeypatch: pytest.MonkeyPatch) -> None:
    small()
    end_early(monkeypatch)
    html = (hunt_folder() / page.PAGE).read_text()
    body = re.sub(r"<(style|script)>.*?</\1>", " ", html, flags=re.DOTALL)
    text = unescape(re.sub(r"<[^>]+>", " ", body))
    assert re.search(
        r"It was not at its end when this page was written \(\d{4}-\d\d-\d\d \d\d:\d\d\)\. "
        r'To hear how it goes now, ask: "How is the edge hunt going\?"',
        text,
    )
    assert "by itself" not in text
