"""What RD-Agent gets to know before it starts, and what stays on this computer. All made up."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import library, memory
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import agent, agent_handover, agent_parts
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_handover import handover

WORKER = Path(__file__).resolve().parents[1] / "workers" / "rdagent"
THEME = "calm stocks after a sharp fall"
LESSON = "Entries on Mondays did worse here"
REASON = "the bars were too few to read"


@pytest.fixture(autouse=True)
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """A state folder with a route; a job is written and its supervisor is only noted down."""
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(files, "worker_python", lambda: Path(sys.executable))
    monkeypatch.setattr(agent_handover, "load_records", lambda _tier: [])
    route = {"model": "m", "price_in": 1.0, "price_out": 1.0, "key_file": "/nowhere"}
    files.write_json(files.root() / "route.json", route)
    launched: list[Path] = []
    monkeypatch.setattr(agent, "_launch", launched.append)
    return launched


def record(name: str, idea: str, tier: str = "checked") -> library.Record:
    facts = {
        "id": name.lower().replace(" ", "-"),
        "name": name,
        "source": {"authors": "A", "title": "T", "venue": "V", "url": "https://example.org"},
        "year_published": 2000,
        "market": "us-equities",
        "idea": idea,
        "mechanism_claimed": "m",
        "data_needed": ["close"],
        "direction": "long",
        "holding_clock": "days",
        "decay_evidence": "none",
        "can_test_today": "yes",
        "tier": tier,
    }
    return library.Record.model_validate(facts)


def finished_job(count: int, *, asset_class: str = "stock", named: str = "f") -> Path:
    """A finished job with one factor a round; the last one gave no values, one looked ahead."""
    asked = {"theme": "older", "asset_class": asset_class, "horizon": 5, "runs": 1, "rounds": None}
    job = files.new_job(asked)
    files.write_json(job / "state.json", {"state": "finished", "run": 1, "reason": "done"})
    for number in range(count):
        found = {"alphaPanelEarlierIcMean": 0.021, "alphaPanelRecentIcMean": -0.004}
        found["alphaPanelLookaheadFlags"] = int(number == 1)
        reading = {"name": f"{named}_{number}", "text": "t", "readings": found}
        if number == 2:
            reading = {"name": f"{named}_{number}", "error": "The code gave no usable values."}
        # The folder names run against the rounds, as the hashes of the real ones do.
        key = f"k{999 - number}"
        files.write_json(job / "factors" / key / "reading.json", reading)
        files.write_json(
            job / "rounds" / f"{number:04d}.json", {"round": number + 1, "factors": [key]}
        )
    return job


def own_notes() -> None:
    memory.note_lesson(LESSON, market="GLD")
    memory.queue("Dip on oil", "set aside", REASON)


def test_the_owners_notes_stay_here_until_he_says_yes(monkeypatch) -> None:
    public = record("Short-term reversal", "Stocks with a sharp fall last week recover.")
    private = record("Sharp fall of a teacher", "Buy calm stocks.", tier="private")
    monkeypatch.setattr(agent_handover, "load_records", lambda _tier: [public, private])
    finished_job(1)
    own_notes()

    found = handover(THEME, "stock")
    assert "f_0: stock, held 5 days, rank correlation earlier +0.021, recent -0.004" in found.text
    assert "Short-term reversal" in found.text
    for word in ("lesson", LESSON, REASON, "Dip on oil", "teacher"):
        assert word.lower() not in found.text.lower()
    assert found.text.endswith(
        "Build on these or go elsewhere. Do not repeat a factor unless you change it, and say what "
        "you changed."
    )

    said = agent.start(THEME)
    assert "Handed over first: 1 earlier factor, 1 library idea." in said
    assert (
        "Your 1 lesson and 1 idea set aside stay on this Mac. To hand them over too, ask the "
        "owner; after a yes: agent.start(theme, lessons=True)." in said
    )
    assert (files.latest_job() / "handover.txt").read_text() == found.text


def test_after_a_yes_the_lessons_and_the_ideas_set_aside_go_too() -> None:
    own_notes()
    memory.queue("Gold on Fridays", "watch", "it may come back")
    said = agent.start(THEME, lessons=True)
    text = (files.latest_job() / "handover.txt").read_text()
    assert f"{LESSON} (GLD). State: holds as noted." in text
    assert f"Dip on oil: {REASON}" in text
    assert "Gold on Fridays" not in text  # it is watched and not set aside
    assert "Handed over first: 1 lesson, 1 idea set aside. The model provider sees them." in said


def test_a_replaced_lesson_is_not_handed_over() -> None:
    memory.note_lesson("the first wording")
    memory.note_lesson("the better wording", replaces=1)
    text = handover(THEME, "stock", lessons=True).text
    assert "the better wording" in text and "the first wording" not in text


def test_the_newest_factors_come_first_with_what_is_known_of_each() -> None:
    finished_job(3, named="old")
    finished_job(1, asset_class="etf", named="new")
    lines = handover(THEME, "stock").text.splitlines()
    named = [line.split(":")[0].removeprefix("- ") for line in lines if line.startswith("- ")]
    assert named == ["new_0", "old_2", "old_1", "old_0"]
    assert "- new_0: etf, held 5 days" in "\n".join(lines)
    assert "- old_2: stock, held 5 days, gave no values" in lines
    assert next(line for line in lines if "old_1" in line).endswith("look-ahead suspected")


def test_a_factor_without_usable_days_is_no_measured_zero() -> None:
    job = finished_job(1)
    found = {"alphaPanelPeriods": 0, "alphaPanelEarlierIcMean": 0.0, "alphaPanelRecentIcMean": 0.0}
    files.write_json(job / "factors" / "k999" / "reading.json", {"name": "f_0", "readings": found})
    text = handover(THEME, "stock").text
    assert "- f_0: stock, held 5 days, gave no usable days" in text.splitlines()


def test_a_part_that_is_too_long_is_said() -> None:
    memory.note_lesson("w" * 2000, scope="s" * 2000)
    memory.queue("n" * 2000, "set aside", "r" * 2000)
    said = agent.start(THEME, lessons=True)
    assert "These were too long to fit." in said


def test_much_that_is_known_stays_short_and_whole(monkeypatch) -> None:
    records = [record(f"Idea {n:02}", "What calm stocks do after a fall") for n in range(30)]
    monkeypatch.setattr(agent_handover, "load_records", lambda _tier: records)
    finished_job(200)
    for number in range(60):
        memory.note_lesson(f"Lesson text {number} " + "with many words " * 12 + "end")
    found = handover(THEME, "stock", lessons=True)
    assert len(found.text) <= 6000
    lines = found.text.splitlines()
    factors = [line for line in lines if line.startswith("- f_")]
    assert 0 < len(factors) <= 40
    assert f"and {200 - len(factors)} more" in lines
    taught = [line for line in lines if line.startswith("- Lesson text")]
    assert 0 < len(taught) <= 15
    assert all(line.endswith("end. State: holds as noted.") for line in taught)
    assert f"and {60 - len(taught)} more" in lines
    assert found.counts["factors"] == len(factors)
    assert found.counts["lessons"] == len(taught)


def test_forty_factors_then_the_number_that_is_left() -> None:
    finished_job(52)
    found = handover(THEME, "stock")
    assert found.counts["factors"] == 40
    assert "and 12 more" in found.text.splitlines()


def test_fifteen_ideas_and_fifteen_lessons_then_the_number_that_is_left(monkeypatch) -> None:
    records = [record(f"Idea {n:02}", "calm") for n in range(18)]
    monkeypatch.setattr(agent_handover, "load_records", lambda _tier: records)
    for number in range(19):
        memory.note_lesson(f"Lesson {number}")
    found = handover(THEME, "stock", lessons=True)
    assert dict(found.counts) == {"ideas": 15, "lessons": 15}
    lines = found.text.splitlines()
    assert "and 3 more" in lines and "and 4 more" in lines
    assert "- Lesson 18. State: holds as noted." in lines  # the newest one


def test_only_words_of_four_letters_or_more_find_an_idea(monkeypatch) -> None:
    records = [
        record("Has a", "a is in the theme too"),
        record("Dips", "buy them"),  # three letters are no match
        record("Calmness", "one word inside another is no match"),
        record("Low risk", "The CALM ones"),
        record("Sharp turns", "calm stocks and a sharp fall"),
    ]
    monkeypatch.setattr(agent_handover, "load_records", lambda _tier: records)
    text = handover(f"buy {THEME}", "stock").text
    names = [line for line in text.splitlines() if line.startswith("- ")]
    assert names == ["- Sharp turns", "- Low risk"]  # the one that shares more words first


def test_nothing_known_writes_no_file() -> None:
    assert "Nothing to hand over yet." in agent.start(THEME)
    assert not (files.latest_job() / "handover.txt").exists()


def test_a_note_that_cannot_be_read_is_said_and_stops_no_job(monkeypatch) -> None:
    def broken(_tier: str) -> list:
        raise library.LibraryError("The library record x.toml is not valid.")

    monkeypatch.setattr(agent_handover, "load_records", broken)
    finished_job(1)
    said = agent.start(THEME)
    assert "Handed over first: 1 earlier factor." in said
    assert "Left out: The library record x.toml is not valid." in said


def test_a_job_that_goes_on_keeps_what_it_began_with(desk) -> None:
    finished_job(1)
    agent.start(THEME)
    job = files.latest_job()
    before = (job / "handover.txt").read_text()
    files.write_json(job / "state.json", {"state": "stopped", "run": 1, "reason": "x"})
    own_notes()
    said = agent.start(THEME, lessons=True)
    assert "It keeps what was handed over at its start." in said
    assert desk == [job, job]
    assert (job / "handover.txt").read_text() == before
    assert not {"lessons", "handover"} & set(files.read_json(job / "job.json"))


def test_the_owner_can_leave_the_handover_out() -> None:
    finished_job(1)
    own_notes()
    assert "Nothing was handed over, as you asked." in agent.start(THEME, handover=False)
    assert not (files.latest_job() / "handover.txt").exists()


@pytest.mark.parametrize("name", ["lessons", "handover"])
def test_a_yes_is_true_and_no_other_word(name: str) -> None:
    with pytest.raises(agent.AgentError, match=f"{name} must be True or False"):
        agent.start(THEME, **{name: "no"})
    assert files.latest_job() is None


def test_the_worker_adds_the_text_after_the_theme(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(WORKER))
    monkeypatch.delitem(sys.modules, "instruction", raising=False)
    made = importlib.import_module("instruction").instruction
    sys.modules.pop("instruction")
    today = "The research theme of the user: calm"
    assert made(tmp_path, "calm") == today
    (tmp_path / "handover.txt").write_text("Already tried by you:\n- f_0")
    assert made(tmp_path, "calm") == f"{today}\n\nAlready tried by you:\n- f_0"


def test_the_parts_of_the_engine_and_their_state() -> None:
    rows = agent_parts.load_parts()
    assert {row["state"] for row in rows} == {"used", "later", "left out"}
    text = agent.parts()
    assert all(row["part"] in text and row["why"] in text for row in rows)
    assert len(text) < 3000
    found = set("".join(c if c.isalpha() else " " for c in text.lower()).split())
    assert not found & set(FORBIDDEN_WORDS)


def test_a_state_that_is_no_state_is_named(tmp_path, monkeypatch) -> None:
    path = tmp_path / "parts.toml"
    path.write_text('[[part]]\npart = "x"\nstate = "soon"\nwhy = "y"\n')
    monkeypatch.setattr(agent_parts, "PARTS_FILE", path)
    with pytest.raises(agent.AgentError, match="soon"):
        agent.parts()


def test_reading_what_is_known_is_no_test() -> None:
    own_notes()
    finished_job(2)
    agent.start(THEME, lessons=True)
    agent.parts()
    assert read_rows() == []
