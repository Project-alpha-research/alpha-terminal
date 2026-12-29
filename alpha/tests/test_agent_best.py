"""The best few factors of a research job, beside what luck alone gives. Every job is made up."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import agent, agent_best
from alpha_terminal.research import agent_files as files

pytestmark = pytest.mark.usefixtures("state")

DAY = pd.Timestamp("2026-12-07")


@pytest.fixture(autouse=True)
def no_supervisor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "_launch", lambda _job: None)


def factor(earlier: float | None, recent: float = 0.0, flags: int = 0, **more: object) -> dict:
    values = {
        "alphaPanelEarlierIcMean": earlier,
        "alphaPanelRecentIcMean": recent,
        "alphaPanelIcMean": 0.01,
        "alphaPanelIcStd": 0.2,
        "alphaPanelEarlierPeriods": 400,
        "alphaPanelTopMinusAllPerYearPct": 2.5,
        "alphaPanelLookaheadFlags": flags,
    }
    return {"text": "t", "readings": {**values, **more}, "runId": 1}


def make_job(found: dict[str, dict], state: str = "finished", theme: str = "calm stocks") -> Path:
    asked = {"theme": theme, "asset_class": "stock", "horizon": 5, "runs": 3, "rounds": None}
    job = files.new_job(asked)
    files.write_json(job / "state.json", {"state": state, "run": 2, "reason": "done"})
    for number, (name, reading) in enumerate(found.items(), start=1):
        files.write_json(job / "factors" / name / "reading.json", {"name": name, **reading})
        files.write_json(
            job / "rounds" / f"{number:04d}.json", {"round": number, "factors": [name]}
        )
    return job


def order(text: str) -> list[str]:
    return re.findall(r"^\d+\. (\w+),", text, re.MULTILINE)


def test_the_recent_part_chooses_nothing() -> None:
    recents = {"a": 0.09, "b": 0.00, "c": 0.05}
    for swap in (recents, {"a": 0.0, "b": 0.09, "c": -0.5}):
        make_job({n: factor(e, swap[n]) for n, e in {"a": 0.01, "b": 0.03, "c": 0.02}.items()})
        text = agent.best()
        assert order(text) == ["b", "c", "a"]
        assert f"1. b, round 2: earlier +0.030, recent {swap['b']:+.3f}" in text


def test_the_luck_of_ten_tries_stands_beside_the_first_one() -> None:
    make_job({f"f{n}": factor(0.03 - n / 1000) for n in range(10)})
    text = agent.best(3)
    assert order(text) == ["f0", "f1", "f2"]
    assert "Best of 10 factors." in text
    # 0.03 / (0.2 / sqrt(400)) = 3.0
    assert "t of the first one's earlier part: 3.00." in text
    assert "10 factors with nothing in them show 1.57 at best, on average." in text
    assert "t is the earlier figure divided by the error that chance alone gives it." in text
    assert "The spread is that of the whole time." in text
    assert "7 more are not shown" in text
    assert "So neither part is fully unseen; only days after the job are." in text


@pytest.mark.parametrize(("n", "wanted"), [(2, 0.52), (10, 1.57), (40, 2.19)])
def test_what_luck_gives_grows_with_the_number_of_tries(n: int, wanted: float) -> None:
    make_job({f"f{k}": factor(0.01) for k in range(n)})
    assert f"{n} factors with nothing in them show {wanted:.2f} at best" in agent.best()


def test_a_flagged_factor_stands_apart_and_counts_as_a_try() -> None:
    make_job({"peek": factor(0.4, flags=3), "fair": factor(0.02), "other": factor(0.01)})
    text = agent.best()
    assert order(text) == ["fair", "other"]
    above, below = text.split("Look-ahead suspected")
    assert "peek" not in above and "peek, round 1: earlier +0.400" in below
    assert "Best of 3 factors." in text


def test_a_job_on_all_coins_speaks_of_its_coins() -> None:
    job = make_job({"a": factor(0.03), "b": factor(0.01)})
    files.write_json(
        job / "job.json", {**files.read_json(job / "job.json"), "asset_class": "crypto-wide"}
    )
    files.write_json(job / "panel" / "coins.json", {"coins": {}, "words": ["9 coins, 4 left."]})
    text = agent.best()
    assert "9 coins, 4 left. Each recorded factor counted as 4 tries." in text
    assert "Stock lists" not in text


def test_one_factor_has_no_luck_number() -> None:
    make_job({"only": factor(0.03), "gone": {"error": "no values"}})
    text = agent.best()
    assert "Best of 1 factor." in text and "3.00" in text
    assert "with nothing in them" not in text
    assert "1 factor gave no values" in text


@pytest.mark.parametrize("spread", [0.0, None])
def test_without_a_spread_there_is_no_t(spread: float | None) -> None:
    make_job({"a": factor(0.03, alphaPanelIcStd=spread), "b": factor(0.01)})
    assert "t of the first one's earlier part: not defined." in agent.best()


def test_a_factor_without_an_earlier_part_is_last_and_says_so() -> None:
    make_job({"none": factor(None), "low": factor(-0.02)})
    text = agent.best()
    assert order(text) == ["low", "none"]
    assert "2. none, round 1: earlier not defined" in text


def test_a_part_without_a_period_is_no_reading_of_zero() -> None:
    # The panel test writes 0 for both when a part holds no period.
    earlier = factor(0.0, alphaPanelEarlierPeriods=0)
    make_job({"none": earlier, "low": factor(-0.02, alphaPanelRecentPeriods=0)})
    text = agent.best()
    assert "1. low, round 2: earlier -0.020, recent not defined; +2.5% a year" in text
    assert "2. none, round 1: earlier not defined, recent +0.000" in text


def test_a_factor_without_a_usable_day_has_no_yearly_figure() -> None:
    empty = {"alphaPanelTopMinusAllPerYearPct": 0.0, "alphaPanelPeriods": 0}
    make_job({"none": factor(0.0, alphaPanelEarlierPeriods=0, **empty)})
    assert "1. none, round 1: earlier not defined, recent +0.000; not defined" in agent.best()


def test_a_factor_that_was_not_recorded_says_so() -> None:
    make_job({"a": {**factor(0.03), "runId": 0}, "b": factor(0.01)})
    lines = agent.best().splitlines()
    assert [line for line in lines if "NOT RECORDED" in line] == [
        "1. a, round 1: earlier +0.030, recent +0.000; +2.5% a year; "
        "NOT RECORDED, not counted as a try"
    ]


def test_a_look_ahead_that_could_not_be_ruled_out_is_said() -> None:
    unsure = {**factor(0.03), "lookaheadUnsure": 2}
    make_job({"a": unsure, "b": factor(0.02, alphaPanelLookaheadErrors=1), "c": factor(0.01)})
    lines = [line for line in agent.best().splitlines() if line[:2] in ("1.", "2.", "3.")]
    assert [line.endswith("could not be ruled out") for line in lines] == [True, True, False]


def test_a_running_job_shows_what_it_has_so_far() -> None:
    assert agent.best() == "The research agent has not run yet."
    job = make_job({"a": factor(0.03), "b": factor(0.01)}, state="running")
    late = {"name": "late", **factor(0.02)}
    files.write_json(job / "factors" / "late" / "reading.json", late)  # its round is not over
    text = agent.best()
    assert "still running" in text and "so far" in text
    assert order(text) == ["a", "late", "b"]
    assert "2. late, this round:" in text


def test_a_job_without_a_reading_is_one_sentence() -> None:
    make_job({"gone": {"error": "no values"}})
    assert "No factor has a reading yet." in agent.best()


def test_the_same_code_in_two_rounds_is_one_try() -> None:
    job = make_job({"a": factor(0.03), "b": factor(0.01)})
    files.write_json(job / "rounds" / "0009.json", {"round": 9, "factors": ["a"]})
    text = agent.best()
    assert "Best of 2 factors." in text and "a, round 1:" in text


def test_many_factors_stay_short_and_no_try_is_counted() -> None:
    names = [f"a_rather_long_factor_name_of_the_model_{n:02}" for n in range(60)]
    make_job({n: factor(k / 1000, flags=k % 3 == 0) for k, n in enumerate(names)}, theme="w " * 300)
    text = agent.best(60)
    assert len(text) < 3000
    left = int(re.search(r"(\d+) more are not shown", text)[1])
    assert len(order(text)) + left == 40
    assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)
    assert read_rows() == []


@pytest.mark.parametrize("count", [0, -1, 2.5, True, "five"])
def test_the_count_is_a_whole_number(count: object) -> None:
    with pytest.raises(agent.AgentError, match="count must be a whole number of 1 or more"):
        agent.best(count)


def test_the_status_ends_with_the_call() -> None:
    job = make_job({"a": factor(0.03)})
    entry = {"round": 1, "factors": ["a"], "names": ["a"], "hypothesis": "h", "why": "w"}
    entry |= {"observations": "o", "next_idea": "n", "built_on": False}
    files.write_json(job / "rounds" / "0001.json", entry)
    last = "The best few, with the luck of so many tries: agent.best()."
    assert agent.status().splitlines()[-1] == last


def test_the_status_of_a_long_job_that_was_cut_off_stays_short() -> None:
    names = [f"a_factor_{n:02}" for n in range(60)]
    job = make_job({name: factor(0.01) for name in names}, state="running", theme="w " * 300)
    for number, name in enumerate(names, start=1):
        entry = {"round": number, "factors": [name], "names": [name], "hypothesis": "h"}
        entry |= {"why": "w", "observations": "o", "next_idea": "n", "built_on": False}
        files.write_json(job / "rounds" / f"{number:04d}.json", entry)
    text = agent.status()
    assert "It goes on now" in text and agent_best.CALL_BEST in text
    assert len(text) < 3000


# --- the status, the page and the best few speak of the same factors ---


def give(job: Path, name: str, mean: float) -> None:
    """A factor with its reading and its code; the job may be killed right after this."""
    reading = {"name": name, **factor(mean, alphaPanelIcMean=mean)}
    files.write_json(job / "factors" / name / "reading.json", reading | {"text": f"all of {name}"})
    files.write_text(job / "factors" / name / "factor.py", f"code_of_{name} = 1\n")


def end_round(job: Path, number: int, *names: str, tried: tuple[str, ...] = ()) -> None:
    entry = {"round": number, "factors": names, "names": names or tried, "hypothesis": "h"}
    entry |= {"why": "w", "observations": "no code", "next_idea": "n", "built_on": False}
    files.write_json(job / "rounds" / f"{number:04d}.json", entry)


def factor_lines(text: str) -> list[str]:
    """The start of each line of the status that is about one factor."""
    return re.findall(r"^(Round [^:]+):", text, re.MULTILINE)


def page_of(job: Path) -> str:
    agent.write_report(job)
    return (job / "report.md").read_text()


def test_a_factor_whose_round_was_cut_off_is_in_the_status_and_on_the_page() -> None:
    job = make_job({})
    give(job, "a", -0.088)
    end_round(job, 1, "a")
    give(job, "b", 0.114)
    text = agent.short_text(job)
    assert "Rounds done: 1. Factors tried: 2." in text
    assert factor_lines(text) == ["Round not finished, b", "Round 1, a"]
    assert "Round not finished, b: rank correlation +0.114" in text
    page = page_of(job)
    for name in "ab":
        assert page.count(f"all of {name}") == page.count(f"code_of_{name} = 1") == 1
    assert page.index("## Round 1") < page.index("## Round not finished") < page.index("all of b")
    assert "Best of 2 factors." in agent.best()
    assert order(agent.best()) == ["b", "a"]

    end_round(job, 2, "b")  # the job went on
    text = agent.short_text(job)
    assert "Rounds done: 2. Factors tried: 2." in text
    assert factor_lines(text) == ["Round 2, b", "Round 1, a"]
    page = page_of(job)
    assert "not finished" not in page and page.count("all of b") == 1


def test_the_same_code_in_two_rounds_counts_once_everywhere() -> None:
    job = make_job({})
    give(job, "a", 0.01)
    give(job, "b", 0.02)
    for number, name in enumerate("aba", start=1):
        end_round(job, number, name)
    text = agent.short_text(job)
    assert "Rounds done: 3. Factors tried: 2." in text
    assert factor_lines(text) == ["Round 2, b", "Round 1, a"]
    assert "Best of 2 factors." in agent.best()
    page = page_of(job)
    assert page.count("all of a") == 1
    assert "The same code as in round 1: a." in page.split("## Round 3")[1]


def test_a_factor_that_was_not_tested_is_not_named() -> None:
    job = make_job({})
    give(job, "a", 0.01)
    end_round(job, 1, "a")
    before = agent.short_text(job), page_of(job), agent.best()
    files.write_json(job / "factors" / "c" / "request.json", {"name": "c"})
    assert (agent.short_text(job), page_of(job), agent.best()) == before


def test_a_job_cut_off_in_its_first_round_shows_its_factor() -> None:
    job = make_job({})
    give(job, "a", 0.01)
    text = agent.short_text(job)
    assert "Rounds done: 0. Factors tried: 1." in text
    assert factor_lines(text) == ["Round not finished, a"]


def test_a_round_without_code_is_named_with_its_reason() -> None:
    job = make_job({})
    give(job, "a", 0.01)
    end_round(job, 1, "a")
    end_round(job, 2, tried=("gone",))
    text = agent.short_text(job)
    assert "Rounds done: 2. Factors tried: 2." in text
    assert "Round 2, gone: no reading. no code" in text
    assert "No reading. no code" in page_of(job)
    assert "Best of 1 factor." in agent.best() and "1 factor gave no values" in agent.best()


def test_the_newest_of_many_factors_is_shown_when_its_round_was_cut_off() -> None:
    job = make_job({})
    for number in range(1, 61):
        give(job, f"f{number:02}", number / 1000)
        if number < 60:
            end_round(job, number, f"f{number:02}")
    text = agent.short_text(job)
    assert len(text) < 3000
    assert "Rounds done: 59. Factors tried: 60." in text
    shown = factor_lines(text)
    assert shown[:2] == ["Round not finished, f60", "Round 59, f59"]
    assert len(shown) + int(re.search(r"(\d+) older factors are not shown", text)[1]) == 60


# --- the line in the daily brief ---

LINE = "Research agent: 2 factors on 'calm stocks'. Ask: what did the research agent find?"


def brief(day: pd.Timestamp = DAY) -> list[str]:
    """What the scan does: the lines, the page, and then the note that they were told."""
    lines, notes = agent_best.brief_part(day)
    assert notes == [] and agent_best.told(day) == []
    return lines


def test_the_brief_says_once_that_a_job_is_finished() -> None:
    assert brief() == []
    job = make_job({"a": factor(0.03), "b": factor(0.01), "gone": {"error": "x"}}, state="running")
    assert brief() == []
    files.write_json(job / "state.json", {"state": "finished", "run": 3, "reason": "done"})
    # A second scan writes the page of the same day again, so the line is still on it.
    assert [brief(), brief(), brief(DAY + pd.Timedelta(days=1))] == [[LINE], [LINE], []]
    make_job({"a": factor(0.03), "b": factor(0.01)})
    assert brief(DAY + pd.Timedelta(days=2)) == [LINE]


def test_a_brief_that_was_not_written_has_told_nothing() -> None:
    make_job({"a": factor(0.03), "b": factor(0.01)})
    agent_best.brief_part(DAY)  # and then the page could not be written
    assert brief(DAY + pd.Timedelta(days=1)) == [LINE]


def test_a_broken_note_leaves_the_line_out_and_says_why() -> None:
    make_job({"a": factor(0.03)})
    (files.root() / "told.json").write_text("not json")
    lines, [note] = agent_best.brief_part(DAY)
    assert lines == []
    assert note.startswith("Research agent: not in the brief. ")


def test_a_damaged_job_leaves_the_line_out_and_says_why() -> None:
    job = make_job({"a": factor(0.03)})
    (job / "factors" / "a" / "reading.json").write_text("null")
    lines, [note] = agent_best.brief_part(DAY)
    assert lines == [] and note.startswith("Research agent: not in the brief. ")


def test_a_dollar_sign_in_a_theme_starts_no_formula() -> None:
    make_job({"a": factor(0.03)}, theme="stocks under 5$ and over 1$")
    assert "$" not in brief()[0]
