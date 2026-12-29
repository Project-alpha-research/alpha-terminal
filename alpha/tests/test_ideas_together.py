"""`ideas_together`: do several ideas win and lose on the same days.

The runs are ledger rows with a stored result made here, so each return is known; the followed
ideas are journal lines. Expected figures are worked by hand or known from how a series was made.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.follow.book import journal
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.together import ideas_together, joined_returns
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from paper_steps import Steps

DAY = 86400
MONDAY = 1577836800 // DAY + 5  # 2020-01-06

pytestmark = pytest.mark.usefixtures("state")


def run(
    returns: Sequence[float], days: Sequence[float] | None = None, pct: float = 0.1, **row: object
) -> int:
    """A recorded run with these returns, on days counted from Monday 2020-01-06."""
    days = range(len(returns)) if days is None else days
    result = {
        "ts": [int((MONDAY + day) * DAY) for day in days],
        "returns": [float(value) for value in returns],
    }
    made = {
        "kind": "run",
        "market": "TEST|1d",
        "costs": {"on": pct > 0, "pct": pct},
        "result_sha256": store_result(result),
    }
    return append_row({**made, **row})["run_index"]


def noise(seed: int, days: int = 5000) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0004, 0.01, days)


def test_two_equal_ideas_are_one_bet() -> None:
    found = ideas_together(runs=[run(noise(1)), run(noise(1))])
    assert found.data["correlations"][0][1] == pytest.approx(1)
    assert found.data["average_correlation"] == pytest.approx(1)
    assert found.data["bets"] == pytest.approx(1.0)
    assert "These 2 ideas behave like about 1.0 separate bets." in str(found)


def test_two_independent_ideas_are_two_bets() -> None:
    found = ideas_together(runs=[run(noise(1)), run(noise(2))])
    assert abs(found.data["correlations"][0][1]) < 0.05
    assert 1.9 <= found.data["bets"] <= 2.0


def test_an_idea_and_its_opposite_cancel_each_other() -> None:
    found = ideas_together(runs=[run(noise(1)), run(-noise(1))])
    assert found.data["correlations"][0][1] == pytest.approx(-1)
    assert found.data["bets"] == pytest.approx(1.0)
    assert found.data["mix"]["volatility_pct"] == pytest.approx(0, abs=1e-9)
    assert found.data["mix"]["sharpe"] is None
    assert "but they cancel each other." in str(found)


def test_ideas_that_move_the_same_way_say_nothing_about_opposites() -> None:
    assert "cancel" not in str(ideas_together(runs=[run(noise(1)), run(noise(1))]))


def test_the_mix_and_the_single_ideas_by_hand() -> None:
    found = ideas_together(runs=[run([0.1, -0.2, 0.1]), run([0.1, 0.0, -0.1])]).data
    # The mix makes 0.1, -0.1 and 0.0: the equity goes 1.1, 0.99, 0.99. Three days in a row are
    # 365.25 bars a year, so the return a year is 0.99 ** (365.25 / 3) - 1.
    assert found["mix"]["worst_fall_pct"] == pytest.approx(10)
    assert found["mix"]["volatility_pct"] == pytest.approx(191.115, abs=1e-3)
    assert found["mix"]["year_pct"] == pytest.approx(-70.58, abs=0.01)
    assert found["mix"]["sharpe"] == pytest.approx(0, abs=1e-9)
    assert found["ideas"][0]["worst_fall_pct"] == pytest.approx(20)
    assert found["ideas"][1]["worst_fall_pct"] == pytest.approx(10)


def test_the_sharpe_a_year_by_hand() -> None:
    found = ideas_together(runs=[run([0.1, 0.0, 0.2]), run([0.1, 0.0, 0.2])]).data
    # Mean 0.1 over spread 0.1 is 1 a bar, times the square root of 365.25 bars a year.
    assert found["ideas"][0]["sharpe"] == pytest.approx(19.1115, abs=1e-3)
    assert found["mix"]["sharpe"] == pytest.approx(19.1115, abs=1e-3)


def test_the_share_of_days_on_which_both_lost() -> None:
    a = run([-0.1, -0.1, 0.1, 0.1, 0.0, -0.1, 0.1, 0.1])
    b = run([-0.1, 0.1, -0.1, 0.1, -0.1, -0.2, 0.1, 0.1])
    assert f"run {a} and run {b}: both lost on 25% of the common days." in str(
        ideas_together(runs=[a, b])
    )


def test_only_days_on_which_every_idea_has_data_count() -> None:
    whole = noise(3, 300)
    runs = [
        run(whole),
        run(whole[100:], range(100, 300)),
        run(whole[:250], range(250)),
    ]
    found = ideas_together(runs=runs)
    assert found.data["common_days"] == 150
    assert "3 ideas on 150 common days, 2020-04-15 to 2020-09-11." in str(found)
    # The days before the first common day and after the last one are left out, not added.
    assert found.data["average_correlation"] == pytest.approx(1)
    assert len({round(idea["year_pct"], 6) for idea in found.data["ideas"]}) == 1


def test_an_idea_of_seven_days_keeps_its_weekend_beside_one_of_five() -> None:
    # Two weeks from a Monday. The coin makes 10% on the first Saturday and on the first Sunday.
    coin = run([0.1 if day in (5, 6) else 0.0 for day in range(14)])
    weekdays = [day for day in range(14) if day % 7 < 5]
    stock = run([0.01, -0.01] * 5, weekdays)
    found = ideas_together(runs=[coin, stock]).data
    assert found["common_days"] == 10
    # 1.21 over 10 bars; 9 steps in 11 days are 298.84 bars a year.
    assert found["ideas"][0]["year_pct"] == pytest.approx((1.21**29.8841 - 1) * 100, rel=1e-4)


def test_bars_shorter_than_a_day_are_joined_to_their_day() -> None:
    hours = [day + hour / 24 for day in range(3) for hour in (4, 12, 20)]
    short = run([0.1, 0.1, 0.0, -0.1, 0.0, 0.0, 0.0, 0.2, 0.0], hours, market="TEST|8h")
    found = ideas_together(runs=[short, run([0.21, -0.1, 0.2])]).data
    assert found["common_days"] == 3
    assert found["correlations"][0][1] == pytest.approx(1)


def test_few_common_days_are_said_beside_the_table() -> None:
    few = str(ideas_together(runs=[run(noise(1, 59)), run(noise(2, 59))]))
    assert "few common days" in few and "Correlation" in few
    assert "few common days" not in str(ideas_together(runs=[run(noise(1, 60)), run(noise(2, 60))]))


def test_ideas_without_days_in_common_get_a_sentence() -> None:
    found = str(ideas_together(runs=[run([0.1, 0.2]), run([0.1, 0.2], [5, 6])]))
    assert "at least two days on which every idea has data" in found


def test_an_idea_that_never_moved_is_not_counted_as_a_bet() -> None:
    still = run(np.zeros(100))
    found = ideas_together(runs=[run(noise(1, 100)), run(noise(1, 100)), still])
    assert found.data["correlations"][0][2] is None
    assert "The 2 ideas that moved behave like about 1.0 separate bets." in str(found)
    assert "fewer than two ideas moved" in str(ideas_together(runs=[still, run(np.zeros(100))]))


def test_each_idea_shows_its_commission_and_what_to_doubt() -> None:
    text = str(
        ideas_together(
            runs=[
                run(noise(1, 80)),
                run(noise(2, 80), pct=0, labels=["lookahead-suspected"]),
                run(noise(3, 80), kind="walkforward"),
            ]
        )
    )
    first, second, third = text.splitlines()[1:4]
    assert first == "1. run 1: TEST 1d, commission 0.10% a side."
    assert "not after costs" in second and "Look-ahead suspected" in second
    assert "best settings, chosen on the same bars" in third
    assert not any(re.search(rf"\b{word}\b", text.lower()) for word in FORBIDDEN_WORDS)


def test_runs_that_cannot_be_used_are_listed_with_the_reason() -> None:
    good = [run(noise(1, 80)), run(noise(2, 80))]
    setup = run([], kind="setup_lab", result_sha256=None)
    trade = run([], kind="setup_trade", result_sha256=None)
    broken = run([], labels=["error"], result_sha256=None)
    lost = run([], result_sha256="0" * 64)
    text = str(ideas_together(runs=[*good, setup, trade, broken, lost, 99]))
    assert f"Left out: run {setup}: a run of the kind Setup Lab keeps no daily returns." in text
    assert f"Left out: run {trade}: a run of the kind Setup trade keeps no daily returns." in text
    assert f"Left out: run {broken}: the run ended with an error" in text
    assert f"Left out: run {lost}: The stored result 000000000000 is damaged or missing." in text
    assert "Left out: run 99: There is no run 99." in text


def test_fewer_than_two_usable_ideas_is_one_sentence() -> None:
    one = run(noise(1, 80))
    said = "This needs at least two ideas with daily returns, and here the number is 1."
    assert str(ideas_together(runs=[one])) == said
    assert str(ideas_together(runs=[one, one])) == said  # the same run twice is one idea
    assert str(ideas_together()) == said.replace("is 1.", "is 0.")


def test_the_saved_ideas_are_read_and_no_ledger_row_is_written(walk400: pd.DataFrame) -> None:
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    save_idea("Turn of the month", run=run(noise(1, 80)), code="trades = []", api=api)
    save_idea("Dip", run=run(noise(2, 80)), code="trades = []", api=api)
    setup_lab(walk400, lambda df: df.close.diff() < 0, symbol="TEST")
    save_idea("Three down", run=len(read_rows()), code="def rule(df): ...", api=api)
    before = ledger_path().read_bytes()
    text = str(ideas_together())
    assert "1. Turn of the month: run 1, TEST 1d, commission 0.10% a side." in text
    assert "Turn of the month and Dip: both lost on " in text
    assert "Left out: Three down: a run of the kind Setup Lab keeps no daily returns." in text
    assert ledger_path().read_bytes() == before


# --- a text short enough to quote whole -----------------------------------------------------------


def test_twenty_ideas_with_long_names_fit_and_say_what_is_not_shown() -> None:
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    for k in range(20):
        last = {"pct": 0, "labels": ["lookahead-suspected"]} if k == 19 else {}
        number = run(noise(k, 80), **last)
        save_idea(
            f"{k} buys the dip after three down days {'x' * 60}",
            run=number,
            code="trades = []",
            api=api,
        )
    found = ideas_together()
    text = str(found)
    assert len(text) < 3000
    assert "20 ideas on 80 common days" in text
    shown = len(re.findall(r"^\d+\. ", text, re.MULTILINE))
    pairs = text.count(": both lost on ")
    assert shown >= 5 and pairs >= 3
    assert f"Not shown to keep this short: {20 - shown} of the 20 ideas" in text
    assert f"and {190 - pairs} of the 190 pairs. " in text
    # What must be said beside a figure is also said for the ideas that are not shown.
    assert "For 1 of these ideas: commission 0, not after costs." in text
    assert "For 1 of these ideas: Look-ahead suspected in this run" in text
    assert f"Average correlation of the pairs: {found.data['average_correlation']:.2f}." in text
    assert re.search(r"^Equal-weight mix +\S+% +\S+% +\S+ +\S+%$", text, re.MULTILINE)
    assert f"These 20 ideas behave like about {found.data['bets']:.1f} separate bets." in text
    assert [len(found.data[key]) for key in ("ideas", "correlations", "both_lost")] == [20, 20, 190]


def test_the_pairs_that_lost_together_most_often_come_first() -> None:
    a, b, c = (run(r) for r in ([-0.1, 0.1, 0.1], [0.1, -0.1, -0.2], [0.1, -0.1, 0.1]))
    text = str(ideas_together(runs=[a, b, c]))
    assert re.findall(r"both lost on (\d+)%", text) == ["33", "0", "0"]
    assert "Not shown" not in text


def test_many_left_out_ideas_are_counted_and_the_text_stays_short() -> None:
    setups = [run([], kind="setup_lab", result_sha256=None) for _ in range(60)]
    for good in ([], [run(noise(k, 80)) for k in range(10)]):
        found = ideas_together(runs=[*good, *setups])
        text = str(found)
        assert len(text) < 3000
        listed = text.count("Left out: ")
        assert listed and f"Lines like these that are not shown: {60 - listed}." in text
        assert len(found.data["left_out"]) == 60


# --- the followed ideas ---------------------------------------------------------------------------


def paper(
    name: str, returns: Sequence[float], number: int, kind: str = "run", **more: object
) -> str:
    """A followed idea with one day line for each return, from 2020-01-06 on; its follow id."""
    start = {
        "type": "start",
        "follow": name,
        "idea": name,
        "name": name,
        "run": number,
        "kind": kind,
        "symbol": "TEST",
        "start": "2020-01-05",
        "options": {"commission_pct": 0.1},
        **more,
    }
    days = [
        {"type": "day", "follow": name, "day": on(k), "position": "long", "return": value}
        for k, value in enumerate(returns)
    ]
    journal().add(lambda _rows: [start, *days])
    return name


def on(k: int) -> str:
    return str(np.datetime64("2020-01-06") + np.timedelta64(k, "D"))


def changed(name: str, k: int, position: str, value: float, counts: float | None = None) -> None:
    """A later reading of day `k`; `counts` is the one on the bars up to it when it differs."""
    now = {"position": position, "return": value}
    line = {"type": "changed", "follow": name, "day": on(k), "was": {}, "now": now}
    line["counts"] = {"position": position, "return": value if counts is None else counts}
    journal().add(lambda _rows: [line])


def test_paper_uses_the_days_of_the_followed_ideas() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("Three down", [0.1, -0.1, 0.2], 2, kind="setup_lab")
    paper("New", [], 3)
    paper("Ended", [0.1, 0.1, 0.1], 4)
    journal().add(lambda _rows: [{"type": "end", "follow": "Ended"}])
    found = ideas_together(paper=True)
    assert [idea["name"] for idea in found.data["ideas"]] == ["A", "Three down"]
    assert found.data["bets"] == pytest.approx(1.0)
    assert "2. Three down: paper days after 2020-01-05, run 2, TEST 1d, commission 0.10%" in str(
        found
    )
    assert "Left out: New: it has no completed day on paper yet." in str(found)


def test_only_paper_days_say_why_their_sharpe_can_differ_from_followed() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("B", [0.1, 0.3, 0.2], 2)
    sentence = (
        "The Sharpe here is scaled by the common days, so it can differ from the one in "
        "followed(). Each day counts on the prices of now, read on the bars up to that day."
    )
    assert str(ideas_together(paper=True)).count(sentence) == 1
    runs = [run(noise(1, 80)), run(noise(2, 80))]
    assert sentence not in str(ideas_together(runs=runs))


def test_paper_uses_the_newest_value_of_a_day() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("B", [0.1, 0.3, 0.2], 2)
    changed("B", 1, "long", 0.4)
    changed("B", 1, "long", -0.1)
    assert ideas_together(paper=True).data["correlations"][0][1] == pytest.approx(1)


def test_the_reading_on_the_bars_up_to_the_day_is_the_one_that_counts() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("B", [0.1, 0.3, 0.2], 2)
    changed("B", 1, "long", 0.4, counts=-0.1)
    assert ideas_together(paper=True).data["correlations"][0][1] == pytest.approx(1)


def test_a_trade_that_was_written_afterwards_is_no_paper_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("A", "B", "C")
    steps.each_day()
    found = ideas_together(paper=True).data
    a, b, c = found["ideas"]
    assert (found["common_days"], found["moving"]) == (12, 1)
    assert (a["year_pct"], a["sharpe"], b["year_pct"], b["sharpe"]) == (0, None, 0, None)
    assert c["year_pct"] == pytest.approx((1.1 ** (365.25 / 12) - 1) * 100, rel=0.2)
    assert c["sharpe"] > 0


def test_a_day_in_the_middle_that_lost_its_bar_for_good_is_no_common_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("Long", "C")
    for sent in ((100,), (100, 110), (100, None, 110), (100, None, 110, 110)):
        steps.scan(*sent)
    found = joined_returns(paper=True).returns
    assert [f"{day:%m-%d}" for day in found.index] == ["01-06", "01-08", "01-09"]
    assert (1 + found["Long"]).prod() == pytest.approx(1.1)


def test_an_old_line_without_a_reading_in_time_is_said() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("B", [0.1, 0.3, 0.2], 2)
    seen = {"position": "long", "return": 0.4}
    old = {"type": "changed", "follow": "B", "day": on(1), "was": seen, "now": seen}
    journal().add(lambda _rows: [old])
    said = str(ideas_together(paper=True))
    assert "1 of these days counts as first written" in said
    assert "Each day counts on the prices of now" not in said


def test_a_script_that_hides_its_open_trade_is_said_beside_its_figures() -> None:
    paper("A", [0.1, -0.1, 0.2], 1, hides_open=True)
    paper("B", [0.1, 0.3, 0.2], 2, hides_open=False)
    said = str(ideas_together(paper=True))
    (of_a,) = [line for line in said.splitlines() if line.startswith("1. A: ")]
    assert of_a.endswith("Finished trades only, and not all of their days.")
    assert said.count("Finished trades only") == 1


def test_a_paper_day_that_lost_its_bar_is_no_common_day() -> None:
    paper("A", [0.1, -0.1, 0.2], 1)
    paper("B", [0.1, 0.3, 0.2], 2)
    changed("B", 1, "no bar", 0.0)
    assert ideas_together(paper=True).data["common_days"] == 2


def test_paper_with_run_numbers_reads_the_follows_of_those_runs() -> None:
    for number, name in enumerate(("A", "B", "C"), start=1):
        paper(name, noise(number, 5), number)
    found = ideas_together(runs=[1, 3, 7], paper=True)
    assert [idea["name"] for idea in found.data["ideas"]] == ["A", "C"]
    assert "Left out: run 7: it is not followed on paper." in str(found)


def test_a_damaged_file_is_a_sentence(state: Path) -> None:
    state.mkdir(exist_ok=True)
    (state / "saved-ideas.json").write_text("{", encoding="utf-8")
    assert "saved-ideas.json cannot be used" in str(ideas_together())
