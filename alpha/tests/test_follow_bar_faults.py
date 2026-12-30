"""A followed idea names the price jumps and the gaps in its bars since the start.

The bars are flat at 100 up to the start, so each paper return is read off the closes that come
after it. The scan has the bars and writes down what it found; the two answers read that alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import follow_rival
from alpha_terminal.engine.ledger import append_row
from alpha_terminal.follow import followed
from alpha_terminal.follow.book import journal
from alpha_terminal.follow_rival import Line, pause_and_rival
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT
from paper_steps import Steps

pytestmark = pytest.mark.usefixtures("state")

JUMP = "one-day move"
GAP = "over 7 days"
OF_THE_TEST = (
    "The bars of this run have 1 one-day move over 50% up or 30% down: check that the prices are "
    "real."
)


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Steps:
    return Steps(monkeypatch)


def day_by_day(steps: Steps, *closes: float | None) -> None:
    for shown in range(1, len(closes) + 1):
        steps.scan(*closes[:shown])


def answers(name: str) -> list[str]:
    return [followed(), str(pause_and_rival(name))]


def test_a_false_rise_after_the_start_is_named_with_its_day(steps: Steps) -> None:
    steps.follow("Long")
    day_by_day(steps, 100, 160, 160)
    shown, beside = answers("Long")
    assert "Paper return +60.00%" in shown
    said = "1 one-day move over 50% up or 30% down (largest +60% on 2020-01-07): check that it is"
    assert [text.count(said) for text in (shown, beside)] == [1, 1]
    assert f"The idea, since its start: {said}" in beside
    assert OF_THE_TEST not in beside


def test_a_false_fall_is_named_for_a_short_idea(steps: Steps) -> None:
    steps.follow("C")
    day_by_day(steps, 100, 55, 55)
    for text in answers("C"):
        assert text.count("(largest -45% on 2020-01-07)") == 1


def test_a_move_under_the_limit_is_not_named(steps: Steps) -> None:
    steps.follow("Long")
    day_by_day(steps, 100, 149, 149)
    shown, beside = answers("Long")
    assert "Paper return +49.00%" in shown
    assert JUMP not in shown + beside and GAP not in shown + beside
    assert {row["type"] for row in journal().read()[0]} == {"start", "day"}


def test_a_false_rise_before_the_start_is_a_doubt_of_the_test_alone(steps: Steps) -> None:
    steps.start = [100.0, 100.0, 160.0, 160.0, 160.0]
    steps.follow("Long")
    day_by_day(steps, 160, 161)
    shown, beside = answers("Long")
    assert JUMP not in shown
    assert beside.count(JUMP) == beside.count(OF_THE_TEST) == 1


def test_a_gap_after_the_start_is_named(steps: Steps) -> None:
    steps.follow("Long")
    steps.scan(100)
    steps.scan(100, *[None] * 9, 100)
    for text in answers("Long"):
        assert text.count("1 gap over 7 days (longest 10 days, from 2020-01-06).") == 1
        assert JUMP not in text


def test_the_sentence_says_which_of_the_two_it_is_about(steps: Steps) -> None:
    """The challenger begins after the jump of the idea, and both see the gap after it."""
    steps.follow("Long")
    steps.scan(160)
    steps.follow("C", challenger="Long")
    steps.scan(160, *[None] * 9, 160)
    text = str(pause_and_rival("C"))
    assert "The idea, since its start: 1 gap" in text
    assert "Challenger, since its start: 1 gap" in text
    long = str(pause_and_rival("Long"))
    assert "The idea, since its start: 1 one-day move" in long
    assert "Challenger, since" not in long


def test_followed_asks_the_terminal_for_nothing(
    steps: Steps, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps.follow("Long")
    day_by_day(steps, 100, 160)

    def refuse(*_args: object, **_options: object) -> None:
        raise AssertionError("the terminal was asked")

    for call in ("__init__", "get", "post"):
        monkeypatch.setattr(TerminalApi, call, refuse)
    assert "+60% on 2020-01-07" in followed()


def test_a_follow_of_before_this_line_gets_it_with_the_next_scan(steps: Steps) -> None:
    """No new day is needed, the lines that are there stay, and an equal scan writes nothing."""
    steps.follow("Long")
    day_by_day(steps, 100, 160)
    path = journal().path
    older = [row for row in journal().read()[0] if row["type"] != "bars"]
    path.unlink()
    bare = [{k: v for k, v in row.items() if k not in ("n", "at", "prev", "hash")} for row in older]
    journal().add(lambda _rows: bare)
    before = path.read_bytes()
    assert JUMP not in followed()
    steps.scan(100, 160)
    after = path.read_bytes()
    assert after.startswith(before) and after != before
    assert "+60% on 2020-01-07" in followed()
    steps.scan(100, 160)
    assert path.read_bytes() == after


def test_a_price_that_the_source_repairs_is_named_no_more(steps: Steps) -> None:
    steps.follow("Long")
    day_by_day(steps, 100, 160)
    steps.scan(100, 101)
    assert "Paper return +1.00%" in followed()
    assert JUMP not in followed()


def test_the_longest_text_with_every_sentence_stays_short_enough_to_quote(
    by_hand, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two futures with faults on both sides, and a test with every doubt."""
    counts = {"alphaDataJumps": 12, "alphaDataGaps": 12}
    labels = ["lookahead-suspected", "fills-outside-bar"]
    append_row({"kind": "run", "market": "W05.F|1d", "labels": labels, "readings": counts})
    days = pd.date_range("2025-12-31", periods=301)
    tested = Line(pd.Series(0.001, index=days.as_unit("s").asi8[:1]), np.array([False]))
    monkeypatch.setattr(follow_rival, "_tested_line", lambda _plan: tested)
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    by_hand(returns, name="x" * 200, symbol="W05.F", pct=0.25, hides_open=True)
    more = {"run": 1234, "symbol": "W06.F", "beside": "saved-1", "pct": 0.25, "hides_open": True}
    by_hand(returns, key="saved-1~1234", **more)
    seen = {"position": "long", "return": 0.0}
    late = {"type": "changed", "day": "2026-01-04", "was": seen, "now": seen}
    faults = [
        "12 one-day moves over 50% up or 30% down (largest +1,000% on 2026-02-01): check that they "
        "are real prices. A trade was open on the jump of 2026-01-15.",
        "12 gaps over 7 days (longest 100 days, from 2026-03-01).",
    ]
    lines = [
        {**line, "follow": key}
        for key in ("saved-1", "saved-1~1234")
        for line in (late, {"type": "bars", "faults": faults})
    ]
    error = {"type": "error", "follow": "saved-1~1234", "error": "no " * 200}
    journal().add(lambda _rows: [*lines, error])
    text = str(pause_and_rival("x" * 200))
    for said in (*faults, "How LSE joins", "Its last error, on ", "Look-ahead suspected"):
        assert said in text
    assert len(text) < MAX_TEXT
