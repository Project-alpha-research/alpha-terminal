"""The score of the blind eye test: the owner's picks beside a coin and four simple rules.

The key files are written by `eye_test` on a made-up library, and every answer goes in through the
app's own route, so the score is read from the same files as in the terminal.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError, eye_score, eye_test
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

OTHER = {"L": "R", "R": "L"}
SIDE = {"L": "left", "R": "right"}


@pytest.fixture
def client() -> TestClient:
    headers = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}
    return TestClient(build_app(), base_url="http://127.0.0.1", headers=headers)


def bars(seed: int) -> pd.DataFrame:
    """A random walk with the made-up setup, a volume of 7, on every 70th bar."""
    days = pd.date_range(end="2026-12-07", periods=900)
    steps = np.random.default_rng(seed).normal(0, 0.02, (900, 2))
    close = 100 * np.exp(steps[:, 0].cumsum())
    opened = close * np.exp(steps[:, 1])
    frame = pd.DataFrame({"open": opened, "close": close, "volume": 1000.0}, index=days)
    frame["high"] = frame[["open", "close"]].max(axis=1)
    frame["low"] = frame[["open", "close"]].min(axis=1)
    frame.loc[days[60::70], "volume"] = 7.0
    return frame


def run(**options):
    return eye_test(lambda df: df.volume == 7.0, **{"name": "pullback", **options})


def make(**options) -> str:
    """A test of 40 pairs, unless told otherwise; the id of it."""
    known = {
        Market(f"QZ{letter}W/USD", "stock"): CleanBars(bars(seed), 0, {})
        for seed, letter in enumerate("ABCDEFGH")
    }
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)
    return run(**options).data["id"]


def key_file(state: Path, test_id: str) -> Path:
    return state / "eye-tests" / f"{test_id}.key.json"


def read(state: Path, test_id: str) -> dict:
    return json.loads(key_file(state, test_id).read_text())


def answer(client: TestClient, test_id: str, pair: int, side: str):
    body = {"pair": pair, "side": side}
    return client.post(f"/api/alpha/eye-test/{test_id}/answer", json=body)


def better(pair: dict) -> str:
    return "R" if pair["right"]["return"] > pair["left"]["return"] else "L"


def pick(client, state: Path, test_id: str, right: Iterable[bool]) -> dict:
    """Answer the first pairs, right or wrong as told, and give the key file after it."""
    pairs = read(state, test_id)["pairs"]
    for pair, good in zip(pairs, right, strict=False):
        side = better(pair) if good else OTHER[better(pair)]
        assert answer(client, test_id, pair["n"], side).status_code == 200
    return read(state, test_id)


def test_always_the_better_side_is_forty_of_forty(client, state: Path) -> None:
    key = pick(client, state, make(), [True] * 40)
    result = eye_score("  pullback ")
    text = str(result)
    assert "higher return 40 times out of 40: 100.0%" in text
    assert "A coin does at least as well less than once in 1,000 times." in text
    picks = np.mean([pair[SIDE[better(pair)]]["return"] for pair in key["pairs"]])
    others = np.mean([pair[SIDE[OTHER[better(pair)]]]["return"] for pair in key["pairs"]])
    assert (
        "Mean return after costs (commission 0.10% a side): "
        f"your picks {100 * picks:+.2f}%, the other charts {100 * others:+.2f}%." in text
    )
    for name, words in (
        ("fall_20", "bigger fall over 20 bars"),
        ("rise_60", "bigger rise over 60 bars"),
        ("volatility_20", "higher volatility over 20 bars"),
        ("range_1", "wider last bar"),
    ):
        count = sum(pair["rules"][name] == better(pair) for pair in key["pairs"])
        assert result.data["rules"][name] == count
        assert [line.split() for line in text.splitlines() if line.startswith(words)] == [
            [*words.split(), str(count)]
        ]
    assert "If a simple rule does as well as you, your eye may be using that rule." in text
    assert "Matches on the same days move together, so the true range is somewhat wider." in text
    assert "Survivors only" in text
    assert "UTC days" in text
    assert "Earlier tests with this name that were scored: 0." in text
    assert len(text) < 3000
    assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())


def test_a_coin_is_near_half(client, state: Path) -> None:
    test_id = make()
    for n, side in enumerate(np.random.default_rng(0).choice(["L", "R"], 40).tolist(), 1):
        answer(client, test_id, n, side)
    assert 10 <= eye_score("pullback").data["right"] <= 30


def test_the_range_and_the_chance_line_of_twenty_six_of_forty(client, state: Path) -> None:
    pick(client, state, make(), [True] * 26 + [False] * 14)
    text = str(eye_score("pullback"))
    assert "26 times out of 40: 65.0% (95% range 49.5% to 77.9%)" in text
    assert "A coin does at least as well about 4 times in 100." in text
    assert "With 40 pairs, a coin gets 26 or more right about 4 times in 100." in text


@pytest.mark.parametrize(
    ("pairs", "said"),
    [
        (1, "With 1 pair, even all right comes to a coin more than 5 times in 100"),
        (4, "With 4 pairs, even all right comes to a coin more than 5 times in 100"),
        (5, "With 5 pairs, a coin gets 5 or more right about 3 times in 100."),
        (7, "With 7 pairs, a coin gets 7 or more right about 8 times in 1,000."),
    ],
)
def test_the_chance_line_of_a_small_test(client, state: Path, pairs: int, said: str) -> None:
    pick(client, state, make(pairs=pairs), [False] * pairs)
    text = str(eye_score("pullback"))
    assert said in text
    assert "A coin always does at least as well." in text


def test_before_the_last_answer_no_figure_and_stop_ends_the_test(client, state: Path) -> None:
    test_id = make()
    pick(client, state, test_id, [True] * 12)
    before = eye_score("pullback")
    assert str(before) == (
        "12 of 40 answered. The score comes after the last pair. Send stop=True to end now."
    )
    assert before.data == {"answered": 12, "pairs": 40}
    assert read_rows() == []

    stopped = eye_score("pullback", stop=True)
    assert "12 times out of 12: 100.0%" in str(stopped)
    assert "12 of 40 pairs answered" in str(stopped)
    assert "With 12 pairs, a coin gets 10 or more right about 2 times in 100." in str(stopped)
    key = read(state, test_id)
    late = answer(client, test_id, 13, "L")
    assert late.status_code == 410  # the page must not show a pick that was not kept as kept
    assert read(state, test_id) == key
    assert '"pairs": []' in client.get(f"/api/alpha/eye-test/{test_id}").text
    assert str(eye_score("pullback")) == str(stopped)
    said = str(run())
    assert "ended after 12 of 40 answers" in said
    assert "go on at" not in said


def test_the_two_halves_of_the_answers_stand_apart(client, state: Path) -> None:
    pick(client, state, make(), [True, False] * 10 + [True] * 20)
    text = str(eye_score("pullback"))
    assert "First half of the answers: 10 of 20 right; second half: 20 of 20 right." in text


def test_earlier_and_recent_matches_stand_apart(client, state: Path) -> None:
    key = pick(client, state, make(), [True] * 40)
    charts = [pair[side] for pair in key["pairs"] for side in ("left", "right")]
    days = [chart["ts"] for chart in charts]
    cut = min(days) + (max(days) - min(days)) * 2 / 3
    picks = [pair[SIDE[better(pair)]] for pair in key["pairs"]]
    split = eye_score("pullback").data["split"]
    for part, inside in (
        ("earlier", [c["return"] for c in picks if c["ts"] < cut]),
        ("recent", [c["return"] for c in picks if c["ts"] >= cut]),
    ):
        assert split[part]["picks"] == {"n": len(inside), "mean": pytest.approx(np.mean(inside))}
        both = sum((c["ts"] < cut) == (part == "earlier") for c in charts)
        assert split[part]["others"]["n"] == both - len(inside)


def test_one_ledger_row_at_the_first_score(client, state: Path) -> None:
    test_id = make()
    pick(client, state, test_id, [True] * 40)
    assert read_rows() == []
    first = str(eye_score("pullback"))
    (row,) = read_rows()
    assert (row["kind"], row["symbol"], row["variants"]) == ("eye_test", "library", 5)
    wanted = {"name": "pullback", "group": "stock", "horizon": 5, "pairs": 40}
    assert wanted.items() <= row["options"].items()
    assert row["look_key"] == hashlib.sha256(f"eye_test|{test_id}".encode()).hexdigest()
    assert read(state, test_id)["run"] == 1
    assert "Recorded as run 1" in first
    assert str(eye_score("pullback")) == first
    assert len(read_rows()) == 1
    assert runs_frame([row])["kind"].tolist() == [15]
    assert list(KIND_CODES.values()).count(15) == 1
    assert headline_lines(row)[0] == "Last run: run 1, Eye test, LIBRARY 1d."


@pytest.mark.parametrize("flagged", [0, 2, None])
def test_the_row_holds_what_the_look_ahead_check_saw(client, state: Path, flagged) -> None:
    test_id = make()
    path = key_file(state, test_id)
    key = json.loads(path.read_text())
    if flagged is None:
        del key["lookahead"]  # a key file of before the check
    else:
        key["lookahead"] = {"checked": 24, "flagged": flagged, "errors": 0}
    path.write_text(json.dumps(key))
    pick(client, state, test_id, [True] * 40)
    eye_score("pullback")
    (row,) = read_rows()
    assert row["labels"] == (["lookahead-suspected"] if flagged else [])
    kept = [(row.get("readings") or {}).get(f"alphaLookahead{n}") for n in ("Checked", "Flags")]
    assert kept == ([None, None] if flagged is None else [24, flagged])


def test_a_ledger_that_cannot_be_written_withholds_nothing(client, state: Path) -> None:
    pick(client, state, make(), [True] * 40)
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("damaged\n")
    for _ in range(2):
        text = str(eye_score("pullback"))
        assert "Not recorded" in text
        assert "40 times out of 40" in text
    ledger_path().unlink()
    assert "Recorded as run 1" in str(eye_score("pullback"))
    assert len(read_rows()) == 1


def test_the_newest_test_is_read_and_the_scored_ones_before_it_are_counted(
    client, state: Path
) -> None:
    pick(client, state, make(pairs=5, seed=9), [True] * 5)
    eye_score("pullback")
    second = make(pairs=6, seed=3)  # a lower seed, made on the same day
    pick(client, state, second, [True] * 6)
    pick(client, state, make(pairs=5, name="another"), [True] * 5)
    text = str(eye_score("pullback"))
    assert "6 times out of 6" in text
    assert "Earlier tests with this name that were scored: 1." in text


@pytest.mark.parametrize("stop", [False, True])
def test_no_answer_and_no_test_are_one_sentence(client, state: Path, stop: bool) -> None:
    test_id = make()
    none_yet = str(eye_score("pullback", stop=stop))
    assert none_yet.startswith('No pair of the eye test "pullback" is answered yet')
    assert answer(client, test_id, 1, "L").status_code == 200  # it was not ended
    key_file(state, test_id).unlink()
    unknown = str(eye_score("breakout", stop=stop))
    assert unknown == 'There is no eye test named "breakout"; make one with eye_test.'
    assert none_yet.count(".") == 1
    assert read_rows() == []


def test_a_name_is_found_in_other_capitals_and_an_unknown_one_lists_what_there_is() -> None:
    make()
    assert 'eye test "pullback"' in str(eye_score("PullBack"))
    run(name="z")
    assert str(eye_score("y")) == 'There is no eye test named "y". There are: "z", "pullback".'
    run(name="Pullback", new=True)  # the newest name comes first, and one name counts once
    assert str(eye_score("y")).endswith('There are: "Pullback", "z".')
    for number in range(10):
        run(name=f"n{number}", pairs=1)
    names = ", ".join(f'"n{number}"' for number in reversed(range(10)))
    assert str(eye_score("y")).endswith(f"There are: {names}.")


def without_pairs(key: dict) -> object:
    return {k: v for k, v in key.items() if k != "pairs"}


@pytest.mark.parametrize("damage", [lambda key: [], without_pairs, None])
def test_a_damaged_key_file_is_a_sentence(
    state: Path, damage: Callable[[dict], object] | None
) -> None:
    test_id = make()
    content = "{" if damage is None else json.dumps(damage(read(state, test_id)))
    key_file(state, test_id).write_text(content)
    with pytest.raises(SetupLabError, match=r"cannot be read\. Move it out of that folder"):
        eye_score("pullback")
