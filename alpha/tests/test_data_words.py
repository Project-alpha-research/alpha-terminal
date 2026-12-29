"""A price jump and a gap stay with a run: each later look at it, and each long test, names them.

BADUP is worked out by hand: 100 on the first 60 bars and 160 on all later ones, and no bar between
a Friday and the Monday 10 days later. EDGE has a move of +49%, one of -29% and a hole of 7 days:
all at the limits, so nothing of it may be named.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.anatomy import trade_anatomy
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import warnings_of
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.grow import grow
from alpha_terminal.how_bad import how_bad
from alpha_terminal.ideas import library
from alpha_terminal.ideas.table import idea_table
from alpha_terminal.long_test import long_test
from alpha_terminal.luck import luck_check
from alpha_terminal.next_check import next_check
from alpha_terminal.real_costs import real_costs
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.return_source import where_from
from alpha_terminal.stress import stress
from alpha_terminal.text import MAX_TEXT

pytestmark = pytest.mark.usefixtures("state")

DAYS = pd.bdate_range("2020-01-06", periods=125)  # a Monday
JUMP_DAY, FRIDAY = f"{DAYS[60]:%F}", f"{DAYS[79]:%F}"
OVER_IT = 'trades = [{"entry_i": 5, "exit_i": 20}, {"entry_i": 50, "exit_i": 70}]'
BOTH = (
    "The bars of this run have 1 one-day move over 50% up or 30% down and 1 gap over 7 days: "
    "check that the prices are real."
)
JUMP = (
    f"1 one-day move over 50% up or 30% down (largest +60% on {JUMP_DAY}): "
    "check that it is a real price."
)
GAP = f"1 gap over 7 days (longest 10 days, from {FRIDAY})."
SUSPECTED = "Look-ahead suspected in this run"
IDEA = """id = "made-up"
name = "Made up"
year_published = 2020
market = "multi"
idea = "Made up."
mechanism_claimed = "None."
data_needed = ["daily prices"]
direction = "long"
holding_clock = "weeks"
decay_evidence = "None."
can_test_today = "yes"

[source]
authors = "Nobody"
title = "Nothing"
venue = "Here"
url = "https://example.org"

[run]
family = "trend"
rule = "Made up."
differs = "Made up."
run_with = "sweep"
data_held = "yes"
data_note = "Made up."
markets = ["BADUP", "EDGE"]
code = '''
trades = [{"entry_i": 5, "exit_i": 70}]
'''
"""


def bars(symbol: str) -> pd.DataFrame:
    place = np.arange(len(DAYS))
    if symbol == "BADUP":
        price, hole = np.where(place < 60, 100.0, 160.0), 5
    else:
        price = np.select([place < 30, place < 60], [100.0, 149.0], 149.0 * 0.71)
        hole = 4  # Monday to Thursday: 7 days from Friday to Friday
    keep = (place < 80) | (place >= 80 + hole)
    prices = dict.fromkeys(("open", "high", "low", "close"), price[keep])
    ts = DAYS[keep].as_unit("s").asi8
    return pd.DataFrame({"ts": ts, **prices, "volume": 1000.0})


def run_on(symbol: str) -> int:
    AlphaEngine().run(OVER_IT, bars(symbol), symbol, "1d", {"commission_pct": 0.1})
    return len(read_rows())


# --- the sentence of a row -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("readings", "said"),
    [
        ({"alphaDataJumps": 1, "alphaDataGaps": 1}, [BOTH]),
        (
            {"alphaDataJumps": 2, "alphaDataGaps": 0},
            [
                "The bars of this run have 2 one-day moves over 50% up or 30% down: "
                "check that the prices are real."
            ],
        ),
        (
            {"alphaDataJumps": 0, "alphaDataGaps": 3},
            ["The bars of this run have 3 gaps over 7 days: check that the prices are real."],
        ),
        ({"alphaDataJumps": 0, "alphaDataGaps": 0}, []),
        ({}, []),
    ],
)
def test_the_two_counts_of_a_row_make_one_sentence(readings: Mapping, said: list[str]) -> None:
    assert warnings_of({"readings": readings}) == said


def test_a_doubt_about_the_script_stands_beside_the_faults() -> None:
    counts = {"alphaDataJumps": 1, "alphaDataGaps": 1}
    first, second = warnings_of({"labels": ["lookahead-suspected"], "readings": counts})
    assert first.startswith(SUSPECTED)
    assert second == BOTH


# --- the looks at a kept run -----------------------------------------------------------------

LOOKS: dict[str, Callable[[int], object]] = {
    "show_result": show_result,
    "how_bad": how_bad,
    "stress": stress,
    "where_from": where_from,
    "trade_anatomy": trade_anatomy,
    "luck_check": luck_check,
    "next_check": next_check,
    "real_costs": real_costs,
}


@pytest.mark.parametrize("look", LOOKS)
def test_a_look_at_a_kept_run_says_it_once(look: str) -> None:
    bad, good = (str(LOOKS[look](run_on(symbol))) for symbol in ("BADUP", "EDGE"))
    assert bad.count(BOTH) == bad.count("one-day move") == bad.count("gap over") == 1
    assert "one-day move" not in good and "gap over" not in good
    assert len(bad) < MAX_TEXT


def test_a_fault_of_the_bars_leads_to_no_check_of_the_script() -> None:
    """`read-the-future` is about the script: a bad price is no reason to offer it."""
    offers = next_check(run_on("BADUP")).data["offers"]
    assert "read-the-future" not in [worry for offer in offers for worry in offer["worries"]]


# --- the long files --------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BADUP and EDGE as long files, a Fed funds rate of 0, and a library of one idea."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "main"
    for folder in ("store/bars", "store/actions", "context/fred"):
        (root / folder).mkdir(parents=True)
    for symbol in ("BADUP", "EDGE"):
        frame = bars(symbol)
        frame["ts"] = pd.to_datetime(frame["ts"], unit="s", utc=True)
        frame.to_parquet(root / f"store/bars/{symbol}.parquet", index=False)
        (root / f"store/actions/{symbol}.json").write_text("[]")
    days = pd.date_range("2019-12-01", DAYS[-1]).date
    path = root / "context/fred/DFF.parquet"
    pd.DataFrame({"obs_date": days, "value": 0.0, "known_from": days}).to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))
    folder = tmp_path / "published"
    folder.mkdir()
    (folder / "made-up.toml").write_text(IDEA)
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)


@pytest.mark.usefixtures("store")
def test_a_long_test_names_the_days_above_its_table() -> None:
    text = long_test(OVER_IT, "BADUP").text
    assert text.count(f"{JUMP} A trade was open on that day.") == text.count(GAP) == 1
    assert text.count("one-day move") == text.count("gap over") == 1
    assert text.index(JUMP) < text.index(GAP) < text.index("Return a year")
    good = long_test(OVER_IT, "EDGE").text
    assert "one-day move" not in good and "gap over" not in good


@pytest.mark.usefixtures("store")
def test_a_long_test_that_was_not_recorded_names_them_once_too() -> None:
    ledger_path().mkdir(parents=True)  # no row can be written into a folder
    found = long_test(OVER_IT, "BADUP")
    assert found.data["run"] == 0
    assert "not recorded" in found.text.splitlines()[0].lower()
    assert found.text.count(JUMP) == found.text.count(GAP) == 1


@pytest.mark.usefixtures("store")
def test_a_table_of_ideas_marks_the_row_of_the_bad_market_alone() -> None:
    lines = idea_table("trend").text.splitlines()
    [bad] = [line for line in lines if line.startswith("BADUP ")]
    [good] = [line for line in lines if line.startswith("EDGE ")]
    assert "|1 1 price jump, 1 gap|beat " in bad
    assert "|1|beat " in good and good.endswith("% of random dates")


@pytest.mark.usefixtures("store")
def test_money_that_grew_over_the_jump_names_it() -> None:
    """10,000 dollars less 0.1% buy at 100 and are worth 160 a share: the figure stays."""
    grown = grow("BADUP", start_with=10000, dividends=False, commission_pct=0.1)
    assert grown.data["reading"]["value"] == pytest.approx(10_000 / 1.001 / 100 * 160)
    assert "15,984.02" in grown.text
    assert grown.text.count(JUMP) == grown.text.count(GAP) == 1
    before = grow("BADUP", start_with=10000, dividends=False, end=f"{DAYS[59]:%F}").text
    assert "one-day move" not in before and "gap over" not in before
    assert "one-day move" not in grow("EDGE", start_with=10000, dividends=False).text
