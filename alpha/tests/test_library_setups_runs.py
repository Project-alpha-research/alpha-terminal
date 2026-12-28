"""Every setup record of the library through Setup Lab itself: none may read a later bar.

The records are read from the library, so one that is added later is tested without a new test. The
end of the file asks for them as the owner does, by a trader's word and on more than one market.
"""

from __future__ import annotations

import re
from pathlib import Path

import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.find import find_ideas, run_idea
from alpha_terminal.ideas.library import Record, library_page, load_records
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi

BARS = 2500
# These read a second market or a file; `test_library_entries.py` runs them on made-up ones.
OTHER_DATA = ("known_on", "closes_of")
SETUPS = [
    r
    for r in load_records()
    if r.run is not None
    and r.run.run_with == "setup_lab"
    and not any(name in r.run.code for name in OTHER_DATA)
]


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture(scope="module")
def walk() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, BARS)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.004, BARS))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, BARS)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, BARS)))
    days = pd.bdate_range("2015-01-01", periods=BARS)
    prices = {"open": open_, "high": high, "low": low, "close": close}
    volume = rng.lognormal(10, 0.6, BARS)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": volume})


def rule_of(record: Record, version: object):
    space = {"pd": pd, "np": np}
    exec(compile(record.run.code, record.id, "exec"), space)
    return space["rule"] if version is None else lambda df: space["rule"](df, version=version)


def test_the_setups_are_in_this_test() -> None:
    assert {r.id for r in SETUPS} >= {
        "high-volume-premium",
        "sweep-of-low",
        "spring",
        "upthrust",
        "three-push-low",
        "order-block-return",
        "pullback-to-average-since-low",
        "round-number-cross",
        "bounce-after-a-fall",
        "breakout-with-trend-strength",
        "big-move-by-volume",
        "step-up-by-usual-range",
        "jump-on-heavy-volume",
        "high-tight-flag",
        "trend-template",
    }


@pytest.mark.parametrize(
    ("record", "version"),
    [pytest.param(r, v, id=f"{r.id}-{v}") for r in SETUPS for v in r.run.versions or [None]],
)
def test_a_setup_record_reads_no_later_bar(
    record: Record, version: object, walk: pd.DataFrame
) -> None:
    looked = setup_lab(walk, rule_of(record, version), symbol="AAA", warmup=record.run.warmup)
    assert looked.data["lookahead"]["flags"] == []
    assert looked.data["lookahead"]["errors"] == 0
    assert len(read_rows()) == 1


def test_a_setup_that_reads_the_next_bar_is_flagged(walk: pd.DataFrame) -> None:
    looked = setup_lab(walk, lambda df: df["close"].shift(-1) > df["close"] * 1.03, symbol="AAA")
    assert looked.data["lookahead"]["flags"]


# --- two rules by hand that the drawn examples leave out ---------------------------------------


def drawn(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    days = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    return frame.assign(ts=days.as_unit("s").asi8, volume=1000.0)


def marks(name: str, df: pd.DataFrame) -> list[int]:
    record = next(r for r in SETUPS if r.id == name)
    return np.flatnonzero(rule_of(record, None)(df)).tolist()


@pytest.mark.parametrize(
    ("age", "close", "found"), [(20, 100.0, [280]), (19, 100.0, []), (20, 99.2, [])]
)
def test_a_pullback_to_the_average_since_the_low(age: int, close: float, found: list[int]) -> None:
    # The low of 90 is `age` bars old. The average since then is a little over 99.5: the bar's
    # low of 99 touches it, and a close of 100 is above it and one of 99.2 under it.
    rows = [(100, 100, 100, 100)] * 280
    rows[280 - age] = (90, 90, 90, 90)
    assert marks("pullback-to-average-since-low", drawn([*rows, (100, 100, 99, close)])) == found


@pytest.mark.parametrize(("between", "found"), [(58, [120]), (59, [])])
def test_an_order_block_is_waited_for_60_bars(between: int, found: list[int]) -> None:
    # The block is bar 60, the strong candle bar 61; then `between` bars above it.
    before = [(100, 101, 99, 100)] * 60 + [(100, 100.5, 98.5, 99), (99, 106, 99, 105.5)]
    away = [(106, 107, 105, 106)] * between
    df = drawn([*before, *away, (105, 105, 99.5, 101)])
    assert marks("order-block-return", df) == found


# --- as the owner asks for them --------------------------------------------------------------

STUDY = """id = "made-up-study"
question = "Does a made-up sweep bounce?"
result = "A made-up answer."
dates = "2001"
markets = "None."
tried = []
limits = []
topics = ["sweep"]
where = "Nowhere."
"""
STUDIED = "You studied this before: Does a made-up sweep bounce? A made-up answer. (2001)"


@pytest.fixture
def study(tmp_path: Path) -> None:
    folder = tmp_path / "state" / "shelf" / "studies"
    folder.mkdir(parents=True)
    (folder / "made-up-study.toml").write_text(STUDY, encoding="utf-8")


@pytest.fixture
def terminal(walk: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """A terminal with the same made-up bars for each market."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"candles": walk.to_numpy().tolist()})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    monkeypatch.setattr(load_module, "TerminalApi", fake)


@pytest.mark.parametrize(
    ("words", "found"),
    [
        ("sweep", "sweep-of-low"),
        ("spring", "spring"),
        ("three push", "three-push-low"),
        ("order block", "order-block-return"),
        ("pullback", "pullback-to-average-since-low"),
        ("round number", "round-number-cross"),
    ],
)
def test_a_traders_word_finds_the_setup(words: str, found: str) -> None:
    listed = re.findall(r"^([a-z0-9-]+) \| ", find_ideas(words, limit=50), re.MULTILINE)
    assert found in listed


def test_one_setup_on_two_markets(terminal: None) -> None:
    text = run_idea("sweep-of-low", symbol=["AAA", "BBB"])
    lines = [line for line in text.splitlines() if re.match("(AAA|BBB)", line)]
    assert [line[:3] for line in lines] == ["AAA", "BBB"]
    assert [row["market"] for row in read_rows()] == ["AAA|1d", "BBB|1d"]
    assert "it does not test this rule" in text
    assert len(text) < 3000


def test_the_owners_own_study_stands_first(terminal: None, study: None) -> None:
    assert find_ideas("sweep").startswith(STUDIED)
    text = run_idea("sweep-of-low", symbol="AAA")
    assert text.startswith(STUDIED)
    assert "Setup Lab: AAA daily bars" in text
    assert STUDIED not in run_idea("spring", symbol="AAA")


@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("upthrust", "Direction: short"),  # its idea expects a fall
        # Its second study is from 1993, ten years before the source.
        (
            "round-number-cross",
            "What later work found: Later studies: not looked up by us. An earlier",
        ),
    ],
)
def test_the_page_states_the_side_and_the_order_of_the_studies(name: str, line: str) -> None:
    record = next(r for r in SETUPS if r.id == name)
    assert f"\n{line}" in library_page(record)
