"""A library idea on the long files of this computer, and one setup over all markets of a kind.

The long files are made up and stand in `ALPHA_DATA_DIR`; the engine, Setup Lab and the ledger are
the real ones.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import alpha_terminal.ideas.library as library
import alpha_terminal.ideas.run as run_module
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import find_record
from alpha_terminal.reports.page import idea_document
from alpha_terminal.setup_lab import SetupLabResult

pytestmark = pytest.mark.usefixtures("state")

SINCE = "2003-01-01"
OVER = """def rule(df, version=5):
    return df["close"] > df["close"].shift(version) * 1.04"""
SWEEP = """n = int(params.get("n", 20))
from alpha_terminal.ideas.steps import in_out
trades = in_out((df["close"] > df["close"].rolling(n).mean()).to_numpy())"""
RECORD = """id = "my-idea"
name = "My idea"
year_published = 2001
market = "us-equities"
idea = "i"
mechanism_claimed = "m"
data_needed = ["daily prices"]
direction = "long"
holding_clock = "days"
decay_evidence = "none"
can_test_today = "yes - daily bars."

[source]
authors = "A"
year = 2001
title = "T"
venue = "V"
url = "https://example.org"

[run]
rule = "{rule}"
differs = "our version is made up."
run_with = "{way}"
data_held = "yes"
data_note = "n"
{more}
code = '''
{code}
'''
"""


@pytest.fixture(autouse=True)
def long_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AAA and BBB with bars since 2001 and one dividend each year, and a Fed funds rate."""
    store = tmp_path / "data" / "main" / "store"
    for folder in ("bars", "actions"):
        (store / folder).mkdir(parents=True)
    days = pd.date_range("2001-01-01", periods=1500, freq="B", tz="UTC")
    for seed, name in enumerate(("AAA", "BBB")):
        close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0002, 0.015, 1500)))
        opened = np.r_[100.0, close[:-1]]
        prices = {
            "open": opened,
            "high": np.maximum(opened, close) * 1.002,
            "low": np.minimum(opened, close) * 0.998,
            "close": close,
        }
        bars = pd.DataFrame({"ts": days, **prices, "volume": 1000.0})
        bars.to_parquet(store / "bars" / f"{name}.parquet")
        paid = [
            {"action_type": "dividend", "ex_date": f"{year}-06-16", "amount": 1.0}
            for year in range(2001, 2006)
        ]
        (store / "actions" / f"{name}.json").write_text(json.dumps(paid))
    rates = tmp_path / "data" / "main" / "context" / "fred" / "DFF.parquet"
    rates.parent.mkdir(parents=True)
    known = days.tz_localize(None).date
    told = {"series_id": "DFF", "obs_date": known, "value": 2.0, "known_from": known}
    pd.DataFrame(told).to_parquet(rates, index=False)
    checksum = {"sha256": hashlib.sha256(rates.read_bytes()).hexdigest()}
    rates.with_suffix(".json").write_text(json.dumps(checksum))
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def add(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "published"
    folder.mkdir()
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)
    monkeypatch.setattr(library, "IMPORTED_DIR", tmp_path / "imported")

    def one(way: str, code: str, more: str = "", rule: str = "r") -> None:
        text = RECORD.format(way=way, code=code, more=more, rule=rule)
        (folder / "my-idea.toml").write_text(text, encoding="utf-8")

    return one


def noted(state: Path) -> list[int]:
    path = state / "idea-runs.json"
    return [n["run"] for n in json.loads(path.read_text())["my-idea"]] if path.exists() else []


def first_day(row: dict) -> str:
    return f"{pd.Timestamp(row['bars_from'], unit='s'):%Y-%m-%d}"


# --- since -----------------------------------------------------------------------------------


def test_a_script_runs_on_the_long_file_with_dividends(add, state: Path) -> None:
    add("sweep", SWEEP, 'markets = ["AAA", "BBB"]')
    text = run_idea("my-idea", since=SINCE, params={"n": 30})
    (row,) = read_rows()
    assert row["market"] == "AAA|1d"
    assert first_day(row) == "2003-01-01"
    assert row["options"]["params"] == {"n": 30}
    assert row["readings"]["alphaDividends"] > 0
    assert row["readings"]["alphaCashInterest"] > 0
    assert noted(state) == [row["run_index"]] == [1]
    assert "Rule: r" in text
    assert "BBB" in text  # the market that was not run is named
    assert "Run 1; 1 try on this market." in text
    assert "Commission: 0.1% a side." in text
    assert len(text) < 3000


def test_the_run_the_text_and_the_page_show_one_holding(add) -> None:
    add("sweep", SWEEP, 'markets = ["AAA"]')
    text = run_idea("my-idea", since=SINCE)
    (row,) = read_rows()
    bars = run_module.load_long("AAA")
    bars = bars[bars["ts"] >= pd.Timestamp(SINCE).timestamp()]
    paid = (1 + bars["dividend"] / bars["open"]).prod()
    growth = paid * bars["close"].iloc[-1] / bars["open"].iloc[0]
    # Bought and sold at 0.1% a side; the shares that a dividend buys pay when they are sold.
    end = growth - 0.001 - 0.001 * growth
    days = (bars["ts"].iloc[-1] - bars["ts"].iloc[0]) / 86_400 * len(bars) / (len(bars) - 1)
    shown = f"{(end ** (365.25 / days) - 1) * 100:.1f}%"
    assert f"{row['readings']['alphaHoldReturnPerYearPct']:.1f}%" == shown
    assert f"Holding the market made {shown} a year: " in row["readings"]["alphaNotes"]
    (line,) = [one for one in text.splitlines() if one.startswith("Holding, with")]
    assert shown in line
    page = [block.get("text", "") for block in idea_document("idea", [row])]
    (beside,) = [text for text in page if text.startswith("Beside")]
    assert beside.splitlines()[1].split()[4] == shown  # after "Return a year" and the strategy


def test_a_long_rule_never_costs_the_words_on_survivors(add) -> None:
    add("sweep", SWEEP, 'markets = ["AAA"]', rule="long rule " * 180)
    text = run_idea("my-idea", since=SINCE)
    assert len(text) < 3000
    assert "of the result were cut." in text or "of the result was cut." in text
    assert "This name exists today; names that failed are not in these files." in text
    assert "Commission: 0.1% a side." in text
    assert "Run 1; 1 try on this market." in text


def test_the_market_named_wins_and_the_rest_of_a_list_is_named(add) -> None:
    add("sweep", SWEEP, 'markets = ["AAA"]')
    text = run_idea("my-idea", since=SINCE, symbol=["BBB", "CCC"])
    assert [row["market"] for row in read_rows()] == ["BBB|1d"]
    assert "CCC" in text


def test_a_year_alone_is_its_first_day(add) -> None:
    add("sweep", SWEEP, 'markets = ["AAA"]')
    run_idea("my-idea", since=2003)
    assert [first_day(row) for row in read_rows()] == [SINCE]


def test_a_setup_runs_on_the_long_file_on_prices_alone(add, state: Path) -> None:
    add("setup_lab", OVER, "horizon = 5\nwarmup = 5")
    text = run_idea("my-idea", since=SINCE, symbol="AAA_LONG")
    (row,) = read_rows()
    assert row["market"] == "AAA|1d"
    assert first_day(row) == SINCE  # a Wednesday with a bar
    assert text.count("ividends") == 1  # the sentence of Setup Lab, once
    note = "Bars: files on this computer (Yahoo Finance, regular trading hours)"
    assert text.count(note) == 1
    assert "2001-" not in text
    assert "2002-" not in text
    assert noted(state) == [1]


def test_later_bars_of_the_long_file_move_no_earlier_match(add, monkeypatch) -> None:
    add("setup_lab", OVER, "horizon = 5\nwarmup = 5")
    seen: list[list[int]] = []
    real, load = run_module.setup_lab, run_module.load_long

    def spy(df: pd.DataFrame, rule, **asked: object) -> SetupLabResult:
        result = real(df, rule, **asked)
        seen.append(result.data["match_bars"])
        return result

    def changed(symbol: str) -> pd.DataFrame:
        bars = load(symbol)
        bars.loc[1200:, ["open", "high", "low", "close"]] *= 3.0
        return bars

    monkeypatch.setattr(run_module, "setup_lab", spy)
    run_idea("my-idea", since="2001-01-01", symbol="AAA")
    monkeypatch.setattr(run_module, "load_long", changed)
    run_idea("my-idea", since="2001-01-01", symbol="AAA")
    first, second = ([bar for bar in matches if bar < 1200] for matches in seen)
    assert first == second
    assert len(first) > 5


def test_versions_and_markets_work_on_the_long_files_too(add, state: Path) -> None:
    add("setup_lab", OVER, "versions = [5, 10]\nhorizon = 5")
    text = run_idea("my-idea", since=SINCE, symbol=["AAA", "BBB", "ZZZ"])
    assert [row["market"] for row in read_rows()] == ["AAA|1d"] * 2 + ["BBB|1d"] * 2
    assert "4 runs were made." in text
    assert text.count("No long history of ZZZ") == 1
    assert text.count("Prices leave dividends out") == 1
    assert text.count("Bars: files on this computer") == 1
    assert noted(state) == [1, 2, 3, 4]


def test_a_ranking_says_that_it_ran_on_the_bars_library(add, monkeypatch) -> None:
    add("panel_test", "def factor(p):\n    return p.close")
    monkeypatch.setattr(run_module, "panel_test", lambda *a, **k: {"text": "ranked", "runId": 3})
    text = run_idea("my-idea", since=SINCE)
    assert (
        "This idea ranks many stocks, and the long files hold only 29 names. "
        "It ran on the bars library.\nranked"
    ) in text


@pytest.mark.parametrize(("way", "code"), [("sweep", SWEEP), ("setup_lab", OVER)])
@pytest.mark.parametrize(
    ("asked", "said"),
    [
        ({"symbol": "ZZZ", "since": SINCE}, "No long history of ZZZ on this computer."),
        ({"symbol": "AAA", "since": "soon"}, "soon"),
        ({"symbol": "AAA", "since": "2090-01-01"}, "2090-01-01"),
    ],
)
def test_what_cannot_run_is_a_sentence_and_no_run(add, state, way, code, asked, said) -> None:
    add(way, code)
    text = run_idea("my-idea", **asked)
    assert said in text
    assert "Rule:" not in text
    assert len(text.splitlines()) == 1
    assert not [row for row in read_rows() if row["error"] is None]
    assert noted(state) == []


@pytest.mark.parametrize(("way", "code"), [("sweep", SWEEP), ("setup_lab", OVER)])
def test_an_idea_without_a_market_asks_for_one(add, way: str, code: str) -> None:
    add(way, code)
    assert run_idea("my-idea", since=SINCE).startswith("This idea names no market. Name one: ")
    assert read_rows() == []


def test_a_script_that_stops_is_a_sentence_and_is_not_noted(add, state: Path) -> None:
    add("sweep", "trades = [][1]")
    text = run_idea("my-idea", symbol="AAA", since=SINCE)
    assert "IndexError" in text
    assert "Rule:" not in text
    assert noted(state) == []


# --- group -----------------------------------------------------------------------------------


@pytest.fixture
def many(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def fake(rule, **asked: object) -> SetupLabResult:
        calls.append({"rule": rule, **asked})
        return SetupLabResult(text="stocks: 300 markets", data={"run_id": 9})

    monkeypatch.setattr(run_module, "setup_many", fake)
    return calls


def test_a_group_is_one_call_with_the_records_warmup_and_horizon(add, many, state) -> None:
    add("setup_lab", OVER, "warmup = 60\nhorizon = 3\nversions = [5, 10]")
    text = run_idea("my-idea", group="stocks")
    (asked,) = many
    assert (asked["group"], asked["warmup"], asked["horizons"]) == ("stocks", 60, (3,))
    assert asked["name"] == "my-idea"
    frame = pd.DataFrame({"close": [1.0] * 5 + [2.0] * 5})
    assert asked["rule"](frame).tolist() == [False] * 5 + [True] * 5  # five bars, the first version
    assert "stocks: 300 markets" in text
    assert "Version: 5" in text
    assert noted(state) == [9]
    said = run_idea("my-idea", group="all", version=10, symbol="AAA")
    assert "group= reads all its markets, so AAA had no effect." in said
    assert many[1]["rule"].keywords == {"version": 10}
    add("setup_lab", OVER)
    run_idea("my-idea", group="coins")
    assert many[2]["horizons"] == (5, 20)


def test_a_group_is_for_setups_only_and_not_with_since(add, many) -> None:
    for way, code in (("sweep", SWEEP), ("panel_test", "def factor(p):\n    return p.close")):
        add(way, code)
        assert "setups only" in run_idea("my-idea", group="stocks")
    add("setup_lab", OVER)
    assert "one of them" in run_idea("my-idea", group="stocks", since=SINCE)
    assert many == []
    assert read_rows() == []


def test_a_long_answer_keeps_what_was_left_unread_and_the_run(add, monkeypatch) -> None:
    add("setup_lab", OVER)
    must_stay = [
        "The 500 seconds were used up: 40 markets are left and not in this answer.",
        "UTC days; stock lists hold survivors only.",
        "Recorded as run 9, 600 tries.",
    ]
    text = "\n".join([*(f"figure {n} {'x' * 60}" for n in range(41)), *must_stay])
    answer = SetupLabResult(text=text, data={"run_id": 9})
    monkeypatch.setattr(run_module, "setup_many", lambda *a, **k: answer)
    shown = run_idea("my-idea", group="all")
    assert len(shown) < 3000
    assert "of the result were cut." in shown
    assert all(line in shown for line in must_stay)


def test_an_empty_bars_library_is_a_sentence(add, state: Path) -> None:
    add("setup_lab", OVER)
    text = run_idea("my-idea", group="stocks")
    assert "Rule:" not in text
    assert "library" in text
    assert read_rows() == []
    assert noted(state) == []


def test_the_first_example_prompt_names_a_record_that_takes_since() -> None:
    assert find_record("moving-average-trend").run.run_with == "sweep"


def test_a_calendar_script_on_a_long_file_says_its_episodes() -> None:
    text = run_idea("halloween-effect", symbol="AAA", since=SINCE)
    # In from the second bar of 2003 to May, then three whole winters; the file ends in September.
    assert text.count("4 separate episodes, from 2003-01-02 to 2006-05-01.") == 1
