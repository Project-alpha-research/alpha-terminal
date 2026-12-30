"""The report page of an idea: its sentences, its blocks, and the rule that the owner's page stays.

Expected values are literals written from the order, never recomputed by the code under test. The
real-terminal cases drive real engine calls and read the pages back through the terminal's own
notebook routes, as the owner's screen does.
"""

from __future__ import annotations

import copy
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.cli import main
from alpha_terminal.daily_scan import scan
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.run_store import store_script
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from alpha_terminal.markets import universe as universe_module
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.beside import comparison_table, random_line
from alpha_terminal.reports.ideas import group_ideas, idea_of, page_name
from alpha_terminal.reports.labels import READING_LABELS
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import (
    CONFIRMATION_LINE,
    FORBIDDEN_WORDS,
    SPLIT_NOTE,
    day,
    footer_line,
    format_value,
    headline_lines,
    plain_reading,
    reading_rows,
    split_table,
    streaks_line,
)
from alpha_terminal.reports.write import ReportError, write_reports
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

R1 = {
    "source": "engine",
    "kind": "run",
    "run_index": 3,
    "script_hash": "abcdef0123456789",
    "market": "AAPL|1d",
    "timeframe": "1d",
    "bars_from": 1577923200,
    "bars_to": 1703808000,
    "bar_count": 1006,
    "labels": [],
    "costs": {"on": True, "pct": 0.1, "from": "default", "total": 142.0},
    "readings": {
        "sharpeRatio": 0.84,
        "netProfit": 1200.0,
        "totalTrades": 42,
        "alphaDeflatedSharpe": 0.41,
        "alphaTrialCount": 3,
        "alphaTrialCountNote": "lower bound: only the tests recorded in this terminal are counted",
        "alphaLookaheadFlags": 0,
        "alphaLookaheadChecked": 8,
        "alphaLookaheadReruns": 16,
        "alphaFillsOutsideBar": 0,
        "alphaDetail": "ALPHA's engine, version 9; bars 2020-01-02 00:00 to 2023-12-29 00:00 "
        "(1006); costs 0.10% a side, the default",
        "alphaSplitDate": "2022-09-02",
        "alphaEarlierBars": 670,
        "alphaRecentBars": 336,
        "alphaEarlierReturnPerYearPct": 8.4,
        "alphaRecentReturnPerYearPct": -2.5,
        "alphaEarlierSharpe": 0.9,
        "alphaRecentSharpe": -0.2,
        "alphaEarlierTrades": 30,
        "alphaRecentTrades": 12,
        "alphaEarlierMaxDrawdownPct": 6.1,
        "alphaRecentMaxDrawdownPct": 9.8,
        "alphaNotes": "A note with $5 in it.",
    },
}


def r1(change: dict | None = None, **fields: object) -> dict:
    """R1 with changed fields; `change` sets readings, and a reading set to `DROP` is removed."""
    row = copy.deepcopy(R1)
    row.update(copy.deepcopy(fields))
    for key, value in (change or {}).items():
        if value == "DROP":
            row["readings"].pop(key)
        else:
            row["readings"][key] = value
    return row


def test_1_the_headline_is_six_plain_sentences() -> None:
    assert headline_lines(R1) == [
        "Last run: run 3, Backtest, AAPL 1d.",
        "Details: ALPHA's engine, version 9; bars 2020-01-02 00:00 to 2023-12-29 00:00 (1006); "
        "costs 0.10% a side, the default.",
        "Sharpe 0.84 a year, after costs of 0.10% a side.",
        "Deflated Sharpe 41%: the chance this Sharpe beats the best of 3 no-skill tries. "
        "Only the tests recorded in this terminal are counted. "
        "With more tries the chance would be lower.",
        "Trades: 42.",
        "Look-ahead: none found in 16 reruns.",
    ]


def test_2_a_line_changes_or_drops_with_its_reading() -> None:
    off = headline_lines(r1(costs={"on": False, "pct": 0.0, "from": "default", "total": 0.0}))
    assert off[2] == "Sharpe 0.84 a year, not after costs."
    suspected = headline_lines(r1({"alphaLookaheadFlags": 2}))
    assert (
        "Look-ahead suspected at 2 cut points: may read future bars; "
        "a stop or limit order inside the bar, a purchase at the same close that the rule reads, "
        "or unseeded random numbers can also cause this."
    ) in suspected
    unchecked = headline_lines(r1({"alphaLookaheadChecked": 0, "alphaLookaheadReruns": 0}))
    assert "Look-ahead: not checked." in unchecked
    fills = headline_lines(r1({"alphaFillsOutsideBar": 3}))
    assert (
        "3 fills lie outside their bar's low to high: such trades could not have happened." in fills
    )
    assert not [t for t in headline_lines(r1({"alphaLookaheadFlags": "DROP"})) if "Look-ahead" in t]
    assert not [t for t in headline_lines(r1({"alphaDetail": "DROP"})) if t.startswith("Details")]
    walk = headline_lines(r1({"alphaDeflatedSharpe": None}, kind="walkforward", timeframe=""))
    assert walk[0] == "Last run: run 3, Walk-forward, AAPL 1d."
    assert not [t for t in walk if t.startswith("Deflated")]


def test_a_walk_forward_row_reads_its_out_of_sample_sharpe_and_an_empty_row_never_raises() -> None:
    row = r1({"sharpeRatio": "DROP", "alphaOosSharpe": 1.2}, kind="walkforward", market="|")
    assert headline_lines(row)[0] == "Last run: run 3, Walk-forward, UNKNOWN."
    assert "Out-of-sample Sharpe 1.20 a year, after costs of 0.10% a side." in headline_lines(row)
    assert headline_lines({"readings": None, "costs": None}) == []


def test_3_the_split_reading_sets_the_earlier_part_beside_the_recent_part() -> None:
    table = split_table(R1)
    assert table is not None
    lines = table.split("\n")
    assert len(lines) == 7
    assert lines[0].startswith("Split reading")
    assert "Earlier part" in lines[0]
    assert "Recent part" in lines[0]
    expected = {
        "Dates": ["2020-01-02 to 2022-09-02", "2022-09-02 to 2023-12-29"],
        "Bars": ["670", "336"],
        "Return a year": ["8.4%", "-2.5%"],
        "Sharpe": ["0.90", "-0.20"],
        "Trades": ["30", "12"],
        "Worst fall": ["6.1%", "9.8%"],
    }
    for line, (label, cells) in zip(lines[1:], expected.items(), strict=True):
        assert line.startswith(label)
        assert line.split("  ")[0] == label
        assert [c.strip() for c in line.removeprefix(label).split("  ") if c.strip()] == cells
    assert split_table(r1({"alphaSplitDate": ""})) == (
        "Split reading: not computed (it needs at least 2 bars with time between them)."
    )
    assert split_table(r1({"alphaSplitDate": "DROP"})) is not None
    assert split_table(r1(kind="walkforward")) is None


HELD_PARTS = {
    "alphaHoldEarlierReturnPerYearPct": 9.0,
    "alphaHoldRecentReturnPerYearPct": 6.0,
    "alphaHoldEarlierSharpe": 0.7,
    "alphaHoldRecentSharpe": 0.5,
    "alphaHoldEarlierMaxDrawdownPct": 20.0,
    "alphaHoldRecentMaxDrawdownPct": 11.5,
}


def test_the_split_reading_ends_with_the_parts_of_holding() -> None:
    table = split_table(r1(HELD_PARTS))
    assert table is not None
    own, held = cells(table)[:7], cells(table)[7:]
    assert own == cells(split_table(R1) or "")
    assert own[0] == ["Split reading", "Earlier part", "Recent part"]
    assert held == [
        ["Holding, return a year", "9.0%", "6.0%"],
        ["Holding, Sharpe", "0.70", "0.50"],
        ["Holding, worst fall", "20.0%", "11.5%"],
    ]


HELD_AND_RANDOM = {
    "alphaReturnPerYearPct": 7.25,
    "maxDrawdownPct": 12.0,
    "alphaHoldReturnPerYearPct": 5.5,
    "alphaHoldSharpe": 0.6,
    "alphaHoldMaxDrawdownPct": 20.0,
    "alphaRandomReturnPerYearPct": 3.0,
    "alphaRandomLowPct": -1.0,
    "alphaRandomHighPct": 9.0,
    "alphaRandomBeatPct": 88.0,
}


def cells(table: str) -> list[list[str]]:
    return [[c.strip() for c in line.split("  ") if c.strip()] for line in table.split("\n")]


def test_the_compact_view_sets_holding_and_random_dates_beside_the_strategy() -> None:
    row = r1(HELD_AND_RANDOM)
    table = comparison_table(row)
    assert table is not None
    assert cells(table) == [
        ["Beside", "Strategy", "Holding", "Random dates (middle)"],
        ["Return a year", "7.2%", "5.5%", "3.0%"],
        ["Sharpe", "0.84", "0.60"],
        ["Worst fall", "12.0%", "20.0%"],
    ]
    shown = texts(idea_document("script-abcdef01", [row]))
    assert shown.index(table) < shown.index(CONFIRMATION_LINE)
    assert (
        "Random dates ran from -1.0% to 9.0% a year; the strategy beat 88% of them."
        in shown[shown.index(table) + 1]
    )


def test_a_run_with_income_says_that_the_random_dates_leave_it_out() -> None:
    said = "Both sides of this comparison leave dividends and interest out."
    assert said not in (random_line(r1(HELD_AND_RANDOM)) or "")
    for key in ("alphaDividends", "alphaCashInterest"):
        assert (random_line(r1({**HELD_AND_RANDOM, key: 0.0})) or "").endswith(said)


def test_without_random_dates_the_table_says_so_and_an_old_row_has_no_table() -> None:
    held = {k: v for k, v in HELD_AND_RANDOM.items() if "Random" not in k}
    row = r1(held)
    assert cells(comparison_table(row) or "")[1] == ["Return a year", "7.2%", "5.5%", "not defined"]
    assert random_line(row) is None
    assert comparison_table(R1) is None


def test_a_monte_carlo_row_shows_no_line_for_a_figure_it_does_not_hold() -> None:
    row = r1(HELD_AND_RANDOM, kind="montecarlo")
    for key in ("sharpeRatio", "maxDrawdownPct"):
        row["readings"].pop(key)
    table = comparison_table(row)
    assert table is not None
    assert cells(table) == [
        ["Beside", "Strategy", "Holding", "Random dates (middle)"],
        ["Return a year", "7.2%", "5.5%", "3.0%"],
    ]
    assert "not defined" not in table
    undefined = r1({**HELD_AND_RANDOM, "sharpeRatio": None, "maxDrawdownPct": None})
    assert cells(comparison_table(undefined) or "")[2:] == [
        ["Sharpe", "not defined", "0.60"],
        ["Worst fall", "not defined", "20.0%"],
    ]


def test_4_two_plain_facts_and_no_other_sentence() -> None:
    assert plain_reading(R1) == []
    assert plain_reading(r1({"netProfit": -50})) == ["Lost money after costs."]
    inside = r1({"alphaSharpeLow": -0.3, "alphaSharpeHigh": 1.2})
    assert plain_reading(inside) == ["Cannot be told apart from no edge."]
    assert plain_reading(r1({"alphaSharpeLow": 0.2, "alphaSharpeHigh": 1.5})) == []
    assert plain_reading(r1({"alphaSharpeLow": 0.0, "alphaSharpeHigh": 0.0})) == []
    poor = r1({"sharpeRatio": 0.1, "totalTrades": 12, "alphaDeflatedSharpe": 0.1})
    assert plain_reading(poor) == []
    both = r1({"netProfit": -1, "alphaSharpeLow": -1.0, "alphaSharpeHigh": 1.0})
    assert plain_reading(both) == ["Lost money after costs.", "Cannot be told apart from no edge."]


def texts(blocks: list[dict]) -> list[str]:
    return [b["text"] for b in blocks]


def test_5_the_page_of_one_run_has_both_views_and_the_footer() -> None:
    blocks = idea_document("script-abcdef01", [R1])
    shown = texts(blocks)
    assert shown[0] == "script-abcdef01"
    assert "Status: active." in shown
    assert "Last run: run 3, Backtest, AAPL 1d." in shown
    note_at = shown.index(SPLIT_NOTE)
    assert shown[note_at] == "The recent part is the last third of the bars by time."
    assert blocks[note_at + 1].get("mono") is True
    assert shown[note_at + 1].startswith("Split reading")
    assert (
        "Confirmation: the forward test on new data. Ask the assistant how the ideas you follow "
        "are doing." in shown
    )
    runs = [b["text"].split("\n") for b in blocks if b.get("mono") and b["text"].startswith("Run")]
    assert runs[0][0].startswith("Run")
    assert runs[0][1].startswith("3")
    assert "Notes: A note with ＄5 in it." in shown
    assert (
        shown[-1]
        == "Readings; no tested edge. UTC daily bars; last bar 2023-12-29; survivors only."
    )
    assert not [t for t in shown if "$" in t]
    assert not [t for t in shown if "Readings, not verdicts" in t]
    assert shown[-2] == "Ask the assistant: explain <any line of this page>."
    assert shown[-3] == "Notes: A note with ＄5 in it."


def test_the_run_table_lists_every_run_newest_first_and_marks_an_error_row() -> None:
    failed = r1(
        None,
        run_index=2,
        labels=["error"],
        readings={},
        costs={"on": None, "pct": None, "from": None, "total": None},
        bars_from=None,
        bars_to=None,
    )
    off = r1(None, run_index=1, costs={"on": False, "pct": 0.0, "from": "x", "total": 0.0})
    shown = texts(idea_document("script-abcdef01", [off, failed, R1]))
    table = next(t for t in shown if t.startswith("Run  "))
    lines = table.split("\n")
    assert lines[0].split() == [
        "Run",
        "Kind",
        "Market",
        "Bars",
        "Sharpe",
        "Deflated",
        "Trials",
        "Costs",
        "Bad",
        "data",
        "Look-ahead",
    ]
    assert [line.split()[0] for line in lines[1:]] == ["3", "2", "1"]
    assert "error" in lines[2]
    assert "2020-01-02..2023-12-29" in lines[1]
    assert "0.10%" in lines[1]
    assert " off" in lines[3]
    assert "Runs of this idea: 3 (1 with an error). Markets: AAPL 1d." in shown
    assert "Last run: run 3, Backtest, AAPL 1d." in shown


@pytest.mark.parametrize(
    ("change", "fields", "cell"),
    [
        ({"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 0}, {}, "0"),
        ({"alphaLookaheadChecked": 0, "alphaLookaheadFlags": 0}, {}, "not checked"),
        ({"alphaLookaheadChecked": "DROP", "alphaLookaheadFlags": 0}, {}, "not checked"),
        ({"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 3}, {}, "3"),
        ({"alphaLookaheadChecked": 0, "alphaLookaheadFlags": 0}, {"labels": ["error"]}, ""),
        ({"alphaLookaheadChecked": "DROP", "alphaLookaheadFlags": "DROP"}, {}, ""),
    ],
)
def test_the_table_tells_a_run_not_checked_from_a_clean_one(
    change: dict, fields: dict, cell: str
) -> None:
    shown = texts(idea_document("script-abcdef01", [r1(change, **fields)]))
    header, line = next(t for t in shown if t.startswith("Run  ")).split("\n")
    assert line[header.index("Look-ahead") :].strip() == cell


def test_only_the_newest_fifty_runs_are_in_the_table() -> None:
    rows = [r1(None, run_index=n) for n in range(1, 61)]
    table = next(t for t in texts(idea_document("script-abcdef01", rows)) if t.startswith("Run  "))
    numbers = [line.split()[0] for line in table.split("\n")[1:]]
    assert numbers[0] == "60"
    assert len(numbers) == 50


def test_an_idea_with_only_error_runs_still_has_a_page() -> None:
    failed = r1(None, labels=["error"], readings={}, bars_from=None, bars_to=None)
    shown = texts(idea_document("script-abcdef01", [failed]))
    assert "No run of this idea finished without an error." in shown
    assert shown[-1].endswith("last bar unknown; survivors only.")
    assert CONFIRMATION_LINE in shown


def test_each_note_has_a_line_and_an_empty_note_is_left_out() -> None:
    listed = texts(idea_document("script-abcdef01", [r1({"alphaNotes": ["a", "b"]})]))
    assert "Notes: a\nb" in listed
    joined = texts(idea_document("script-abcdef01", [r1({"alphaNotes": "Few; so 0.; Two."})]))
    assert "Notes: Few; so 0.\nTwo." in joined
    empty = texts(idea_document("script-abcdef01", [r1({"alphaNotes": ""})]))
    assert not [t for t in empty if t.startswith("Notes")]


def test_6_no_sentence_of_ours_grades_a_result() -> None:
    whole = re.compile(r"\b(?:" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)
    written = [*READING_LABELS.values(), SPLIT_NOTE, CONFIRMATION_LINE]
    for row in (
        R1,
        r1(
            {
                "netProfit": -5,
                "alphaSharpeLow": -1.0,
                "alphaSharpeHigh": 1.0,
                "alphaLookaheadFlags": 2,
            }
        ),
        r1({"alphaFillsOutsideBar": 3, "alphaLookaheadChecked": 0}),
        r1(kind="walkforward"),
    ):
        written += headline_lines(row) + plain_reading(row) + [footer_line(row)]
        written += [split_table(row) or ""]
        # The row's own note is data, not our words.
        written += [t for t in texts(idea_document("script-abcdef01", [row])) if "A note" not in t]
    for text in written:
        assert not whole.search(text), text
        assert "$" not in text


# The reading keys of the engine's answers that the ledger stores, as the phase 2 index lists them.
LABELLED = [
    "netProfit",
    "sharpeRatio",
    "totalTrades",
    "maxDrawdownPct",
    "profitFactor",
    "alphaBarCount",
    "alphaBarsDroppedBadClose",
    "alphaBarsDroppedClosedDay",
    "alphaBarsDroppedDuplicate",
    "alphaBarsDroppedForming",
    "alphaBarsDroppedMisplaced",
    "alphaBarsDroppedWeekend",
    "alphaBarsFrom",
    "alphaBarsPerPath",
    "alphaBarsPerYear",
    "alphaBarsTo",
    "alphaBestParams",
    "alphaCashInterest",
    "alphaCostFrom",
    "alphaCostPct",
    "alphaCostTotal",
    "alphaCostsOn",
    "alphaDataGaps",
    "alphaDataHash",
    "alphaDataJumps",
    "alphaDataSource",
    "alphaDatesReturnPerYearPct",
    "alphaDeflatedLuckOnly",
    "alphaDeflatedSharpe",
    "alphaDetail",
    "alphaDividends",
    "alphaEarlierBars",
    "alphaEarlierLooks",
    "alphaEarlierMaxDrawdownPct",
    "alphaEarlierReturnPerYearPct",
    "alphaEarlierSharpe",
    "alphaEarlierTrades",
    "alphaEngine",
    "alphaEngineVersion",
    "alphaExpectedMaxSharpe",
    "alphaFillsOutsideBar",
    "alphaFlatTrades",
    "alphaGrossLeverageMax",
    "alphaHoldEarlierMaxDrawdownPct",
    "alphaHoldEarlierReturnPerYearPct",
    "alphaHoldEarlierSharpe",
    "alphaHoldMaxDrawdownPct",
    "alphaHoldNetProfit",
    "alphaHoldOosNetProfit",
    "alphaHoldRecentMaxDrawdownPct",
    "alphaHoldRecentReturnPerYearPct",
    "alphaHoldRecentSharpe",
    "alphaHoldReturnPerYearPct",
    "alphaHoldSharpe",
    "alphaLeverageFlag",
    "alphaLookaheadChecked",
    "alphaLookaheadErrors",
    "alphaLookaheadFirstBar",
    "alphaLookaheadFlags",
    "alphaLookaheadReruns",
    "alphaMeanBlock",
    "alphaOosBars",
    "alphaOosSharpe",
    "alphaOwnDeflatedSharpe",
    "alphaOwnTrialCount",
    "alphaPboSplits",
    "alphaPermutationErrors",
    "alphaPermutationP",
    "alphaPermutationSharpe",
    "alphaPermutations",
    "alphaProbOverfit",
    "alphaProbSharpePositive",
    "alphaProfitFactorCapped",
    "alphaRandomBeatPct",
    "alphaRandomDraws",
    "alphaRandomHighPct",
    "alphaRandomLowPct",
    "alphaRandomReturnPerYearPct",
    "alphaRankedBy",
    "alphaRecentBars",
    "alphaRecentMaxDrawdownPct",
    "alphaRecentReturnPerYearPct",
    "alphaRecentSharpe",
    "alphaRecentTrades",
    "alphaResampled",
    "alphaReturnPerYearPct",
    "alphaRuinDrawdownPct",
    "alphaRunId",
    "alphaSameBarTrades",
    "alphaScriptHash",
    "alphaSharpeBasis",
    "alphaSplitDate",
    "alphaTrialCount",
    "alphaTrialCountNote",
    "alphaVariants",
    "alphaVariantsFailed",
]


def test_7_every_stored_reading_has_a_label_and_the_note_is_shown_once() -> None:
    assert [key for key in LABELLED if key not in READING_LABELS] == []
    everything = {key: 1 for key in [*LABELLED, "alphaNotes"]}
    rows = reading_rows(everything)
    assert not [label for label, _ in rows if label.startswith("Notes")]
    assert len(rows) == len(LABELLED)
    assert ["Details of the run", "1"] in rows


def test_a_reading_is_a_label_a_value_and_an_unlabelled_one_follows_by_key() -> None:
    rows = reading_rows(
        {"alphaZed": 1, "alphaProbOverfit": 0.41, "alphaCostPct": 0.1, "alphaEarlierLooks": None}
    )
    assert rows == [
        ["Cost per side, percent of traded value", "0.10%"],
        ["Earlier tests counted on this market", "not defined"],
        ["Probability that the best variant is overfitted", "41%"],
        ["alphaZed", "1"],
    ]


def test_values_are_shown_by_their_kind() -> None:
    assert format_value("totalTrades", 42) == "42"
    assert format_value("sharpeRatio", 0.836) == "0.84"
    assert format_value("alphaDeflatedSharpe", 0.41) == "41%"
    assert format_value("alphaProbSharpePositive", 1) == "100%"
    assert format_value("maxDrawdownPct", 12.345) == "12.35%"
    assert format_value("alphaExpectedMaxSharpe", 0.01234) == "0.0123"
    assert format_value("alphaPermutationP", 1 / 1001) == "0.001"
    assert format_value("alphaSplitDate", "2022-09-02") == "2022-09-02"
    assert format_value("x", True) == "yes"
    assert format_value("x", False) == "no"
    assert day(None) == ""
    assert day(1577923200) == "2020-01-02"


def test_8_ideas_are_scripts_in_the_order_of_their_first_run() -> None:
    rows = [
        {"source": "engine", "kind": "run", "script_hash": "a" * 16},
        {"source": "engine", "kind": "montecarlo", "script_hash": "b" * 16},
        {"source": "engine", "kind": "walkforward", "script_hash": "a" * 16},
        {"source": "other", "kind": "run", "script_hash": "c" * 16},
        {"source": "engine", "kind": "sweep", "script_hash": "d" * 16},
    ]
    ideas = group_ideas(rows)
    assert {name: len(found) for name, found in ideas.items()} == {
        "script-aaaaaaaa": 2,
        "script-bbbbbbbb": 1,
    }
    assert list(ideas) == ["script-aaaaaaaa", "script-bbbbbbbb"]


def test_an_idea_is_named_by_its_name_or_its_script_and_a_page_says_what_it_is() -> None:
    assert idea_of({"idea": "momentum", "script_hash": "ab" * 8}) == "momentum"
    assert idea_of({"idea": "", "script_hash": "abcdef0123456789"}) == "script-abcdef01"
    assert idea_of({}) == "script-unknown"
    row = {**R1, "recorded_at": "2026-12-09T14:35:59+00:00"}
    # This run stored no script.
    assert page_name("script-abcdef01", [row]) == "AAPL 1d: script abcdef01 (2026-12-09)"
    assert page_name("script-abcdef01", [row], 2) == (
        "AAPL 1d: script abcdef01 (2026-12-09, page 2)"
    )
    assert page_name("momentum", [row]) == "momentum report"


@pytest.mark.parametrize(
    ("script", "name"),
    [
        ("# run: STONE 1d\n\n# Buy a dip\ntrades = []  # none", "STONE 1d: Buy a dip"),
        ("import math\n#\n# -----\n  ## Second try\n", "STONE 1d: Second try"),
        (
            "# Buy after three red days in an uptrend\ntrades = []",
            "STONE 1d: Buy after three red days in...",
        ),
        ("# run: STONE 1d\ntrades = []", "STONE 1d: script abcdef01"),
        ("trades = []", "STONE 1d: script abcdef01"),
    ],
)
def test_a_page_is_named_by_its_market_and_the_first_comment_of_its_script(
    script: str, name: str
) -> None:
    row = {
        "market": "STONE|1d",
        "recorded_at": "2026-12-09T14:35:59+00:00",
        "script_sha256": store_script(script),
    }
    assert len(name) <= 40
    assert page_name("script-abcdef01", [row]) == f"{name} (2026-12-09)"
    assert page_name("script-abcdef01", [row], 2) == f"{name} (2026-12-09, page 2)"


# --- over HTTP, against the real terminal in process ---------------------------------------------

S1 = '# run: AAPL 1d\ntrades = [{"entry_i": 2, "exit_i": 5}]'
S2 = '# run: AAPL 1d\ntrades = [{"entry_i": 3, "exit_i": 6}]'


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def listed(api: TerminalApi) -> list[dict]:
    return sorted(api.get("/api/notebooks"), key=lambda page: page["name"])


@pytest.fixture
def two_ideas(f10) -> tuple[str, str]:
    """Two runs of one pinned script and one of another; returns the two idea names."""
    engine = AlphaEngine()
    engine.run(S1, f10(), "AAPL", "1d")
    engine.run(S1, f10(), "AAPL", "1d")
    engine.run(S2, f10(), "AAPL", "1d")
    first, second = group_ideas(read_rows())
    return first, second


def expected_blocks(idea: str) -> list[dict]:
    return idea_document(idea, group_ideas(read_rows())[idea])


def test_9_a_page_is_written_for_each_idea(api: TerminalApi, two_ideas: tuple[str, str]) -> None:
    receipts = write_reports(api)
    assert [r.action for r in receipts] == ["written", "written"]
    pages = listed(api)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    assert {p["folder"] for p in pages} == {"ALPHA reports"}
    assert [p["name"] for p in pages] == sorted(
        f"AAPL 1d: {idea.replace('-', ' ')} ({today})" for idea in two_ideas
    )
    for receipt in receipts:
        assert api.get(f"/api/notebooks/{receipt.page_id}")["blocks"] == expected_blocks(
            receipt.idea
        )


def count_puts(api: TerminalApi, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    puts: list[str] = []
    real_put = api.put
    monkeypatch.setattr(
        api, "put", lambda path, *a, **k: (puts.append(path), real_put(path, *a, **k))[1]
    )
    return puts


def test_10_a_second_write_changes_nothing(
    api: TerminalApi, two_ideas: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_reports(api)
    puts = count_puts(api, monkeypatch)
    again = write_reports(api)
    assert [r.action for r in again] == ["unchanged", "unchanged"]
    assert len(listed(api)) == 2
    assert puts == []


def test_11_a_new_run_updates_the_same_page(
    api: TerminalApi, two_ideas: tuple[str, str], f10
) -> None:
    first = write_reports(api)
    AlphaEngine().run(S1, f10(), "AAPL", "1d")
    second = write_reports(api)
    assert [r.action for r in second] == ["updated", "unchanged"]
    assert second[0].page_id == first[0].page_id
    assert len(listed(api)) == 2
    assert api.get(f"/api/notebooks/{first[0].page_id}")["blocks"] == expected_blocks(two_ideas[0])


OLD_NAME = "script-042bda97 report (AAPL 1d, first run 2026-12-01)"


def with_an_old_name(api: TerminalApi, state: Path, idea: str) -> dict:
    """Our page of `idea` as an earlier version of ours left it; the page."""
    (receipt,) = write_reports(api, idea=idea)
    page = api.get(f"/api/notebooks/{receipt.page_id}")
    api.put(f"/api/notebooks/{receipt.page_id}", {**page, "name": OLD_NAME})
    path = state / "reports" / "index.json"
    index = json.loads(path.read_text())
    index[idea][-1]["name"] = OLD_NAME
    path.write_text(json.dumps(index))
    return api.get(f"/api/notebooks/{receipt.page_id}")


def test_a_page_with_an_old_name_gets_the_new_one_and_keeps_its_id(
    api: TerminalApi, state: Path, two_ideas: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    idea = two_ideas[0]
    old = with_an_old_name(api, state, idea)
    (receipt,) = write_reports(api, idea=idea)
    assert (receipt.action, receipt.page_id) == ("updated", old["id"])
    (page,) = listed(api)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    assert page["name"] == receipt.name == f"AAPL 1d: {idea.replace('-', ' ')} ({today})"
    assert api.get(f"/api/notebooks/{old['id']}")["blocks"] == old["blocks"]
    puts = count_puts(api, monkeypatch)
    assert write_reports(api, idea=idea)[0].action == "unchanged"
    assert puts == []


@pytest.mark.parametrize("change", ["blocks", "name"])
def test_a_page_with_an_old_name_that_the_owner_changed_keeps_it(
    api: TerminalApi, state: Path, two_ideas: tuple[str, str], change: str
) -> None:
    idea = two_ideas[0]
    page = with_an_old_name(api, state, idea)
    page = {**page, **{"blocks": {"blocks": page["blocks"][1:]}, "name": {"name": "Mine"}}[change]}
    api.put(f"/api/notebooks/{page['id']}", page)
    assert write_reports(api, idea=idea)[0].action == "unchanged"
    (kept,) = listed(api)
    assert (kept["id"], kept["name"]) == (page["id"], page["name"])


def test_a_new_run_keeps_the_name_the_owner_gave_the_page(
    api: TerminalApi, two_ideas: tuple[str, str], f10
) -> None:
    first = write_reports(api, idea=two_ideas[0])[0]
    page = api.get(f"/api/notebooks/{first.page_id}")
    api.put(f"/api/notebooks/{first.page_id}", {**page, "name": "Mine"})
    for _ in range(2):
        AlphaEngine().run(S1, f10(), "T", "1d")
        receipt = write_reports(api, idea=two_ideas[0])[0]
        assert (receipt.action, receipt.page_id, receipt.name) == ("updated", first.page_id, "Mine")
        assert [p["name"] for p in listed(api)] == ["Mine"]


def test_12_a_page_the_owner_wrote_on_is_never_touched(
    api: TerminalApi, client: TestClient, two_ideas: tuple[str, str], f10
) -> None:
    first = write_reports(api)[0]
    doc = api.get(f"/api/notebooks/{first.page_id}")
    doc["blocks"] = [*doc["blocks"], {"id": "mine", "type": "text", "x": 0, "y": 0, "w": 9, "h": 9}]
    doc["blocks"][-1].update(text="my idea", size=16)
    api.put(f"/api/notebooks/{first.page_id}", doc)
    left = client.get(f"/api/notebooks/{first.page_id}").content
    AlphaEngine().run(S1, f10(), "AAPL", "1d")
    receipts = write_reports(api)
    assert [r.action for r in receipts] == ["written", "unchanged"]
    assert receipts[0].page_id != first.page_id
    assert receipts[0].name is not None
    assert receipts[0].name.startswith("AAPL 1d: script ")
    assert receipts[0].name.endswith(", page 2)")
    assert client.get(f"/api/notebooks/{first.page_id}").content == left
    assert len(listed(api)) == 3
    # The next write follows the new page, not the owner's.
    AlphaEngine().run(S1, f10(), "AAPL", "1d")
    assert [r.action for r in write_reports(api)] == ["updated", "unchanged"]
    assert len(listed(api)) == 3


def test_13_a_deleted_page_is_written_again_as_a_new_page(
    api: TerminalApi, client: TestClient, two_ideas: tuple[str, str], f10
) -> None:
    first = write_reports(api)[0]
    assert client.delete(f"/api/notebooks/{first.page_id}").status_code < 300
    AlphaEngine().run(S1, f10(), "AAPL", "1d")
    receipts = write_reports(api)
    assert [r.action for r in receipts] == ["written", "unchanged"]
    assert receipts[0].page_id != first.page_id
    assert len(listed(api)) == 2


def test_14_two_writers_at_once_make_one_page_per_idea(
    api: TerminalApi, two_ideas: tuple[str, str], state: Path
) -> None:
    results: list[list] = []
    failures: list[BaseException] = []

    def work() -> None:
        try:
            results.append(write_reports(api))
        except Exception as error:  # noqa: BLE001 - shown by the assertion below
            failures.append(error)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert failures == []
    assert len(listed(api)) == 2
    index = json.loads((state / "reports" / "index.json").read_text())
    assert sorted(index) == sorted(two_ideas)
    assert [len(entries) for entries in index.values()] == [1, 1]


def test_only_the_named_idea_is_written(api: TerminalApi, two_ideas: tuple[str, str]) -> None:
    receipts = write_reports(api, idea=two_ideas[1])
    assert [(r.idea, r.action) for r in receipts] == [(two_ideas[1], "written")]
    assert len(listed(api)) == 1


def test_15_an_unknown_idea_is_one_plain_sentence(api: TerminalApi) -> None:
    with pytest.raises(ReportError, match=r"^No idea named nope in the run ledger\.$"):
        write_reports(api, idea="nope")


def test_no_runs_write_nothing_and_ask_the_terminal_nothing() -> None:
    class Silent(TerminalApi):
        def _send(self, *a, **k):  # type: ignore[no-untyped-def]
            raise AssertionError("the terminal was asked")

    assert write_reports(Silent(client=httpx.Client())) == []


def one_row() -> None:
    append_row({**R1, "recorded_at": "x"})


def test_16_the_command_says_when_the_terminal_does_not_answer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    one_row()
    assert main(["report", "--url", "http://127.0.0.1:9"]) == 1
    assert "does not answer" in capsys.readouterr().err


def test_17_a_damaged_ledger_is_one_sentence_and_no_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    assert main(["report"]) == 1
    err = capsys.readouterr().err
    assert "is damaged at line 1" in err
    assert err.count("\n") == 1
    assert "Traceback" not in err


def test_the_command_counts_new_updated_and_unchanged_pages(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], f10
) -> None:
    from alpha_terminal import cli

    app = build_app()
    monkeypatch.setattr(
        cli,
        "TerminalApi",
        lambda url: TerminalApi(client=TestClient(app, base_url="http://127.0.0.1")),
    )
    assert main(["report"]) == 0
    assert capsys.readouterr().out == "No runs in the ledger yet.\n"
    AlphaEngine().run(S1, f10(), "AAPL", "1d")
    AlphaEngine().run(S2, f10(), "AAPL", "1d")
    assert main(["report"]) == 0
    assert capsys.readouterr().out == (
        "Report pages: 2 new, 0 updated, 0 unchanged. Open Workspace, Notebook.\n"
    )
    AlphaEngine().run(S2, f10(), "AAPL", "1d")
    assert main(["report", "--idea", group_ideas(read_rows()).popitem()[0]]) == 0
    assert capsys.readouterr().out == (
        "Report pages: 0 new, 1 updated, 0 unchanged. Open Workspace, Notebook.\n"
    )
    assert main(["report", "--idea", "nope"]) == 1
    assert capsys.readouterr().err == "No idea named nope in the run ledger.\n"


def test_a_held_lock_is_one_plain_sentence(
    api: TerminalApi, two_ideas: tuple[str, str], monkeypatch: pytest.MonkeyPatch, state: Path
) -> None:
    import filelock
    from alpha_terminal.reports import write

    monkeypatch.setattr(write, "LOCK_TIMEOUT", 0.2)
    with filelock.FileLock(str(state / "reports" / "index.json.lock")):
        pass  # creates the folder's lock file
    holder = filelock.FileLock(str(state / "reports" / "index.json.lock"))
    with holder, pytest.raises(ReportError, match="index.json.lock is held by another program"):
        write_reports(api)


def test_a_damaged_index_is_one_plain_sentence(
    api: TerminalApi, two_ideas: tuple[str, str], state: Path
) -> None:
    (state / "reports").mkdir(parents=True)
    (state / "reports" / "index.json").write_text("{not json")
    with pytest.raises(ReportError, match="report index .* cannot be used"):
        write_reports(api)
    assert listed(api) == []


# --- the scan ------------------------------------------------------------------------------------

NOW = datetime(2026, 12, 8, 0, 30, tzinfo=UTC)


def scan_terminal(client: TestClient) -> TerminalApi:
    """A terminal that answers candles itself and everything else through the real app."""
    days = pd.bdate_range(end="2026-12-07", periods=320)
    rows = [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/candles":
            return httpx.Response(200, json={"candles": rows})
        real = client.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content,
            headers={
                k: v for k, v in request.headers.items() if k not in ("host", "content-length")
            },
        )
        return httpx.Response(real.status_code, content=real.content, headers=real.headers)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=http)


def run_scan(client: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        universe_module, "default_markets", lambda: [Market("AAA", "stock"), Market("BBB", "stock")]
    )
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    api = scan_terminal(client)
    return api, scan(api, now=NOW, state=state, pacer=pacer, brief=False)


def test_a_scan_writes_the_report_pages_after_the_runs_table(
    client: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch, two_ideas: tuple[str, str]
) -> None:
    api, report = run_scan(client, state, monkeypatch)
    # Both ideas ran on AAPL, so its research page is the third page.
    folders = sorted(page["folder"] for page in listed(api))
    assert folders == ["ALPHA reports", "ALPHA reports", "ALPHA research"]
    assert not [text for text in report.unwritten if "Report pages" in text]


def test_a_scan_says_in_one_sentence_when_the_pages_cannot_be_written(
    client: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(api: TerminalApi) -> None:
        raise ReportError("The report index is broken.")

    monkeypatch.setattr(scan_module, "write_reports", refuse)
    _, report = run_scan(client, state, monkeypatch)
    assert report.unwritten[-1] == "Report pages: not written. The report index is broken."
    assert len([text for text in report.unwritten if "Report pages" in text]) == 1


# --- the Sharpe range and the checks of the deep view ---------------------------------------------

CHECKS_MISSING = "Checks: not computed (this run's stored result is missing or damaged)."
BREAK_EVEN_OFF = "Break-even cost: not computed (costs off, or no profit before costs)."


def drawn_texts(blocks: list[dict]) -> list[str]:
    """Every line of the page; the equity line has no text."""
    return [line for b in blocks for line in b.get("text", "").split("\n")]


def stored_run_rows(f10) -> list[dict]:
    AlphaEngine().run(
        '# run: AAPL 1d\ntrades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8}]',
        f10(),
        "T",
        "1d",
    )
    return list(group_ideas(read_rows()).values())[0]


def test_the_range_line_follows_the_sharpe_line_and_drops_with_a_zero_range() -> None:
    lines = headline_lines(r1({"alphaSharpeLow": 0.1234, "alphaSharpeHigh": 1.5}))
    at = next(i for i, t in enumerate(lines) if t.startswith("Sharpe 0.84"))
    assert lines[at + 1] == (
        "Sharpe range: 0.12 to 1.50 a year. This is a 95% range, made by drawing the days of "
        "this test again many times, in blocks."
    )
    old, new = (dict.fromkeys(("alphaSharpeLow", "alphaSharpeHigh"), v) for v in (0.0, None))
    for change in (old, new, {}):
        assert not [t for t in headline_lines(r1(change)) if t.startswith("Sharpe range")]


def test_14_a_run_without_a_stored_result_says_so_in_one_line(f10) -> None:
    rows = stored_run_rows(f10)
    rows[0]["result_sha256"] = None
    shown = drawn_texts(idea_document("idea", rows))
    assert CHECKS_MISSING in shown
    assert not [t for t in shown if t.startswith("Trade streaks")]
    rows[0]["result_sha256"] = "0" * 64  # a hash with no file
    assert CHECKS_MISSING in drawn_texts(idea_document("idea", rows))


def test_19_the_range_decides_the_second_plain_fact(f10) -> None:
    row = stored_run_rows(f10)[0]
    row["readings"].update({"alphaSharpeLow": -0.2, "alphaSharpeHigh": 0.9})
    lost = ["Lost money after costs."] if row["readings"]["netProfit"] < 0 else []
    assert plain_reading(row) == [*lost, "Cannot be told apart from no edge."]


def test_21_a_row_without_net_profit_has_a_break_even_line_and_no_error(f10) -> None:
    rows = stored_run_rows(f10)
    rows[0]["kind"] = "montecarlo"
    rows[0]["readings"].pop("netProfit")
    shown = drawn_texts(idea_document("idea", rows))
    assert BREAK_EVEN_OFF in shown
    assert any(t.startswith("Trade streaks:") for t in shown)
    rows[0]["costs"]["total"] = None
    assert BREAK_EVEN_OFF in drawn_texts(idea_document("idea", rows))


def test_the_checks_say_what_the_stored_result_holds(f10) -> None:
    from alpha_terminal.engine import run_store

    pnls = [10, -2, 3, 1, 8, -4, 2, 2, 1, 3, 6]
    trades = [
        {"entry_ts": 0, "exit_ts": 1, "direction": "long", "pnl": p, "pnl_pct": 0.0, "bars_held": 1}
        for p in pnls
    ]
    returns = [0.01, -0.004, 0.012, 0.0, 0.006, -0.002, 0.009, 0.003] * 10
    row = stored_run_rows(f10)[0]
    row["result_sha256"] = run_store.store_result(
        {"ts": [], "returns": returns, "trades": trades, "capital": 1000.0, "bars_per_year": 252.0}
    )
    row["bar_count"] = 81
    row["costs"].update({"pct": 0.1, "total": 50.0})
    row["readings"]["netProfit"] = 100.0
    shown = drawn_texts(idea_document("idea", [row]))
    assert (
        "Profit concentration: the best 2 of 11 trades made 60% of the net profit; "
        "without the single best trade the net would be 20." in shown
    )
    earning = {**row, "readings": {**row["readings"], "alphaCashInterest": 70.0}}
    assert (
        "Profit concentration: the best 2 of 11 trades made 60% of the trades' profit; "
        "without the single best trade that profit would be 20."
        in drawn_texts(idea_document("idea", [earning]))
    )
    assert (
        "Break-even cost: above about 0.30% a side, this run's profit would be gone "
        "(costs taken to scale with the rate)." in shown
    )
    track = next(t for t in shown if t.startswith("Track record needed: about"))
    assert track.endswith("This run has 81 bars.")
    assert any(t.startswith("Trade streaks: ") and "runs of wins and losses" in t for t in shown)


def test_a_range_that_rounds_to_zero_has_no_minus() -> None:
    def said(low: float) -> tuple[str, list[str]]:
        row = r1({"alphaSharpeLow": low, "alphaSharpeHigh": 0.98})
        return next(t for t in headline_lines(row) if t.startswith("Sharpe range")), (
            plain_reading(row)
        )

    line, facts = said(-0.0012)
    assert line.startswith("Sharpe range: 0.00 to 0.98 a year.")
    assert facts == ["Cannot be told apart from no edge."]  # by the full number
    assert said(-0.012)[0].startswith("Sharpe range: -0.01 to 0.98 a year.")


def test_the_count_of_tries_says_which_way_it_errs() -> None:
    row = r1({"alphaSharpeLow": 0.1234, "alphaSharpeHigh": 1.5})
    page = "\n".join(drawn_texts(idea_document("idea", [row])))
    assert "bootstrap" not in page
    assert "ower bound" not in page
    other = headline_lines(r1({"alphaTrialCountNote": "Something else"}))
    assert next(t for t in other if t.startswith("Deflated")).endswith(" Something else.")


def test_tries_that_differ_more_than_luck_are_not_called_no_skill() -> None:
    note = (
        "Your tries on this market differ more than luck alone makes them, so the deflated Sharpe "
        "is too strict here. Against the best of 3 tries that differ by luck alone, the chance is "
        "over 99%."
    )
    row = r1({"alphaDeflatedLuckOnly": 0.999, "alphaNotes": f"A first note.; {note}; A last one."})
    (said,) = [line for line in headline_lines(row) if line.startswith("Deflated")]
    assert said.startswith(
        "Deflated Sharpe 41%: the chance this Sharpe beats the best of 3 tries that differ as "
        f"much as yours. {note} "
    )
    page = "\n".join(drawn_texts(idea_document("idea", [row])))
    assert said in page and "no-skill tries." not in page
    label = "Chance the Sharpe beats the best of tries that differ by luck alone"
    assert [label, "100%"] in reading_rows(row["readings"])
    older = "\n".join(drawn_texts(idea_document("idea", [R1])))
    assert "beats the best of 3 no-skill tries." in older and label not in older


def test_the_streaks_line_follows_p() -> None:
    from alpha_terminal.engine.checks import trade_streaks

    in_turn = streaks_line(trade_streaks([1, -1] * 5))
    assert in_turn == (
        "Trade streaks: 10 runs of wins and losses, against 6.0 expected by chance (p 0.01): "
        "of 100 random orders of these trades, about 1 are at least this far from the expected "
        "number. Fewer runs than expected mean clumps, more mean that wins and losses take turns."
    )
    pairs = streaks_line(trade_streaks([1, 1, -1, -1] * 10))
    assert "20 runs of wins and losses, against 21.0 expected by chance (p 0.75)" in pairs
    assert "about 75 are" in pairs
    # A trade that made exactly 0 is no win and no loss.
    assert streaks_line(trade_streaks([1, 0.0, -1] * 5)) == in_turn
    for p, share in ((0.95, "about 95 are"), (0.005, "about 1 are"), (0.001, "fewer than 1 are")):
        line = streaks_line({"runs": 178, "expected": 178.6, "p": p})
        assert share in line
        assert "more than chance would give" not in line


def held_and_empty(pnls: list[float]) -> list[dict]:
    """Trades that use the whole account, each followed by one that opens inside it with nothing."""
    trades, booked = [], 1000.0
    for k, pnl in enumerate(pnls):
        shared = {"direction": "long", "bars_held": 5, "entry_price": 100.0}
        size = {"qty": booked / 100, "pnl": pnl, "pnl_pct": pnl / booked * 100}
        trades.append({**shared, **size, "entry_ts": 10 * k, "exit_ts": 10 * k + 5})
        empty = {"qty": 0.0, "pnl": 0.0, "pnl_pct": 0.0}
        trades.append({**shared, **empty, "entry_ts": 10 * k + 2, "exit_ts": 10 * k + 7})
        booked += pnl
    return trades


def checks_of(f10, trades: list[dict]) -> list[str]:
    from alpha_terminal.engine import run_store

    returns = [0.01, -0.004, 0.012, 0.0, 0.006, -0.002, 0.009, 0.003] * 10
    row = stored_run_rows(f10)[0]
    row["result_sha256"] = run_store.store_result(
        {"ts": [], "returns": returns, "trades": trades, "capital": 1000.0, "bars_per_year": 252.0}
    )
    return drawn_texts(idea_document("idea", [row]))


def test_trades_without_money_are_left_out_of_the_checks(f10) -> None:
    shown = checks_of(f10, held_and_empty([20.0, -10.0] * 5))
    at = next(i for i, t in enumerate(shown) if t.startswith("Trade streaks: "))
    assert shown[at].startswith("Trade streaks: 10 runs of wins and losses, against 6.0 expected")
    assert shown[at + 1].startswith("Profit concentration: the best 1 of 10 trades")
    assert shown[at + 2] == "10 trades held no money and are left out here."
    alone = held_and_empty([20.0, -10.0] * 5)[:2] + held_and_empty([20.0, -10.0] * 5)[2::2]
    assert "1 trade held no money and is left out here." in checks_of(f10, alone)


def test_the_best_tenth_is_a_tenth_of_the_trades_with_money(f10) -> None:
    trades = held_and_empty([10, -2, 3, 1, 8, -4, 2, 2, 1, 3, 6])
    shown = checks_of(f10, trades[:-1])
    assert any("the best 2 of 11 trades made 60%" in t for t in shown)
    assert "10 trades held no money and are left out here." in shown
    assert not [t for t in checks_of(f10, trades[::2]) if "held no money" in t]


def test_the_count_of_trades_says_how_many_made_nothing() -> None:
    assert "Trades: 11." in headline_lines(r1({"totalTrades": 11, "alphaFlatTrades": 0}))
    assert "Trades: 255, 170 of them without a gain or a loss." in headline_lines(
        r1({"totalTrades": 255, "alphaFlatTrades": 170})
    )
