"""The one Sharpe of a ledger row, in each list that shows it.

A ranking is read by the Sharpe of its top third less all markets: the top third's own Sharpe is
high in any rising market. The rows are made up, with the two figures far apart.
"""

from __future__ import annotations

import pytest
from alpha_terminal.engine.ledger import append_row, main_sharpe
from alpha_terminal.engine.runs_table import runs_frame, tested_ideas
from alpha_terminal.ideas.know_parts import figure
from alpha_terminal.ideas.memory import note_lesson
from alpha_terminal.ideas.story_records import result_line
from alpha_terminal.reports.market_pages import market_document
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import headline_lines

pytestmark = pytest.mark.usefixtures("state")

PANEL = "PANEL:stock|1d"


def row(kind: str, market: str, **readings: float | None) -> dict:
    return append_row(
        {
            "kind": kind,
            "market": market,
            "script_hash": "ab12cd34ee",
            "bars_from": 1577836800,
            "bars_to": 1672444800,
            "bar_count": 700,
            "costs": {"on": True, "pct": 0.1},
            "variants": 1,
            "readings": readings,
            "labels": [],
        }
    )


def ranking(less_all: float | None) -> dict:
    return row("panel", PANEL, sharpeRatio=1.51, alphaPanelSpreadSharpe=less_all)


def page_text(blocks: list[dict]) -> str:
    return "\n".join(block.get("text", "") for block in blocks)


def test_a_ranking_is_read_less_all_markets_in_every_list() -> None:
    one = ranking(-1.18)
    assert main_sharpe(one) == (-1.18, "Sharpe less all markets")
    shown = [
        tested_ideas(),
        result_line(one),
        figure(one),
        headline_lines(one)[1],
        note_lesson("Luck.", runs=[1]),
    ]
    assert shown[0].endswith("| Sharpe less all markets -1.18, 0.10% a side")
    assert shown[1] == "Sharpe less all markets -1.18, commission 0.10% a side."
    assert shown[2] == "Sharpe less all markets -1.18 a year, 0.10% a side"
    assert shown[3] == "Sharpe less all markets -1.18 a year, after costs of 0.10% a side."
    assert "run 1 (Sharpe less all markets -1.18, 0.10% a side)" in shown[4]
    assert "1.51" not in " ".join(shown)
    assert runs_frame([one])["sharpe"].tolist() == [-1.18]
    assert " -1.18 " in page_text(market_document("PANEL:stock", [], [one]))
    (runs,) = [
        line for line in page_text(idea_document("x", [one])).splitlines() if line.startswith("1 ")
    ]
    assert " -1.18 " in runs and "1.51" not in runs


def test_a_ranking_with_no_edge_reads_zero_and_not_the_other_figure() -> None:
    one = ranking(0.0)
    assert "Sharpe less all markets 0.00" in tested_ideas()
    assert result_line(one).startswith("Sharpe less all markets 0.00,")
    assert runs_frame([one])["sharpe"].tolist() == [0.0]


def test_a_ranking_without_the_figure_has_no_sharpe() -> None:
    one = ranking(None)
    assert tested_ideas().endswith("| no Sharpe")
    shown = [result_line(one), figure(one), *headline_lines(one), note_lesson("A.", runs=[1])]
    assert "Sharpe" not in " ".join(shown)
    assert runs_frame([one])["sharpe"].isna().all()


@pytest.mark.parametrize(
    ("kind", "readings", "value", "name", "listed"),
    [
        ("run", {"sharpeRatio": 0.8}, "0.80", "Sharpe", "Sharpe"),
        ("walkforward", {"alphaOosSharpe": 0.3}, "0.30", "Out-of-sample Sharpe", "Sharpe"),
    ],
)
def test_a_backtest_and_a_walk_forward_read_as_before(
    kind: str, readings: dict, value: str, name: str, listed: str
) -> None:
    one = row(kind, "GLD|1d", **readings)
    assert main_sharpe(one) == (float(value), name)
    assert tested_ideas().endswith(f"| {listed} {value}, 0.10% a side")
    assert result_line(one) == f"{name} {value}, commission 0.10% a side."
    assert figure(one) == f"{name.replace('Out', 'out')} {value} a year, 0.10% a side"
    assert f"{name} {value} a year, after costs of 0.10% a side." in headline_lines(one)
    assert f"run 1 (Sharpe {value}, 0.10% a side)" in note_lesson("A.", runs=[1])
    assert runs_frame([one])["sharpe"].tolist() == [float(value)]
    for page in (market_document("GLD", [], [one]), idea_document("x", [one])):
        assert f" {value} " in page_text(page)
