"""Pictures of a setup: every match as a small candle chart on a Notebook page.

The market is made by hand. Each match bar falls from 100 to 90 or lower, further than the match
before it, so a chart shows by itself whether the marked bar is the match: it has the tallest body.
Each page is written and read back through the app's own notebook routes, and each chart is measured
from the SVG it holds.
"""

from __future__ import annotations

import base64
import json
import pkgutil
import re
from datetime import UTC, datetime
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import SetupLabError, setup_lab, show_setup
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

DAY = 86400
START = 1577836800  # 2020-01-01
SVG = "{http://www.w3.org/2000/svg}"
DATA = "data:image/svg+xml;base64,"
TWENTY = [60 + 30 * i for i in range(20)]
PAGE = "Setup: pullback on SPY"


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger and the page index of each test are its own."""


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def market(matches: list[int], count: int = 700) -> pd.DataFrame:
    """Flat at 100. The bar after match k opens at 101 + k; 20 bars after it, k - 10% is gained."""
    prices = np.tile([100.0, 101.0, 99.0, 100.5], (count, 1))
    for k, p in enumerate(matches):
        prices[p] = (100, 101, 89 - k / 2, 90 - k / 2)
        if p + 1 < count:
            prices[p + 1] = (101 + k, 104 + k, 99, 103 + k)
        if p + 20 < count:
            last = (101 + k) * (0.9 + 0.01 * k)
            prices[p + 20] = (last, max(last, 101), min(last, 99), last)
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"])
    frame.insert(0, "ts", START + np.arange(count) * DAY)
    return frame.assign(volume=1000.0)


def show(api: TerminalApi, matches: list[int], count: int = 700, **options) -> str:
    asked = {"symbol": "SPY", "warmup": 0, "name": "pullback", "commission_pct": 0} | options
    rule = asked.pop("rule", lambda df: pd.Series(df.index.isin(matches)))
    return show_setup(market(matches, count), rule, api=api, **asked)


def pages(api: TerminalApi) -> dict[str, dict]:
    return {p["name"]: api.get(f"/api/notebooks/{p['id']}") for p in api.get("/api/notebooks")}


def charts(page: dict) -> list[ElementTree.Element]:
    images = [block for block in page["blocks"] if block["type"] == "image"]
    assert all(block["src"].startswith(DATA) for block in images)
    return [
        ElementTree.fromstring(base64.b64decode(block["src"].removeprefix(DATA)))
        for block in images
    ]


def words(chart: ElementTree.Element) -> str:
    return " | ".join(text.text or "" for text in chart.iter(f"{SVG}text"))


def texts(page: dict) -> list[str]:
    return [block["text"] for block in page["blocks"] if block["type"] == "text"]


def parts(chart: ElementTree.Element, kind: str) -> list[dict[str, float]]:
    return [
        {key: float(node.get(key)) for key in ("x", "y", "width", "height", "y1") if node.get(key)}
        for node in chart.iter()
        if node.get("class") == kind
    ]


def date(bar: int) -> str:
    return datetime.fromtimestamp(START + bar * DAY, UTC).strftime("%Y-%m-%d")


def middle(box: dict[str, float]) -> float:
    return box["x"] + box["width"] / 2


def test_twenty_matches_give_the_newest_twelve_the_three_best_and_the_three_worst(api) -> None:
    said = show(api, TWENTY)
    assert f"Open Workspace, Notebook, {PAGE}." in said
    page = pages(api)[PAGE]
    assert page["folder"] == "ALPHA reports"
    drawn = charts(page)
    # Match k returns k - 10 percent over 20 bars, so the last ones are the best.
    wanted = [*reversed(TWENTY[8:]), *reversed(TWENTY[17:]), *TWENTY[:3]]
    assert len(drawn) == 18
    assert [date(bar) in words(chart) for bar, chart in zip(wanted, drawn, strict=True)] == [
        True
    ] * 18
    assert "20 bars: +9.00%" in words(drawn[12])
    assert "20 bars: -10.00%" in words(drawn[15])
    assert "not after costs" in words(drawn[0])
    assert len(json.dumps(page).encode()) < 2_000_000


def test_the_marked_bar_is_the_match_and_the_line_is_the_next_open(api) -> None:
    show(api, TWENTY)
    for k, chart in zip(range(19, 7, -1), charts(pages(api)[PAGE])[:12], strict=True):
        bodies, (mark,), (entry,) = (parts(chart, kind) for kind in ("body", "match", "entry"))
        assert len(bodies) == 61
        # An earlier match can be in the same chart, and it fell less.
        tallest = max(range(61), key=lambda i: bodies[i]["height"])
        assert tallest == 40
        assert middle(mark) == pytest.approx(middle(bodies[40]), abs=0.1)
        # The next bar rose, so its open is the lower edge of its body.
        assert entry["y1"] == pytest.approx(bodies[41]["y"] + bodies[41]["height"], abs=0.11)
        assert f"entry: {101 + k}, the next open" in words(chart)
        (after,) = parts(chart, "after")
        assert middle(bodies[40]) < after["x"] < middle(bodies[41])
        assert "after the match" in words(chart)


def test_each_chart_stands_alone_on_the_page(api) -> None:
    show(api, TWENTY)
    blocks = pages(api)[PAGE]["blocks"]
    assert len({block["id"] for block in blocks}) == len(blocks)
    for i, a in enumerate(blocks):
        for b in blocks[i + 1 :]:
            apart_x = a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"]
            assert apart_x or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"]


def test_the_page_starts_with_the_lines_and_the_tables_of_a_saved_setup(api) -> None:
    said = show(api, TWENTY)
    title, *shown = texts(pages(api)[PAGE])
    assert title == PAGE
    assert shown[0].startswith("Setup Lab: SPY daily bars 2020-01-01 to ")
    assert "survivors only" in shown[0]
    assert shown[1].startswith("Matches: 20 bars met the rule; 20 separate matches")
    assert shown[2] == "Entry: next bar's open. Costs: 0.00% a side (as sent), not after costs."
    returns, split = shown[3].split("\n"), shown[5].split("\n")
    heads = ["Bars held", "Matches", "Mean", "Median", "Random dates", "Difference", "95% range"]
    assert re.split(r"\s{2,}", returns[0]) == [*heads, "Gains"]
    assert [line.split()[0] for line in returns[1:]] == ["1", "3", "5", "10", "20"]
    # Match k returns k - 10 percent over 20 bars, for k from 0 to 19.
    assert returns[5].split()[:4] == ["20", "20", "-0.50%", "-0.50%"]
    assert re.split(r"\s{2,}", split[0]) == ["Split reading", "Earlier part", "Recent part"]
    assert split[5].startswith("20 bars")
    assert split[5].count(" matches)") == 2
    assert "Each horizon counted as one try (run 1)." in shown[6]
    assert not set(FORBIDDEN_WORDS) & set(said.lower().split())
    assert len(read_rows()) == 1


def test_the_page_is_in_plain_words_and_the_printed_answer_stays(api) -> None:
    # The last match has one bar after it, and the 20 bars after the first two overlap.
    bars = [60, 75, 98]
    said = show(api, bars, count=100)
    page = pages(api)[PAGE]
    blocks = [block for block in page["blocks"] if block["type"] == "text"]
    whole = "\n".join(texts(page))
    assert not [text for text in ("h=", "n=", "diff ") if text in whole]
    assert {block["w"] for block in blocks} == {720}
    assert "After 20 bars: matches overlap, so they are not independent" in whole
    assert "1 match is too recent for 3 bars" in whole
    assert "After 5 bars: lost money, not after costs" in whole
    # What the assistant prints is Setup Lab's own text, unchanged.
    printed = setup_lab(
        market(bars, 100), lambda df: pd.Series(df.index.isin(bars)), symbol="SPY", commission_pct=0
    ).text
    assert said.split("\n")[1:-1] == printed.split("\n")[:-1]
    assert "h=20: matches overlap, so they are not independent" in printed
    assert "1 match too recent for h=3" in printed


def test_four_matches_are_each_shown_once(api) -> None:
    show(api, TWENTY[:4])
    page = pages(api)[PAGE]
    shown = [words(chart) for chart in charts(page)]
    assert len(shown) == 4
    assert all(date(bar) in text for bar, text in zip(TWENTY[3::-1], shown, strict=True))
    assert not any("best" in text or "worst" in text for text in texts(page))


@pytest.mark.parametrize(("count", "charts_shown"), [(12, 12), (13, 18)])
def test_the_best_and_worst_rows_start_at_thirteen_matches(api, count, charts_shown) -> None:
    show(api, TWENTY[:count])
    assert len(charts(pages(api)[PAGE])) == charts_shown


def test_a_match_on_the_last_bar_has_no_entry_yet(api) -> None:
    show(api, [5, 99], count=100)
    last, first = charts(pages(api)[PAGE])
    assert "entry: next open, not known yet" in words(last)
    assert "5 bars: not complete yet" in words(last)
    assert "20 bars: not complete yet" in words(last)
    assert "after the match" not in words(last)
    assert (parts(last, "entry"), parts(last, "after")) == ([], [])
    assert len(parts(last, "body")) == 41
    # Five bars before the first match, and all twenty after it.
    assert len(parts(first, "body")) == 26
    assert middle(parts(first, "match")[0]) == pytest.approx(
        middle(parts(first, "body")[5]), abs=0.1
    )


def test_a_return_shows_once_its_bars_are_complete(api) -> None:
    show(api, [60], count=66)  # five bars after the match
    (chart,) = charts(pages(api)[PAGE])
    # In at 101 and out at 100.5.
    assert "5 bars: -0.50% | 20 bars: not complete yet" in words(chart)


def test_costs_are_taken_from_each_return(api) -> None:
    show(api, [60], commission_pct=None)
    # -10% over 20 bars, less 0.10% a side.
    assert "20 bars: -10.20%" in words(charts(pages(api)[PAGE])[0])
    assert "not after costs" not in words(charts(pages(api)[PAGE])[0])


def test_later_bars_do_not_change_an_earlier_picture(api) -> None:
    show(api, [60, 100], name="one")
    bars = market([60, 100])
    bars.loc[81:, ["open", "high", "low", "close"]] *= 3
    show_setup(
        bars,
        lambda df: pd.Series(df.index.isin([60, 100])),
        symbol="SPY",
        name="one",
        commission_pct=0,
        api=api,
    )
    (changed,) = pages(api).values()
    show(api, [60, 100], name="two")
    before = charts(pages(api)["Setup: two on SPY"])
    after = charts(changed)
    # The first match ends at bar 80; only the title differs, by the name of the setup.
    same = [ElementTree.tostring(c).replace(b"two", b"one") for c in (before[1], after[1])]
    assert same[0] == same[1]
    assert ElementTree.tostring(before[0]) != ElementTree.tostring(after[0])


def test_the_same_name_replaces_our_page_and_keeps_one_the_owner_changed(api) -> None:
    show(api, TWENTY[:4])
    show(api, TWENTY[:5])
    (page,) = pages(api).values()
    assert len(charts(page)) == 5
    page["blocks"].append({"id": "mine", "type": "text", "x": 0, "y": 0, "text": "my own note"})
    api.put(f"/api/notebooks/{page['id']}", page)
    said = show(api, TWENTY[:6])
    assert f"{PAGE} (page 2)." in said
    found = pages(api)
    assert "my own note" in texts(found[PAGE])
    assert len(charts(found[f"{PAGE} (page 2)"])) == 6


def test_the_name_and_the_symbol_are_escaped_in_the_picture(api) -> None:
    show(api, [60], name='<b>5 & "up"\x07</b>', symbol="A&B")
    (page,) = pages(api).values()
    assert page["name"] == 'Setup: <b>5 & "up" </b> on A&B'
    assert 'A&B: <b>5 & "up" </b>' in words(charts(page)[0])


def test_no_match_is_one_sentence_and_no_page(api) -> None:
    said = show(api, [])
    assert said == "The rule matched no bar of SPY, so there is nothing to draw and no page."
    assert pages(api) == {}


def test_an_empty_name_is_a_plain_sentence(api) -> None:
    with pytest.raises(SetupLabError, match="Give the setup a name"):
        show(api, [60], name=" ")


def test_a_terminal_that_does_not_answer_keeps_the_table() -> None:
    said = show(TerminalApi("http://127.0.0.1:9"), TWENTY)
    assert said.startswith("The page was not written. ALPHA Terminal does not answer")
    assert "h=20 n=20 mean" in said


@pytest.mark.parametrize("matches", [[], TWENTY])
def test_a_look_that_is_not_recorded_says_so(api, monkeypatch, matches) -> None:
    def refuse(_row):
        raise LedgerError("the disk is full")

    monkeypatch.setattr(looks, "append_row", refuse)
    assert "Not recorded" in show(api, matches)
    if matches:
        assert "Not recorded" in "\n".join(texts(pages(api)[PAGE]))


def test_the_pictures_have_an_entry_that_names_the_call() -> None:
    tool = next(t for t in load_tools() if t.id == "setup-pictures")
    assert pkgutil.resolve_name(tool.call) is show_setup
    assert "show_setup from alpha_terminal.setup_lab" in tool.prompt
