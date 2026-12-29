"""Before any number: matches, near misses and ordinary dates of a rule, with the outcome hidden.

The market is made by hand. An ordinary bar is flat with a volume of 1,000, so it meets none of the
three conditions, and each planted bar meets all of them or all but one. Every page is written and
read back through the app's own notebook routes.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab import SetupLabError, confirm_setup, setup_lab
from alpha_terminal.setup_lab.conditions import evaluate, rule_of, sentence
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

START = 1577836800  # 2020-01-01
SVG = "{http://www.w3.org/2000/svg}"
DATA = "data:image/svg+xml;base64,"
PAGE = "Is this what you meant? pullback on SPY"
QUESTION = "Tell me for each number yes or no: is this what you mean?"
LAST = "The bars after each mark are hidden on purpose. Answer first."
BUSY, FELL, GAP = "a busy day", "a close below the open", "an open below the last close"
CONDITIONS = {
    BUSY: lambda d: d.volume > 1500,
    FELL: lambda d: d.close < d.open,
    GAP: lambda d: d.open < d.close.shift(1),
}
MATCHES = [300, 400, 500, 600, 700]
MISSES = {800: BUSY, 900: FELL, 1000: GAP}


@pytest.fixture(autouse=True)
def own_state(state: Path) -> Path:
    return state


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def market(matches=MATCHES, misses=MISSES, count: int = 1500) -> pd.DataFrame:
    prices = np.tile([100.0, 101.0, 95.0, 100.0], (count, 1))
    volume = np.full(count, 1000.0)
    for p in [*matches, *misses]:
        missed = misses.get(p)
        volume[p] = 1000 if missed == BUSY else 2000
        prices[p, 0] = 100 if missed == GAP else 98
        prices[p, 3] = 99 if missed == FELL else 96
    frame = pd.DataFrame(prices, columns=["open", "high", "low", "close"])
    frame.insert(0, "ts", START + np.arange(count) * 86400)
    return frame.assign(volume=volume)


def restless(count: int = 1500) -> pd.DataFrame:
    """A random walk on which the three conditions are often true together."""
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    opened = np.roll(close, 1) * (1 + rng.normal(0, 0.005, count))
    opened[0] = 100
    return pd.DataFrame(
        {
            "ts": START + np.arange(count) * 86400,
            "open": opened,
            "high": np.maximum(opened, close) * 1.002,
            "low": np.minimum(opened, close) * 0.998,
            "close": close,
            "volume": rng.uniform(1000, 2000, count),
        }
    )


def confirm(api: TerminalApi, df: pd.DataFrame, conditions=CONDITIONS, **options) -> str:
    asked = {"symbol": "SPY", "warmup": 200, "name": "pullback"} | options
    return confirm_setup(conditions, df, api=api, **asked)


def pages(api: TerminalApi) -> dict[str, dict]:
    return {p["name"]: api.get(f"/api/notebooks/{p['id']}") for p in api.get("/api/notebooks")}


def texts(page: dict) -> list[str]:
    return [" ".join(block["text"].split()) for block in page["blocks"] if block["type"] == "text"]


def charts(page: dict) -> list[ElementTree.Element]:
    return [
        ElementTree.fromstring(base64.b64decode(block["src"].removeprefix(DATA)))
        for block in page["blocks"]
        if block["type"] == "image"
    ]


def words(chart: ElementTree.Element) -> str:
    return " ".join(node.text or "" for node in chart.iter(f"{SVG}text"))


def marked_bars(page: dict) -> list[int]:
    """The marked bar of each chart, from the date under it."""
    found = [re.search(r"No\. (\d+): (\S+)", words(chart)) for chart in charts(page)]
    assert [int(hit[1]) for hit in found] == list(range(1, len(found) + 1))
    return [int(pd.Timestamp(hit[2], tz="UTC").timestamp() - START) // 86400 for hit in found]


def kept(state: Path) -> dict:
    return json.loads((state / "setup-pages.json").read_text())


def test_the_page_holds_the_planted_bars_in_three_groups(api, state) -> None:
    said = confirm(api, market())
    page = pages(api)[PAGE]
    assert page["folder"] == "ALPHA reports"
    bars = marked_bars(page)
    assert bars[:5] == MATCHES[::-1]
    assert bars[5:8] == [800, 900, 1000]  # one for each condition, in the order of the conditions
    assert len(bars) == 12
    assert all(bar >= 200 and bar not in [*MATCHES, *MISSES] for bar in bars[8:])
    shown = [words(chart) for chart in charts(page)]
    for text, missed in zip(shown[5:8], (BUSY, FELL, GAP), strict=True):
        assert f"Missed only: {missed}" in text
    assert not any("Missed only" in text for text in shown[:5] + shown[8:])
    assert texts(page)[-1] == LAST
    assert page["blocks"][-1]["text"] == LAST

    assert f"Buy at the next open when: {BUSY}, {FELL}, and {GAP}." in said
    assert "5 separate matches" in said
    assert all(f"Missed only: {name}: 1" in said for name in CONDITIONS)
    assert "1500 bars" in said
    assert "Charts drawn: 12 (match: 5, near miss: 3, ordinary date: 4)." in said
    assert f"Open Workspace, Notebook, {PAGE}." in said
    assert said.endswith(QUESTION)
    assert "nothing is tested" in said
    assert len(said) < 3000


def test_the_marks_are_kept_for_the_next_step(api, state) -> None:
    confirm(api, market(), name="other")
    confirm(api, market())
    confirm(api, market())
    entries = kept(state)["SPY"]
    assert set(entries) == {"other", "pullback"}
    entry = entries["pullback"]
    assert (entry["page"], entry["conditions"]) == (PAGE, [BUSY, FELL, GAP])
    marks = entry["marks"]
    assert [(m["ts"] - START) // 86400 for m in marks] == marked_bars(pages(api)[PAGE])
    assert [m["number"] for m in marks] == list(range(1, 13))
    groups = ["match"] * 5 + ["near miss"] * 3 + ["ordinary date"] * 4
    assert [m["group"] for m in marks] == groups
    assert [m["missed"] for m in marks] == [None] * 5 + [BUSY, FELL, GAP] + [None] * 4


def test_a_match_that_would_show_the_outcome_of_a_newer_one_is_skipped(api) -> None:
    said = confirm(api, market([600, 615], {}))
    bars = marked_bars(pages(api)[PAGE])
    assert 615 in bars
    assert 600 not in bars
    assert "1 match was skipped" in said


def test_no_chart_holds_the_bars_after_another_mark(api) -> None:
    confirm(api, restless())
    page = pages(api)[PAGE]
    bars = marked_bars(page)
    assert len(bars) > 8  # not the matches alone
    assert all(len(bodies(chart)) == 40 for chart in charts(page))
    for shown in bars:
        chart = range(shown - 39, shown + 1)
        for other in bars:
            assert not set(chart) & set(range(other + 1, other + 21)), (shown, other)


def bodies(chart: ElementTree.Element) -> list[ElementTree.Element]:
    return [node for node in chart.iter() if node.get("class") == "body"]


def test_one_condition_cannot_fill_the_near_misses(api, state) -> None:
    many = {1400 - 70 * i: BUSY for i in range(10)}
    confirm(api, market([], many | {300: FELL, 400: FELL}))
    missed = [m["missed"] for m in kept(state)["SPY"]["pullback"]["marks"][:8]]
    assert missed == [BUSY, FELL, BUSY, FELL, BUSY, BUSY, BUSY, BUSY]


def test_a_near_miss_beside_a_match_is_left_out(api, state) -> None:
    # 1400 to 750 fill the matches, so 300 is a match that is not drawn itself.
    matches = [300, *range(750, 1401, 90)]
    said = confirm(api, market(matches, {310: BUSY, 420: BUSY}))
    marks = kept(state)["SPY"]["pullback"]["marks"]
    assert [(m["ts"] - START) // 86400 for m in marks if m["missed"]] == [420]
    assert f"Missed only: {BUSY}: 1" in said


def test_nothing_after_the_marks_reaches_the_page(api) -> None:
    before = market()
    confirm(api, before)
    page = pages(api)[PAGE]
    newest = max(marked_bars(page))
    after = before.copy()
    after.loc[newest + 1 :, ["open", "high", "low", "close"]] *= 3
    after.loc[newest + 1, "open"] = 400.0  # no gap down from the last bar before the change
    confirm(api, after)
    (again,) = pages(api).values()
    assert json.dumps(again["blocks"]) == json.dumps(page["blocks"])
    for chart in charts(page):
        assert len(bodies(chart)) == 40
        (band,) = [node for node in chart.iter() if node.get("class") == "match"]
        last = bodies(chart)[-1]
        assert (
            float(band.get("x"))
            < float(last.get("x"))
            < float(band.get("x")) + float(band.get("width"))
        )
        assert not [node for node in chart.iter() if node.get("class") in ("after", "entry")]
    said = " ".join([*texts(page), *map(words, charts(page))])
    assert "%" not in said
    assert "return" not in said


def test_the_rule_of_the_conditions_is_the_rule_written_by_hand() -> None:
    def by_hand(d):
        return (d.volume > 1500) & (d.close < d.open) & (d.open < d.close.shift(1))

    ours, theirs = (
        setup_lab(market(), rule, symbol="SPY", warmup=200).data["match_bars"]
        for rule in (rule_of(CONDITIONS), by_hand)
    )
    assert ours == theirs == MATCHES


def test_the_table_and_the_sentence_of_the_conditions() -> None:
    table = evaluate(CONDITIONS, market())
    assert list(table.columns) == [BUSY, FELL, GAP]
    assert table.loc[800].tolist() == [False, True, True]
    two = {"above the 200-day average": None, "3 lower closes in a row": None}
    assert sentence(two) == (
        "Buy at the next open when: above the 200-day average, and 3 lower closes in a row."
    )
    assert sentence({"a busy day": None}) == "Buy at the next open when: a busy day."


def test_a_condition_with_a_wrong_answer_is_named(api) -> None:
    wrong = CONDITIONS | {"three rows only": lambda d: d.close.head(3) > 1}
    with pytest.raises(SetupLabError, match=r'"three rows only".*3 answers for 1500 bars'):
        confirm(api, market(), wrong)


@pytest.mark.parametrize("call", [sentence, rule_of, lambda c: evaluate(c, market())])
def test_no_condition_is_one_plain_sentence(call) -> None:
    with pytest.raises(SetupLabError, match="Give at least one named condition"):
        call({})


@pytest.mark.parametrize(
    ("options", "said"), [({"name": " "}, "Give the setup a name"), ({"warmup": -1}, "warmup")]
)
def test_a_wrong_setting_is_a_plain_sentence(api, options, said) -> None:
    with pytest.raises(SetupLabError, match=said):
        confirm(api, market(), **options)


def test_nothing_is_tested_so_the_ledger_does_not_grow(api) -> None:
    setup_lab(market(), rule_of(CONDITIONS), symbol="SPY", warmup=200)
    before = len(read_rows())
    confirm(api, market())
    assert len(read_rows()) == before == 1


@pytest.mark.parametrize(
    "ahead", [lambda d: d.close.shift(-1) > d.close, lambda d: ~(d.close.shift(-1) < d.close)]
)
def test_a_condition_that_reads_the_next_bar_is_named(api, ahead) -> None:
    said = confirm(api, restless(), {FELL: CONDITIONS[FELL], "tomorrow rises": ahead})
    on_page = " ".join(texts(pages(api)[PAGE]))
    for text in (said, on_page):
        assert '"tomorrow rises": Look-ahead suspected at bar' in text
        assert f'"{FELL}": Look-ahead' not in text


def test_one_condition_has_no_ordinary_dates(api, state) -> None:
    said = confirm(api, market(), {BUSY: CONDITIONS[BUSY]})
    groups = {m["group"] for m in kept(state)["SPY"]["pullback"]["marks"]}
    assert "ordinary date" not in groups
    sentence_of_it = "With one condition there are no ordinary dates"
    assert sentence_of_it in said
    assert sentence_of_it in " ".join(texts(pages(api)[PAGE]))


def test_the_ordinary_dates_follow_the_name_and_the_symbol(api, state) -> None:
    for name in ("pullback", "other"):
        confirm(api, market(), name=name)
    first = kept(state)["SPY"]
    confirm(api, market())
    again = kept(state)["SPY"]
    assert again["pullback"]["marks"] == first["pullback"]["marks"]
    assert again["pullback"]["marks"][8:] != again["other"]["marks"][8:]


def test_a_page_the_owner_changed_is_kept(api, state) -> None:
    confirm(api, market())
    (page,) = pages(api).values()
    page["blocks"].append({"id": "mine", "type": "text", "x": 0, "y": 0, "text": "my own note"})
    api.put(f"/api/notebooks/{page['id']}", page)
    said = confirm(api, market())
    assert f"{PAGE} (page 2)" in said
    assert "my own note" in texts(pages(api)[PAGE])
    assert kept(state)["SPY"]["pullback"]["page"] == f"{PAGE} (page 2)"


def test_a_page_that_is_not_written_leaves_no_marks(state) -> None:
    said = confirm(TerminalApi("http://127.0.0.1:9"), market())
    assert "The page was not written. ALPHA Terminal does not answer" in said
    assert "5 separate matches" in said
    assert QUESTION not in said
    assert not (state / "setup-pages.json").exists()


def test_a_damaged_file_of_marks_is_said_and_left_alone(api, state) -> None:
    state.mkdir(exist_ok=True)
    (state / "setup-pages.json").write_text("{")
    said = confirm(api, market())
    assert "The marks were not kept" in said
    assert PAGE in pages(api)
    assert (state / "setup-pages.json").read_text() == "{"


def test_too_few_bars_is_one_sentence_and_no_page(api) -> None:
    assert "too few for a warmup of 200" in confirm(api, market([], {}, 200))
    assert pages(api) == {}


def test_many_long_conditions_still_fit_in_one_answer(api) -> None:
    def ahead(d):
        return d.close.shift(-1) > d.close

    long = {f"condition {i} {'with a long name ' * 12}".strip(): ahead for i in range(12)}
    said = confirm(api, restless(), long)
    assert len(said) < 3000
    assert said.endswith(QUESTION)
    assert "left out here" in said
    on_page = " ".join(texts(pages(api)[PAGE]))
    assert all(f'"{name}": Look-ahead suspected' in on_page for name in long)
