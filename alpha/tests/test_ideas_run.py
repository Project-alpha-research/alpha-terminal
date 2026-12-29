"""Running an idea in several versions and on several markets, and the length of what is printed.

The ideas here are made up and stand in a temporary library. The tools underneath are the real
ones: only the terminal is a fake, with other bars for each market.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.ideas.library as library
import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import run as run_module
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.research import bars_store
from alpha_terminal.setup_lab import load_bars, setup_lab
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

RULE = "def rule(df, version):\n    return df.close > df.close.shift(version)"
# It marks a bar when the next one is higher, so the look-ahead check must flag it.
LEAK = "def rule(df, version):\n    return df.close.shift(-version) > df.close"
THREE = "versions = [1, 2, 3]\n"
LUCK = "The best of several is partly luck."


def percent(value: float) -> str:
    return f"{value * 100:+.2f}"


@pytest.fixture
def idea(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Puts one made-up idea in a temporary library and gives its id."""
    folder = tmp_path / "published"
    folder.mkdir()
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)

    def make(
        code: str = RULE,
        more: str = THREE,
        *,
        way: str = "setup_lab",
        markets: str = '["SPY"]',
        rule: str = "Buy after a higher close.",
        name: str = "Made up",
        long: str = "",
    ) -> str:
        (folder / "made-up.toml").write_text(
            f'id = "made-up"\nname = "{name}"\nyear_published = 2001\nmarket = "multi"\n'
            'idea = "i"\nmechanism_claimed = "m"\ndata_needed = ["daily prices"]\n'
            f'direction = "long"\nholding_clock = "days"\ndecay_evidence = "It faded. {long}"\n'
            'can_test_today = "yes"\n[source]\nauthors = "Someone"\nyear = 2001\n'
            f'title = "Paper {long}"\nvenue = "V"\nurl = "https://example.org"\n'
            f'[run]\nrule = "{rule}"\ndiffers = "our version"\nrun_with = "{way}"\n'
            f'data_held = "yes"\ndata_note = "Prices only. {long}"\nmarkets = {markets}\n'
            f"{more}code = '''\n{code}\n'''\n",
            encoding="utf-8",
        )
        return "made-up"

    return make


@pytest.fixture(autouse=True)
def asked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """600 bars for each market, others for each name; the list holds the markets asked for."""
    symbols: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        symbol = request.url.params["symbol"]
        symbols.append(symbol)
        if symbol == "DOWN":
            return httpx.Response(502, json={"detail": "candles failed"})
        rng = np.random.default_rng(sum(symbol.encode()))
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
        candles = [[1577836800 + i * 86400, c, c, c, c, 1000.0] for i, c in enumerate(close)]
        return httpx.Response(200, json={"candles": candles})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    monkeypatch.setattr(load_module, "TerminalApi", fake)
    return symbols


def lines_of(text: str) -> list[list[str]]:
    """The cells of each line of the table, without its two head lines."""
    rows = [re.split(r"\s{2,}", line) for line in text.splitlines()]
    return [row for row in rows if len(row) > 3 and row[0] != "market"]


def noted(state: Path) -> list[int]:
    notes = json.loads((state / "idea-runs.json").read_text(encoding="utf-8"))
    return [note["run"] for note in notes["made-up"]]


# --- the short table -------------------------------------------------------------------------


def test_three_versions_are_three_lines_with_the_figures_of_three_direct_calls(
    state: Path, idea, asked: list[str]
) -> None:
    text = run_idea(idea())
    assert asked == ["SPY"]
    rows = read_rows()
    assert [row["variants"] for row in rows] == [2, 2, 2]
    assert noted(state) == [row["run_index"] for row in rows] == [1, 2, 3]

    lines = lines_of(text)
    assert [line[:2] for line in lines] == [["SPY", "1"], ["SPY", "2"], ["SPY", "3"]]
    bars = load_bars("SPY")
    for line, version in zip(lines, (1, 2, 3), strict=True):
        data = setup_lab(
            bars, lambda df, n=version: df.close > df.close.shift(n), symbol="SPY", horizons=[5, 20]
        ).data
        # The rule is true often, so the cell holds the trades of each horizon.
        expected = ["/".join(str(row["n"]) for row in data["horizons"].values()) + "*"]
        for row in data["horizons"].values():
            low, high = map(percent, row["range"])
            expected += [
                percent(row["mean"]),
                percent(row["random_mean"]),
                f"{percent(row['diff'])} ({low} to {high})",
                percent(row["earlier"]["mean"]),
                percent(row["recent"]["mean"]),
            ]
        assert line[2:] == expected


def test_a_run_with_one_match_has_no_range_in_the_table(idea) -> None:
    text = run_idea(idea("def rule(df, version):\n    return df.index == 50 + version"))
    assert text.count("(no range)") == 6  # three versions at two horizons
    assert text.count("No range: one match.") == 1
    assert "No range" not in run_idea(idea())


def test_what_stands_under_the_table_is_said_once(idea) -> None:
    text = run_idea(idea())
    for said in (
        "Costs: 0.10% a side (default).",
        f"3 runs were made. {LUCK}",
        "Random dates: same market, same count.",
        "UTC days; stock lists hold survivors only.",
    ):
        assert text.count(said) == 1
    assert "ook-ahead" not in text
    assert len(text) < 3000


def test_one_version_gives_the_full_text_and_one_row(state: Path, idea) -> None:
    text = run_idea(idea(), version=2)
    assert "Setup Lab: SPY daily bars" in text
    assert "Version: 2\n" in text
    assert LUCK not in text
    assert len(read_rows()) == 1
    assert noted(state) == [1]


def test_a_version_that_is_not_there_is_a_sentence_with_the_list(idea) -> None:
    assert run_idea(idea(), version=9) == "This idea has no version 9. Its versions are: 1, 2, 3."
    none = idea("def rule(df):\n    return df.close > 1", "")
    assert run_idea(none, version=1) == "This idea has no versions, so ask for it without one."
    assert read_rows() == []


def test_two_markets_and_three_versions_are_six_lines(idea, asked: list[str]) -> None:
    text = run_idea(idea(), symbol=["SPY", "QQQ"])
    assert [line[:2] for line in lines_of(text)] == [
        [market, version] for market in ("SPY", "QQQ") for version in "123"
    ]
    assert asked == ["SPY", "QQQ"]
    assert "6 runs were made." in text


def test_one_version_on_two_markets_reads_the_records_own_horizon(idea) -> None:
    text = run_idea(idea(more=THREE + "horizon = 10\n"), symbol=["SPY", "QQQ"], version=3)
    assert [line[:2] for line in lines_of(text)] == [["SPY", "3"], ["QQQ", "3"]]
    assert [row["options"]["horizons"] for row in read_rows()] == [[10], [10]]


def test_a_rule_without_versions_runs_on_a_list_of_markets(idea) -> None:
    made = idea("def rule(df):\n    return df.close > df.close.shift(1)", "")
    assert [line[:2] for line in lines_of(run_idea(made, symbol=["SPY", "QQQ"]))] == [
        ["SPY", "-"],
        ["QQQ", "-"],
    ]


def test_more_than_twelve_lines_name_what_was_left_out(idea) -> None:
    text = run_idea(idea(), symbol=["AA", "BB", "CC", "DD", "EE"])
    assert len(lines_of(text)) == len(read_rows()) == 12
    assert "Not run, because one table holds 12 lines: EE 1, EE 2, EE 3." in text
    assert len(text) < 3000


def test_a_rule_that_is_true_often_has_a_star_and_the_trades_of_each_horizon(idea) -> None:
    code = "def rule(df, version):\n    return (df.index % 5 == 0) & (df.index < 100)"
    text = run_idea(idea(code, "versions = [1]\n"))
    (line,) = lines_of(text)
    # 20 matches, all with 5 bars after them; at h=20 the bars 0, 20, 40, 60 and 80.
    assert line[2] == "20/5*"
    star = (
        "* The days of the rule lie close together, so trades that do not overlap are counted, for "
        "each h in turn."
    )
    assert star in text.splitlines()
    assert "No range: fewer than 10 matches." in text
    assert "each separate match" not in text


def test_the_trades_without_their_whole_horizon_are_not_in_the_cell(idea, monkeypatch) -> None:
    whole = load_module.load_bars
    monkeypatch.setattr(
        run_module, "load_bars", lambda symbol, **asked: whole(symbol, **asked).iloc[:100]
    )
    code = "def rule(df, version):\n    return df.index % 5 == 0"
    (line,) = lines_of(run_idea(idea(code, "versions = [1]\n")))
    assert line[2] == "19/4*"


def test_a_long_list_of_markets_is_still_a_short_text(idea) -> None:
    text = run_idea(idea(LEAK), symbol=[f"MARKET{n}" for n in range(200)])
    assert len(lines_of(text)) == 12
    assert "and 568 more." in text
    assert len(text) < 3000


def test_the_time_that_is_used_up_names_what_is_left(idea, monkeypatch) -> None:
    clock = iter([0.0, 1.0, 11.0])
    monkeypatch.setattr(run_module, "monotonic", lambda: next(clock))
    text = run_idea(idea(), seconds=10)
    assert [line[1] for line in lines_of(text)] == ["1"]
    assert "Not run, because the 10 seconds were used up: SPY 2, SPY 3." in text
    assert "1 run was made." in text


def test_a_horizon_without_a_complete_match_says_so(idea) -> None:
    code = "def rule(df, version):\n    return df.index == 600 - 1 - version"
    text = run_idea(idea(code, "versions = [10]\n"))
    (line,) = lines_of(text)
    assert line[-1] == "no match"
    assert line.count("no match") == 1


def test_a_look_ahead_is_named_with_its_market_and_version(idea) -> None:
    code = "def rule(df, version):\n    return df.close.shift(-1 if version == 2 else 1) > df.close"
    text = run_idea(idea(code), symbol=["SPY", "QQQ"])
    (said,) = [line for line in text.splitlines() if "ook-ahead" in line]
    assert said.startswith("Look-ahead suspected in SPY 2 (8 of 8), QQQ 2 (8 of 8): the rule")


def test_a_run_that_fails_hides_no_other_run(state: Path, idea) -> None:
    code = "def rule(df, version):\n    return df.close > {1: 1, 3: 3}[version]"
    text = run_idea(idea(code), symbol=["DOWN", "SPY"])
    assert text.count("No result for") == 2
    assert [line[:2] for line in lines_of(text)] == [["SPY", "1"], ["SPY", "3"]]
    assert "No result for DOWN: " in text
    assert "candles failed" in text
    assert "No result for SPY 2: KeyError: 2" in text
    assert "2 runs were made." in text
    assert noted(state) == [1, 2]


def test_a_run_that_was_not_recorded_is_said(state: Path, idea) -> None:
    (state / "ledger" / "runs.jsonl").mkdir(parents=True)
    text = run_idea(idea())
    assert len(lines_of(text)) == 3
    assert "Not recorded; not in the try count: SPY 1, SPY 2, SPY 3." in text


# --- settings and markets for the other tools ------------------------------------------------


def test_settings_and_a_list_of_markets_reach_a_sweep(idea, monkeypatch) -> None:
    sent: list[dict] = []

    def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
        sent.append(body)
        random = {"alphaRandomReturnPerYearPct": 8.61, "alphaRandomBeatPct": 37.2}
        return {"stats": {"alphaRunId": len(sent), "totalTrades": 3, **random}}

    fake = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: fake)
    monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))
    made = idea("trades = []", "", way="sweep")
    text = run_idea(made, symbol=["AA", "BB"], params={"average_bars": 50})
    assert "| random dates return/yr % | beat % of random dates |" in text
    assert "\nAA | 0.0 | none | 8.6 | 37 |" in text
    assert [body["symbol"] for body in sent] == ["AA", "BB"]
    assert [body["options"]["params"] for body in sent] == [{"average_bars": 50}] * 2
    run_idea(made)
    assert "params" not in sent[-1]["options"]


def test_settings_for_another_kind_are_answered_with_a_sentence(idea) -> None:
    text = run_idea(idea(), params={"n": 1})
    assert text == "This idea takes no settings. Only an idea that sweep runs takes params."
    assert read_rows() == []


# --- what stands on top, and the length --------------------------------------------------------


def test_the_note_on_data_and_the_later_work_follow_the_source(idea) -> None:
    text = run_idea(idea(), version=1)
    places = [
        text.index(part)
        for part in (
            "\nRule: ",
            "\nWhat differs from the source: ",
            "\nSource: Someone",
            "\nData held: yes. Prices only.",
            "\nWhat later work found: It faded.",
            "Setup Lab: SPY",
        )
    ]
    assert places == sorted(places)


def test_a_study_on_the_topic_stands_first_and_the_run_follows(state: Path, idea) -> None:
    folder = state / "shelf" / "studies"
    folder.mkdir(parents=True)
    for topic, name in (("round number", "round"), ("flag", "flag")):
        (folder / f"{name}.toml").write_text(
            f'id = "{name}"\nquestion = "Does a {topic} matter?"\nresult = "No."\n'
            'dates = "2001"\nmarkets = "one"\ntried = []\nlimits = []\nwhere = "/"\n'
            f'topics = ["{topic}"]\n',
            encoding="utf-8",
        )
    text = run_idea(idea(name="The Round Number", rule="Buy a flagged bar."), version=1)
    assert text.startswith(
        "You studied this before: Does a round number matter? No. (2001)\nThe Round Number\n"
    )
    assert text.count("You studied") == 1
    assert "Setup Lab: SPY" in text
    assert "You studied" not in run_idea(idea(rule="Buy a flagged bar."), version=1)
    assert "Does a flag matter?" in run_idea(idea(rule="Buy a flag."), version=1)


def planted(monkeypatch: pytest.MonkeyPatch, size: int) -> str:
    """A tool's text of `size` characters with a look-ahead sentence and a run number in it."""
    top = "Setup Lab: SPY daily bars\nh=5 n=9 mean +1.00%\n  earlier +1.00% | recent +1.00%"
    end = "Look-ahead suspected at bar 7: planted.\n{}\nEach horizon counted as one try (run 41)."
    filler = "\n".join(f"note {n:03d} {'x' * 40}" for n in range(200))
    room = size - len(top) - len(end)
    text = f"{top}\n{end.format(filler[: room + 1])}"
    assert len(text) == size
    answer = SimpleNamespace(text=text, data={"run_id": 41})
    monkeypatch.setattr(run_module, "setup_lab", lambda *_a, **_k: answer)
    return text


@pytest.mark.parametrize(
    ("size", "gone"),
    [
        (1500, ["What later work found"]),
        (1900, ["What later work found", "Source: "]),
        (2600, ["What later work found", "Source: ", "Data held: "]),
    ],
)
def test_the_head_gives_way_first_and_in_this_order(idea, monkeypatch, size, gone) -> None:
    tool = planted(monkeypatch, size)
    text = run_idea(idea(long="long " * 90), version=1)
    assert len(text) < 3000
    assert tool in text
    parts = ["What later work found", "Source: ", "Data held: "]
    assert [part for part in parts if part not in text] == gone
    assert "The page of this idea holds the rest." in text
    assert "cut" not in text


def test_a_long_text_loses_whole_lines_but_never_the_flag_or_the_run(idea, monkeypatch) -> None:
    tool = planted(monkeypatch, 2800).splitlines()
    text = run_idea(idea(long="long " * 300, rule="Buy. " * 60), version=1)
    assert len(text) < 3000
    assert "Look-ahead suspected at bar 7: planted." in text
    assert "(run 41)" in text
    left = [line for line in tool if line not in text.splitlines()]
    assert left
    assert f"\n{len(left)} lines of the result were cut." in text
    # They went from the end: what stays is the start of the text, whole.
    assert [line for line in tool if line.startswith("note")][-len(left) :] == left


def test_the_split_reading_goes_and_stays_with_its_figures(idea, monkeypatch) -> None:
    made, seen = idea(), set()
    for size in range(2500, 2960, 10):
        planted_end = f"Look-ahead suspected at bar 7. {'x' * (size - 90)} (run 41)"
        text = f"Setup Lab\nh=5 mean +1.00%\n  earlier +1.00% | recent +1.00%\n{planted_end}"
        answer = SimpleNamespace(text=text, data={"run_id": 41})
        monkeypatch.setattr(run_module, "setup_lab", lambda *_a, _r=answer, **_k: _r)
        shown = run_idea(made, version=1)
        assert planted_end in shown
        assert ("h=5" in shown) == ("  earlier" in shown)
        seen.add("h=5" in shown)
    assert seen == {True, False}


# --- long past studies and a long result -------------------------------------------------------

LOSERS = ["long-loser-rebound", "short-term-reversal", "weekly-reversal-most-traded"]
STUDIED = "You studied this before: "
MISSING = [
    "Names that failed are missing.",
    "Delisted stocks are absent.",
    "Survivors only.",
    "That flatters a rule that buys losers.",
]


@pytest.fixture
def stocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A made-up panel in place of the stocks of the bars library."""
    moves = np.random.default_rng(6).normal(0.0002, 0.015, (1100, 60))
    close = pd.DataFrame(
        50 * np.exp(moves.cumsum(axis=0)),
        index=pd.bdate_range("2018-01-01", periods=1100),
        columns=[f"T{n}" for n in range(60)],
    )
    made = SimpleNamespace(open=close, high=close, low=close, close=close, volume=close * 1000)
    monkeypatch.setattr(bars_store, "load_panel", lambda **_asked: made)


def put_studies(state: Path, count: int) -> None:
    """Studies on the topics of the three ideas, each with the longest line the shelf prints."""
    folder = state / "shelf" / "studies"
    folder.mkdir(parents=True)
    for n in range(count):
        (folder / f"s{n}.toml").write_text(
            f'id = "s{n}"\nquestion = "{"q" * 210}"\nresult = "{"r" * 260}"\n'
            f'dates = "{"d" * 90}"\nmarkets = "m"\ntried = []\nlimits = []\nwhere = "/"\n'
            'topics = ["losers", "reversal", "return"]\n',
            encoding="utf-8",
        )


@pytest.mark.parametrize("name", LOSERS)
def test_three_long_studies_leave_the_result_and_the_survivor_words(
    state: Path, stocks: None, name: str
) -> None:
    put_studies(state, 3)
    text = run_idea(name)
    assert len(text) < 3000
    for said in (
        "That flatters a rule that buys losers most of all",
        "survivors only",
        "After costs:",
        "Earlier part",
        "Recent part",
    ):
        assert said in text
    studied = [line for line in text.splitlines() if line.startswith(STUDIED)]
    assert len(studied) == 3
    assert max(map(len, studied)) <= 300
    assert "of the result were cut" not in text


@pytest.mark.parametrize("name", LOSERS)
def test_one_long_study_stands_whole_above_an_unchanged_text(
    state: Path, stocks: None, name: str
) -> None:
    alone = run_idea(name)
    shutil.rmtree(state)  # the second run is then run 1 too
    put_studies(state, 1)
    line = f"{STUDIED}{'q' * 197}... {'r' * 247}... ({'d' * 77}...)"
    assert run_idea(name) == f"{line}\n{alone}"
    for said in ("Source: ", "Data held: ", "What later work found: "):
        assert said in alone


def test_the_studies_are_shortened_before_the_note_on_data_goes(
    state: Path, idea, monkeypatch
) -> None:
    put_studies(state, 3)
    tool = planted(monkeypatch, 1300)
    text = run_idea(idea(name="Losers"), version=1)
    assert tool in text
    assert "\nData held: yes. Prices only." in text
    assert "Source: " not in text
    assert [len(line) for line in text.splitlines()[:3]] == [300] * 3


def test_a_result_that_is_too_long_keeps_the_words_on_missing_names(idea, monkeypatch) -> None:
    tool = planted(monkeypatch, 2800).splitlines()
    text = run_idea(idea(long=" ".join(MISSING), rule="Buy. " * 60), version=1)
    assert len(text) < 3000
    for said in MISSING:
        assert text.count(said) == 1
    assert "Prices only" not in text
    assert "The page of this idea holds the rest." in text
    left = [line for line in tool if line not in text.splitlines()]
    assert left
    assert f"\n{len(left)} lines of the result were cut." in text
    assert [line for line in tool if line.startswith("note")][-len(left) :] == left
