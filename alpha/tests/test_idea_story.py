"""The story of one idea: every step comes from a record, and nothing that did not happen is told.

Runs go through the app as the owner's do, or through our engine where only the record matters. The
page is read back through the terminal's own notebook routes.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import record_look
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.home.bars import Pacer
from alpha_terminal.ideas.card import add_run, idea_card
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import Code, Table, idea_story, story_parts
from alpha_terminal.launcher import build_app
from alpha_terminal.notebook import safe_text
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.stress import stress
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.backtest.contract import BacktestError

NAME = "Gold in January"
SCRIPT = (
    '"""Buy each seventh day."""\n'
    "# Hold for five days, costs $1.\n"
    "step = 7\n"
    'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 6, step)]'
)
CHANGED = SCRIPT.replace("step = 7", "step = 9")


class Bars:
    name = "lse"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        return self.frame.copy()


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def client(walk400: pd.DataFrame) -> TestClient:
    app = build_app()
    app.state.registry.register(Bars(walk400))
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def backtest(client: TestClient, script: str = SCRIPT, **options) -> int:
    body = {"provider": "lse", "symbol": "XAU/USD", "timeframe": "1d", "script": script}
    client.post("/api/backtest", json={**body, "options": options})
    return read_rows()[-1]["run_index"]


def quick(frame: pd.DataFrame, script: str = SCRIPT, symbol: str = "XAU/USD", **options) -> int:
    with contextlib.suppress(BacktestError):
        AlphaEngine().run(script, frame, symbol, "1d", options)
    return len(read_rows())


def words(name: str = NAME) -> str:
    """Every sentence, script line and cell of the story, as one text."""
    said = []
    for part in story_parts(name):
        said.append(part.heading)
        for item in part.items:
            if isinstance(item, Table):
                said += ["  ".join(row) for row in item.rows]
            else:
                said.append(item.text if isinstance(item, Code) else item)
    return "\n".join(said)


def part(heading: str, name: str = NAME) -> list:
    return next(list(p.items) for p in story_parts(name) if p.heading == heading)


def steps(name: str = NAME) -> list[str]:
    """One text for each step: its sentences and its changed lines."""
    items = [i.text if isinstance(i, Code) else i for i in part("What was done", name)]
    return re.split(r"\n(?=Step )", "\n".join(items))


def page_of(api: TerminalApi, name: str = f"Story: {NAME}") -> dict:
    (found,) = [p for p in api.get("/api/notebooks") if p["name"] == name]
    return api.get(f"/api/notebooks/{found['id']}")


@pytest.fixture
def three(client: TestClient, api: TerminalApi) -> list[int]:
    """The script, the same with one line changed, and that one with commission 0."""
    runs = [
        backtest(client),
        backtest(client, CHANGED),
        backtest(client, CHANGED, commission_pct=0),
    ]
    save_idea(NAME, run=runs[0], why="Jewellers buy.", api=api)
    add_run(NAME, runs[1], api=api)
    add_run(NAME, runs[2], reason="the same rule without costs", api=api)
    return runs


def test_three_runs_are_three_steps_with_what_changed(three: list[int], api: TerminalApi) -> None:
    first, second, third = steps()
    assert first.startswith("Step 1: run 1,") and "Backtest, XAU/USD 1d." in first
    assert "Changed since" not in first
    assert "- step = 7" in second and "+ step = 9" in second
    assert "Changed since run 1: 1 code line taken out, 1 put in." in second
    assert "Commission: 0.10% a side in run 2, 0.00% a side in run 3." in third
    assert "step = 9" not in third
    assert "Reason: the same rule without costs." in third
    assert words().count("no reason recorded") == 2
    said = idea_story(NAME, api=api)
    assert "3 steps" in said and "2 of them without a reason" in said
    assert "Open Workspace, Notebook, Story: Gold in January." in said
    assert len(said) < 1500


def test_each_figure_is_the_ledgers(three: list[int]) -> None:
    for step, row in zip(steps(), read_rows(), strict=True):
        readings, paid = row["readings"], row["costs"]["pct"]
        assert f"Sharpe {readings['sharpeRatio']:.2f}, {readings['totalTrades']} trades" in step
        assert ("not after costs" if paid == 0 else f"commission {paid:.2f}% a side") in step
        assert row["recorded_at"][:10] in step


def test_the_rule_the_data_and_the_script_are_word_for_word(three: list[int]) -> None:
    rule = part("The rule")
    assert "Why it was saved: Jewellers buy." in rule
    quoted = next(i.text for i in rule if isinstance(i, Code))
    assert quoted == "Buy each seventh day.\n# Hold for five days, costs $1."
    data = " ".join(part("The data"))
    assert "XAU/USD 1d: 400 bars from 2010-01-01 to 2011-02-04" in data
    assert "The cleaning dropped nothing." in data
    assert story_parts(NAME)[-1].heading == "The script of run 3"
    assert story_parts(NAME)[-1].items[0].text == CHANGED


def test_a_step_that_was_not_made_is_not_told(three: list[int], api: TerminalApi) -> None:
    idea_story(NAME, api=api)
    page = " ".join(b.get("text", "") for b in page_of(api)["blocks"])
    assert "Walk-forward" not in page and "Monte Carlo" not in page
    assert "The opposite direction: not looked at." in part("Other explanations")
    assert "No card was written." in part("The idea")
    known = " ".join(i for i in part("What is known") if isinstance(i, str))
    assert "paper" not in known.lower()


def test_what_the_records_hold_about_other_explanations(three: list[int], api: TerminalApi) -> None:
    idea_card(NAME, claim="Gold rises in January", rivals="The dollar falls.", api=api)
    idea_card(NAME, claim="Gold rises in the first week", api=api)
    row = read_rows()[2]
    stress(3, seconds=0.5)
    others = part("Other explanations")
    held = f"{row['readings']['alphaHoldReturnPerYearPct']:.1f}% a year"
    assert "What else could cause it: The dollar falls." in others
    assert any(i.startswith("Holding the market (run 3)") and held in i for i in others)
    assert any(i.startswith("Random dates (run 3)") for i in others)
    assert any(i.startswith("The opposite direction: looked at in run 4") for i in others)
    assert any(i.startswith("Costs: run 3 is not after costs") for i in others)
    idea = " ".join(part("The idea"))
    assert "Claim: Gold rises in the first week (first wording, " in idea
    assert "Gold rises in January)" in idea
    assert "dollar" not in idea
    assert "Step 4: run 4" in steps()[3] and "Harder look at run 3" in steps()[3]


def test_a_look_at_a_run_is_a_step_with_its_name(three: list[int]) -> None:
    from alpha_terminal.compare_runs import compare

    compare(1, 2)
    last = steps()[-1]
    assert "Closer look (compare) at run 2, with run 1" in last
    assert "Changed since" not in last and "Sharpe" not in last


def test_a_look_at_the_costs_and_a_walk_forward_are_told_from_their_rows(
    three: list[int], client: TestClient
) -> None:
    record_look(read_rows()[1], "real_costs", {})
    body = {"provider": "lse", "symbol": "XAU/USD", "timeframe": "1d", "params": {"n": "5,7"}}
    script = SCRIPT.replace("step = 7", 'step = int(params.get("n", 7))')
    answer = client.post("/api/backtest/walkforward", json={**body, "script": script, "folds": 3})
    assert answer.status_code == 200
    add_run(NAME, 5)
    row, (*_, costs, folds) = read_rows()[4], steps()
    assert "Closer look (real_costs) at run 2" in costs
    assert any(i.startswith("Costs: looked at in run 4, for run 2.") for i in others())
    assert "Walk-forward, XAU/USD 1d." in folds
    assert f"Out-of-sample Sharpe {row['readings']['alphaOosSharpe']:.2f}" in folds


def others() -> list:
    return part("Other explanations")


def test_an_error_is_a_step_without_figures_and_another_script_only_a_try(
    walk400: pd.DataFrame,
) -> None:
    good = quick(walk400)
    bad = quick(walk400, "raise ValueError('no bars')")
    quick(walk400, "trades = []")
    quick(walk400, SCRIPT, symbol="SPY")
    add_run(NAME, good)
    add_run(NAME, bad, reason="a typing error")
    told = steps()
    assert len(told) == 3  # SPY has the same script, the run without trades another one
    assert "ended with an error" in told[1] and "no bars" in told[1]
    assert "Sharpe" not in told[1] and "commission" not in told[1].lower()
    seen = " ".join(part("Days already seen"))
    assert "from 2010-01-01 to 2011-02-04 (2 tries)" in seen
    assert "Only days after that are new to this idea." in seen


def test_one_market_is_this_market(walk400: pd.DataFrame) -> None:
    add_run(NAME, quick(walk400))
    assert part("Days already seen") == [
        "Tests on this market have used the days from 2010-01-01 to 2011-02-04 (1 try). "
        "Only days after that are new to this idea."
    ]


def test_each_setup_lab_story_holds_its_own_run(walk400: pd.DataFrame, api: TerminalApi) -> None:
    rules = {
        "Up days": "def rule(df):\n    return df.close > df.open",
        "Down days": "def rule(df):\n    return df.close < df.open",
    }
    for name, text in rules.items():
        space: dict = {}
        exec(text, space)
        setup_lab(walk400, space["rule"], symbol="SPY")
        save_idea(name, run=len(read_rows()), code=text, api=api)
    for number, name in enumerate(rules, 1):
        (step,) = steps(name)
        assert f"Step 1: run {number}," in step and "Setup Lab" in step
        assert read_rows()[number - 1]["readings"]["matches"] == 1
        assert " 1 match, " in step
        random = next(i for i in part("Other explanations", name) if i.startswith("Random dates"))
        mean = read_rows()[number - 1]["readings"]["horizons"]["5"]["random_mean"]
        assert f"{mean * 100:+.2f}%" in random
        last = story_parts(name)[-1]
        assert last.heading == f"The rule as it was saved with run {number}"
        assert last.items[0].text == rules[name]


def saved_rule(frame: pd.DataFrame, api: TerminalApi, text: str) -> list:
    """What "The rule" says about a Setup Lab rule saved with this text."""
    space: dict = {}
    exec(text, space)
    setup_lab(frame, space["rule"], symbol="SPY")
    save_idea(NAME, run=len(read_rows()), code=text, api=api)
    return part("The rule")


def test_the_docstring_of_a_setup_lab_rule_is_quoted(
    walk400: pd.DataFrame, api: TerminalApi
) -> None:
    text = 'def rule(df):\n    """Buy a close above the open."""\n    return df.close > df.open'
    rule = saved_rule(walk400, api, text)
    assert rule[-2:] == ["The script's own words:", Code("Buy a close above the open.")]


def test_docstrings_are_quoted_in_the_order_of_the_script(
    walk400: pd.DataFrame, api: TerminalApi
) -> None:
    held = "\n    ".join(f"Line {number}." for number in range(1, 10))
    text = (
        '"""Up days."""\n'
        "class Day:\n"
        '    """One day."""\n'
        "    def up(self, df):\n"
        '        """Its close is above its open."""\n'
        "        return df.close > df.open\n"
        "def rule(df):\n"
        f'    """{held}"""\n'
        "    return Day().up(df)  # no line of its own"
    )
    lines = saved_rule(walk400, api, text)[-1].text.split("\n")
    assert lines[:3] == ["Up days.", "One day.", "Its close is above its open."]
    assert lines[3:] == [f"Line {number}." for number in range(1, 8)]  # ten lines in all


def test_a_rule_without_a_docstring_or_a_comment_line_says_so(
    walk400: pd.DataFrame, api: TerminalApi
) -> None:
    rule = saved_rule(walk400, api, "def rule(df):\n    return df.close > df.open")
    assert rule[-1].startswith("The script has no docstring and no comment line to quote;")


def test_sixty_runs_show_forty_steps(walk400: pd.DataFrame, api: TerminalApi) -> None:
    add_run(NAME, quick(walk400))
    row = read_rows()[0]
    for _ in range(59):
        append_row(row)
    told = steps()
    assert sum(step.startswith("Step ") for step in told) == 40
    assert "20 not shown" in words()
    assert told[4].startswith("Step 5: run 5,") and "Step 26: run 26," in "\n".join(told)
    said = idea_story(NAME, api=api)
    assert "60 steps" in said
    assert len(said) < 1500


def test_a_second_call_sends_nothing_and_the_owners_page_stays(
    three: list[int], api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = ledger_path().read_bytes()
    idea_story(NAME, api=api)
    page = page_of(api)
    sent: list[str] = []
    put = api.put
    monkeypatch.setattr(api, "put", lambda path, body, **k: sent.append(path) or put(path, body))
    assert "Open Workspace, Notebook, Story: Gold in January." in idea_story(NAME, api=api)
    assert sent == []
    assert page_of(api) == page
    page["blocks"][0]["text"] = "mine"
    put(f"/api/notebooks/{page['id']}", page)
    kept = api.get(f"/api/notebooks/{page['id']}")
    assert "Story: Gold in January (page 2)" in idea_story(NAME, api=api)
    assert api.get(f"/api/notebooks/{page['id']}") == kept
    assert ledger_path().read_bytes() == ledger


def test_every_sentence_and_cell_is_on_the_page(three: list[int], api: TerminalApi) -> None:
    idea_story(NAME, api=api)

    def flat(text: str) -> str:
        return " ".join(safe_text(text).split())

    page = flat(" ".join(b.get("text", "") for b in page_of(api)["blocks"]))
    for one in story_parts(NAME):
        assert flat(one.heading) in page
        for item in one.items:
            texts = [c for row in item.rows for c in row] if isinstance(item, Table) else [item]
            assert all(flat(getattr(t, "text", t)) in page for t in texts)


def test_what_is_known_and_the_limits(three: list[int]) -> None:
    known = part("What is known")
    table = next(item for item in known if isinstance(item, Table))
    assert table.rows[0] == ("Split reading", "Earlier part", "Recent part")
    assert any(
        isinstance(i, str) and i.startswith("Newest finished run with figures: run 3")
        for i in known
    )
    limits = " ".join(part("Limits"))
    assert "Bars are UTC days; stock lists hold survivors only." in limits
    assert "not after costs" in limits
    ahead = next(i for i in known if isinstance(i, str) and i.startswith("Look-ahead"))
    assert ahead in part("Limits")
    text = words()
    day = max(row["recorded_at"] for row in read_rows())[:10]
    assert f"The newest record is of {day}." in text
    whole = re.compile(r"\b(?:" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)
    assert not whole.search(text)


def test_the_paper_days_are_told_when_there_are_some(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")
    closes = [101.0 + i for i in range(13)]
    days = pd.DataFrame(
        {
            "ts": [1577836800 + i * 86400 for i in range(13)],  # from 2020-01-01
            "open": [close - 1 for close in closes],
            "high": [close + 1 for close in closes],
            "low": [close - 3 for close in closes],
            "close": closes,
            "volume": 1000.0,
        }
    )
    market = Bars(days.iloc[:10])
    app = build_app()
    app.state.registry.register(market)
    api = TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))
    script = 'n = len(df)\ntrades = [{"entry_i": 2, "exit_i": n - 1}]'
    body = {"provider": "lse", "symbol": "BTC/USD", "timeframe": "1d", "script": script}
    api.post("/api/backtest", {**body, "options": {}})
    save_idea(NAME, run=1, api=api)
    follow(NAME, api=api)
    for shown in (11, 12, 13):
        market.frame = days.iloc[:shown]
        update_follows(api, Pacer(clock=lambda: 0.0, sleep=lambda _s: None))
    # The bars close at 110, 111, 112 and 113 on the last day of the test and the three after it.
    known = [i for i in part("What is known") if isinstance(i, str)]
    assert any(
        i.startswith("Followed on paper since 2020-01-10: 3 days, paper return +2.73%")
        and "Too few days to tell." in i
        for i in known
    )


def test_a_name_that_is_not_known_gets_three_close_ones(three: list[int], api: TerminalApi) -> None:
    idea_card("Gold in July", api=api)
    idea_card("Silver in January", api=api)
    before = api.get("/api/notebooks")
    said = idea_story("Gold in Januar", api=api)
    assert said.count('"') == 8
    assert '"Gold in January"' in said and '"Gold in July"' in said
    assert "\n" not in said
    assert api.get("/api/notebooks") == before
    assert "steps" in idea_story("2", api=api)
    assert idea_story("99", api=api).startswith("There is no")


def test_a_silent_terminal_still_answers(walk400: pd.DataFrame) -> None:
    add_run(NAME, quick(walk400))
    said = idea_story(NAME, api=TerminalApi("http://127.0.0.1:9"))
    assert "1 step" in said and "The page was not written." in said
