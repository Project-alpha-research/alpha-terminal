"""`next_check` and `find_check`: what is offered, in which order, and that each offer runs."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.checks import Check, shown, table
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.next_check import find_check, next_check
from alpha_terminal.real_costs import real_costs
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab

STOP_HERE = "Or stop here. Each further test on the same bars makes a lucky result more likely."
EVERY_10 = 'trades = [{"entry_i": i, "exit_i": i + 8} for i in range(1, len(df) - 9, 10)]'
# A run that gives no reason for a check: many trades, a steady gain, a cost far from break-even.
CALM = {
    "netProfit": 20_000.0,
    "totalTrades": 100,
    "maxDrawdownPct": 10.0,
    "alphaSharpeLow": 0.5,
    "alphaSharpeHigh": 1.5,
    "alphaReturnPerYearPct": 12.0,
    "alphaHoldReturnPerYearPct": 5.0,
    "alphaEarlierSharpe": 1.0,
    "alphaRecentSharpe": 0.9,
    "alphaTrialCount": 1,
}
PAID = {"on": True, "pct": 0.1, "total": 2000.0}
FREE = {"on": False, "pct": 0.0, "total": 0.0}
WORRY = {check.id: check.words for check in table()}

pytestmark = pytest.mark.usefixtures("state")


def planted(
    *,
    kind: str = "run",
    costs: dict = PAID,
    labels: tuple[str, ...] = (),
    pnl: tuple[float, ...] = (200.0,) * 100,
    error: str | None = None,
    options: dict | None = None,
    **readings: object,
) -> int:
    """One made-up ledger row, calm but for what is given; a reading of None is left out."""
    kept = {k: v for k, v in {**CALM, **readings}.items() if v is not None}
    row = {
        "kind": kind,
        "symbol": "TEST",
        "timeframe": "1d",
        "market": "TEST|1d",
        "bars_from": 1577836800,
        "bars_to": 1640995200,
        "options": options or {},
        "costs": costs,
        "labels": list(labels),
        "readings": kept,
        "error": error,
        "result_sha256": store_result({"trades": [{"pnl": p} for p in pnl]}),
    }
    return append_row(row)["run_index"]


def offered(run: int) -> list[str]:
    """The function of each call that is offered, in order."""
    return re.findall(r"^   Code: from \S+ import (\w+); print\(", next_check(run).text, re.M)


@pytest.fixture
def real_run(walk400: pd.DataFrame) -> int:
    AlphaEngine().run(EVERY_10, walk400, "TEST", "1d", {})
    return len(read_rows())


def only_a_run(check: Check) -> bool:
    return check.call == f"{check.function}({{run}})"


def test_the_checks_that_are_not_built_yet_are_named() -> None:
    ready = {check.id for check in shown()}
    waiting = [check.id for check in table() if check.id not in ready]
    print("Not shown:", ", ".join(waiting) or "none")
    # These need nothing that is not in this branch, so a slip in their name shows here.
    assert {"cost-fragile", "few-trades", "lucky-trades", "shaky", "losing", "deep-fall"} <= ready


def test_every_shown_call_that_takes_a_run_number_runs(real_run: int, tmp_path: Path) -> None:
    codes = sorted({check.code(real_run) for check in shown() if only_a_run(check)})
    assert len(codes) >= 6

    def send(numbered: tuple[int, str]) -> subprocess.CompletedProcess[str]:
        script = tmp_path / f"_agent_run_{numbered[0]}.py"
        script.write_text(numbered[1])
        # The command line of `run_python` in their server.
        line = [sys.executable, "-m", "lse_terminal.cli", "--run-script", str(script)]
        return subprocess.run(line, cwd=tmp_path, capture_output=True, text=True, timeout=300)

    with ThreadPoolExecutor(4) as pool:
        for code, done in zip(codes, pool.map(send, enumerate(codes)), strict=True):
            assert done.returncode == 0, f"{code}\n{done.stderr}"
            assert "Traceback" not in done.stderr, f"{code}\n{done.stderr}"
            assert len(done.stdout.strip()) > 100, f"{code}\n{done.stdout}"


def test_every_other_shown_call_takes_the_arguments_shown() -> None:
    others = [check for check in shown() if not only_a_run(check)]
    assert others
    for check in others:
        call = ast.parse(check.call.replace("{run}", "12"), mode="eval").body
        function = getattr(importlib.import_module(check.module), check.function)
        named = {word.arg: word.value for word in call.keywords}
        inspect.signature(function).bind(*call.args, **named)


@pytest.mark.parametrize(
    ("row", "worry", "function", "seen"),
    [
        ({"costs": FREE}, "cost-fragile", "real_costs", "without costs"),
        (
            {"costs": {**PAID, "total": 15_000.0}},
            "cost-fragile",
            "real_costs",
            "about 0.23% a side, and it paid 0.10%",
        ),
        ({"totalTrades": 12}, "few-trades", "can_it_see", "It made 12 trades."),
        ({"alphaSharpeLow": -0.2}, "few-trades", "can_it_see", "-0.20 to 1.50"),
        ({"alphaTrialCount": 25}, "many-tries", "can_it_see", "25 tries"),
        ({"labels": ("lookahead-suspected",)}, "read-the-future", "real_costs", "Look-ahead"),
        ({"labels": ("fills-outside-bar",)}, "read-the-future", "real_costs", "outside their bar"),
        ({"netProfit": -3000.0}, "losing", "why_losing", "It lost 3,000"),
        ({"alphaRecentSharpe": -0.4}, "start-date", "luck_check", "1.00 earlier, -0.40"),
        ({"pnl": (5000.0,) * 5 + (-10.0,) * 95}, "lucky-trades", "luck_check", "5 best trades"),
        ({"maxDrawdownPct": 35.0}, "deep-fall", "how_bad", "35.0%"),
    ],
)
def test_what_a_run_shows_leads_to_its_check(row, worry: str, function: str, seen: str) -> None:
    run = planted(**row)
    text = next_check(run).text
    assert offered(run) == [function, "stress"]
    first = text.split("\n1. ")[1].split("\n2. ")[0]
    assert first.startswith(WORRY[worry])
    assert seen in first
    assert text.split("\n")[-1] == STOP_HERE


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"totalTrades": 30, "alphaTrialCount": 19, "maxDrawdownPct": 30.0},
        dict.fromkeys(CALM),
        # The engine writes 0 and 0 for a range, and 0 for a Sharpe, that it did not compute.
        {"alphaSharpeLow": 0.0, "alphaSharpeHigh": 0.0, "alphaEarlierSharpe": 0.0},
        {"costs": {"on": None, "pct": None, "total": None}},
    ],
)
def test_a_calm_run_and_a_missing_reading_leave_only_the_last_check(row: dict) -> None:
    assert offered(planted(**row)) == ["stress"]


def test_a_market_that_did_better_is_offered_once_its_call_is_built(monkeypatch) -> None:
    from alpha_terminal import stress

    run = planted(alphaHoldReturnPerYearPct=12.0)
    monkeypatch.delattr(stress, "where_from", raising=False)
    assert offered(run) == ["stress"]
    monkeypatch.setattr(stress, "where_from", lambda run: "", raising=False)
    assert offered(run) == ["where_from", "stress"]
    assert "holding the market made 12.0%" in next_check(run).text


def test_look_ahead_is_first_and_one_call_is_offered_once() -> None:
    run = planted(costs=FREE, labels=("lookahead-suspected",), totalTrades=12, alphaTrialCount=25)
    text = next_check(run).text
    assert offered(run) == ["real_costs", "can_it_see", "stress"]
    assert f"1. {WORRY['read-the-future']}; {WORRY['cost-fragile'].lower()}\n" in text
    assert f"2. {WORRY['few-trades']}; {WORRY['many-tries'].lower()}\n" in text


def test_at_most_three_are_offered_and_the_rest_are_named() -> None:
    run = planted(
        costs=FREE,
        labels=("lookahead-suspected", "fills-outside-bar"),
        totalTrades=12,
        netProfit=-500.0,
        alphaRecentSharpe=-1.0,
        alphaTrialCount=25,
        maxDrawdownPct=35.0,
    )
    text = next_check(run).text
    assert offered(run) == ["real_costs", "can_it_see", "why_losing"]
    assert f'"{WORRY["start-date"]}"' in text and f'"{WORRY["deep-fall"]}"' in text
    assert len(text) < 3000


def test_a_call_already_made_is_not_offered_again() -> None:
    run = planted(costs=FREE)
    assert offered(run) == ["real_costs", "stress"]
    append_row({"kind": "look", "look": "real_costs", "options": {"run": run}})
    append_row({"kind": "stress", "options": {"run": run}})
    again = next_check(run).text
    assert offered(run) == []
    assert "Already looked at: real_costs (run 2), stress (run 3)." in again
    assert again.split("\n")[-1] == STOP_HERE
    # A look at one run says nothing about another.
    assert offered(planted(costs=FREE)) == ["real_costs", "stress"]


def test_a_real_look_is_found_again(walk400: pd.DataFrame) -> None:
    AlphaEngine().run(EVERY_10, walk400, "TEST", "1d", {"commission_pct": 0})
    assert "real_costs" in offered(1)
    real_costs(1)
    assert "real_costs" not in offered(1)
    assert "Already looked at: real_costs (run 2)." in next_check(1).text


def test_a_setup_gets_the_checks_of_a_setup(walk400: pd.DataFrame) -> None:
    setup_lab(walk400, lambda df: df.close < df.open, symbol="TEST", warmup=60)
    text = next_check(1).text
    assert offered(1) == ["confirm_setup", "compare_setup", "when_it_works"]
    assert "Use the same df and rule as in run 1." in text
    assert "symbol TEST and warmup 60" in text
    for later in ("other-markets-setup", "which-part"):
        assert f'"{WORRY[later]}"' in text
        assert find_check(WORRY[later]).data["checks"][0] == later
    assert text.split("\n")[-1] == STOP_HERE


def test_a_comparison_of_a_setup_is_not_sent_to_itself() -> None:
    run = planted(kind="setup_compare", options={"warmup": 60})
    assert offered(run) == ["confirm_setup", "when_it_works", "setup_many"]
    assert f"Already looked at: compare_setup (run {run})." in next_check(run).text


def test_rows_that_are_not_a_result_say_what_to_ask_instead() -> None:
    broken = planted(error="boom", labels=("error",))
    walk = planted(kind="walkforward", alphaBestParams="fast=5")
    look = append_row({"kind": "look", "look": "real_costs", "options": {"run": 1}})["run_index"]
    harder = append_row({"kind": "stress", "options": {"run": 1}})["run_index"]
    panel = append_row({"kind": "panel", "options": {}})["run_index"]
    assert next_check(broken).text == "Run 1 ended with an error. Repair the script first."
    told = next_check(walk).text.split("\n")
    assert told[0].startswith("This run tried many settings. Run a plain backtest with the ones")
    assert "fast=5" in told[0]
    assert told[1:] == [STOP_HERE]
    assert next_check(look).text == "Run 3 is a closer look at run 1. Ask about run 1."
    assert next_check(harder).text == "Run 4 is a closer look at run 1. Ask about run 1."
    assert "Ask about a backtest or a Setup Lab run." in next_check(panel).text
    assert next_check(99).text == "There is no run 99. The newest run is 5."


def test_an_empty_ledger_says_so() -> None:
    assert next_check(1).text == "No run is recorded yet. Test an idea first, then ask again."


def test_a_damaged_result_is_said_and_the_rest_still_reads(state: Path) -> None:
    run = planted(costs=FREE)
    for stored in (state / "results").iterdir():
        stored.write_bytes(b"broken")
    assert offered(run) == ["real_costs", "stress"]
    assert "is damaged or missing" in next_check(run).text


def test_plain_words_find_a_check_with_an_example() -> None:
    found = find_check("I think it only works in bull markets")
    assert found.data["checks"][0] == "bull-or-bear"
    assert "from alpha_terminal.setup_lab import when_trades; print(when_trades(12))" in found.text
    assert "12 is an example" in found.text
    assert 1 <= found.text.count("   Code: ") <= 3
    # A setup's call takes no run number, so it says what the names stand for.
    assert "df" in find_check("which filter is needed").text.split("\n")[-1]


def test_words_that_find_nothing_give_the_whole_list() -> None:
    found = find_check("asdf")
    assert found.data == {"checks": []}
    ready = {check.id for check in shown()}
    for check in table():
        assert (f"- {check.words}" in found.text.split("\n")) == (check.id in ready)


def test_both_calls_only_read_and_grade_nothing(state: Path, real_run: int) -> None:
    runs: list[Callable[[], object]] = [lambda run=run: next_check(run) for run in (real_run, 99)]
    runs += [
        lambda said=said: find_check(said) for said in ("costs", "how deep", "asdf", "x" * 9999)
    ]
    before = {p: p.read_bytes() for p in state.rglob("*") if p.is_file()}
    assert ledger_path() in before
    for ask in runs:
        text = str(ask())
        assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))
        assert len(text) < 3000
    assert {p: p.read_bytes() for p in state.rglob("*") if p.is_file()} == before
