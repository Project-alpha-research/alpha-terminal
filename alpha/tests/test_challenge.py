"""`challenge`: the money of a whole cycle of attempts, with the rules as the owner typed them.

The walk itself is tested in `test_challenge_walk.py`. The expected figures without an edge are
literals from the order, worked out before this module was written.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.challenge import RulesError, challenge, cycle, draw, read_rules
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.reports.words import FORBIDDEN_WORDS

from alpha_validation.propfirm import PropFirmRules

NEEDED = {"account": 50_000, "target": 3_000, "max_loss": 2_000, "trailing": False, "fee": 165}
FULL = {**NEEDED, "min_days": 2, "share": 0.9, "min_payout": 1_000, "min_funded_days": 5}
MANY = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 390, 7)]'


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture(scope="module")
def no_edge() -> np.ndarray:
    returns = np.random.default_rng(3).normal(0, 0.01, 2520)
    return returns - returns.mean()


def backtest(frame: pd.DataFrame, timeframe: str = "1d", **options: object) -> int:
    AlphaEngine().run(MANY, frame, "TEST", timeframe, options)
    return len(read_rows())


def with_returns(run: int, returns: np.ndarray) -> int:
    """A copy of the row of `run` whose stored result has these returns."""
    row = read_rows()[run - 1]
    result = {"ts": [], "returns": list(returns), "trades": [], "capital": 1e5}
    kept = {k: v for k, v in row.items() if k not in ("run_index", "recorded_at", "schema")}
    return append_row({**kept, "result_sha256": store_result(result)})["run_index"]


def figures(returns: np.ndarray, rules: Mapping, attempts: int) -> dict:
    paths = returns[draw(len(returns), 252, np.random.default_rng(1))]
    return cycle(paths, read_rules(rules), attempts)


def test_no_edge_and_a_dear_fee_lose_money(no_edge: np.ndarray) -> None:
    dear, cheap = (figures(no_edge, {**FULL, "fee": fee}, 1) for fee in (1_000, 165))
    assert dear["reached"] == pytest.approx(0.3996, abs=5e-5)
    assert dear["paid"] == pytest.approx(0.2522, abs=5e-5)
    assert dear["mean"] == pytest.approx(-177.3, abs=0.05) and dear["median"] == -1_000
    assert cheap["mean"] == pytest.approx(657.7, abs=0.05) and cheap["median"] == -165
    assert dear["even_fee"] == pytest.approx(822.7, abs=0.05)
    assert cheap["even_fee"] == pytest.approx(dear["even_fee"], abs=1e-9)
    four = figures(no_edge, {**FULL, "fee": 1_000}, 4)
    assert four["reached"] == pytest.approx(0.8696, abs=5e-5)
    assert four["mean"] == pytest.approx(-839.2, abs=0.05)
    assert four["attempts"] == pytest.approx(3.948, abs=5e-4)


@pytest.mark.parametrize("funded_fee", [0, 120])
def test_the_fee_at_which_the_mean_is_nothing(no_edge: np.ndarray, funded_fee: float) -> None:
    rules = {**FULL, "funded_fee": funded_fee}
    even = figures(no_edge, rules, 1)["even_fee"]
    assert figures(no_edge, {**rules, "fee": even}, 1)["mean"] == pytest.approx(0, abs=1e-6)


def test_each_typed_rule_reaches_the_walk_and_the_others_have_their_stated_value() -> None:
    plain = read_rules(NEEDED)
    assert plain.firm == PropFirmRules(
        account_size=50_000,
        profit_target=3_000,
        max_drawdown=2_000,
        trailing=False,
        lock_at_profit=None,
        daily_loss_limit=None,
        min_trading_days=0,
        profit_split=0.8,
        min_payout=0,
        min_funded_days=1,
        eval_fee=165,
    )
    assert plain.funded_fee == 0
    more = {**FULL, "trailing": True, "lock_at": 1_500, "daily_loss": 700, "funded_fee": 9}
    typed = read_rules(more)
    assert (typed.firm.lock_at_profit, typed.firm.daily_loss_limit) == (1_500, 700)
    assert (typed.firm.trailing, typed.firm.min_trading_days, typed.funded_fee) == (True, 2, 9)
    assert (typed.firm.min_funded_days, typed.firm.min_payout) == (5, 1_000)


def test_the_text_of_a_run(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    got = challenge(run, FULL)
    said = str(got)
    assert len(said) < 3_000
    assert f"Run {run}: TEST 1d" in said and "commission 0.10% a side" in said
    assert "as you typed them" in said
    for shown in ("account 50,000", "target 3,000", "max_loss 2,000", "trailing no", "fee 165"):
        assert shown in said
    for shown in ("min_days 2", "share 0.9", "min_payout 1,000", "min_funded_days 5"):
        assert shown in said
    assert "Not given, so set here: daily_loss none, lock_at none, funded_fee 0." in said
    for sentence in (
        "The limits are read at the end of each day. A firm that measures inside the day ends more "
        "accounts than this.",
        "The mean is made by few paths; look at the median.",
        "The firm can change its rules and can refuse a payout; that is not in here.",
        "This is a price of a bet, not a reason to take it.",
        "with no edge at all",
        "at the size of the test; size=0.5 halves each day",
    ):
        assert sentence in said
    assert not set(re.findall(r"[a-z]+", said.casefold())) & set(FORBIDDEN_WORDS)
    assert "$" not in said and "nan" not in said


def test_the_figures_in_the_text_are_those_of_the_same_paths(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    got = challenge(run, NEEDED)
    returns = np.array(load_run(run).result["returns"])
    paths = returns[draw(len(returns), 252, np.random.default_rng(7))]
    assert got.data["run"]["1"] == cycle(paths, read_rules(NEEDED), 1)
    assert got.data["run"]["4"] == cycle(paths, read_rules(NEEDED), 4)
    flat = (returns - returns.mean())[draw(len(returns), 252, np.random.default_rng(7))]
    assert got.data["no edge"]["4"] == cycle(flat, read_rules(NEEDED), 4)
    line = next(x for x in str(got).split("\n") if x.startswith("Reached the target"))
    assert f"{got.data['run']['1']['reached'] * 100:.1f}%" in line


def test_without_an_edge_a_dear_offer_is_named_and_a_cheap_one_is_not(walk400) -> None:
    run = backtest(walk400)
    sentence = "Without an edge this offer costs money on average."
    dear = challenge(run, {**FULL, "fee": 20_000})
    assert dear.data["no edge"]["1"]["mean"] < 0 and sentence in str(dear)
    # A run that gains each day still says what the same offer costs without its edge.
    gains = with_returns(run, np.random.default_rng(6).normal(0.004, 0.01, 500))
    good = challenge(gains, {**FULL, "fee": 1_500})
    assert good.data["run"]["1"]["mean"] > 0 > good.data["no edge"]["1"]["mean"]
    assert sentence in str(good)
    free = challenge(run, {**FULL, "fee": 0})
    assert free.data["run"]["1"]["lost_money"] == 0  # a path that ends at 0 lost nothing
    assert free.data["no edge"]["1"]["mean"] >= 0 and sentence not in str(free)


def test_attempts_that_follow_each_other_are_shown_beside_the_formula(walk400) -> None:
    # Each day equals the day before for 20 days, so good and bad weeks come in long stretches.
    returns = np.repeat(np.random.default_rng(4).normal(0, 0.01, 60), 20)
    run = with_returns(backtest(walk400), returns)
    got = challenge(run, FULL)
    one, walked = (got.data["run"][n]["reached"] for n in ("1", "4"))
    formula = 1 - (1 - one) ** 4
    assert got.data["formula"] == pytest.approx(formula)
    said = str(got)
    assert (
        f"If one attempt works in {one * 100:.1f}% of cases, 4 would give {formula * 100:.1f}%"
        in said
    )
    assert "only when they do not depend on each other" in said
    assert (
        f"On paths that keep only about 5 days together, 4 attempts gave {walked * 100:.1f}%."
        in said
    )


SMALL = {"account": 100, "target": 5, "max_loss": 5, "trailing": False, "fee": 1}


def test_the_true_order_of_good_and_bad_years_by_hand(walk400: pd.DataFrame) -> None:
    # Five good days make 5.1%, so start days 0 to 495 reach the target; after them only bad days
    # follow, and every attempt is lost. That is 496 of 901 start days, with 1 attempt and with 4.
    run = with_returns(backtest(walk400), np.repeat([0.01, -0.01], 500))
    got = challenge(run, SMALL, days=100)
    order = got.data["true order"]
    assert (order["days"], order["start days"]) == (100, 901)
    assert order["1"] == order["4"] == pytest.approx(496 / 901)
    assert got.data["formula"] > 0.9 and got.data["run"]["4"]["reached"] > 0.8
    assert (
        "In the true order of the run's days, from each of 901 start days, one attempt worked in "
        "55.0% and 4 in a row in 55.0%. These start days share most of their days, so they are "
        "few separate cases." in str(got)
    )


def test_days_by_chance_give_both_figures_and_no_judgement(walk400: pd.DataFrame) -> None:
    returns = np.random.default_rng(1).normal(0, 0.003, 2520)
    run = with_returns(backtest(walk400), returns - returns.mean())
    rules = {"account": 50_000, "target": 1_500, "max_loss": 1_500, "trailing": False, "fee": 165}
    got = challenge(run, rules)
    said = str(got)
    assert got.data["true order"]["start days"] == 2269
    for figure in (got.data["run"]["4"]["reached"], got.data["true order"]["4"]):
        assert 0 < figure < 1 and f"{figure * 100:.1f}%" in said
    words = set(re.findall(r"[a-z]+", said.casefold()))
    assert not words & {"better", "best", "worse", "right", "wrong", "correct", "real"}


@pytest.mark.parametrize("length", [200, 252])
def test_a_run_no_longer_than_the_days_takes_half_of_itself(walk400, length: int) -> None:
    run = with_returns(backtest(walk400), np.random.default_rng(2).normal(0, 0.01, length))
    got = challenge(run, NEEDED)
    order = got.data["true order"]
    assert (order["days"], order["start days"]) == (length // 2, length // 2 + 1)
    assert (
        f"The run has only {length} days, so each start day has {length // 2} days here, half of "
        "the run, and not 252." in str(got)
    )


def test_one_day_more_than_the_days_gives_two_start_days(walk400: pd.DataFrame) -> None:
    run = with_returns(backtest(walk400), np.random.default_rng(2).normal(0, 0.01, 253))
    got = challenge(run, NEEDED)
    assert (got.data["true order"]["days"], got.data["true order"]["start days"]) == (252, 2)
    assert "half of the run" not in str(got)


def test_a_run_under_20_days_is_too_short_for_the_true_order(walk400: pd.DataFrame) -> None:
    first = backtest(walk400)
    returns = np.random.default_rng(2).normal(0, 0.01, 20)
    short = challenge(with_returns(first, returns[:19]), NEEDED)
    assert short.data["true order"] is None
    assert "The run has only 19 days, too short to show this in the true order" in str(short)
    assert challenge(with_returns(first, returns), NEEDED).data["true order"]["days"] == 10


def test_a_cycle_worked_out_by_hand() -> None:
    # Path 1 gains 7% and then 2% twice: day 1 reaches the target, day 2 pays 1,000, day 3 again.
    # Path 2 falls 5% each day: three accounts are lost and three fees are paid.
    paths = np.array([[0.07, 0.02, 0.02], [-0.05, -0.05, -0.05]])
    typed = read_rules({**NEEDED, "fee": 100, "funded_fee": 40, "share": 0.5})
    got = cycle(paths, typed, 4)
    first, second = 0.5 * 2_000 - 100 - 40, -300
    assert (got["reached"], got["paid"], got["lost_money"]) == (0.5, 0.5, 0.5)
    assert got["first_payout_day"] == 2 and got["attempts"] == 2
    assert got["mean"] == got["median"] == pytest.approx((first + second) / 2)
    assert got["low"] == pytest.approx(second + 0.05 * (first - second))
    assert got["high"] == pytest.approx(first - 0.05 * (first - second))
    assert got["unfinished"] == 0.5
    # 1,000 less 40 over both paths, for four fees in all.
    assert got["even_fee"] == pytest.approx(960 / 4)


def test_a_rule_that_changes_nothing_is_named_and_the_longest_text_stays_short(walk400) -> None:
    run = backtest(walk400)
    unused = "lock_at changes nothing here"
    assert unused in str(challenge(run, {**NEEDED, "lock_at": 1_500}))
    trails = {**NEEDED, "trailing": True, "lock_at": 1_500}
    assert unused not in str(challenge(run, trails))
    large = {"account": 1_000_000, "target": 100_000, "max_loss": 100_000, "fee": 12_345.67}
    rules = {**FULL, **large, "daily_loss": 50_000.5, "lock_at": 99_999.5, "funded_fee": 1_234.5}
    said = str(challenge(run, rules, size=12.345, attempts=1_000, days=300))
    assert len(said) < 3_000


def test_half_the_size_halves_each_day(walk400: pd.DataFrame) -> None:
    first = backtest(walk400)
    returns = np.array(load_run(first).result["returns"])
    half = with_returns(first, returns * 0.5)
    wanted = challenge(half, NEEDED).data
    got = challenge(first, NEEDED, size=0.5)
    assert got.data["run"] == wanted["run"] and got.data["no edge"] == wanted["no edge"]
    assert "0.5 times the size of the test" in str(got)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"fee": None}, "fee"),
        ({"max_loss": None, "trailing": None}, "max_loss, trailing"),
        ({"colour": 1}, "colour"),
        ({"target": -3_000}, "target"),
        ({"share": 90}, "share"),
        ({"trailing": "yes"}, "trailing"),
        ({"account": "50k"}, "account"),
        ({"min_days": 2.5}, "min_days"),
        ({"daily_loss": 0}, "daily_loss"),
        ({"fee": float("nan")}, "fee"),
        ({"fee": True}, "fee"),
    ],
)
def test_a_rule_that_cannot_be_used_is_one_sentence(change: dict, said: str) -> None:
    rules = {k: v for k, v in {**NEEDED, **change}.items() if v is not None}
    with pytest.raises(RulesError) as problem:
        read_rules(rules)
    assert said in str(problem.value)
    assert "\n" not in str(challenge(1, rules)) and said in str(challenge(1, rules))
    assert read_rows() == []


def test_rules_that_are_no_table_and_numbers_that_cannot_be(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    assert "account, target, max_loss, trailing, fee" in str(challenge(run))
    assert "account" in str(challenge(run, "50k"))
    for wrong in ({"size": 0}, {"size": float("inf")}, {"attempts": 0}, {"days": 0}):
        text = str(challenge(run, NEEDED, **wrong))
        assert next(iter(wrong)) in text and "\n" not in text
    assert len(read_rows()) == 1


def test_a_run_that_is_not_daily_or_not_there_is_one_sentence(walk400: pd.DataFrame) -> None:
    hourly = walk400.assign(ts=1262304000 + np.arange(400) * 3600)
    text = str(challenge(backtest(hourly, "1h"), NEEDED))
    assert "\n" not in text and "daily bars" in text and "1h" in text
    assert "There is no run 9." in str(challenge(9, NEEDED))
    assert len(read_rows()) == 1


def test_a_run_with_one_return_is_one_sentence(walk400: pd.DataFrame) -> None:
    run = with_returns(backtest(walk400), np.array([0.01]))
    assert "\n" not in str(challenge(run, NEEDED))


def test_one_row_and_no_try(walk400: pd.DataFrame) -> None:
    run = backtest(walk400)
    before = earlier_looks(read_rows(), "TEST|1d", "")
    said = str(challenge(run, FULL, size=0.5, attempts=3, days=100))
    row = read_rows()[-1]
    assert len(read_rows()) == 2
    assert (row["kind"], row["look"], row["variants"]) == ("look", "challenge", 0)
    assert row["options"] == {
        "run": run,
        **FULL,
        "daily_loss": None,
        "lock_at": None,
        "funded_fee": 0,
        "size": 0.5,
        "attempts": 3,
        "days": 100,
    }
    assert earlier_looks(read_rows(), "TEST|1d", "") == before
    assert "it adds no try" in said and "over 100 days" in said
    assert "3 attempts" in said


def test_one_attempt_alone_has_no_formula(walk400: pd.DataFrame) -> None:
    got = challenge(backtest(walk400), NEEDED, attempts=1)
    assert "If one attempt works" not in str(got) and "true order" not in str(got)
    assert "true order" not in got.data
    assert list(got.data["run"]) == ["1"]
    assert len(str(got)) < 3_000


def test_a_run_without_costs_says_so(walk400: pd.DataFrame) -> None:
    assert "not after costs" in str(challenge(backtest(walk400, commission_pct=0), NEEDED))
