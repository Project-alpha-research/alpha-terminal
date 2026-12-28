"""The six lessons: each runs, and what it claims is true in its figures for other seeds too.

A lesson that rests on a lucky seed would teach something false, so every claim is checked on 20
other seeds through `figures(seed)`, and must hold on at least 16 of them.
"""

from __future__ import annotations

import pkgutil
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.learn import card_for, lesson
from alpha_terminal.learn.lessons import (
    LESSONS,
    costs,
    factor_and_model,
    leaks,
    luck,
    missing_data,
    trends,
)
from alpha_terminal.learn.lessons.market import bars, following, hold_while
from alpha_terminal.reports.words import FORBIDDEN_WORDS

IDS = ["missing-data", "factor-and-model", "costs", "luck", "leaks", "trends"]
OTHER_SEEDS = range(100, 120)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    append_row({"kind": "run", "market": "SPY|1d", "readings": {}, "labels": []})
    return folder


def losers_are_missing(f: dict) -> bool:
    return f["left_mean"] > f["all_mean"] and f["left"] == 40


def noise_fits_the_past(f: dict) -> bool:
    return f["noise_first"] > f["model_first"] and f["noise_second"] < f["model_second"]


def costs_eat_the_frequent_rule(f: dict) -> bool:
    often, seldom = (f[name][0.20] for name in ("often", "seldom"))
    return often["paid"] > seldom["paid"] and often["trades"] > seldom["trades"]


def many_tries_look_better(f: dict) -> bool:
    return f["best"][1] <= f["best"][10] <= f["best"][100]


def the_cheat_is_seen(f: dict) -> bool:
    return f["honest"]["flags"] == 0 < f["cheat"]["flags"]


def a_trend_helps_the_trend_rule(f: dict) -> bool:
    return f["follow"]["sharpe"] > f["none"]["sharpe"]


CLAIMS: list[tuple[object, Callable[[dict], bool]]] = [
    (missing_data, losers_are_missing),
    (factor_and_model, noise_fits_the_past),
    (costs, costs_eat_the_frequent_rule),
    (luck, many_tries_look_better),
    (trends, a_trend_helps_the_trend_rule),
]


def test_the_list_names_the_six_with_their_questions() -> None:
    said = str(lesson())
    assert [one.id for one in LESSONS] == IDS
    for one in LESSONS:
        assert one.id in said and one.question in said


@pytest.mark.parametrize("name", IDS)
def test_a_lesson_runs_twice_the_same_and_records_nothing(name: str) -> None:
    before = ledger_path().read_bytes()
    said = str(lesson(name))
    assert said == str(lesson(name))
    assert ledger_path().read_bytes() == before
    assert len(said) < 2500
    assert not set(re.findall(r"[a-z]+", said.casefold())) & set(FORBIDDEN_WORDS)
    assert "nan" not in said and "$" not in said
    one = next(one for one in LESSONS if one.id == name)
    assert said.startswith(f"{one.title}\n{one.question}\n")
    # The last line names a card that exists and the next lesson.
    card, following = re.search(
        r'print\(explain\("(.+?)"\)\); print\(lesson\("(.+?)"\)\)$', said.split("\n")[-1]
    ).groups()
    assert card_for(card).id == card
    assert following == IDS[(IDS.index(name) + 1) % 6]


def test_every_call_that_a_lesson_prints_imports() -> None:
    found = {
        f"{module}:{name.strip()}"
        for one in LESSONS
        for module, names in re.findall(
            r"from (alpha_terminal[\w.]*) import ([\w, ]+);", str(lesson(one.id))
        )
        for name in names.split(",")
    }
    assert "alpha_terminal.ideas.published_returns:published" in found
    assert all(callable(pkgutil.resolve_name(call)) for call in found)


def test_the_trend_lesson_ends_with_the_published_effect_and_does_not_run_it() -> None:
    said = str(lesson("trends")).split("\n")[-2]
    assert said.startswith("Momentum before and after it was published: ")
    assert said.endswith("print(published('momentum'))")


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("Luck", "luck"),
        ("why the best of many tests looks good", "luck"),
        ("missing data", "missing-data"),
        ("what is a factor", "factor-and-model"),
        ("costs", "costs"),
        ("cheating", "leaks"),
        ("why may trends last?", "trends"),
    ],
)
def test_words_find_their_lesson(said: str, name: str) -> None:
    assert lesson(said).data["lesson"] == name


def test_an_unknown_lesson_gives_the_list() -> None:
    assert str(lesson("asdf")).endswith(str(lesson()))
    assert "No lesson fits these words." in str(lesson("asdf"))


@pytest.mark.parametrize(("module", "claim"), CLAIMS, ids=lambda v: getattr(v, "__name__", ""))
def test_the_claim_holds_for_the_shown_seed_and_for_others(module, claim) -> None:
    assert claim(module.figures(module.SEED))
    assert sum(claim(module.figures(seed)) for seed in OTHER_SEEDS) >= 16


def test_the_look_ahead_check_sees_the_cheat_and_not_the_honest_rule() -> None:
    # Each check runs the script 16 times, so three other seeds are enough here.
    assert all(the_cheat_is_seen(leaks.figures(seed)) for seed in (leaks.SEED, 100, 101, 102))


def test_the_expected_best_of_empty_tries_is_the_formula() -> None:
    expected = luck.figures(luck.SEED)["expected"]
    assert expected[1] == 0
    assert [round(expected[n], 3) for n in (10, 100)] == [0.050, 0.080]


def test_the_deflated_sharpe_counts_the_tries() -> None:
    for seed in (luck.SEED, 100, 101):
        found = luck.figures(seed)
        assert found["deflated"] < found["alone"]


def test_the_costs_in_the_text_are_those_of_the_dearest_runs() -> None:
    found = costs.figures(costs.SEED)
    said = " ".join(costs.run().split())
    for name in ("often", "seldom"):
        free, dear = found[name][0.0], found[name][0.20]
        assert f"the rule with {dear['trades']} trades paid {dear['paid']:,.0f}" in said
        assert free["paid"] == 0 and dear["net"] < free["net"]
        # The cost that leaves nothing: what one run made before costs over what 1% a side takes.
        small = found[name][0.05]
        even = 0.05 * (small["net"] + small["paid"]) / small["paid"]
        assert found[name]["even"] == pytest.approx(even)


def test_prices_that_follow_and_the_days_a_rule_holds_by_hand() -> None:
    assert following(np.array([0.10, 0.0, 0.02]), 0.5) == pytest.approx([0.10, 0.05, 0.045])
    frame = bars(np.array([0.0, 0.1, 0.1, -0.1, -0.1, 0.1, 0.1]))
    assert frame["open"].tolist()[1:] == frame["close"].tolist()[:-1]
    # Two days rise, so the rule buys at the open after the first and sells at the open after the
    # first fall. It buys again on the last day but one, and the last bar closes that trade.
    script = hold_while("df.close > df.open", 1)
    trades = AlphaEngine()._execute(script, frame, {}, {}, 30)[0]
    assert [(t["entry_i"], t["exit_i"]) for t in trades] == [(2, 4)]
    longer = bars(np.array([0.0, 0.1, 0.1, -0.1, -0.1, 0.1, 0.1, 0.1]))
    trades = AlphaEngine()._execute(script, longer, {}, {}, 30)[0]
    assert [(t["entry_i"], t["exit_i"]) for t in trades] == [(2, 4), (6, 7)]


def test_the_yardstick_of_the_losers_keeps_those_that_left() -> None:
    found = missing_data.figures(missing_data.SEED)
    assert found["all"] == 60 and found["left"] == 40
    # 40 that are left and 20 that left make the mean of all 60.
    whole = (40 * found["left_mean"] + 20 * found["gone_mean"]) / 60
    assert found["all_mean"] == pytest.approx(whole)
    assert found["gone_mean"] < found["all_mean"] < found["left_mean"]
