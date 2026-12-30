"""`bot_test`: the learning bots beside holding, equal weight and a trend rule, on made-up files.

The lab is stood in for, so what a bot answers is known; `test_lab_bot_test.py` runs the real one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import bot_test as study
from alpha_terminal import lab
from alpha_terminal.bot_test import FUNDS, bot_test
from alpha_terminal.engine.kinds import kind_words
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.ideas.memory_records import is_market
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.text import MAX_TEXT

DAYS = pd.bdate_range("2012-01-02", "2020-12-31")
EQUAL = np.r_[np.full(8, 1 / 8), 0.0]
CASH = np.r_[np.zeros(8), 1.0]
Answer = Callable[[int, int], dict]


def noise(days: int, seed: int = 3) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(0.0002, 0.01, (days, 8))
    return 50 * np.exp(np.cumsum(steps, axis=0))


@pytest.fixture
def write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    store = tmp_path / "data" / "main" / "store"
    for folder in ("bars", "actions"):
        (store / folder).mkdir(parents=True)

    def files(
        close: np.ndarray, opened: np.ndarray | None = None, names: Sequence[str] = FUNDS
    ) -> None:
        opened = close if opened is None else opened
        days = DAYS[: len(close)].tz_localize("UTC")
        for n, name in enumerate(names):
            table = {"ts": days, "volume": 1.0, "open": opened[:, n], "close": close[:, n]}
            table |= {"high": close[:, n], "low": close[:, n]}
            pd.DataFrame(table).to_parquet(store / "bars" / f"{name}.parquet", index=False)
            (store / "actions" / f"{name}.json").write_text(json.dumps([]))

    return files


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> dict:
    """What the lab was given; every bot holds equal weights until `lab_says` replaces it."""
    given: dict = {}
    lab_says(monkeypatch, lambda seed, steps: {"weights": np.tile(EQUAL, (steps, 1))}, given)
    return given


def lab_says(monkeypatch: pytest.MonkeyPatch, answer: Answer, given: dict | None = None) -> None:
    def run_lab(program: str, payload: dict, timeout: float) -> dict:
        if given is not None:
            given.update(payload, program=program, timeout=timeout)
        steps = len(payload["read"])
        return {"runs": [{"seed": s, **answer(s, steps)} for s in payload["seeds"]]}

    monkeypatch.setattr(study, "run_lab", run_lab)


def test_bots_that_hold_equal_weights_are_equal_weight(write, asked) -> None:
    write(noise(len(DAYS)))
    found = bot_test()
    rows = found.data["rows"]
    assert rows["Bot, seed 2"] == rows["Equal weight"]
    assert rows["Equal weight"]["year_pct"] != 0
    less = found.data["less"]["equal weight"]
    assert (less["mean"], less["range"]) == (0.0, (0.0, 0.0))
    assert "less equal weight: +0.0 points a year (95% range +0.0 to +0.0" in found.text
    line = next(line for line in found.text.splitlines() if "less equal weight" in line)
    assert "cannot be told apart" in line.lower()
    assert found.data["distance_pct"] == 0.0
    assert "half the differences of the fund weights, 0.0% on average" in found.text


def test_the_figures_of_holding_by_hand(write, asked) -> None:
    """Every fund gains 0.1% a day: a step is 1.001 to the 5th, and the first pays 0.1%."""
    write(np.tile(1.001 ** np.arange(len(DAYS))[:, None], 8))
    held = bot_test().data
    steps = len(asked["read"])
    grown = 1.001 ** (5 * steps) * 0.999
    assert held["rows"]["SPY held"]["year_pct"] == pytest.approx(
        (grown ** (50.4 / steps) - 1) * 100
    )
    # The commission is paid once, at the start: one whole account over all the years.
    assert held["rows"]["SPY held"]["turnover"] == pytest.approx(50.4 / steps)
    assert held["returns"]["SPY held"][0] == pytest.approx(1.001**5 * 0.999 - 1)
    assert held["returns"]["SPY held"][1:] == pytest.approx(1.001**5 - 1)


def test_the_worst_fall_counts_from_the_highest_opening(write, asked) -> None:
    close = np.full((len(DAYS), 8), 100.0)
    close[-300:] = 80.0
    close[-200:] = 90.0
    write(close)
    row = bot_test(commission_pct=0).data["rows"]["SPY held"]
    assert row["worst_fall_pct"] == pytest.approx(20.0)


def test_the_trend_rule_holds_an_eighth_in_each_fund_above_its_price_of_a_year_ago(
    write, asked
) -> None:
    rise = np.where(np.arange(8) < 3, 1.0005, 0.9995)
    write(100 * rise ** np.arange(len(DAYS))[:, None])
    weights = bot_test().data["weights"]["Trend rule"]
    np.testing.assert_allclose(
        weights, np.tile(np.r_[[1 / 8] * 3, [0] * 5, 5 / 8], (len(weights), 1))
    )


def test_all_five_seeds_are_shown_also_when_one_is_far_better(write, asked, monkeypatch) -> None:
    rise = np.where(np.arange(8) == 7, 1.002, 1.0)
    write(noise(len(DAYS)) * rise ** np.arange(len(DAYS))[:, None])
    alone = np.r_[np.zeros(7), 1.0, 0.0]
    lab_says(
        monkeypatch,
        lambda seed, steps: {"weights": np.tile(alone if seed == 3 else EQUAL, (steps, 1))},
    )
    found = bot_test()
    for seed in range(5):
        assert f"Bot, seed {seed}  " in found.text
    assert found.data["middle"] != 3
    assert "this is luck of the draw" in found.text
    [row] = read_rows()
    assert (row["kind"], row["market"], row["symbol"], row["timeframe"]) == (
        "bot_test", "FUNDS8|1w", "FUNDS8", "1w",
    )  # fmt: skip
    assert row["variants"] == 5
    yearly = [found.data["rows"][f"Bot, seed {seed}"]["sharpe"] for seed in range(5)]
    assert np.array(row["variant_sharpes"]) * 50.4**0.5 == pytest.approx(yearly)
    assert row["costs"] == {"on": True, "pct": 0.1, "from": "default"}


def test_a_seed_that_was_not_finished_is_named(write, asked, monkeypatch) -> None:
    write(noise(len(DAYS)))
    lab_says(
        monkeypatch,
        lambda seed, steps: (
            {"missing": "the time was used up"}
            if seed == 4
            else {"weights": np.tile(EQUAL, (steps, 1))}
        ),
    )
    text = bot_test().text
    assert len(re.findall(r"^Bot, seed \d  ", text, re.MULTILINE)) == 4
    assert "Seed 4 was not run: the time was used up." in text
    assert read_rows()[0]["variants"] == 4


def test_what_the_lab_is_given(write, asked) -> None:
    write(noise(len(DAYS)))
    bot_test(commission_pct=0.2)
    learn, read = asked["learn"], asked["read"]
    assert DAYS[learn[-1] + 6] <= pd.Timestamp("2015-12-31")
    last_learned = DAYS.searchsorted(pd.Timestamp("2015-12-31"), side="right") - 1
    assert read[0] - last_learned >= 252
    assert set(np.diff(read)) == {5}
    assert (asked["program"], asked["seconds"], asked["timeout"]) == ("bot_test", 420, 540)
    assert (asked["cost"], asked["every"], asked["seeds"]) == (0.002, 5, [0, 1, 2, 3, 4])
    assert asked["opened"].shape == asked["close"].shape == (len(DAYS), 8)


def test_only_the_days_that_all_funds_have_are_used(write, asked) -> None:
    write(noise(len(DAYS)))
    write(noise(len(DAYS))[:2200, 4:5], names=["TLT"])
    bot_test()
    assert len(asked["close"]) == 2200


def test_later_bars_change_no_earlier_step(write, asked) -> None:
    close = noise(len(DAYS))
    write(close[:2000])
    before = bot_test().data
    changed = close.copy()
    changed[2000:] *= np.random.default_rng(9).uniform(0.5, 2, close[2000:].shape)
    write(changed)
    after = bot_test().data
    for name, returns in before["returns"].items():
        assert len(after["returns"][name]) > len(returns) > 100
        np.testing.assert_array_equal(after["returns"][name][: len(returns)], returns)
        np.testing.assert_array_equal(
            after["weights"][name][: len(returns)], before["weights"][name]
        )


@pytest.mark.parametrize(("up", "word"), [(1.002, "above"), (0.998, "below")])
def test_a_range_without_zero_is_above_or_below(write, asked, monkeypatch, up, word) -> None:
    path = np.ones((len(DAYS), 8))
    path[:, 0] = up ** np.arange(len(DAYS))
    write(noise(len(DAYS)) * path)
    lab_says(monkeypatch, lambda seed, steps: {"weights": np.tile(np.eye(9)[0], (steps, 1))})
    found = bot_test()
    line = next(line for line in found.text.splitlines() if "less equal weight" in line)
    assert f": {word}." in line
    less = found.data["less"]["equal weight"]
    own, other = (found.data["returns"][name] for name in ("Bot, seed 0", "Equal weight"))
    assert less["mean"] == pytest.approx(np.mean(own - other) * 50.4 * 100)
    assert "first two thirds" in found.text


def test_a_bot_in_cash_is_half_away_from_equal_weight(write, asked, monkeypatch) -> None:
    write(noise(len(DAYS)))
    lab_says(monkeypatch, lambda seed, steps: {"weights": np.tile(CASH, (steps, 1))})
    found = bot_test()
    assert found.data["distance_pct"] == pytest.approx(50.0)
    assert found.data["rows"]["Bot, seed 0"]["sharpe"] is None
    assert read_rows()[0]["variant_sharpes"] == []


def test_new_weeks_name_the_first_run(write, asked) -> None:
    said = "The same test was made before on older bars: run 1 on"
    write(noise(len(DAYS))[:-5])
    assert said not in bot_test().text
    write(noise(len(DAYS)))
    assert said in bot_test().text and said not in bot_test(commission_pct=0).text


def test_a_second_look_says_how_many_there_were(write, asked) -> None:
    write(noise(len(DAYS)))
    first, second = bot_test().text, bot_test(commission_pct=0).text
    once = "Read once: a second look with other settings uses these years up."
    assert once in first and once in second
    assert "earlier look" not in first
    assert "The ledger holds 1 earlier look, so this is look 2." in second
    assert "not after costs" in second and "not after costs" not in first
    assert read_rows()[1]["labels"] == ["costs-off"]


def test_without_the_lab_there_is_one_sentence_and_no_row(write, monkeypatch) -> None:
    write(noise(len(DAYS)))
    monkeypatch.setattr(lab, "lab_installed", lambda: False)
    text = bot_test().text
    assert "not installed" in text and "uv sync --frozen --project" in text
    assert "\n" not in text and read_rows() == []


def test_a_lab_without_the_packages_gives_the_install_command_and_no_row(
    write, asked, monkeypatch
) -> None:
    write(noise(len(DAYS)))
    why = "the lab does not hold the package gymnasium"
    lab_says(monkeypatch, lambda seed, steps: {"missing": why})
    text = bot_test().text
    assert why in text and "uv sync --frozen --project" in text
    assert "\n" not in text and read_rows() == []


def test_a_missing_file_is_one_sentence(write, asked) -> None:
    write(noise(len(DAYS)), names=FUNDS[:-1])
    assert bot_test().text.startswith("No long history of USO on this computer.")
    assert not asked and read_rows() == []


def test_files_that_end_too_early_are_one_sentence(write, asked) -> None:
    write(noise(1100))
    assert "end too early" in bot_test().text
    assert not asked and read_rows() == []


def test_a_ledger_that_cannot_be_written_withholds_nothing(write, asked) -> None:
    write(noise(len(DAYS)))
    ledger_path().mkdir(parents=True)
    text = bot_test().text
    assert "Not recorded" in text and "Bot, seed 4  " in text


def test_the_text_is_short_and_grades_nothing(write, asked) -> None:
    write(noise(len(DAYS)))
    bot_test()
    text = str(bot_test())
    assert len(text) < MAX_TEXT
    assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)
    for said in (
        "Eight funds that are still traded today. Dividends are left out, which is hard on the "
        "bond funds. Cash earns nothing here. The worst fall is read at the openings every fifth "
        "day; inside the week it was deeper.",
        "The same method, the same data, another start: this is luck of the draw.",
        "0.10% of traded value a side",
    ):
        assert said in text


def test_the_eight_funds_are_no_single_market_and_the_kind_reads_well() -> None:
    assert not is_market("FUNDS8")
    assert kind_words("bot_test") == "Bot test"
