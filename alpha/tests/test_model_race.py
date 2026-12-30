"""The model race: several models beside plain momentum. The lab is stood in for."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks, trials
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.lab import LabError
from alpha_terminal.markets.universe import Market
from alpha_terminal.rank_markets import race, rank_markets, study
from alpha_terminal.rank_markets.reading import forward_returns
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import ResearchPanel
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.research.universe import UNIVERSE_NOTE
from alpha_terminal.text import MAX_TEXT

DAYS = pd.bdate_range(end="2026-12-04", periods=900)
MARKETS = 12
FAMILIES = {
    "volume": 0.001,
    "today's bar": 0.03,
    "place in the range": 0.02,
    "size of the swings": 0.004,
    "direction": 0.01,
}
Change = Callable[[str, dict, dict], dict]


@pytest.fixture(autouse=True)
def close(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """A bars library of made-up markets; each price of a day is its close."""
    steps = np.random.default_rng(3).normal(0, 0.01, (len(DAYS), MARKETS))
    names = [f"S{m:02d}" for m in range(MARKETS)]
    frame = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=DAYS, columns=names)
    markets = tuple(Market(name, "stock") for name in names)
    panel = ResearchPanel(*[frame] * 5, markets=markets, missing=(), short=())
    monkeypatch.setattr(study, "load_panel", lambda *_: panel)
    return frame


def lab(monkeypatch: pytest.MonkeyPatch, change: Change | None = None) -> list[tuple]:
    """A lab whose models answer random scores; `change` may set parts of one model's answer."""
    seen: list[tuple] = []

    def run(program: str, payload: dict, timeout: float) -> dict:
        seen.append((program, payload, timeout))
        shape = payload["bars"]["close"].shape
        answers = []
        for number, name in enumerate(payload["models"]):
            scores = np.random.default_rng(number).normal(size=(2, *shape))
            scores[:, : payload["folds"][0]["read"][0]] = np.nan
            one = {"name": name, "scores": scores[0], "shuffled": scores[1:], "families": FAMILIES}
            answers.append(one | (change(name, payload, one) if change else {}))
        return {"models": answers}

    monkeypatch.setattr(race, "run_lab", run)
    return seen


def missing(*names: str) -> Change:
    reason = {"missing": "the lab does not hold the package xgboost"}
    return lambda name, payload, one: reason if name in names else {}


def line(text: str, start: str) -> str:
    return next(row for row in text.splitlines() if row.startswith(start))


def test_without_models_the_text_is_the_one_of_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """The text below was printed by the call before it could take `models`."""

    def run(program: str, payload: dict, timeout: float) -> dict:
        scores = np.random.default_rng(0).normal(size=(6, len(DAYS), MARKETS))
        scores[:, : payload["folds"][0]["read"][0]] = np.nan
        today = np.arange(MARKETS, dtype=float)
        return {"scores": scores[0], "shuffled": scores[1:], "today": today, "fits": []}

    monkeypatch.setattr(study, "run_lab", run)
    assert rank_markets().text == BEFORE
    assert "models" not in read_rows()[0]["options"]


def test_the_race_of_an_own_list_is_not_called_the_research_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab(monkeypatch)
    group = rank_markets(models=["linear"]).text
    own = rank_markets(models=["linear"], symbols=["S00", "S01", "S02"]).text
    assert UNIVERSE_NOTE in group.split("\n")[0] and "your own list" not in group
    assert "The markets are your own list; " in own.split("\n")[0]
    assert "Home" not in own and "1,000 stocks" not in own


def test_right_scores_have_a_rank_correlation_of_1_and_their_twin_near_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def right(name: str, payload: dict, one: dict) -> dict:
        return {"scores": forward_returns(payload["bars"]["open"], 5)}

    lab(monkeypatch, right)
    got = rank_markets(models=["lightgbm"])
    found = got.data["lines"]["lightgbm"]
    assert found["rank_corr"]["mean"] == pytest.approx(1.0)
    assert abs(found["shuffled"]) < 0.1
    assert line(got.text, "LightGBM less momentum").endswith(": above.")
    assert "+1.000 (+1.000 to +1.000)" in line(got.text, "LightGBM  ")


def test_scores_upside_down_are_below_momentum(monkeypatch: pytest.MonkeyPatch) -> None:
    lab(monkeypatch, lambda n, p, one: {"scores": -forward_returns(p["bars"]["open"], 5)})
    assert line(rank_markets(models=["linear"]).text, "Linear less momentum").endswith(": below.")


def test_the_scores_of_momentum_differ_from_momentum_by_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def same(name: str, payload: dict, one: dict) -> dict:
        return {"scores": race.momentum_scores(pd.DataFrame(payload["bars"]["close"]))}

    lab(monkeypatch, same)
    got = rank_markets(models=["linear"])
    assert "Linear less momentum: +0.000 (+0.000 to +0.000): cannot be told apart." in got.text
    first, second = got.data["lines"]["momentum"], got.data["lines"]["linear"]
    assert first["rank_corr"] == second["rank_corr"]
    assert first["top_less_all"] == second["top_less_all"]


def test_momentum_by_hand_whatever_the_last_20_bars_are() -> None:
    t = 299
    prices = np.random.default_rng(1).uniform(50, 200, 300)
    prices[t - 252], prices[t - 21] = 100, 150
    for last in (1.0, 9.0):
        prices[t - 20 :] = last
        assert race.momentum_scores(pd.DataFrame({"A": prices}))[t, 0] == pytest.approx(0.5)


def test_momentum_counts_each_markets_own_bars() -> None:
    prices = pd.Series(np.random.default_rng(1).uniform(50, 200, 300))
    holes = prices.set_axis(np.delete(np.arange(310), np.s_[280:290])).reindex(range(310))
    got = race.momentum_scores(pd.DataFrame({"A": holes}))[:, 0]
    assert np.isnan(got[280:290]).all()
    assert got[309] == pytest.approx(prices[299 - 21] / prices[299 - 252] - 1)


def test_later_bars_change_no_earlier_score_of_momentum(close: pd.DataFrame) -> None:
    cut, later = 700, close.copy()
    later.iloc[cut + 1 :] *= np.random.default_rng(9).uniform(0.5, 2, (len(DAYS) - cut - 1, 12))
    first, second = race.momentum_scores(close), race.momentum_scores(later)
    np.testing.assert_array_equal(first[: cut + 1], second[: cut + 1])
    assert not np.array_equal(first[cut + 1 :], second[cut + 1 :])


def test_the_twin_of_momentum_gives_each_market_one_other_market_every_day() -> None:
    scores = np.arange(8.0) + 100 * np.arange(50)[:, None]  # the market is score % 100
    scores[10:20, 3] = np.nan
    got = race.handed_on(scores, 7)
    assert (np.isnan(got) == np.isnan(scores)).all()
    source = got % 100
    assert (source != np.arange(8)).all()
    whole_days = np.delete(source, np.s_[10:20], axis=0)
    assert (whole_days == whole_days[0]).all()
    # A market without a score is passed over: one other market gets another giver, no more.
    assert (source[15] != source[0]).sum() == 2


def test_days_a_model_has_no_scores_for_are_left_out_for_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab(monkeypatch)
    whole = rank_markets(models=["linear", "lightgbm"])

    def holes(name: str, payload: dict, one: dict) -> dict:
        one["scores"][700:800] = np.nan
        return one if name == "linear" else {}

    # A second call must draw its own scores, so the holes stay in this one.
    lab(monkeypatch, holes)
    got = rank_markets(models=["linear", "lightgbm"])
    read = whole.data["read_days"]
    assert got.data["read_days"] == read - 100
    assert f"Read on {read - 100} unseen days" in got.text
    assert "100 days are left out for every line, because one line had no scores." in got.text
    assert "days are left out for every line" not in whole.text
    for name in ("momentum", "lightgbm"):
        assert got.data["lines"][name]["rank_corr"] != whole.data["lines"][name]["rank_corr"]


def test_a_market_a_model_has_no_scores_for_is_left_out_for_all(
    monkeypatch: pytest.MonkeyPatch, close: pd.DataFrame
) -> None:
    """Else two lines rank different markets, and their difference is not between two models."""

    def right_but_one(name: str, payload: dict, one: dict) -> dict:
        right = race.momentum_scores(close)
        right[:, 0] = np.nan
        return {"scores": right}

    lab(monkeypatch, right_but_one)
    got = rank_markets(models=["linear"])
    assert got.data["differences"]["linear"]["range"] == pytest.approx((0, 0))


def test_a_missing_model_is_named_and_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    lab(monkeypatch, missing("xgboost"))
    got = rank_markets(models=["linear", "xgboost"])
    assert "Not run: XGBoost (the lab does not hold the package xgboost)." in got.text
    assert "Linear less momentum" in got.text and "XGBoost less momentum" not in got.text
    assert "The best of 2 lines is partly luck." in got.text
    (row,) = read_rows()
    assert (row["variants"], len(row["variant_sharpes"])) == (2, 2)


def test_a_model_left_out_for_time_is_to_be_asked_for_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def late(name: str, payload: dict, one: dict) -> dict:
        return {"missing": "the time was used up"} if name == "neural" else {}

    lab(monkeypatch, late)
    text = rank_markets(models=["linear", "neural"]).text
    assert "Not run: Small network (the time was used up; ask for it alone)." in text


def test_with_every_model_missing_momentum_stands_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    lab(monkeypatch, missing("xgboost", "catboost"))
    got = rank_markets(models=["xgboost", "catboost"])
    assert list(got.data["lines"]) == ["momentum"]
    assert "No model ran, so momentum stands alone." in got.text
    assert "less momentum" not in got.text and "partly luck" not in got.text
    assert read_rows()[0]["variants"] == 1


def test_the_lab_gets_420_seconds_for_the_models_and_540_in_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = lab(monkeypatch)
    rank_markets(models=["momentum", "neural"])
    ((program, payload, timeout),) = seen
    assert (program, payload["models"], payload["deals"]) == ("rank_models", ["neural"], 1)
    assert (payload["seconds"], timeout) == (420, 540)
    assert "neural" not in rank_markets.__doc__


@pytest.mark.parametrize("models", [["momentum"], "momentum", []])
def test_momentum_alone_starts_no_lab(
    monkeypatch: pytest.MonkeyPatch, models: list[str] | str
) -> None:
    seen = lab(monkeypatch)
    got = rank_markets(models=models)
    assert not seen and list(got.data["lines"]) == ["momentum"]
    assert "Not run" not in got.text
    assert got.text.endswith("Recorded as run 1, counted as 1 try.")


def test_wrong_models_are_one_plain_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = lab(monkeypatch)
    with pytest.raises(ResearchError, match="no model named 'forest'. The known ones: momentum, l"):
        rank_markets(models=["linear", "forest"])
    with pytest.raises(ResearchError, match="At most 4 models besides momentum"):
        rank_markets(models=["linear", "lightgbm", "xgboost", "catboost", "neural"])
    assert not seen and not read_rows()


def test_one_row_counts_each_line_as_a_try(monkeypatch: pytest.MonkeyPatch) -> None:
    lab(monkeypatch)
    for models in (["linear", "lightgbm"], ["momentum", "linear", "lightgbm"], ["linear"]):
        rank_markets(models=models)
    first, again, other = read_rows()
    assert (first["kind"], first["variants"], len(first["variant_sharpes"])) == (
        "rank_markets", 3, 3,
    )  # fmt: skip
    assert first["look_key"] == again["look_key"] != other["look_key"]
    assert trials.earlier_looks([first, again], "PANEL:stock|1d", "another look")[0] == 3


def test_the_recorded_sharpe_is_that_of_the_top_third_less_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab(monkeypatch, lambda n, p, one: {"scores": forward_returns(p["bars"]["open"], 5)})
    data = rank_markets(models=["linear"]).data
    momentum, right = read_rows()[0]["variant_sharpes"]
    assert right > 1 > momentum
    assert np.sign(momentum) == np.sign(data["lines"]["momentum"]["top_less_all"]["mean"])


def test_a_lab_that_fails_leaves_a_row_that_counts_as_no_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(program: str, payload: dict, timeout: float) -> dict:
        raise LabError("The lab is not installed.")

    monkeypatch.setattr(race, "run_lab", broken)
    with pytest.raises(LabError, match="not installed"):
        rank_markets(models=["linear"])
    (row,) = read_rows()
    assert (row["error"], row["variants"], row["labels"]) == (
        "The lab is not installed.", 0, ["error"],
    )  # fmt: skip


def test_a_ledger_that_fails_never_withholds_the_race(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(row: dict) -> dict:
        raise LedgerError("disk full")

    lab(monkeypatch)
    monkeypatch.setattr(looks, "append_row", broken)
    text = rank_markets(models=["linear"], commission_pct=0).text
    assert "Not recorded" in text and "not after costs" in text and "less momentum" in text


def test_what_a_model_used_is_said_only_when_it_found_something(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def one_right(name: str, payload: dict, one: dict) -> dict:
        right = forward_returns(payload["bars"]["open"], 5)
        return {"scores": right} if name == "linear" else {}

    lab(monkeypatch, one_right)
    text = rank_markets(models=["linear", "lightgbm"]).text
    assert "Linear used: today's bar 0.030, place in the range 0.020, direction 0.010." in text
    assert "LightGBM: It found nothing, so what it used says nothing." in text
    assert "single inputs that say the same thing share their weight" in text


def test_the_longest_text_stays_short_and_grades_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def right(name: str, payload: dict, one: dict) -> dict:
        one["scores"][700:800] = np.nan
        after = forward_returns(payload["bars"]["open"], 5)
        return {"scores": np.where(np.isfinite(one["scores"]), after, np.nan)}

    lab(monkeypatch, right)
    text = rank_markets(models=["linear", "lightgbm", "xgboost", "neural"]).text
    assert len(text) < MAX_TEXT
    assert text.count("survivors only") == 1 and "0.10% a side (default)" in text
    assert "more note" not in text and "every line on the same days and markets" in text
    assert "For today's list run rank_markets()." in text
    said = set(text.lower().replace(".", " ").replace(",", " ").split())
    assert not said & set(FORBIDDEN_WORDS) and "better model" not in text


BEFORE = f"""\
Rank markets: 12 markets, daily bars 2023-06-26 to 2026-12-04 (900 days). UTC days. \
{UNIVERSE_NOTE}
Model: LightGBM on Qlib's 158 Alpha158 features. It learns which markets do better over the 5 \
days after the next open. One fit a year, only on the days before that year, with 6 days left \
out on each side of the days that stop the fit.
Read on 258 unseen days, 2025-12-02 to 2026-11-26. Entry: next day's open; exit: the open 5 \
days later. Costs: 0.10% a side (default), on what changes hands.
Mean per 5 days (95% range of the mean) | earlier part | last third of the time | lowest and \
highest of 5 models with shuffled labels. With nothing to find, the model still falls outside \
those 5 about 33% of the time.
rank correlation: +0.006 (-0.037 to +0.048) | earlier +0.008 | recent -0.000 | shuffled -0.031 \
to +0.011
top third: -0.13% (-0.36% to +0.10%) | earlier -0.16% | recent -0.08% | shuffled -0.23% to \
-0.12%
bottom third: -0.08% (-0.31% to +0.15%) | earlier -0.10% | recent -0.04% | shuffled -0.16% to \
-0.05%
all equally: -0.00% (-0.22% to +0.21%) | earlier -0.02% | recent +0.02% | shuffled -0.00% to \
-0.00%
top less all: -0.13% (-0.25% to +0.00%) | earlier -0.14% | recent -0.10% | shuffled -0.22% to \
-0.11%
top less bottom (both sides pay): -0.32% (-0.51% to -0.13%) | earlier -0.32% | recent -0.32% | \
shuffled -0.40% to -0.24%
Rank correlation by year: 2025 +0.050, 2026 +0.001.
Ranking on 2026-12-04: 12 markets, 12 different scores ("=" joins equal ones). Highest: S11, \
S10, S09, S08, S07, S06. Lowest: S05, S04, S03, S02, S01, S00.
The rank correlation cannot be told apart from 0.
The top third cannot be told apart from holding all the markets equally.
The top third lost money after costs.
The bottom third lost money after costs.
Recorded as run 1, counted as 1 try."""
