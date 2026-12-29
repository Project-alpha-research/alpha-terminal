"""Rank markets: the splits, the readings, the text and the ledger row. The lab is stood in for."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks, trials
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.ideas.memory_records import is_market
from alpha_terminal.lab import LabError
from alpha_terminal.rank_markets import rank_markets, study
from alpha_terminal.rank_markets.folds import days_needed, today_fold, yearly_folds
from alpha_terminal.rank_markets.reading import (
    Series,
    costs_paid,
    forward_returns,
    rank_correlation,
    read_scores,
    third_weights,
)
from alpha_terminal.research import bars_store
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.research.universe import UNIVERSE_NOTE
from alpha_terminal.text import MAX_TEXT
from scipy.stats import spearmanr

DAYS = pd.bdate_range(end="2026-12-04", periods=900)


def walk(days: int, markets: int, seed: int = 3) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(0, 0.01, (days, markets))
    return 100 * np.exp(np.cumsum(steps, axis=0))


def fill_library(days: pd.DatetimeIndex, markets: int, names: str = "") -> np.ndarray:
    close = walk(len(days), markets)
    rows = {}
    for m in range(markets):
        price = close[:, m]
        frame = pd.DataFrame(
            {"open": price, "high": price * 1.01, "low": price * 0.99, "close": price,
             "volume": 1e6},
            index=days,
        )  # fmt: skip
        symbol = names[m] if names else f"S{m:02d}"
        bars_store._write_bars(symbol, frame)
        rows[symbol] = {
            "symbol": symbol, "asset_class": "stock", "rows": len(days),
            "first": f"{days[0]:%Y-%m-%d}", "last": f"{days[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-08", "findings": 0,
        }  # fmt: skip
    bars_store._write_index(rows)
    return close


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_no_split_is_fitted_on_a_price_of_the_days_it_is_stopped_or_read_on(horizon: int) -> None:
    for fold in [*yearly_folds(DAYS, horizon), today_fold(DAYS, horizon)]:
        (_, train_end), (valid, valid_end), (read, _) = fold["train"], fold["valid"], fold["read"]
        # The label of day t ends at the open of day t + 1 + horizon.
        assert (train_end - 1) + 1 + horizon < valid
        assert (valid_end - 1) + 1 + horizon < read


def test_the_read_days_follow_each_other_and_start_with_a_year() -> None:
    folds = yearly_folds(DAYS, 5)
    assert folds[0]["read"][0] == days_needed(5)
    assert folds[-1]["read"][1] == len(DAYS)
    for before, after in zip(folds, folds[1:], strict=False):
        assert before["read"][1] == after["read"][0]
        first = after["read"][0]
        assert DAYS[first].year == DAYS[first - 1].year + 1


def test_forward_returns_are_next_open_to_the_open_horizon_days_later() -> None:
    opened = walk(12, 2)
    got = forward_returns(opened, 3)
    assert got[4, 1] == pytest.approx(opened[8, 1] / opened[5, 1] - 1)
    assert np.isnan(got[8:]).all() and np.isfinite(got[:8]).all()


def test_rank_correlation_is_scipys() -> None:
    rng = np.random.default_rng(1)
    scores, returns = rng.normal(size=(6, 9)), rng.normal(size=(6, 9))
    scores[2, 3] = np.nan
    got = rank_correlation(scores, returns)
    for t in range(6):
        ok = np.isfinite(scores[t])
        assert got[t] == pytest.approx(spearmanr(scores[t, ok], returns[t, ok]).statistic)


def test_costs_are_paid_on_what_changes_hands() -> None:
    weights = np.array([[1.0, 0.0], [0.5, 0.5]])
    returns = np.array([[0.1, 0.0], [0.0, 0.0]])
    paid = costs_paid(weights, returns, np.array([True, True]), 1, 0.001)
    # Day 1 buys everything; day 2 sells half and buys half, then sells everything.
    assert paid == pytest.approx([0.001, 0.001 + 0.001])


def test_equal_scores_are_ordered_by_chance_and_not_by_name() -> None:
    returns = np.zeros((400, 9))
    weights = third_weights(np.zeros((400, 9)), returns, np.random.default_rng(5))
    held = (weights["top"] > 0).mean(axis=0)
    assert held.min() > 0.2 and held.max() < 0.47


def test_a_perfect_score_shows_and_the_two_parts_are_the_last_third_apart() -> None:
    opened = walk(300, 9)
    scores = forward_returns(opened, 5)
    read, found = read_scores(scores, opened, DAYS[:300], 5, 0.001, 7)
    assert found["rank_corr"].mean() == pytest.approx(1.0)
    assert found["top"].mean() > found["all"].mean() > found["bottom"].mean()
    recent = found["top"].recent
    assert read[recent][0] >= read[0] + (read[-1] - read[0]) * 2 / 3 > read[~recent][-1]


def test_later_bars_do_not_move_the_readings_of_earlier_days() -> None:
    opened, cut = walk(200, 9), 120
    scores = np.random.default_rng(2).normal(size=opened.shape)
    later = opened.copy()
    later[cut + 1 :] *= 3
    _, first = read_scores(scores, opened, DAYS[:200], 5, 0.001, 7)
    _, second = read_scores(scores, later, DAYS[:200], 5, 0.001, 7)
    known = cut - 5  # the last day whose exit open is at or before the cut
    for name in first:
        assert first[name].values[:known].tolist() == second[name].values[:known].tolist()
    assert first["top"].values[known:].tolist() != second["top"].values[known:].tolist()


def test_every_figure_by_hand_with_one_percent_a_side() -> None:
    """Three markets that gain 10%, nothing and -10% a day, ranked right on three days."""
    opened = 100 * np.cumprod(np.tile([1.1, 1.0, 0.9], (5, 1)), axis=0)
    scores = np.tile([3.0, 2.0, 1.0], (5, 1))
    _, found = read_scores(scores, opened, DAYS[:5], 1, 0.01, 7)
    # The first day buys, the last also sells; a held market is not traded in between.
    assert found["top"].values == pytest.approx([0.09, 0.10, 0.09])
    assert found["bottom"].values == pytest.approx([-0.11, -0.10, -0.11])
    # Thirds that moved to 1.1, 1.0 and 0.9 thirds are traded back: 0.2 / 3 changes hands.
    back = 0.01 * 0.2 / 3
    assert found["all"].values == pytest.approx([-0.01, -back, -back - 0.01])
    assert found["top_less_all"].values == pytest.approx([0.10, 0.10 + back, 0.10 + back])
    # Long one third and short the other: 20% a day, and both sides pay.
    assert found["top_less_bottom"].values == pytest.approx([0.18, 0.20, 0.18])


def test_the_range_is_the_papers_with_students_table_value() -> None:
    """Written from the paper's formula, with t(0.975, 4) = 2.776 from a printed table."""
    n, horizon = 60, 5  # 4 terms: 60 / (3 x 5), below 0.4 x 60^(2/3)
    x = np.random.default_rng(4).normal(0.01, 0.1, n)
    t = np.arange(1, n + 1)
    weights = [np.sqrt(2 / n) * sum(x * np.cos(np.pi * j * (t - 0.5) / n)) for j in range(1, 5)]
    wide = 2.776 * np.sqrt(sum(w * w for w in weights) / 4 / n)
    got = Series(x, t > 40).range(horizon)
    assert got == pytest.approx((x.mean() - wide, x.mean() + wide), rel=1e-3)
    assert Series(x[:14], t[:14] > 9).range(horizon) is None


@pytest.mark.parametrize("days", [120, 380, 1880])
def test_days_that_share_their_outcome_do_not_make_the_range_narrow(days: int) -> None:
    """Daily figures over 20 shared days whose true mean is 0. Resampled blocks of days, the first
    way, left out 0 on 9% to 36% of such series."""
    rng = np.random.default_rng(8)
    out = 0
    for _ in range(1000):
        steps = np.r_[0, np.cumsum(rng.normal(size=days + 20))]
        low, high = Series(steps[20:] - steps[:-20], np.zeros(days + 1, dtype=bool)).range(20)
        out += not low <= 0 <= high
    assert out / 1000 < 0.085


# ── The whole call, with the lab stood in for ─────────────────────────


def stand_in(seen: list | None = None, change: Callable | None = None) -> Callable:
    """A lab that answers random scores; `change` may set others."""

    def run(program: str, payload: dict, timeout: float) -> dict:
        if seen is not None:
            seen.append((program, payload, timeout))
        shape = payload["bars"]["close"].shape
        scores = np.random.default_rng(0).normal(size=(1 + payload["deals"], *shape))
        scores[:, : payload["folds"][0]["read"][0]] = np.nan
        today = np.arange(shape[1], dtype=float)
        answer = {"scores": scores[0], "shuffled": scores[1:], "today": today, "fits": []}
        return answer | (change(payload, answer) if change else {})

    return run


def test_one_call_gives_a_short_text_and_one_ledger_row(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library(DAYS, 12)
    seen: list = []
    monkeypatch.setattr(study, "run_lab", stand_in(seen))
    got = rank_markets()
    assert len(got.text) < MAX_TEXT
    assert "0.10% a side (default)" in got.text and "lowest and highest of 5 models" in got.text
    assert "outside those 5 about 33% of the time" in got.text
    assert got.text.count("survivors only") == 1
    assert got.data["ranking"][0] == "S11" and "Highest: S11, S10" in got.text
    rows = read_rows()
    assert [(row["kind"], row["variants"], row["error"]) for row in rows] == [
        ("rank_markets", 1, None)
    ]
    assert got.text.endswith("Recorded as run 1, counted as 1 try.")
    assert list(runs_frame(rows)["k_rank_markets"]) == [1.0]
    assert seen[0][0] == "rank_markets" and seen[0][2] == study.SECONDS


def test_the_row_is_a_try_at_the_group_and_names_no_single_market(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library(DAYS, 6)
    monkeypatch.setattr(study, "run_lab", stand_in())
    rank_markets()
    rank_markets(symbols=["S00", "S01", "S02"])
    rows = read_rows()
    assert trials.earlier_looks(rows, "PANEL:stock|1d", "another look")[0] == 1
    assert not any(is_market(row["market"].partition("|")[0]) for row in rows)


def test_an_own_list_is_not_called_the_research_list(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library(DAYS, 12)
    monkeypatch.setattr(study, "run_lab", stand_in())
    group, own = rank_markets().text, rank_markets(symbols=["S00", "S01", "S02"]).text
    assert UNIVERSE_NOTE in group.split("\n")[0] and "your own list" not in group
    assert own.split("\n")[0].endswith(
        "The markets are your own list; stocks, funds and coins are survivors only."
    )
    assert "Home" not in own and "1,000 stocks" not in own
    assert len(own) < MAX_TEXT


def test_the_earlier_and_the_recent_part_stand_under_their_own_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scores that are right in the earlier part of the time and upside down in the last third."""
    fill_library(DAYS, 6)

    def turning(payload: dict, answer: dict) -> dict:
        right = forward_returns(payload["bars"]["open"], 5)
        first, last = payload["folds"][0]["read"][0], len(DAYS) - 7
        span = DAYS[last] - DAYS[first]
        right[DAYS[first] + span * 2 / 3 <= DAYS] *= -1
        right[:first] = np.nan
        return {"scores": right}

    monkeypatch.setattr(study, "run_lab", stand_in(change=turning))
    assert "earlier +1.000 | recent -1.000 |" in str(rank_markets())


def test_the_shuffled_models_are_read_as_the_model_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same scores must give the same figures in both places, costs included."""
    fill_library(DAYS, 6)

    def twins(payload: dict, answer: dict) -> dict:
        return {"shuffled": np.stack([answer["scores"]] * 5)}

    monkeypatch.setattr(study, "run_lab", stand_in(change=twins))
    data = rank_markets(commission_pct=1).data
    for name, real in data["real"].items():
        assert data["shuffled"][name] == pytest.approx([real["mean"]] * 5)


def test_the_shuffled_column_goes_from_the_lowest_to_the_highest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library(DAYS, 6)

    def ends(payload: dict, answer: dict) -> dict:
        right = forward_returns(payload["bars"]["open"], 5)
        return {"shuffled": np.stack([answer["scores"], right, -right])}

    monkeypatch.setattr(study, "run_lab", stand_in(change=ends))
    text = str(rank_markets())
    row = next(line for line in text.splitlines() if line.startswith("rank correlation:"))
    assert row.endswith("| shuffled -1.000 to +1.000")
    assert "lowest and highest of 3 models" in text


def test_days_with_one_score_for_every_market_are_counted_and_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert study._one_score_days(np.array([[1.0, 1.0], [1.0, 2.0], [np.nan, np.nan]])) == 0.5
    fill_library(DAYS, 6)
    flat = stand_in(change=lambda payload, answer: {"shuffled": answer["shuffled"] * 0})
    monkeypatch.setattr(study, "run_lab", flat)
    assert "on 0% of the days for the model, on 100% for" in str(rank_markets())

    def once(payload: dict, answer: dict) -> dict:
        answer["shuffled"][0, -1] = 0.0
        return {}

    monkeypatch.setattr(study, "run_lab", stand_in(change=once))
    assert "on 0% of the days for the model, on under 1% for" in str(rank_markets())


def ranked(monkeypatch: pytest.MonkeyPatch, today: list[float]) -> str:
    """The line of today's ranking when the model gives these scores."""
    fill_library(DAYS, len(today))
    tied = stand_in(change=lambda payload, answer: {"today": np.array(today)})
    monkeypatch.setattr(study, "run_lab", tied)
    return next(x for x in str(rank_markets()).splitlines() if x.startswith("Ranking on"))


def test_equal_scores_today_are_joined_and_not_shown_as_an_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = ranked(monkeypatch, [1.0, 2.0, 2.0, 0.0, 1.0, 1.0])
    assert "6 markets, 3 different scores" in text
    assert "Highest: S01 = S02, S00 (and 2 more with the score of S00)." in text
    assert text.endswith("Lowest: S04 = S05, S03 (and 1 more with the score of S04).")


def test_a_tie_longer_than_the_list_says_how_many_more_there_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = ranked(monkeypatch, [0.0] * 5 + [1.0] * 35)
    assert "S13 = S14 (and 25 more with the score of S14)." in text
    assert "all with the same score, so there is no order" in ranked(monkeypatch, [1.0] * 12)


def test_a_market_with_no_bar_on_the_last_day_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    text = ranked(monkeypatch, [1.0, np.nan, 2.0, 0.0, np.nan, 3.0])
    assert ": 4 markets, 4 different scores" in text
    assert "No bar on 2026-12-04, so not in the ranking of that day: S01, S04." in str(
        rank_markets()
    )


def test_a_text_with_many_notes_stays_short_and_says_what_it_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library(DAYS, 6)
    monkeypatch.setattr(study, "run_lab", stand_in())
    monkeypatch.setattr(study, "_facts", lambda data: [f"Note {n}. " + "x" * 200 for n in range(9)])
    text = rank_markets().text
    assert len(text) < MAX_TEXT
    assert "Note 0." in text and "Note 8." not in text
    assert "more notes are in .data['notes']." in text
    assert text.endswith("Recorded as run 1, counted as 1 try.")


def test_a_ledger_that_fails_never_withholds_the_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library(DAYS, 6)
    monkeypatch.setattr(study, "run_lab", stand_in())

    def broken(row: dict) -> dict:
        raise LedgerError("disk full")

    monkeypatch.setattr(looks, "append_row", broken)
    text = str(rank_markets(commission_pct=0))
    assert "Not recorded" in text and "not after costs" in text and "Highest:" in text


def test_a_lab_that_fails_leaves_a_row_that_counts_as_no_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_library(DAYS, 6)

    def broken(program: str, payload: dict, timeout: float) -> dict:
        raise LabError("The lab is not installed.")

    monkeypatch.setattr(study, "run_lab", broken)
    with pytest.raises(LabError, match="not installed"):
        rank_markets()
    (row,) = read_rows()
    assert (row["error"], row["variants"], row["labels"]) == (
        "The lab is not installed.", 0, ["error"],
    )  # fmt: skip


def test_a_day_when_most_markets_were_shut_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library(DAYS, 6)
    stub = pd.DatetimeIndex(["2026-12-05"])
    frame = bars_store._read_bars("S00")
    more = pd.concat([frame, frame.iloc[-1:].set_axis(stub)])
    bars_store._write_bars("S00", more)
    monkeypatch.setattr(study, "run_lab", stand_in())
    got = rank_markets()
    assert got.data["bar_count"] == len(DAYS)
    assert "1 days when most of the markets were shut are left out." in got.text


def test_crypto_beside_stocks_is_read_on_the_stocks_days(monkeypatch: pytest.MonkeyPatch) -> None:
    fill_library(DAYS, 6)
    rows = {row["symbol"]: row for row in bars_store.index()}
    every_day = pd.date_range(DAYS[0], DAYS[-1])
    price = pd.Series(np.arange(len(every_day)) + 100.0, index=every_day)
    coin = pd.DataFrame(dict.fromkeys(["open", "high", "low", "close", "volume"], price))
    bars_store._write_bars("COIN", coin)
    rows["COIN"] = rows["S00"] | {"symbol": "COIN", "asset_class": "crypto"}
    bars_store._write_index(rows)
    seen: list = []
    monkeypatch.setattr(study, "run_lab", stand_in(seen))
    got = rank_markets(symbols=["COIN", "S00", "S01", "S02"])
    assert got.data["bar_count"] == len(DAYS)
    assert seen[0][1]["bars"]["close"][:, 0].tolist() == price[DAYS].tolist()
    assert "Crypto is read on the other markets' trading days only." in got.text


def test_too_little_data_is_a_plain_sentence() -> None:
    with pytest.raises(ResearchError, match="at least 3 markets"):
        rank_markets()
    fill_library(DAYS[:400], 6)
    with pytest.raises(ResearchError, match="hold 400 days; the model needs at least 644 days"):
        rank_markets()


def test_a_name_given_as_text_is_one_market_and_not_its_letters() -> None:
    fill_library(DAYS, 6, names="ACSVXZ")
    with pytest.raises(ResearchError, match="it holds 0 of those asked for"):
        rank_markets(symbols="CVX")


def test_a_wrong_setting_is_a_plain_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    for horizon in (0, "5", 2.5):
        with pytest.raises(ResearchError, match="horizon must be a whole number of 1 or more"):
            rank_markets(horizon)
    for seed in (-1, 2**40):
        with pytest.raises(ResearchError, match="seed must be a whole number from 0 to"):
            rank_markets(seed=seed)
    fill_library(DAYS, 6)
    monkeypatch.setattr(study, "run_lab", stand_in())
    assert rank_markets(5.0).data["horizon"] == 5
