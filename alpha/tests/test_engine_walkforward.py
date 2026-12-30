"""The walk-forward of the engine: every variant once, one continuous series, ranked by risk.

Each case calls `AlphaEngine().walkforward` (or `walk_forward` on built variants) and reads the
answer. Expected numbers come from the plain formulas written in the cases below, never from the
engine: the equity of the holding script is 100000 + (1 + i) * 1000 on bar i, as the fixture's
prices rise by 1 a bar and 1000 units are bought at 100.
"""

from __future__ import annotations

import bisect
import json
import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.answers.check import check_answer
from alpha_terminal.engine import accounting
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.walkforward import Variant, folds, sharpe, walk_forward
from alpha_terminal.reports.words import reading_rows
from lse_terminal.backtest.contract import BacktestError

from alpha_oracle_ref.bailey_ldp import psr, sr0

pytestmark = pytest.mark.usefixtures("state")

HOLD = (
    'k = int(params.get("k", 1))\n'
    'trades = [{"entry_i": 0, "exit_i": len(df) - 1}] if k == 1 else []'
)
NO_COST = {"commission_pct": 0}
PER_YEAR = 365.25  # daily bars with no gaps


@pytest.fixture
def answer(f10) -> dict:
    return AlphaEngine().walkforward(HOLD, f10(), {"k": "1,2"}, folds=2, train=0.6, options=NO_COST)


def equity(i: int) -> float:
    return 100000.0 + (1 + i) * 1000 if i < 9 else 109000.0


def reading(r: list[float]) -> float:
    r = np.array(r)
    return float(r.mean() / r.std(ddof=1))


def whole_returns() -> list[float]:
    return [equity(i + 1) / equity(i) - 1 for i in range(9)]


def test_both_folds_choose_the_variant_that_trades(answer: dict) -> None:  # 1
    assert answer["combosPerFold"] == 2
    assert answer["alphaVariants"] == 2
    assert answer["metric"] == "sharpe"
    assert answer["type"] == "walkforward"
    assert [f["bestParams"] for f in answer["folds"]] == [{"k": 1.0}, {"k": 1.0}]


def test_the_folds_keep_their_geometry_and_read_the_one_series(answer: dict) -> None:  # 2
    first, second = answer["folds"]
    assert [first[k] for k in ("trainStart", "trainEnd", "testStart", "testEnd")] == [3, 5, 6, 7]
    assert [second[k] for k in ("trainStart", "trainEnd", "testStart", "testEnd")] == [5, 7, 8, 9]
    # Each slice starts with fresh money: 100000 * (106000 / 103000 - 1), and so on.
    assert first["trainNetProfit"] == pytest.approx(2912.6213592)
    assert first["oosNetProfit"] == pytest.approx(1886.7924528)
    assert first["efficiency"] == pytest.approx(0.9716981132)
    assert second["trainNetProfit"] == pytest.approx(2857.1428571)
    assert second["oosNetProfit"] == pytest.approx(925.9259259)
    assert second["efficiency"] == pytest.approx(0.4861111111)


def test_the_totals_add_the_test_slices(answer: dict) -> None:  # 3
    assert answer["totalOosNetProfit"] == pytest.approx(2812.7183788)
    assert answer["meanEfficiency"] == pytest.approx(0.7289046122)
    assert answer["totalOosTrades"] == 0  # the one trade entered on bar 0, in no test slice
    assert all(isinstance(f["oosTrades"], int) for f in answer["folds"])


def on_prices(f10, prices: list[float], folds: int, script: str = HOLD) -> dict:
    """A walk-forward of two values on ten bars, each of which has one price."""
    df = f10().assign(**dict.fromkeys(("open", "high", "low", "close"), prices))
    got = AlphaEngine().walkforward(
        script, df, {"k": "1,2"}, folds=folds, train=0.6, options=NO_COST
    )
    assert "__NaN" not in json.dumps(got, allow_nan=False)
    return got


LONG = 'trades = [{"entry_i": 0, "exit_i": len(df) - int(params["k"])}]'


def test_efficiency_is_none_when_every_fold_lost_in_training(answer: dict, f10) -> None:
    got = on_prices(f10, [100.0 - i for i in range(10)], 3, LONG)
    assert [fold["efficiency"] for fold in got["folds"]] == [None, None, None]
    assert got["meanEfficiency"] is None
    assert (
        "Efficiency is not defined in any of the 3 folds, because the chosen settings lost money "
        "in training." in got["alphaNotes"]
    )
    assert "Efficiency" not in answer["alphaNotes"]


def test_the_mean_efficiency_is_over_the_folds_that_have_one(f10) -> None:
    # The first fold trains on bars 3 to 5, which fall; the second on bars 5 to 7, which rise.
    got = on_prices(f10, [100, 99, 98, 97, 96, 90, 95, 100, 102, 104], 2, LONG)
    first, second = got["folds"]
    assert first["trainNetProfit"] < 0 < second["trainNetProfit"]
    assert first["efficiency"] is None
    assert got["meanEfficiency"] == second["efficiency"] > 0
    assert (
        "Efficiency is not defined in 1 of 2 folds, because the chosen settings lost money in "
        "training there; the mean is over the other folds." in got["alphaNotes"]
    )


def test_settings_that_made_no_trade_in_training_did_not_lose_money(f10) -> None:
    got = on_prices(f10, [100.0 - i for i in range(10)], 1)
    assert got["folds"][0]["bestParams"] == {"k": 2.0}  # the one that never trades
    assert (
        "Efficiency is not defined in the only fold, because the chosen settings made no money "
        "in training." in got["alphaNotes"]
    )


def test_the_train_metric_is_the_annual_sharpe_of_the_train_slice(answer: dict) -> None:  # 4
    r0 = [1000 / 103000, 1000 / 104000, 1000 / 105000]
    r1 = [1000 / 105000, 1000 / 106000, 1000 / 107000]
    assert reading(r0) * math.sqrt(PER_YEAR) == pytest.approx(1987.505664144603, rel=1e-9)
    assert answer["folds"][0]["trainMetric"] == pytest.approx(1987.505664144603, rel=1e-9)
    assert answer["folds"][1]["trainMetric"] == pytest.approx(2025.7304273875413, rel=1e-9)
    assert reading(r1) * math.sqrt(PER_YEAR) == pytest.approx(2025.7304273875413, rel=1e-9)


def test_the_joined_test_slices_make_one_out_of_sample_series(answer: dict) -> None:  # 5
    joined = [1000 / 106000, 1000 / 107000, 1000 / 108000, 0.0]
    assert answer["alphaOosSharpe"] == pytest.approx(
        reading(joined) * math.sqrt(PER_YEAR), rel=1e-9
    )
    assert answer["alphaOosSharpe"] == pytest.approx(28.66393402455496, rel=1e-9)
    assert answer["alphaOosBars"] == 4


def test_the_variant_that_trades_beats_the_one_that_does_not_in_every_block(answer: dict) -> None:
    assert answer["alphaProbOverfit"] == 0.0  # 6
    assert answer["alphaPboSplits"] == 70


def test_the_deflated_sharpe_reads_the_best_variant_against_both_tries(answer: dict) -> None:  # 7
    r1 = np.array(whole_returns())
    s1 = reading(whole_returns())
    assert answer["alphaDeflatedSharpe"] == pytest.approx(
        psr(r1, sr0(np.var([s1, 0.0], ddof=1), 2)), rel=1e-9
    )
    assert answer["alphaTrialCount"] == 2
    assert answer["alphaRankedBy"] == "sharpe"
    assert answer["alphaBestParams"] == "k=1"


def test_the_ledger_row_keeps_both_variants_as_trials(answer: dict) -> None:  # 8
    (row,) = read_rows()
    assert (row["kind"], row["variants"]) == ("walkforward", 2)
    assert row["variant_sharpes"] == [pytest.approx(reading(whole_returns())), 0.0]
    assert answer["alphaRunId"] == 1


def test_a_variant_that_fails_is_counted_and_named(f10) -> None:  # 9
    script = 'k = int(params.get("k", 1))\nassert k != 3, "k three is not allowed"\n' + HOLD
    got = AlphaEngine().walkforward(
        script, f10(), {"k": "1,2,3"}, folds=2, train=0.6, options=NO_COST
    )
    assert (got["alphaVariants"], got["alphaVariantsFailed"]) == (3, 1)
    third = got["alpha"]["variants"][2]
    assert "k three is not allowed" in third["error"]
    assert got["alphaTrialCount"] == 3
    assert [v["error"] for v in got["alpha"]["variants"][:2]] == ["", ""]


def test_a_grid_of_two_names_runs_every_pair_in_grid_order(f10) -> None:  # 10
    script = (
        'a = int(params.get("a", 1)); b = int(params.get("b", 1))\n'
        'trades = [{"entry_i": 0, "exit_i": 1 + (a + b) % 5}]'
    )
    got = AlphaEngine().walkforward(
        script, f10(), {"a": "1,2,3", "b": "1,2,3"}, folds=2, train=0.6, options=NO_COST
    )
    variants = got["alpha"]["variants"]
    assert len(variants) == got["alphaVariants"] == 9
    assert variants[0]["params"] == {"a": 1.0, "b": 1.0}
    assert variants[1]["params"] == {"a": 1.0, "b": 2.0}
    assert variants[3]["params"] == {"a": 2.0, "b": 1.0}
    assert set(variants[0]) == {
        "params",
        "sharpe",
        "perBarSharpe",
        "netProfit",
        "totalTrades",
        "error",
    }


def test_the_test_slices_are_slices_of_the_run_the_script_makes_alone(
    walk400, lookahead_scripts
) -> None:  # 11
    script = (
        'fast_n = int(params.get("fast", 5)); slow_n = int(params.get("slow", 20))\n'
        + lookahead_scripts["CLEAN"]
        .replace("rolling(5)", "rolling(fast_n)")
        .replace("rolling(20)", "rolling(slow_n)")
    )
    engine = AlphaEngine()
    got = engine.walkforward(
        script, walk400, {"fast": "5,10", "slow": "20"}, folds=4, options=NO_COST
    )
    per_year = 399 * 365.25 * 86400 / (399 * 86400)
    joined = []
    for fold in got["folds"]:
        alone = engine.run(
            script, walk400, "", "", {"params": fold["bestParams"], **NO_COST}
        ).equity_curve
        eq = np.array([e for _, e in alone])
        returns = np.diff(eq) / eq[:-1]
        start, end = fold["testStart"], fold["testEnd"]
        joined.extend(returns[start - 1 : end])
        assert fold["oosNetProfit"] == pytest.approx(
            100000 * (eq[end] / eq[start - 1] - 1), rel=1e-12
        )
        assert fold["trainNetProfit"] == pytest.approx(
            100000 * (eq[fold["trainEnd"]] / eq[fold["trainStart"] - 1] - 1), rel=1e-12
        )
    assert len(got["folds"]) == 4
    assert got["alphaOosSharpe"] == pytest.approx(reading(joined) * math.sqrt(per_year), rel=1e-12)


def test_one_variant_has_no_overfitting_probability(f10) -> None:  # 12
    got = AlphaEngine().walkforward(HOLD, f10(), {"k": "1"}, folds=2, train=0.6, options=NO_COST)
    assert got["alphaProbOverfit"] is None
    assert got["alphaPboSplits"] == 0
    assert (
        "Overfitting probability not computed: fewer than two variants; "
        "it is shown as not defined." in got["alphaNotes"]
    )
    (row,) = read_rows()
    assert row["readings"]["alphaProbOverfit"] is None
    assert ["Probability that the best variant is overfitted", "not defined"] in reading_rows(
        row["readings"]
    )
    # Their page formats these keys, so none of them may be missing.
    json.dumps(got, allow_nan=False)
    for key in ("combosPerFold", "totalOosNetProfit", "totalOosTrades", "meanEfficiency"):
        assert isinstance(got[key], int | float), key
    for fold in got["folds"]:
        for key in ("trainNetProfit", "oosNetProfit", "oosTrades", "efficiency"):
            assert isinstance(fold[key], int | float), key


def test_another_metric_is_not_used_and_lookahead_is_checked_on_the_best(f10) -> None:  # 13
    got = AlphaEngine().walkforward(
        HOLD, f10(), {"k": "1,2"}, folds=2, train=0.6, metric="profitFactor", options=NO_COST
    )
    assert 'the metric "profitFactor" is not used for ranking' in got["alphaNotes"]
    assert (
        "Look-ahead was checked on one variant, the best over all bars (k=1)." in got["alphaNotes"]
    )
    assert got["metric"] == "sharpe"


def test_each_variant_runs_once_and_the_best_one_once_more(
    f10, monkeypatch: pytest.MonkeyPatch
) -> None:  # 14
    from alpha_terminal.engine import state

    inner: list[int] = []
    original = AlphaEngine.run

    def counting(self, *args, **kwargs):
        if state._CALL.get() is not None:
            inner.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AlphaEngine, "run", counting)
    AlphaEngine().walkforward(HOLD, f10(), {"k": "1,2"}, folds=2, train=0.6, options=NO_COST)
    assert len(inner) == 3


def grid_of(n: int) -> dict[str, str]:
    return {"k": "1," + ",".join(str(i) for i in range(10, 9 + n))}


@pytest.mark.parametrize(
    ("kwargs", "sentence"),
    [
        ({"folds": 0}, "folds was 0; 4 folds were used."),
        ({"folds": 2.5}, "folds was 2.5; 4 folds were used."),
        ({"folds": "x"}, "folds was 'x'; 4 folds were used."),
        ({"train": 1.0}, "train was 1.0; 0.7 was used."),
        ({"train": "x"}, "train was 'x'; 0.7 was used."),
        ({"metric": "bogus"}, 'the metric "bogus" is not used for ranking'),
        (
            {"params": {}},
            "No parameter grid: one variant was run, so the overfitting probability is not "
            "computed.",
        ),
        (
            {"params": {"k": "x:y"}},
            "The grid for k could not be read (param spec 'x:y' must be lo:hi:step or v1,v2,...); "
            "that name was left out.",
        ),
        ({"params": grid_of(501)}, "501 variants were run."),
        ({"folds": 20}, "folds fit in 10 bars."),
    ],
)
def test_an_input_their_engine_refuses_is_read_with_a_note(f10, kwargs: dict, sentence) -> None:
    call = {"params": {"k": "1,2"}, "folds": 2, "train": 0.6, **kwargs}
    got = AlphaEngine().walkforward(HOLD, f10(), options=NO_COST, **call)
    assert sentence in got["alphaNotes"]
    assert got["folds"], "an answer with folds"


def test_more_than_five_hundred_variants_are_run_and_no_probability_is_computed(f10) -> None:
    got = AlphaEngine().walkforward(HOLD, f10(), grid_of(501), folds=2, train=0.6, options=NO_COST)
    assert got["alphaVariants"] == 501
    assert got["alphaProbOverfit"] is None
    json.dumps(got, allow_nan=False)
    assert "not computed: more than 500 variants" in got["alphaNotes"]
    assert [f["bestParams"] for f in got["folds"]] == [{"k": 1.0}, {"k": 1.0}]
    assert len(got["alpha"]["variants"]) == 501


def test_too_many_folds_fit_fewer_and_none_fit_none(f10) -> None:
    many = AlphaEngine().walkforward(
        HOLD, f10(), {"k": "1,2"}, folds=20, train=0.6, options=NO_COST
    )
    assert 0 < len(many["folds"]) < 20
    assert f"Only {len(many['folds'])} of 20 folds fit in 10 bars." in many["alphaNotes"]
    tiny = AlphaEngine().walkforward(
        HOLD, f10().iloc[:1], {"k": "1,2"}, folds=2, train=0.6, options=NO_COST
    )
    assert tiny["folds"] == []
    assert "Walk-forward folds not computed: 1 bars are too few" in tiny["alphaNotes"]
    assert (tiny["alphaVariants"], tiny["alphaOosBars"], tiny["alphaOosSharpe"]) == (2, 0, 0.0)
    assert tiny["totalOosNetProfit"] == 0.0


def test_every_variant_failing_is_the_scripts_failure(f10) -> None:
    with pytest.raises(BacktestError, match="Every variant failed. The last error: .*ZeroDivision"):
        AlphaEngine().walkforward(
            "trades = [1/0]", f10(), {"k": "1,2"}, folds=2, train=0.6, options=NO_COST
        )
    (row,) = read_rows()
    assert (row["labels"], row["variants"]) == (["error"], 0)


def test_the_answer_is_plain_json(answer: dict) -> None:  # 16
    json.dumps(answer, allow_nan=False)
    assert isinstance(answer["folds"], list)
    assert isinstance(answer["folds"][0]["bestParams"], dict)
    for key in ("totalOosNetProfit", "totalOosTrades", "meanEfficiency", "combosPerFold"):
        assert isinstance(answer[key], int | float), key


def test_one_fold_that_starts_at_bar_zero_takes_its_start_from_the_capital(f10) -> None:  # 17
    got = AlphaEngine().walkforward(
        HOLD, f10(), {"k": "1,2"}, folds=1, train=0.6, metric="profitFactor", options=NO_COST
    )
    (fold,) = got["folds"]
    assert (fold["trainStart"], fold["trainEnd"]) == (0, 5)
    assert math.isfinite(fold["trainMetric"])
    assert fold["trainNetProfit"] == pytest.approx(106000 - 100000)
    assert fold["trainMetric"] == pytest.approx(
        reading([1000 / equity(i) for i in range(5)]) * math.sqrt(PER_YEAR), rel=1e-9
    )


def test_the_chosen_variant_is_the_one_with_the_best_sharpe_not_the_most_profit() -> None:
    steady = np.array([0.001, 0.0011, 0.0009, 0.001, 0.0012, 0.0008, 0.001, 0.001])
    wild = np.array([0.05, -0.04, 0.06, -0.05, 0.05, -0.03, 0.05, -0.04])
    eq_steady = 100000 * np.r_[1.0, np.cumprod(1 + steady)]
    eq_wild = 100000 * np.r_[1.0, np.cumprod(1 + wild)]
    assert eq_wild[-1] > eq_steady[-1]  # more money, with far more risk
    variants = [
        Variant({"k": 1.0}, eq_wild, wild, [], sharpe(wild), ""),
        Variant({"k": 2.0}, eq_steady, steady, [], sharpe(steady), ""),
    ]
    got = walk_forward(variants, folds(9, 1, 0.5), PER_YEAR)
    assert got["folds"][0]["bestParams"] == {"k": 2.0}


def test_a_tie_takes_the_first_variant_in_grid_order() -> None:
    flat = np.zeros(8)
    eq = np.full(9, 100000.0)
    variants = [Variant({"k": float(k)}, eq, flat, [], 0.0, "") for k in (3, 4)]
    got = walk_forward(variants, folds(9, 1, 0.5), PER_YEAR)
    assert got["folds"][0]["bestParams"] == {"k": 3.0}


def test_sharpe_is_zero_when_it_is_not_defined() -> None:
    assert sharpe(np.array([0.01])) == 0.0
    assert sharpe(np.array([0.01, 0.01, 0.01])) == 0.0
    assert sharpe(np.array([1.0, 3.0])) == pytest.approx(2.0 / math.sqrt(2.0))


def test_the_geometry_is_theirs_and_gives_way_to_fewer_folds() -> None:
    assert folds(10, 2, 0.6) == [(3, 5, 6, 7), (5, 7, 8, 9)]
    assert folds(10, 1, 0.6) == [(0, 5, 6, 9)]
    four = [(5, 5, 6, 6), (6, 6, 7, 7), (7, 7, 8, 8), (8, 8, 9, 9)]  # the most that fit
    assert folds(10, 50, 0.6) == folds(10, 4, 0.6) == four
    assert folds(10, 10_000_000, 0.6) == four  # at once, not counted down from ten million
    assert folds(1, 4, 0.7) == []
    assert folds(0, 4, 0.7) == []


def walk_hold(f10, grid: dict[str, str], script: str = HOLD, **options: object) -> dict:
    call = {"folds": 2, "train": 0.6, **options}
    return AlphaEngine().walkforward(script, f10(), grid, options=NO_COST, **call)


def test_a_name_the_script_does_not_read_is_left_out_and_named(answer: dict, f10) -> None:
    got = walk_hold(f10, {"k": "1,2", "nope": "1,2,3"})
    for name in ("folds", "alpha", "alphaBestParams", "alphaProbOverfit", "alphaOosSharpe"):
        assert got[name] == answer[name], name
    assert (got["alphaVariants"], got["combosPerFold"], got["alphaPboSplits"]) == (2, 2, 70)
    plain, row = read_rows()
    assert (row["variants"], row["variant_sharpes"]) == (2, plain["variant_sharpes"])
    assert (
        "The script has no setting named nope, so its values were left out. It reads: k."
        in got["alphaNotes"]
    )
    assert "no setting named" not in answer["alphaNotes"]


def test_a_grid_of_names_the_script_does_not_read_is_an_empty_grid(f10) -> None:
    got = walk_hold(f10, {"nope": "1,2,3", "nada": "1,2"})
    assert (got["alphaVariants"], got["alphaBestParams"]) == (1, "")
    assert got["alphaProbOverfit"] is None
    assert (
        "The script has no setting named nope, nada, so their values were left out. It reads: k."
        in got["alphaNotes"]
    )
    assert "No parameter grid: one variant was run" in got["alphaNotes"]
    assert read_rows()[-1]["variants"] == 1
    none = walk_hold(f10, {"nope": "1,2"}, 'trades = [{"entry_i": 0, "exit_i": 9}]')
    assert "so its values were left out. It reads no settings." in none["alphaNotes"]


def test_real_settings_that_change_nothing_stay_and_have_no_probability(f10) -> None:
    got = walk_hold(f10, {"k": "2,3"})
    assert (got["alphaVariants"], read_rows()[-1]["variants"]) == (2, 2)
    assert (got["alphaProbOverfit"], got["alphaPboSplits"]) == (None, 0)
    assert (
        "Overfitting probability not computed: all variants made the same returns; "
        "it is shown as not defined." in got["alphaNotes"]
    )
    assert "no setting named" not in got["alphaNotes"]


def test_a_setting_read_only_beside_another_value_stays(f10) -> None:
    script = (
        'a = params.get("a", 1); b = params.get("b", 1) if a > 1 else 1\n'
        'trades = [{"entry_i": 0, "exit_i": int(a + 2 * b)}]'
    )
    got = walk_hold(f10, {"a": "1,2", "b": "1,2"}, script)
    assert got["alphaVariants"] == 4
    assert "no setting named" not in got["alphaNotes"]


def test_a_first_variant_that_fails_does_not_hide_the_settings_read(f10) -> None:
    script = 'k = params["k"]\nassert k != 1, "not one"\nn = params["n"]\ntrades = []'
    got = walk_hold(f10, {"k": "1,2", "n": "1,2", "nope": "1,2"}, script)
    assert (got["alphaVariants"], got["alphaVariantsFailed"]) == (4, 2)
    assert "no setting named nope, so" in got["alphaNotes"]


def test_a_large_grid_is_cut_to_its_real_settings(f10) -> None:
    got = walk_hold(f10, {"nope": "1:300:1", "k": "2,1"})
    assert (got["alphaVariants"], got["alphaBestParams"]) == (2, "k=1")
    assert [f["bestParams"] for f in got["folds"]] == [{"k": 1.0}, {"k": 1.0}]
    assert "not computed: more than 500 variants were run;" in got["alphaNotes"]
    json.dumps(got, allow_nan=False)


def test_the_folds_have_dates_and_the_unused_bars_are_named(f10) -> None:
    ts = [1704067200 + i * 86400 for i in range(10)]  # 2024-01-01 and on
    got = AlphaEngine().walkforward(
        HOLD, f10().assign(ts=ts), {"k": "1,2"}, folds=2, train=0.6, options=NO_COST
    )
    names = ("alphaTrainFrom", "alphaTrainTo", "alphaTestFrom", "alphaTestTo")
    assert [[f[name] for name in names] for f in got["folds"]] == [
        ["2024-01-04", "2024-01-06", "2024-01-07", "2024-01-08"],
        ["2024-01-06", "2024-01-08", "2024-01-09", "2024-01-10"],
    ]
    said = "The folds choose settings on bars from 2024-01-04 and test them on 2024-01-07 to "
    assert f"{said}2024-01-10. The 3 bars before are in no fold." in got["alphaNotes"]
    whole = walk_hold(f10, {"k": "1,2"}, folds=1)
    assert "The folds choose settings on bars from" in whole["alphaNotes"]
    assert "in no fold" not in whole["alphaNotes"]


def test_changing_bars_after_a_fold_does_not_move_that_fold() -> None:
    rng = np.random.default_rng(3)
    first = rng.normal(0.001, 0.01, (2, 11))
    later = first.copy()
    later[:, 8:] = rng.normal(0.5, 0.3, (2, 3))  # the returns into bars 9 to 11 change
    geometry = [(2, 4, 5, 7), (4, 6, 7, 11)]

    def fold_zero(r: np.ndarray) -> dict:
        variants = []
        for k, row in enumerate(r):
            eq = 100000.0 * np.r_[1.0, np.cumprod(1 + row)]
            variants.append(Variant({"k": float(k)}, eq, row, [], sharpe(row), ""))
        return walk_forward(variants, geometry, PER_YEAR)["folds"][0]

    assert fold_zero(first) == fold_zero(later)


SHORTENS = (
    'k = int(params.get("k", 5))\n'
    'df["ma"] = df.close.rolling(k).mean()\n'
    "df.dropna(inplace=True)\n"
    "c = df.close.to_numpy(); m = df.ma.to_numpy()\n"
    "trades = []; e = None\n"
    "for i in range(len(c) - 1):\n"
    "    if e is None and c[i] > m[i]: e = i + 1\n"
    "    elif e is not None and c[i] < m[i]:\n"
    '        trades.append({"entry_i": e, "exit_i": i + 1}); e = None\n'
)


def at(curve: list, when) -> float:
    """The last equity known at that time; the capital before the first kept bar."""
    k = bisect.bisect_right([ts for ts, _ in curve], int(when)) - 1
    return curve[k][1] if k >= 0 else 100000.0


def test_a_script_that_shortens_its_frame_is_read_on_the_windows_bars(walk400) -> None:
    """`dropna` makes each variant's frame shorter by its own warm-up; folds are on the window."""
    engine = AlphaEngine()
    got = engine.walkforward(SHORTENS, walk400, {"k": "1,10,30"}, folds=3, options=NO_COST)
    assert len(got["folds"]) == 3
    assert (got["alphaVariants"], got["alphaVariantsFailed"]) == (3, 0)
    (row,) = read_rows()  # taken before the plain runs below add rows of their own
    assert row["kind"] == "walkforward"
    window = walk400["ts"].to_numpy()
    for fold in got["folds"]:
        alone = engine.run(SHORTENS, walk400, "", "", {"params": fold["bestParams"], **NO_COST})
        stamps = [ts for ts, _ in alone.equity_curve]
        start, end = fold["testStart"], fold["testEnd"]
        before = at(alone.equity_curve, window[start - 1])
        net = 100000 * (at(alone.equity_curve, window[end]) / before - 1)
        assert fold["oosNetProfit"] == pytest.approx(net, rel=1e-12)
        entered = sum(
            start <= bisect.bisect_left(window, stamps[accounting._bars(t)[0]]) <= end
            for t in alone.trades
        )
        assert fold["oosTrades"] == entered


def rise_then_fall(f10) -> pd.DataFrame:
    """Test bars 6 to 7 rise from 100 to 110, and test bars 8 to 9 fall from 110 to 99."""
    opens, closes = [100.0] * 8 + [110.0] * 2, [100.0] * 7 + [110.0] * 2 + [99.0]
    prices = {"open": opens, "close": closes}
    return f10().assign(**prices, high=np.maximum(opens, closes), low=np.minimum(opens, closes))


def on_two_folds(df: pd.DataFrame, pct: float) -> dict:
    options = {"commission_pct": pct, "capital": 100_000}
    return AlphaEngine().walkforward(HOLD, df, {"k": "1,2"}, folds=2, train=0.6, options=options)


@pytest.mark.parametrize(
    ("pct", "each", "total", "costs"),
    [
        (0, [10_000, -10_000], 0, "both not after costs"),
        # One entry on bar 0: 99,900 to 109,900, then 109,900 to 98,801 after the sale.
        (0.1, [10_010.01001, -10_099.18107], -89, "both after"),
    ],
)
def test_holding_the_test_bars_stands_beside_the_chosen_settings(
    f10, pct: float, each: list[float], total: float, costs: str
) -> None:
    got = on_two_folds(rise_then_fall(f10), pct)
    assert [fold["alphaHoldNetProfit"] for fold in got["folds"]] == pytest.approx(each)
    assert got["alphaHoldOosNetProfit"] == pytest.approx(sum(each), abs=1e-4)
    said = (
        f"On the same test bars holding the market made {total}, and the chosen settings made "
        f"{got['totalOosNetProfit']:,.0f}, {costs}"
    )
    assert got["alphaNotes"].count(said) == 1
    # The best variant runs once more for the look-ahead check, and adds no comparison of its own.
    assert "Look-ahead was checked on one variant" in got["alphaNotes"]
    assert got["alphaNotes"].count("olding the market made") == 1
    assert "Random dates: " not in got["alphaNotes"]
    assert not [key for key in got if key.startswith("alphaRandom")]


def test_a_walk_forward_without_folds_says_nothing_of_holding(f10) -> None:
    got = on_two_folds(rise_then_fall(f10).iloc[:2], 0.1)
    assert got["folds"] == []
    assert "alphaHoldOosNetProfit" not in got
    assert "olding the market" not in got["alphaNotes"]


def test_later_bars_do_not_move_holding_in_an_earlier_fold(f10) -> None:
    df = rise_then_fall(f10)
    changed = df.copy()
    changed.loc[9, ["high", "close"]] *= 3
    first, second = (on_two_folds(bars, 0.1)["folds"] for bars in (df, changed))
    assert first[0]["alphaHoldNetProfit"] == second[0]["alphaHoldNetProfit"]
    assert first[1]["alphaHoldNetProfit"] != second[1]["alphaHoldNetProfit"]


def test_an_answer_may_say_what_holding_made_on_the_test_bars(f10) -> None:
    run = on_two_folds(rise_then_fall(f10), 0.1)["alphaRunId"]
    right = "Holding made -89 on the test bars. It is one of 2 tries."
    assert "all are on record" in check_answer(right, [run])
    wrong = check_answer("The net profit of the rule was -89. It is one of 2 tries.", [run])
    assert "-89 is written as the run's own net profit." in wrong
