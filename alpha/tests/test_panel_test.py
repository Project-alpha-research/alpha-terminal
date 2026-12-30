"""The panel reading: rank many markets by a number, then what the thirds did next.

Expected values are literals worked out by hand from the order's cases. Every panel is synthetic
and built here; the ledger is in a temporary state folder.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.markets.bars import DAY_DEFINITION
from alpha_terminal.reports.labels import READING_LABELS
from alpha_terminal.research import panel_stats

pytestmark = pytest.mark.usefixtures("state")

entry = importlib.import_module("alpha_terminal.research.panel_test")
FRAMES = ("open", "high", "low", "close", "volume")
FIXED_NOTES = [
    "Stock lists hold survivors only: delisted names are absent.",
    "Prices leave dividends out.",
    "The markets are those on ALPHA's lists, chosen with hindsight, not the list that existed on "
    "each past day.",
    "The history is from {first} to {last}.",
    "Rank correlation and the three thirds are before costs. The two figures a year are after a "
    "commission of 0.10% a side on each name replaced; top third minus all markets leaves the "
    "all-markets figure uncharged. Each return a year is compounded: the growth of all periods "
    "multiplied together and brought to one year; top third minus all markets is the difference of "
    "two such figures.",
    DAY_DEFINITION,
    "A panel reading: no order fills were simulated.",
]
DEFLATED = (
    "alphaDeflatedSharpe",
    "alphaProbSharpePositive",
    "alphaExpectedMaxSharpe",
    "alphaOwnDeflatedSharpe",
    "alphaDeflatedLuckOnly",
)
VERDICTS = ("passed", "failed", "supported", "rejected", "significant", "proven", "validated")


@pytest.fixture
def six(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(panel_stats, "MIN_MARKETS", 6)


def panel_of(opens: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        open=opens,
        high=opens * 1.01,
        low=opens * 0.99,
        close=opens.copy(),
        volume=opens * 0 + 1000,
    )


def p6(days: int = 8) -> SimpleNamespace:
    index = pd.date_range("2021-01-04", periods=days, freq="D")
    growth = dict(zip("ABCDEF", (0.06, 0.05, 0.04, 0.03, 0.02, 0.01), strict=True))
    return panel_of(
        pd.DataFrame({m: 100 * (1 + g) ** np.arange(days) for m, g in growth.items()}, index=index)
    )


def fix(panel: SimpleNamespace) -> pd.DataFrame:
    return pd.DataFrame(
        [[6.0, 5, 4, 3, 2, 1]] * 8,
        index=pd.date_range("2021-01-04", periods=8, freq="D"),
        columns=list("ABCDEF"),
    )


def walk(z: np.ndarray) -> SimpleNamespace:
    days, markets = z.shape
    index = pd.date_range("2015-01-01", periods=days, freq="D")
    opens = 100 * np.exp(np.cumsum(0.01 * z, axis=0))
    return panel_of(pd.DataFrame(opens, index=index, columns=[f"M{i:03d}" for i in range(markets)]))


def rw(markets: int, days: int, seed: int) -> SimpleNamespace:
    return walk(np.random.default_rng(seed).standard_normal((days, markets)))


def momentum(p: SimpleNamespace) -> pd.DataFrame:
    return p.close.pct_change(20)


def peek(p: SimpleNamespace) -> pd.DataFrame:
    return p.close.pct_change().shift(-1)


def check(result: dict) -> dict:
    """Case 18, run on the results of the other cases: finite, the fixed notes, no verdict."""
    readings, text = result["readings"], result["text"]
    json.dumps(readings, allow_nan=False)
    for key, value in readings.items():
        undefined = value is None and key in DEFLATED
        assert undefined or isinstance(value, str) or math.isfinite(value), key
    days = {"first": readings["alphaPanelFirstDay"], "last": readings["alphaPanelLastDay"]}
    assert "; ".join(FIXED_NOTES).format(**days) in readings["alphaNotes"]
    for word in (*VERDICTS, "grade"):
        assert word not in readings["alphaNotes"].lower()
    assert text.count("A panel reading: no order fills were simulated.") == 1
    assert text.count("survivors only") == 1
    assert len(text) < 3000
    return readings


def hand(panel: SimpleNamespace | None = None, factor=fix, **more: object) -> dict:
    options = {"name": "hand", "horizon": 1, **more}
    return entry.panel_test(factor, panel=panel or p6(), **options)


def test_04_05_17_the_hand_panel(six: None) -> None:
    result = hand()
    r = check(result)
    assert "The history is from 2021-01-04 to 2021-01-11." in r["alphaNotes"]
    expected = {"Periods": 6, "DaysSkipped": 0, "IcDays": 6, "IcPositiveShare": 1.0}
    assert {k: r[f"alphaPanel{k}"] for k in expected} == expected
    assert r["alphaPanelIcMean"] == pytest.approx(1.0, abs=1e-9)
    assert r["alphaPanelIcStd"] == pytest.approx(0.0, abs=1e-9)
    means = [r[f"alphaPanel{k}MeanPct"] for k in ("Top", "Mid", "Bottom", "All")]
    assert means == pytest.approx([5.5, 3.5, 1.5, 3.5], abs=1e-7)
    assert r["alphaPanelTurnover"] == 0.0
    assert r["alphaPanelPeriodsPerYear"] == pytest.approx(365.25, abs=1e-9)
    assert r["alphaPanelTopReturnPerYearPct"] == pytest.approx(
        ((1.053 * 1.055**5) ** (365.25 / 6) - 1) * 100, rel=1e-9
    )
    assert r["alphaPanelAllPerYearPct"] == pytest.approx((1.035**365.25 - 1) * 100, rel=1e-9)
    assert r["alphaPanelTopMinusAllPerYearPct"] == pytest.approx(
        r["alphaPanelTopReturnPerYearPct"] - r["alphaPanelAllPerYearPct"], rel=1e-9
    )
    assert r["alphaPanelSplitDate"] == "2021-01-09"
    assert (r["alphaPanelEarlierPeriods"], r["alphaPanelRecentPeriods"]) == (4, 2)
    assert r["alphaPanelEarlierTopReturnPerYearPct"] == pytest.approx(
        ((1.053 * 1.055**3) ** (365.25 / 4) - 1) * 100, rel=1e-9
    )
    assert r["alphaPanelRecentTopReturnPerYearPct"] == pytest.approx(
        (1.055**365.25 - 1) * 100, rel=1e-9
    )
    assert r["alphaPanelEarlierIcMean"] == pytest.approx(1.0)
    assert r["alphaPanelRecentIcMean"] == pytest.approx(1.0)

    (row,) = read_rows()
    assert (row["source"], row["kind"], row["market"]) == ("panel", "panel", "PANEL:stock|1d")
    assert (row["variants"], len(row["variant_sharpes"]), row["data"]) == (1, 1, [])
    assert (row["costs"]["pct"], row["costs"]["on"]) == (0.1, True)
    assert (row["bars_from"], row["bars_to"], row["bar_count"]) == (1609718400, 1610323200, 8)
    assert row["readings"]["sharpeRatio"] == r["alphaPanelSharpe"]
    assert row["readings"]["alphaNotes"] == r["alphaNotes"]
    assert result["runId"] == row["run_index"] == r["alphaRunId"]


def test_06_07_reversed_and_constant_factors(six: None) -> None:
    reverse = check(hand(factor=lambda p: -fix(p)))
    assert reverse["alphaPanelIcMean"] == pytest.approx(-1.0)
    assert reverse["alphaPanelTopMeanPct"] == pytest.approx(1.5)
    assert reverse["alphaPanelBottomMeanPct"] == pytest.approx(5.5)
    assert reverse["alphaPanelTurnover"] == 0.0
    flat = check(hand(factor=lambda p: fix(p) * 0 + 1))
    assert (flat["alphaPanelPeriods"], flat["alphaPanelIcDays"]) == (6, 0)
    assert (flat["alphaPanelIcMean"], flat["alphaPanelTurnover"]) == (0.0, 0.0)
    assert (
        "The rank correlation is not defined on any day because the factor does not vary across "
        "markets." in flat["alphaNotes"]
    )


def test_08_days_with_too_few_markets_are_skipped() -> None:
    panel = rw(25, 200, 1)
    for name in FRAMES:
        getattr(panel, name).iloc[100:, 15:] = np.nan
    r = entry.panel_test(lambda p: p.close.pct_change(5), name="gap", panel=panel)["readings"]
    assert (r["alphaPanelPeriods"], r["alphaPanelDaysSkipped"]) == (18, 20)
    assert (
        "20 rebalance days were skipped: fewer than 20 markets had a factor value and a return."
        in r["alphaNotes"]
    )


def test_09_a_factor_that_reads_the_next_day_is_flagged() -> None:
    clean = check(entry.panel_test(momentum, name="m", panel=rw(60, 600, 2)))
    assert (clean["alphaPanelLookaheadFlags"], clean["alphaPanelLookaheadChecked"]) == (0, 5)
    assert "Look-ahead suspected" not in clean["alphaNotes"]
    leaky = entry.panel_test(peek, name="leak", panel=rw(60, 600, 2))
    assert check(leaky)["alphaPanelLookaheadFlags"] >= 1
    assert re.search(
        r"Look-ahead suspected: factor values up to \d{4}-\d\d-\d\d changed when later days "
        r"were removed\.",
        leaky["readings"]["alphaNotes"],
    )
    assert [row["labels"] for row in read_rows()] == [[], ["lookahead-suspected"]]
    assert "Look-ahead suspected" in read_rows()[-1]["readings"]["alphaNotes"]


def test_10_later_data_does_not_move_earlier_periods() -> None:
    panel, later = rw(60, 600, 2), rw(60, 600, 2)
    for name in FRAMES:
        getattr(later, name).iloc[401:] *= 3

    def table(p: SimpleNamespace) -> pd.DataFrame:
        factor = momentum(p)
        fwd = panel_stats.forward_returns(p.open, 5)
        found = panel_stats.period_table(factor, fwd, panel_stats.rebalance_rows(factor, 5))[0]
        return found[found.index < p.open.index[395]]

    first = table(panel)
    assert len(first) > 50
    pd.testing.assert_frame_equal(first, table(later), rtol=0, atol=1e-12)


def test_11_a_planted_signal_reads_above_a_random_one() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_normal((600, 60))
    signal = sum(np.roll(z, -k, axis=0) for k in range(1, 6)) + 2.0 * rng.standard_normal(z.shape)
    panel = walk(z)

    def fixed(values: np.ndarray):
        return lambda p: pd.DataFrame(values, index=panel.close.index, columns=panel.close.columns)

    planted = check(entry.panel_test(fixed(signal), name="planted", panel=panel))
    noise = check(entry.panel_test(fixed(rng.standard_normal(z.shape)), name="noise", panel=panel))
    margin = 3 * noise["alphaPanelIcStd"] / math.sqrt(noise["alphaPanelIcDays"])
    assert planted["alphaPanelIcMean"] > noise["alphaPanelIcMean"] + margin
    assert (
        planted["alphaPanelTopMeanPct"]
        > planted["alphaPanelMidMeanPct"]
        > planted["alphaPanelBottomMeanPct"]
    )


def test_12_the_same_look_is_one_try() -> None:
    results = [
        entry.panel_test(momentum, name="m", horizon=h, panel=rw(60, 600, 2)) for h in (5, 5, 10)
    ]
    keys = [row["look_key"] for row in read_rows()]
    assert keys[0] == keys[1] != keys[2]
    assert len(json.loads(keys[0])["data"][0]) == 64
    assert [r["readings"]["alphaTrialCount"] for r in results] == [1, 1, 2]
    assert results[2]["readings"]["alphaEarlierLooks"] == 1


def change(days: int):
    """One function that makes many rankings: its code is the same for each number of days."""
    return lambda p: p.close.pct_change(days)


def change_of(p: SimpleNamespace, days: int) -> pd.DataFrame:
    return p.close.pct_change(days)


def tries_of(panel: SimpleNamespace, *asked: tuple[object, str]) -> list[int]:
    """The tries so far that each call says, call after call."""
    return [
        entry.panel_test(factor, name=name, panel=panel)["readings"]["alphaTrialCount"]
        for factor, name in asked
    ]


def test_the_rankings_of_a_loop_are_a_try_each() -> None:
    panel = rw(60, 600, 2)

    def loop() -> list[int]:
        found = []
        for n in (10, 30, 90):
            # The loop as a person writes it; each lambda is used up before `n` moves on.
            factor = lambda p: p.close.pct_change(n)  # noqa: B023, E731
            r = entry.panel_test(factor, name=f"momentum {n}", panel=panel)
            found.append(r["readings"]["alphaTrialCount"])
        return found

    assert loop() == [1, 2, 3]
    rows = read_rows()
    assert len({row["look_key"] for row in rows}) == 3
    assert len({row["script_hash"] for row in rows}) == 1
    assert loop() == [3, 3, 3]


@pytest.mark.parametrize("kind", ["returned", "partial", "table"])
def test_different_rankings_with_one_code_or_name_are_a_try_each(kind: str) -> None:
    panel = rw(60, 600, 2)
    makers = {
        "returned": change,
        "partial": lambda n: partial(change_of, days=n),
        "table": lambda n: change_of(panel, n),
    }
    asked = [(makers[kind](n), "momentum") for n in (10, 30, 90)]
    assert tries_of(panel, *asked) == [1, 2, 3]


def test_one_ranking_is_one_try_whatever_its_name_or_code() -> None:
    panel = rw(60, 600, 2)

    def ten_days(p: SimpleNamespace) -> pd.DataFrame:
        return p.close.pct_change(10)

    table = ten_days(panel)
    asked = [(table, "a"), (table, "b"), (table, "c"), (ten_days, "d")]
    asked.append((lambda p: p.close.pct_change(10), "e"))
    assert tries_of(panel, *asked) == [1] * 5
    assert len({row["script_hash"] for row in read_rows()}) == 5


def test_a_zero_with_a_minus_is_the_same_value() -> None:
    panel = rw(60, 600, 2)
    table = (change_of(panel, 10) > 0).astype(float)
    assert tries_of(panel, (table, "a"), (table.where(table > 0, -0.0), "b")) == [1, 1]


def test_the_luck_number_is_that_of_three_written_functions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel = rw(60, 600, 2)
    written = [
        lambda p: p.close.pct_change(10),
        lambda p: p.close.pct_change(30),
        lambda p: p.close.pct_change(90),
    ]
    found = []
    for name, factors in (("one", [change(n) for n in (10, 30, 90)]), ("three", written)):
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / name))
        runs = [entry.panel_test(f, name=f"m{i}", panel=panel) for i, f in enumerate(factors)]
        found.append(runs[-1]["readings"])
    assert found[0]["alphaTrialCount"] == found[1]["alphaTrialCount"] == 3
    assert found[0]["alphaDeflatedSharpe"] == found[1]["alphaDeflatedSharpe"]
    assert found[0]["alphaDeflatedSharpe"] < found[0]["alphaProbSharpePositive"]


def test_a_factor_that_raises_leaves_the_next_good_call_at_one_try() -> None:
    panel = rw(60, 600, 2)
    with pytest.raises(entry.PanelTestError):
        entry.panel_test(_raise(ValueError("boom")), name="m", panel=panel)
    (row,) = read_rows()
    assert (row["labels"], row["variants"]) == (["error"], 0)
    assert json.loads(row["look_key"])["script"] == row["script_hash"]
    assert tries_of(panel, (change(10), "m")) == [1]


def test_the_sharpes_of_other_horizons_are_brought_to_the_same_length() -> None:
    def daily() -> dict:
        return entry.panel_test(momentum, name="m", horizon=1, panel=rw(60, 600, 2))["readings"]

    daily()
    (own,) = read_rows()[0]["variant_sharpes"]
    for days in (10, 20, 40, 60):  # the same Sharpe a year, read once in `days` days
        append_row(
            {
                "market": "PANEL:stock|1d",
                "labels": [],
                "options": {"horizon": days},
                "variants": 1,
                "variant_sharpes": [own * math.sqrt(days)],
                "look_key": f"a look at {days} days",
            }
        )
    readings = daily()
    assert readings["alphaTrialCount"] == 5
    assert readings["alphaExpectedMaxSharpe"] == pytest.approx(0.0, abs=1e-9)


def _raise(error: Exception):
    def factor(panel: SimpleNamespace) -> pd.DataFrame:
        raise error

    return factor


def test_13_a_failing_factor_is_an_error_row_and_not_a_try(six: None) -> None:
    cases = [
        (_raise(ValueError("boom")), "The factor function failed: ValueError: boom."),
        (lambda p: p.close["A"], "must return a DataFrame"),
        (_raise(KeyError("k")), "The factor function failed: KeyError"),
        (_raise(NameError("n")), "The factor function failed: NameError: n."),
        (_raise(RuntimeError("r")), "The factor function failed: RuntimeError: r."),
    ]
    for factor, sentence in cases:
        with pytest.raises(entry.PanelTestError, match=re.escape(sentence)):
            hand(factor=factor)
    rows = [(row["labels"], row["variants"]) for row in read_rows()]
    assert rows == [(["error"], 0)] * len(cases)
    assert hand()["readings"]["alphaEarlierLooks"] == 0


@pytest.mark.parametrize("error", [NameError, RuntimeError])
def test_13_a_factor_that_fails_on_a_cut_panel_is_a_note(six: None, error: type[Exception]) -> None:
    def factor(panel: SimpleNamespace) -> pd.DataFrame:
        if len(panel.close) < 8:
            raise error("too short")
        return fix(panel)

    result = hand(factor=factor)
    # Eight days are cut at five places; the last cut keeps all eight, so four raise.
    assert result["readings"]["alphaPanelLookaheadErrors"] == 4
    assert "The factor raised an error on 4 of the cut panels" in result["text"]
    assert len(read_rows()) == 1


def test_14_bad_arguments_write_no_row() -> None:
    cases = [
        ({"name": ""}, rw(25, 30, 6), "Give the test a name"),
        ({"horizon": 0}, rw(25, 30, 6), "from 1 to 60"),
        ({"horizon": 2.5}, rw(25, 30, 6), "from 1 to 60"),
        ({}, rw(12, 30, 6), "holds 12 markets"),
        ({}, rw(25, 1, 6), "needs at least 2 days"),
    ]
    for more, panel, sentence in cases:
        with pytest.raises(entry.PanelTestError, match=sentence):
            hand(panel, **more)
    assert read_rows() == []


def test_15_no_ledger_and_a_slow_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(values: dict) -> dict:
        raise LedgerError("x")

    with monkeypatch.context() as patch:
        patch.setattr(looks, "append_row", broken)
        lost = entry.panel_test(momentum, name="m", panel=rw(60, 600, 2))
    assert lost["readings"]["alphaNotes"].startswith("Not recorded; not in the try count")
    assert lost["runId"] == 0
    assert "Not recorded" in lost["text"]
    assert "Counted as one try" not in lost["text"]
    monkeypatch.setattr(entry, "CHECK_SKIP_SECONDS", -1.0)
    r = entry.panel_test(momentum, name="m", panel=rw(60, 600, 2))["readings"]
    assert r["alphaPanelLookaheadChecked"] == 0
    assert "The look-ahead check was skipped: the factor took more than 20 s." in r["alphaNotes"]


def test_16_five_hundred_markets_fit_in_the_time() -> None:
    panel = rw(500, 2520, 4)
    r = entry.panel_test(momentum, name="big", panel=panel)["readings"]
    assert r["alphaPanelSeconds"] < 30
    assert r["alphaPanelPeriods"] == len(panel_stats.rebalance_rows(momentum(panel), 5))


def test_19_the_runs_table_holds_a_panel_row(six: None) -> None:
    hand()
    engine = {"run_index": 2, "kind": "run", "market": "AAPL|1d", "labels": []}
    frame = runs_frame([*read_rows(), engine])
    assert list(frame["kind"]) == [KIND_CODES["panel"], KIND_CODES["run"]]
    assert list(KIND_CODES.values()).count(KIND_CODES["panel"]) == 1


def test_23_no_day_with_enough_markets() -> None:
    def thin(p: SimpleNamespace) -> pd.DataFrame:
        ones = p.close * 0 + 1
        ones.iloc[:, :12] = np.nan
        return ones

    result = entry.panel_test(thin, name="thin", panel=rw(25, 30, 5))
    r = check(result)
    assert (r["alphaPanelPeriods"], r["alphaPanelIcMean"], r["alphaPanelSharpe"]) == (0, 0, 0)
    assert r["alphaPanelSplitDate"] == ""
    assert r["alphaPanelFirstEntry"] == ""
    assert "No day had enough markets, so no reading was made." in r["alphaNotes"]
    assert [r[key] for key in DEFLATED] == [None] * len(DEFLATED)
    (row,) = read_rows()
    assert [row["readings"][key] for key in DEFLATED] == [None] * len(DEFLATED)
    assert (row["variants"], row["variant_sharpes"]) == (1, [])


def test_a_factor_without_values_prints_no_figure() -> None:
    def nothing(p: SimpleNamespace) -> pd.DataFrame:
        return p.close * np.nan

    text = entry.panel_test(nothing, name="nothing", panel=rw(24, 60, 5))["text"]
    head, rule, said, recorded = text.splitlines()
    assert head.startswith("Panel test: nothing. 24 stock markets, 60 UTC days ")
    assert rule.startswith("Rule: rank by the factor at the close of day t;")
    assert said == "No day had enough markets, so no reading was made."
    assert recorded.endswith("Counted as one try at PANEL:stock|1d (run 1; 1 tries so far).")
    assert "+0.00%" not in text


def test_24_the_text(six: None) -> None:
    result = hand()
    lines = result["text"].split("\n")
    assert len(lines) == 9
    assert "above 0 on 100% of 6 days" in lines[2]
    assert lines[4].startswith("Top third replaces ")
    assert lines[5].startswith("Luck: ")
    assert "to 2021-01-09)" in lines[6]
    assert "days skipped" not in result["text"]
    assert "Only 6 periods: its numbers say little." in result["readings"]["alphaNotes"]
    short = hand(p6(4), factor=lambda p: fix(p).iloc[:4], horizon=2)
    assert short["readings"]["alphaPanelPeriods"] == 1
    assert short["text"].split("\n")[6].startswith("Earlier part only:")
    assert "Earlier part only: from 2021-01-05, rank correlation" in short["text"]
    one = panel_stats.with_costs(pd.DataFrame({"top": [0.0], "all": [0.0], "turnover": [1.0]}), 0.1)
    earlier, recent, split = panel_stats.split_tables(one)
    assert earlier.equals(one)
    assert recent.empty
    assert split is None


ABOVE = "Luck: the chance that the top third less all markets is above 0 is "


@pytest.mark.parametrize(
    ("chance", "best", "tries", "said"),
    [
        (
            0.018,
            0.0004,
            6,
            f"{ABOVE}2%; that it beats the best of 6 tries without skill, under 1%.",
        ),
        (0.018, 0.018, 1, f"{ABOVE}2%."),
        (0.998, 0.4, 2, f"{ABOVE}over 99%; that it beats the best of 2 tries without skill, 40%."),
        (None, None, 6, "Luck: not computed."),
        (None, None, 1, "Luck: not computed."),
    ],
)
def test_the_luck_line_in_plain_words(
    six: None,
    monkeypatch: pytest.MonkeyPatch,
    chance: float | None,
    best: float | None,
    tries: int,
    said: str,
) -> None:
    given = {"alphaProbSharpePositive": chance, "alphaDeflatedSharpe": best}
    given["alphaTrialCount"] = tries
    real = entry.text_of
    monkeypatch.setattr(
        entry, "text_of", lambda call, readings, *rest: real(call, readings | given, *rest)
    )
    lines = hand()["text"].split("\n")
    assert [line for line in lines if line.startswith("Luck")] == [said]
    none = hand(factor=lambda p: fix(p) * np.nan)
    assert none["readings"]["alphaPanelPeriods"] == 0 and "Luck:" not in none["text"]


def test_random_rankings_of_rising_stocks_say_their_luck() -> None:
    draws = np.random.default_rng(11)
    panel = walk(0.05 + draws.standard_normal((600, 45)))

    def show(chance: float) -> str:
        return "under 1%" if chance < 0.01 else "over 99%" if chance > 0.99 else f"{chance:.0%}"

    for number in (1, 2):
        scores = panel.close * 0 + draws.random(45)
        result = entry.panel_test(scores, name=f"random {number}", panel=panel)
        readings = check(result)
        assert readings["alphaTrialCount"] == number
        said = f"{ABOVE}{show(readings['alphaProbSharpePositive'])}"
        if number == 2:
            best = show(readings["alphaDeflatedSharpe"])
            said += f"; that it beats the best of 2 tries without skill, {best}"
        assert result["text"].split("\n").count(f"{said}.") == 1
        assert result["text"].count("Luck") == 1


def test_a_true_ranking_after_good_and_bad_ones_is_not_said_to_be_luck() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_normal((600, 41))
    panel = walk(z)
    signal = sum(np.roll(z, -k, axis=0) for k in range(1, 6))
    noise = rng.standard_normal((2, *z.shape))
    for number, scores in enumerate((signal, noise[0], -signal, signal + noise[1])):
        table = pd.DataFrame(scores, index=panel.close.index, columns=panel.close.columns)
        result = entry.panel_test(table, name=f"ranking {number}", panel=panel)
    readings = check(result)
    assert readings["alphaDeflatedSharpe"] < 0.95 < readings["alphaDeflatedLuckOnly"]
    (line,) = [line for line in result["text"].split("\n") if line.startswith("Luck")]
    note = (
        "Your tries on this market differ more than luck alone makes them, so the deflated Sharpe "
        "is too strict here. Against the best of 4 tries that differ by luck alone, the chance is "
        "over 99%."
    )
    assert line.startswith(f"{ABOVE}over 99%; that it beats the best of 4 tries that differ as ")
    assert " as much as yours, " in line and line.endswith(f"%. {note}")
    assert "without skill" not in result["text"]
    assert result["text"].count(note) == readings["alphaNotes"].count(note) == 1
    assert read_rows()[-1]["readings"]["alphaDeflatedLuckOnly"] > 0.99


@pytest.mark.parametrize(
    ("empty", "first", "fed", "periods", "split", "tops"),
    [  # the periods, the split day and the returns were read before the first entry day was shown
        (200, "2021-07-21", True, (39, 26, 13), "2021-11-28", (-3.729255, -6.637656, 2.362175)),
        (0, "2021-01-02", False, (79, 52, 27), "2021-09-19", (-3.000236, -6.786818, 4.731271)),
    ],
)
def test_the_earlier_part_begins_on_the_first_entry_day(
    empty: int, first: str, fed: bool, periods: tuple, split: str, tops: tuple
) -> None:
    z = np.random.default_rng(8).standard_normal((400, 30))
    index = pd.date_range("2021-01-01", periods=400, freq="D")
    panel = panel_of(pd.DataFrame(100 * np.exp(np.cumsum(0.01 * z, axis=0)), index=index))

    def factor(p: SimpleNamespace) -> pd.DataFrame:
        values = p.close.copy()
        values.iloc[:empty] = np.nan
        return values

    result = entry.panel_test(factor, name="late", panel=panel)
    r, lines = check(result), result["text"].splitlines()
    assert r["alphaPanelFirstEntry"] == first
    assert read_rows()[0]["readings"]["alphaPanelFirstEntry"] == first
    assert "(2021-01-01 to 2022-02-04)" in lines[0]
    assert r["alphaPanelSplitDate"] == split
    sides = ("", "Earlier", "Recent")
    assert tuple(r[f"alphaPanel{side}Periods"] for side in sides) == periods
    found = [r[f"alphaPanel{side}TopReturnPerYearPct"] for side in sides]
    assert found == pytest.approx(tops, abs=1e-5)
    assert f"Earlier part ({first} to {split}): " in result["text"]
    said = f" The first ranking could be made for {first}; the days before it only feed the rule."
    assert lines[1].endswith("Commission 0.10% a side." + (said if fed else ""))
    assert ("only feed the rule" in result["text"]) == fed


def test_a_year_too_large_for_a_number_is_said_and_not_an_error(six: None) -> None:
    panel = p6(4)
    for name in ("open", "high", "low", "close"):
        getattr(panel, name).iloc[-1] *= 1000
    result = hand(panel, factor=lambda p: fix(p).iloc[:4], horizon=2)
    json.dumps(result, allow_nan=False)
    assert result["readings"]["alphaPanelTopReturnPerYearPct"] is None
    assert result["readings"]["alphaPanelTopBeforeCostsPerYearPct"] is None
    assert (
        "top third not defined (not defined before costs); top third minus all markets not defined;"
        in result["text"]
    )
    assert "the same markets held equally not defined, without costs." in result["text"]


def test_25_a_factor_table_in_place_of_a_function(six: None) -> None:
    by_function = hand()["readings"]
    table = hand(factor=fix(p6()))["readings"]
    for key, value in by_function.items():
        if key.startswith("alphaPanel") and "Lookahead" not in key and key != "alphaPanelSeconds":
            assert table[key] == value, key
    looks = ("Checked", "Flags", "Errors")
    assert [table[f"alphaPanelLookahead{k}"] for k in looks] == [0, 0, 0]
    assert (
        "Look-ahead was not checked: the factor came as a table, not as a function."
        in table["alphaNotes"]
    )
    assert read_rows()[-1]["script_hash"] == hashlib.sha256(b"hand").hexdigest()

    told = hand(factor=fix(p6()), lookahead=(5, 2, 0))["readings"]
    assert [told[f"alphaPanelLookahead{k}"] for k in looks] == [5, 2, 0]
    assert read_rows()[-1]["labels"] == ["lookahead-suspected"]
    assert "the caller's check found" in told["alphaNotes"]

    written = len(read_rows())
    for factor, given in ((fix, (5, 0, 0)), (fix(p6()), (1, -1, 0))):
        with pytest.raises(entry.PanelTestError, match="Give lookahead only with a factor table"):
            hand(factor=factor, lookahead=given)
    assert len(read_rows()) == written

    hand(factor=fix(p6()), source="abc")
    assert read_rows()[-1]["script_hash"] == hashlib.sha256(b"abc").hexdigest()


@pytest.mark.parametrize(("horizon", "said"), [(1, "1 day later"), (2, "2 days later")])
def test_the_rule_counts_its_days_in_plain_words(six: None, horizon: int, said: str) -> None:
    assert f"sell at the open {said}. " in hand(horizon=horizon)["text"]


WINNERS = (
    "The markets are today's list. This flatters a rule that buys past winners, because many names "
    "are on the list because they rose."
)


@pytest.mark.parametrize(
    ("asset_class", "times"),
    [("stock", 1), ("crypto", 1), ("etf", 0), ("small", 0), ("forex", 0), ("futures", 0)],
)
def test_the_text_says_that_the_list_of_today_flatters_past_winners(
    asset_class: str, times: int
) -> None:
    panel = rw(25, 200, 1)
    result = entry.panel_test(momentum, name="m", panel=panel, asset_class=asset_class)
    assert result["text"].count(WINNERS) == times
    assert result["text"].count("past winners") == times
    assert len(result["text"]) < 3000


def two_years(commission_pct: float) -> dict:
    """Two periods of a year: the top third made 21% and 0%, and replaced all and half its names."""
    table = pd.DataFrame({"top": [0.21, 0.0], "all": 0.0, "turnover": [1.0, 0.5]})
    table = table.assign(ic=0.0, mid=0.0, bottom=0.0)
    return panel_stats.summarise(panel_stats.with_costs(table, commission_pct), 1)


def test_the_top_third_a_year_before_and_after_costs_by_hand() -> None:
    found = two_years(0.1)
    # The root of 1.21, and the root of 1.208 x 0.999.
    assert found["top_year_before_costs"] == pytest.approx(10.0)
    assert found["top_year"] == pytest.approx(9.854, abs=1e-3)
    free = two_years(0)
    assert (free["top_year_before_costs"], free["top_year"]) == pytest.approx((10.0, 10.0))


def test_the_text_shows_the_top_third_a_year_before_costs(
    six: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = two_years(0.1)
    monkeypatch.setattr(panel_stats, "summarise", lambda net, per_year: found)
    result = hand()
    assert "After costs: top third +9.9% a year (+10.0% before costs); " in result["text"]
    (row,) = read_rows()
    assert row["readings"]["alphaPanelTopBeforeCostsPerYearPct"] == pytest.approx(10.0)
    assert READING_LABELS["alphaPanelTopBeforeCostsPerYearPct"]
