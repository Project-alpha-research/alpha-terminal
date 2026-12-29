"""A repeat of an old test is named with its run number, whichever tool made the test.

Seams: the printed answers and the ledger rows. The market is made up: 400 daily bars, and a rule
that is true on named days only, so the days that two tests share are known by hand.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import repeats
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import record_look
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.ideas import run as ideas_run
from alpha_terminal.research.character import character
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.reading import look_key
from alpha_terminal.research.reading import record as record_reading
from alpha_terminal.setup_lab import (
    candle_table,
    compare_setup,
    setup_lab,
    take_apart,
    trade_setup,
    when_it_works,
)

DAY = 86400
FIRST = 1609459200  # 2021-01-01
TODAY = f"{datetime.now(UTC):%Y-%m-%d}"
SIX = (50, 100, 150, 200, 250, 300)
MATCHES = "A test with the same matches and settings was made before: run "

pytestmark = pytest.mark.usefixtures("state")


def market() -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.01, 400)))
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": FIRST + np.arange(400) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) * 1.005,
            "low": np.minimum(opened, close) * 0.995,
            "close": close,
            "volume": 1000.0,
        }
    )


def bars(first: int, last: int) -> pd.DataFrame:
    """Bars `first` to `last` of the market, both included."""
    return market().iloc[first : last + 1].reset_index(drop=True)


def day_of(bar: int) -> str:
    return f"{datetime.fromtimestamp(FIRST + bar * DAY, UTC):%Y-%m-%d}"


def true_on(*places: int) -> Callable[[pd.DataFrame], pd.Series]:
    stamps = [FIRST + place * DAY for place in places]
    return lambda df: df["ts"].isin(stamps)


def lab(first: int = 0, last: int = 279, on: tuple[int, ...] = SIX, **more: object):
    settings = {"symbol": "MADE", "horizons": (1, 5), "commission_pct": 0.1} | more
    return setup_lab(bars(first, last), true_on(*on), **settings)


def same_test(run: int, last: int) -> str:
    return f"The same test was made before: run {run} on {TODAY}, on bars to {day_of(last)}."


def same_matches(run: int, last: int) -> str:
    return f"{MATCHES}{run} on {TODAY}, on bars to {day_of(last)}."


def tries() -> int:
    return earlier_looks(read_rows(), "MADE|1d", "")[0]


# --- one test, twice -----------------------------------------------------------------------------


def test_the_same_call_names_the_first_run_and_counts_no_new_try() -> None:
    first, counted = lab(), tries()
    second = lab()
    assert "made before" not in first.text
    said = f"{same_test(1, 279)} The same look as run 1, so no new try (run 2)."
    assert said in second.text and "counted as one try" not in second.text
    assert tries() == counted == 2
    assert [row["variants"] for row in read_rows()] == [2, 2]
    assert (first.data["repeat"].run, second.data["repeat"].run) == (0, 1)


def panel() -> SimpleNamespace:
    steps = np.random.default_rng(2).standard_normal((300, 60))
    days = pd.date_range("2021-01-04", periods=300, freq="D")
    close = pd.DataFrame(100 * np.exp(np.cumsum(steps * 0.01, axis=0)), index=days)
    close.columns = [f"M{i}" for i in range(60)]
    return SimpleNamespace(open=close, high=close, low=close, close=close, volume=close * 0 + 1)


def ranked() -> SimpleNamespace:
    found = panel_test(lambda p: p.close.pct_change(5), name="m", panel=panel())
    return SimpleNamespace(text=found["text"], data=found["readings"])


def look() -> SimpleNamespace:
    row = {"run_index": 9, "market": "MADE|1d", "bars_to": FIRST + 399 * DAY, "look_key": "x"}
    return SimpleNamespace(text=record_look(row, "costs", {}, variants=2), data={})


def reading() -> SimpleNamespace:
    facts = {"bars_from": FIRST, "bars_to": FIRST + 399 * DAY, "bar_count": 400}
    key = look_key(market(), {"way": 1})
    return SimpleNamespace(text=record_reading("grow", "MADE", facts, {}, key, variants=1), data={})


ONE = {"symbol": "MADE", "commission_pct": 0.1}
CONDITIONS = {"up": lambda d: d.close > d.open, "high": lambda d: d.close > d.close.shift(5)}
CALLS = {
    "setup_lab": lambda: lab(0, 399),
    "trade_setup": lambda: trade_setup(market(), true_on(*SIX), **ONE),
    "when_it_works": lambda: when_it_works(market(), true_on(*SIX), **ONE),
    "compare_setup": lambda: compare_setup(market(), true_on(*SIX), horizon=5, **ONE),
    "candle_table": lambda: candle_table(market(), **ONE),
    "take_apart": lambda: take_apart(CONDITIONS, market(), **ONE),
    "panel_test": ranked,
    "record_look": look,
    "reading.record": reading,
}


def figures(text: str) -> list[str]:
    """The lines without the one that holds the run number."""
    lines = [line for line in text.splitlines() if "run 1" not in line and "Recorded" not in line]
    return [line for line in lines if "Look-ahead" not in line]


@pytest.mark.parametrize("name", CALLS)
def test_each_tool_names_the_first_run_once(name: str) -> None:
    first, second = CALLS[name](), CALLS[name]()
    assert "made before" not in first.text
    bars_to = "2021-10-30" if name == "panel_test" else day_of(399)
    said = f"The same test was made before: run 1 on {TODAY}, on bars to {bars_to}."
    assert second.text.count("made before") == 1
    assert f"{said} The same look as run 1, so no new try (run 2" in second.text
    assert figures(first.text) == figures(second.text)
    own = {"run_id", "alphaRunId", "alphaPanelSeconds", "repeat", "shuffled", "alphaNotes"}
    shown = [{k: v for k, v in one.data.items() if k not in own} for one in (first, second)]
    np.testing.assert_equal(*shown)


def test_a_kind_that_is_no_try_gets_the_sentence_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alpha_terminal.research.character.load_bars", lambda *_a, **_k: market())
    first, second = str(character("MADE")), str(character("MADE"))
    assert "made before" not in first and "Recorded as run 1;" in first
    assert f"{same_test(1, 399)} Recorded as run 2; it adds no try, because no rule" in second


def test_an_error_row_is_no_earlier_test() -> None:
    lab()
    row = {k: v for k, v in read_rows()[0].items() if k not in ("run_index", "recorded_at")}
    path = ledger_path()
    path.write_text("")
    append_row(row | {"labels": ["error"], "error": "it failed"})
    assert "made before" not in lab().text
    assert "run 2 on" in lab().text


def test_a_damaged_ledger_gives_the_answer_without_the_sentence() -> None:
    lab()
    with ledger_path().open("a") as fh:
        fh.write("{cut short\n")
    text = lab().text
    assert "h=5 n=5" in text and "Not recorded; not in the try count." in text
    assert "made before" not in text


def test_another_kind_with_an_equal_key_is_another_test() -> None:
    row = {"market": "MADE|1d", "look_key": "k", "labels": [], "run_index": 1}
    found = repeats.find_repeat([row | {"kind": "one"}], row | {"kind": "two"})
    assert (found.run, found.sentence, found.same_look) == (0, "", 1)


# --- the same setup on newer bars ----------------------------------------------------------------


def test_new_bars_with_the_same_matches_name_the_old_run() -> None:
    lab()
    text = lab(20, 399).text
    assert f"{same_matches(1, 279)} Each horizon counted as one try (run 2)." in text
    assert tries() == 4  # new bars are a new look
    assert read_rows()[1]["match_dates"] == [day_of(bar) for bar in SIX]


@pytest.mark.parametrize(
    "other",
    [
        {"on": (50, 100, 151, 200, 250, 300)},
        {"horizons": (1, 6)},
        {"warmup": 3},
        {"seed": 8},
        {"commission_pct": 0.2},
        {"symbol": "OTHER"},
    ],
    ids=str,
)
def test_another_rule_or_setting_is_another_test(other: dict) -> None:
    lab()
    assert "made before" not in lab(20, 399, **other).text


def test_a_run_of_days_cut_by_the_first_bar_is_left_out() -> None:
    on = (*range(10, 51), *SIX[1:])
    old, new = lab(0, 279, on), lab(20, 399, on)
    assert (old.data["match_bars"][0], new.data["match_bars"][0]) == (10, 0)
    assert same_matches(1, 279) in new.text


def test_a_rule_that_is_true_often_is_known_again() -> None:
    on = tuple(range(3, 400, 7))
    old, new = lab(0, 279, on), lab(20, 399, on)
    assert (old.data["counted"], new.data["counted"]) == ("trades", "trades")
    assert same_matches(1, 279) in new.text


@pytest.mark.parametrize(("on", "first"), [((50, 100), 0), ((), 0), ((50, 100, 150), 20)], ids=str)
def test_few_matches_are_known_on_equal_bars_only(on: tuple[int, ...], first: int) -> None:
    """With another first day the first match is left out, so three matches are two."""
    lab(on=on)
    assert same_test(1, 279) in lab(on=on).text
    assert "made before" not in lab(first, 280, on).text


def test_all_matches_count_when_both_tests_begin_on_the_same_day() -> None:
    lab(on=(50, 100, 150))
    assert same_matches(1, 279) in lab(0, 280, (50, 100, 150)).text


def test_a_setup_without_its_first_match_is_another_setup() -> None:
    lab()
    assert "made before" not in lab(on=SIX[1:]).text


@pytest.mark.parametrize(("usable_from", "run"), [("2020-01-08", 0), ("2020-01-20", 1)])
def test_the_first_match_is_left_out_only_when_the_first_days_differ(
    usable_from: str, run: int
) -> None:
    days = ["2020-01-10", "2020-02-10", "2020-03-10", "2020-04-10", "2020-05-11"]
    row = {"kind": "setup_lab", "market": "MADE|1d", "bars_to": FIRST}
    old = row | {"look_key": "a", "run_index": 1, "match_dates": days, "usable_from": "2020-01-08"}
    new = row | {"look_key": "b", "match_dates": days[1:], "usable_from": usable_from}
    found = repeats.find_repeat([old], new)
    assert (found.run, MATCHES in found.sentence) == (run, bool(run))


@pytest.mark.parametrize("name", ["trade_setup", "when_it_works", "compare_setup"])
def test_the_other_setup_calls_know_an_older_test(name: str) -> None:
    ask = functools.partial(globals()[name], symbol="MADE", commission_pct=0.1)
    ask(bars(0, 279), true_on(*SIX))
    text = ask(bars(20, 399), true_on(*SIX)).text
    assert text.count(same_matches(1, 279)) == 1 and "no new try" not in text


def test_a_trade_with_an_average_range_begins_after_its_bars() -> None:
    """The first 14 bars have no average range, so a match there is in neither test."""
    on = (25, *SIX)
    trade_setup(bars(0, 279), true_on(*on), **ONE)
    assert read_rows()[0]["usable_from"] == day_of(14)
    assert same_matches(1, 279) in trade_setup(bars(20, 399), true_on(*on), **ONE).text


def test_an_old_row_without_match_dates_is_read_as_before() -> None:
    lab()
    row = read_rows()[0]
    drop = ("match_dates", "usable_from", "run_index", "recorded_at")
    ledger_path().write_text("")
    append_row({k: v for k, v in row.items() if k not in drop})
    assert "made before" not in lab(20, 399).text
    assert same_test(1, 279) in lab().text


# --- the ideas and the engine --------------------------------------------------------------------


def test_run_idea_names_the_first_run_of_each_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ideas_run, "load_bars", lambda *_a, **_k: market())
    one, again = (ideas_run.run_idea("turn-of-the-month", symbol="SPY") for _ in range(2))
    assert "made before" not in one
    assert again.count(same_test(1, 399)) == 1
    many = ideas_run.run_idea("turn-of-the-month", symbol=["SPY", "GLD"])
    assert "Made before with the same matches and settings: SPY (run 2)." in many
    twice = ideas_run.run_idea("turn-of-the-month", symbol=["SPY", "GLD"])
    assert "Made before with the same matches and settings: SPY (run 3), GLD (run 4)." in twice


def test_a_typed_default_capital_is_the_same_test() -> None:
    script = 'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 8, "exit_i": 20}]'
    options = ({}, {"capital": 100_000}, {"capital": 5_000})
    made = [AlphaEngine().run(script, market(), "MADE", "1d", o).stats for o in options]
    said = "The same script, settings and market were tested before: run 1 on"
    assert [said in stats["alphaNotes"] for stats in made] == [False, True, False]
    assert [stats.get("alphaRepeatOfRun") for stats in made] == [None, 1, None]
    json.dumps(made[1], allow_nan=False)


# --- the same trades from a script that was written anew ------------------------------------------

HELD = ((5, 8), (15, 18), (25, 28), (35, 38))
PLAIN = """trades = []
for a, b in SPANS:
    trades.append({"entry_i": a, "exit_i": b + int(params.get("k", 0)), "dir": "long"})"""
RENAMED = """found = SPANS
wait = params.get("k", 0)
trades = [{"entry_i": one, "exit_i": two + int(wait), "dir": "long"} for one, two in found]"""
REMARK = "# buy, wait, sell\n" + PLAIN
SAME_TRADES = "A test with the same trades and settings was made before: run 1 on "


def rising(count: int = 60) -> pd.DataFrame:
    opened = 100.0 + np.arange(count)
    frame = pd.DataFrame({"ts": FIRST + np.arange(count) * DAY, "open": opened, "volume": 1000.0})
    return frame.assign(high=opened + 2, low=opened - 2, close=opened + 1)


def tested(script: str = PLAIN, held: tuple = HELD, count: int = 60, **other: object) -> dict:
    text, asked = script.replace("SPANS", repr(held)), {"symbol": "MADE", "timeframe": "1d"} | other
    return AlphaEngine().run(text, rising(count), **asked).stats


def on_made(call: str, script: str) -> dict:
    """A Monte Carlo or a walk-forward, whose market comes with the options."""
    own = {"params": {"k": "0,1"}, "folds": 1} if call == "walkforward" else {"runs": 20}
    carried = {"alpha_symbol": "MADE", "alpha_timeframe": "1d"}
    text = script.replace("SPANS", repr(HELD))
    return getattr(AlphaEngine(), call)(text, rising(), options=carried, **own)


@pytest.mark.parametrize("script", [RENAMED, REMARK], ids=["renamed", "remark"])
@pytest.mark.parametrize("call", ["run", "montecarlo", "walkforward"])
def test_a_script_written_anew_names_the_first_run(call: str, script: str) -> None:
    make = tested if call == "run" else functools.partial(on_made, call)
    first, second = make(PLAIN), make(script)
    assert "alphaRepeatOfRun" not in first and "made before" not in first["alphaNotes"]
    assert f"{SAME_TRADES}{TODAY}, on bars to {day_of(59)}." in second["alphaNotes"]
    assert second["alphaRepeatOfRun"] == 1
    assert first["alphaTrialCount"] == second["alphaTrialCount"] == tries()
    assert tries() == (2 if call == "walkforward" else 1)


@pytest.mark.parametrize(
    ("other", "count"),
    [
        ({"held": (*HELD[:2], (25, 29), HELD[3])}, 2),
        ({"script": RENAMED.replace("long", "short")}, 2),
        ({"options": {"commission_pct": 0.2}}, 2),
        ({"symbol": "OTHER"}, 1),
        ({"options": {"to": day_of(50)}}, 2),
    ],
    ids=str,
)
def test_other_trades_or_settings_are_another_test(other: dict, count: int) -> None:
    tested()
    stats = tested(**{"script": RENAMED} | other)
    assert "made before" not in stats["alphaNotes"] and "alphaRepeatOfRun" not in stats
    assert stats["alphaTrialCount"] == count


@pytest.mark.parametrize("held", [(), HELD[:2]], ids=str)
def test_fewer_than_three_trades_name_no_run(held: tuple) -> None:
    tested(held=held)
    stats = tested(RENAMED, held)
    assert "alphaRepeatOfRun" not in stats and stats["alphaTrialCount"] == 2


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "deleted"])
def test_new_bars_name_a_run_whose_result_is_there_and_add_a_try(state, stored: bool) -> None:
    tested()
    if not stored:
        (state / "results" / f"{read_rows()[0]['result_sha256']}.json.gz").unlink()
    stats = tested(RENAMED, (*HELD, (62, 65)), 70)
    said = f"{SAME_TRADES}{TODAY}, on bars to {day_of(59)}."
    assert (said in stats["alphaNotes"], "alphaRepeatOfRun" in stats) == (stored, stored)
    assert stats.get("alphaRepeatOfRun", 1) == 1
    assert (stats["alphaTrialCount"], stats["alphaRunId"]) == (2, 2)
