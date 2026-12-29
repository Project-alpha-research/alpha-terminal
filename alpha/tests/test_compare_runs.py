"""Two recorded runs side by side: what differs, by how much, and what the days can tell.

Each case makes real runs through our engine. The sums in the assertions are worked out here, from
the prices, and not read from the module.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.compare_runs import compare
from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, warnings_of
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.words import FORBIDDEN_WORDS

SCRIPT = """hold = int(params.get("hold", 5))
trades = [{"entry_i": i, "exit_i": i + hold} for i in range(20, len(df) - hold, 25)]
"""
DAY = 86400
REASON = "so the difference in the result comes from it"
CANNOT_SAY = "so this comparison cannot say which of them moved the result"
NO_TELLING = "So these days cannot tell the two apart."
UNCHECKED = "This run was not checked for look-ahead."
SUSPECTED = "Look-ahead suspected in this run: the figures may use future prices."
OUTSIDE = "Some fills of this run lie outside their bar: nobody could trade them."


@pytest.fixture(autouse=True)
def own_state(state: Path) -> Path:
    return state


def backtest(
    frame: pd.DataFrame, script: str = SCRIPT, symbol: str = "TEST", size: str = "1d", **options
) -> int:
    given = {"commission_pct": 0.1, "capital": 1000, **options}
    AlphaEngine().run(script, frame, symbol, size, given)
    return len(read_rows())


def rows_of(text: str) -> dict[str, list[str]]:
    """The cells of the result table by the name of their row."""
    lines = [re.split(r"  +", line) for line in text.splitlines()]
    return {cells[0]: cells[1:] for cells in lines if len(cells) == 4 and cells[0]}


def test_the_same_run_twice_has_no_difference(walk400: pd.DataFrame) -> None:
    text = str(compare(backtest(walk400), backtest(walk400)))
    assert "The code is the same." in text
    assert "The bars are the same." in text
    table = rows_of(text)
    assert list(table) == [
        "Return a year",
        "Sharpe",
        "Worst fall",
        "Trades",
        "Net profit",
        "Time in a trade",
    ]
    assert all(one == two and gap == "0" for one, two, gap in table.values())
    assert table["Trades"][0] == "15"
    assert table["Time in a trade"][0] == "18.8%"  # 15 trades of 5 bars in 400 bars
    assert "No difference was found." in text
    assert REASON not in text and CANNOT_SAY not in text
    assert "with a 95% range of the difference from 0.00 to 0.00" in text and NO_TELLING in text
    assert "There is 1 try on TEST 1d." in text  # the same test twice is one try
    assert SURVIVORS in text


def test_only_the_commission_differs(f10) -> None:
    script = 'trades = [{"entry_i": 2, "exit_i": 6, "entry": 100, "exit": 110}]'
    first = backtest(f10(), script, commission_pct=0.10)
    second = backtest(f10(), script, commission_pct=0.50)
    reading = compare(first, second)
    text = str(reading)
    assert "Commission: 0.10% a side in run 1, 0.50% a side in run 2." in text
    assert f"Only the commission differs, {REASON}." in text
    # 1,000 buys 10 at 100 and sells them at 110: a rate is paid on 1,000 and on 1,100.
    gap = -(0.005 - 0.001) * (1000 + 1100)
    assert reading.data["figures"]["Net profit"]["difference"] == pytest.approx(gap)
    assert rows_of(text)["Net profit"][2] == "-8.40"
    assert "Too few common days (or returns that do not vary) for a range." in text
    assert "commission 0.10% a side" in text and "commission 0.50% a side" in text


def test_a_changed_line_is_shown_before_and_after(walk400: pd.DataFrame) -> None:
    first = backtest(walk400)
    second = backtest(walk400, SCRIPT.replace("range(20", "range(30"))
    text = str(compare(first, second))
    for start, sign in ((20, "-"), (30, "+")):
        line = f'{sign}trades = [{{"entry_i": i, "exit_i": i + hold}} for i in range({start}, '
        assert f"\n{line}" in text
    assert "@@" not in text and "\n---" not in text and "\n+++" not in text
    assert f"Only the code differs, {REASON}." in text


def test_a_changed_market_line_is_no_change_of_code(walk400: pd.DataFrame) -> None:
    text = str(compare(backtest(walk400), backtest(walk400, f"# run: TEST 1d\n{SCRIPT}")))
    assert "The code is the same; only the market line or spaces differ." in text
    assert "No difference was found." in text


def test_a_long_change_shows_twelve_short_lines_and_counts_the_rest(walk400: pd.DataFrame) -> None:
    more = "".join(f"value_{i} = '{'x' * 200}'\n" for i in range(40))
    params = {f"a_long_setting_name_{i}": "y" * 80 for i in range(30)}
    first = backtest(walk400)
    text = str(compare(first, backtest(walk400, f"{more}{SCRIPT}")))
    shown = [line for line in text.splitlines() if line.startswith("+value_")]
    assert len(shown) == 12 and {len(line) for line in shown} == {90}
    assert "28 more changed lines are not shown." in text
    # With many settings beside it, the code goes first.
    text = str(compare(first, backtest(walk400, f"{more}{SCRIPT}", params=params)))
    assert len(text) < 3000
    assert "+value_" not in text and "40 more changed lines are not shown." in text
    assert "a_long_setting_name_0" in text
    assert re.search(r"\d+ more differences in settings are not shown\.", text)
    assert rows_of(text)["Trades"] and SURVIVORS in text


def test_a_corrected_close_is_named_by_its_day(walk400: pd.DataFrame) -> None:
    first = backtest(walk400.iloc[:390])
    later = backtest(walk400)
    text = str(compare(first, later))
    assert "On the 390 days both hold, 0 closes differ." in text
    assert "The source changed its data." not in text
    assert f"Only the dates differ, {REASON}." in text
    assert "The table is for all days of each run" in text
    changed = walk400.copy()  # a trade is open on bar 97
    changed.loc[97, "close"] *= 1.002
    text = str(compare(later, backtest(changed)))
    day = pd.to_datetime(walk400["ts"][97], unit="s").strftime("%Y-%m-%d")
    assert (
        f"On the 400 days both hold, 1 close differs by more than 0.1%, on {day}. "
        "The source changed its data." in text
    )
    assert f"Only the bars differ, {REASON}." in text


def test_later_bars_with_corrected_opens_are_not_only_other_dates(walk400: pd.DataFrame) -> None:
    changed = walk400.copy()
    changed.loc[45, "open"] *= 1.002
    text = str(compare(backtest(walk400.iloc[:390]), backtest(changed)))
    assert "0 closes differ. Other values of these bars differ." in text
    assert "Only the dates differ" not in text
    assert f"Only the data differs, {REASON}." in text


def split(frame: pd.DataFrame, shares: int, before: int = 400) -> pd.DataFrame:
    """The bars as the source sends them after a split: cents, and whole shares."""
    after = frame.astype({"volume": "float64"})
    rows = after.index < before
    prices = ["open", "high", "low", "close"]
    after.loc[rows, prices] = (after.loc[rows, prices] / shares).round(2)
    after.loc[rows, "volume"] = (after.loc[rows, "volume"] * shares).round()
    return after


def test_a_split_is_not_named_beside_a_commission(walk400: pd.DataFrame) -> None:
    first = backtest(walk400, commission_pct=0.10)
    reading = compare(first, backtest(split(walk400, 2), commission_pct=0.50))
    text = str(reading)
    assert (
        "On the 400 days both hold, 0 closes differ. A split accounts for 400 of them: there the "
        "prices of run 2 are 0.5 times those of run 1. Past the split, no price differs by more "
        "than 0.1%." in text
    )
    assert f"Only the commission differs, {REASON}." in text
    assert reading.data["causes"] == ["commission"]
    assert "Other values" not in text and CANNOT_SAY not in text


def test_a_split_and_later_bars_name_only_the_dates(walk400: pd.DataFrame) -> None:
    text = str(compare(backtest(walk400.iloc[:390]), backtest(split(walk400, 3))))
    assert "On the 390 days both hold, 0 closes differ. A split accounts for 390 of them" in text
    assert f"Only the dates differ, {REASON}." in text
    # The split came on day 300 of the common days, and the first copy was not adjusted yet.
    text = str(compare(backtest(walk400.iloc[:390]), backtest(split(walk400, 2, before=300))))
    assert "A split accounts for 300 of them" in text
    assert f"Only the dates differ, {REASON}." in text


def test_a_split_alone_is_named_and_not_random_numbers(walk400: pd.DataFrame) -> None:
    reading = compare(backtest(walk400), backtest(split(walk400, 2)))
    assert f"Only the split differs, {REASON}." in str(reading)
    assert reading.data["causes"] == ["split"]
    assert "Nothing on record differs" not in str(reading)


def test_a_corrected_value_is_still_found_past_a_split(walk400: pd.DataFrame) -> None:
    first = backtest(walk400)
    for column in ("open", "volume"):
        changed = split(walk400, 2)
        changed.loc[45, column] *= 1.01
        text = str(compare(first, backtest(changed)))
        assert "0 closes differ. A split accounts for 399 of them" in text
        assert "Other values of these bars differ." in text
        assert "Only the bars differ" in text


def test_a_changed_extra_column_is_a_change_of_the_bars(walk400: pd.DataFrame) -> None:
    script = """paid = df["dividend"]
trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 380) if paid[i] > 0]"""
    one, two = (walk400.assign(dividend=0.0, note="x") for _ in range(2))
    one.loc[50, "dividend"] = two.loc[90, "dividend"] = 0.4
    reading = compare(backtest(one, script), backtest(two, script))
    text = str(reading)
    assert "0 closes differ. Other values of these bars differ." in text
    assert f"Only the bars differ, {REASON}." in text
    assert reading.data["causes"] == ["bars"]
    # A split explains prices and volume, and no other column.
    moved = split(one, 2)
    moved.loc[45, "note"] = "y"
    text = str(compare(1, backtest(moved, script)))
    assert "A split accounts for 399 of them" in text
    assert "Other values of these bars differ." in text


def test_bars_without_volume_are_compared(walk400: pd.DataFrame) -> None:
    bare = walk400.drop(columns="volume")
    changed = bare.copy()
    changed.loc[45, "open"] *= 1.002
    first = backtest(bare)
    text = str(compare(first, backtest(changed)))
    assert "0 closes differ. Other values of these bars differ." in text
    assert f"Only the bars differ, {REASON}." in text
    halved = split(walk400, 2).drop(columns="volume")
    text = str(compare(first, backtest(halved)))
    assert "A split accounts for 400 of them" in text
    assert f"Only the split differs, {REASON}." in text


def test_a_column_that_one_run_has_is_named(walk400: pd.DataFrame) -> None:
    first = backtest(walk400.drop(columns="volume"))
    reading = compare(first, backtest(walk400))
    assert "0 closes differ. Only run 2 has the bar column volume." in str(reading)
    assert reading.data["causes"] == ["bars"]
    corrected = walk400.assign(dividend=0.0, rate=1.0)
    corrected.loc[97, "close"] *= 1.002
    text = str(compare(2, backtest(corrected)))
    assert "The source changed its data. Only run 4 has the bar columns dividend, rate." in text


def test_bars_that_differ_only_in_order_or_days_are_not_random_numbers(
    walk400: pd.DataFrame,
) -> None:
    by_place = "trades = [{'entry_i': 5, 'exit_i': 50 if df.columns[1] == 'open' else 90}]"
    turned = walk400[["ts", "close", "high", "low", "open", "volume"]]
    others = [(walk400, turned, by_place)]
    # Each copy lacks one other day, so the first bar, the last bar and the count are the same.
    others.append((walk400.drop(index=22), walk400.drop(index=23), SCRIPT))
    for one, two, script in others:
        reading = compare(backtest(one, script), backtest(two, script))
        assert "The two copies still differ, in their days, order or number format." in str(reading)
        assert reading.data["causes"] == ["bars"]


def test_code_and_dates_together_name_no_reason(walk400: pd.DataFrame) -> None:
    first = backtest(walk400.iloc[:390])
    second = backtest(walk400, SCRIPT.replace("range(20", "range(30"))
    text = str(compare(first, second))
    assert f"Code and dates both changed, {CANNOT_SAY}. Change one at a time." in text
    assert "Only the" not in text


def test_each_setting_that_differs_is_named(walk400: pd.DataFrame) -> None:
    first = backtest(walk400, params={"hold": 5, "same": 1})
    second = backtest(walk400, params={"hold": 9, "same": 1})
    third = backtest(walk400, params={"same": 1}, capital=5000)
    text = str(compare(first, second))
    assert "Setting hold: 5 in run 1, 9 in run 2." in text and "same:" not in text
    assert f"Only the setting hold differs, {REASON}." in text
    text = str(compare(second, third))
    assert "Setting hold: 9 in run 2, not set in run 3." in text
    assert "Capital: 1,000 in run 2, 5,000 in run 3." in text
    assert f"Capital and setting hold both changed, {CANNOT_SAY}." in text


def test_a_difference_that_moves_nothing_is_no_reason(walk400: pd.DataFrame) -> None:
    first = backtest(walk400, params={"unused": 1})
    text = str(compare(first, backtest(walk400, params={"unused": 2})))
    assert "Only the setting unused differs, and the results are the same." in text
    assert REASON not in text


def test_another_engine_version_is_named(walk400: pd.DataFrame) -> None:
    backtest(walk400)
    append_row({**read_rows()[0], "engine_version": 5})
    text = str(compare(1, 2))
    assert f"Engine version: {ENGINE_VERSION} in run 1, 5 in run 2." in text
    assert "Only the engine version differs, and the results are the same." in text


def test_random_numbers_without_a_seed(walk400: pd.DataFrame) -> None:
    script = """import numpy as np
starts = np.random.default_rng().choice(np.arange(5, 380), 20, replace=False)
trades = [{"entry_i": int(i), "exit_i": int(i) + 5} for i in sorted(starts)]"""
    text = str(compare(backtest(walk400, script), backtest(walk400, script)))
    assert (
        "Nothing on record differs, but the results do. "
        "A script with random numbers and no seed can do this." in text
    )


def test_bars_of_two_sizes_have_no_range(walk400: pd.DataFrame) -> None:
    hours = walk400.assign(ts=walk400["ts"].iloc[0] + np.arange(400) * 3600)
    reading = compare(backtest(hours, size="1h"), backtest(walk400))
    text = str(reading)
    assert (
        "The bars differ in size, so their Sharpe ratios are not set side by side day by day."
        in text
    )
    assert "95% range" not in text and reading.data["sharpe"] is None
    assert "days both hold" not in text


def test_two_markets_are_compared_on_their_common_days(walk400: pd.DataFrame) -> None:
    other = walk400.assign(ts=walk400["ts"] + 100 * DAY)
    reading = compare(backtest(walk400), backtest(other, symbol="OTHER"))
    text = str(reading)
    assert text.splitlines()[0] == (
        "Two different markets, TEST 1d and OTHER 1d, compared on the days both hold."
    )
    assert "On the 299 days both runs saw, run 2 has a Sharpe " in text
    assert reading.data["sharpe"]["bars"] == 299  # the first bar of each has no return
    assert "tries on" not in text and "try on" not in text


def test_a_steady_gain_on_the_same_days_is_seen(walk400: pd.DataFrame) -> None:
    script = """trades = [{"entry_i": i, "exit_i": i + 1, "entry": df.close[i - 1] / EDGE,
      "exit": df.close[i]} for i in range(1, len(df) - 1, 2)]"""
    first = backtest(walk400, script.replace("EDGE", "1.0"), commission_pct=0)
    second = backtest(walk400, script.replace("EDGE", "1.002"), commission_pct=0)
    up, down = str(compare(first, second)), str(compare(second, first))
    found = re.search(r"run 2 has a Sharpe (\S+) higher, with a 95% range from (\S+) to", up)
    assert found and 0 < float(found[2]) < float(found[1])
    assert "The range does not hold 0." in up and NO_TELLING not in up
    assert re.search(r"run 1 has a Sharpe \S+ lower, with a 95% range from -\S+ to -", down)
    assert "There are 2 tries on TEST 1d. When the best of many tries is picked" in up
    assert "not after costs" in up


def test_a_side_file_is_compared_by_its_content(walk400: pd.DataFrame, tmp_path: Path) -> None:
    script = 'v = data["SIDE"]["value"]\ntrades = [{"entry_i": 5, "exit_i": int(v[0])}]'
    path = tmp_path / "side.csv"
    for leave in (50, 90):
        path.write_text(f"ts,value\n1,{leave}\n")
        AlphaEngine().run(script, walk400, "TEST", "1d", {}, {"SIDE": str(path)})
    text = str(compare(1, 2))
    assert "Data file SIDE: its content differs." in text
    assert f"Only the other data differs, {REASON}." in text


def test_a_figure_that_one_run_lacks(walk400: pd.DataFrame) -> None:
    AlphaEngine().montecarlo(SCRIPT, walk400, 20, 1)
    AlphaEngine().run(SCRIPT, walk400, "", "", {})
    table = rows_of(str(compare(1, 2)))
    assert table["Sharpe"][0] == table["Sharpe"][2] == "not on record"
    assert table["Sharpe"][1] != "not on record"
    assert table["Time in a trade"] == ["18.8%", "18.8%", "0"]


def test_a_run_that_cannot_be_opened_gives_its_own_sentence(walk400: pd.DataFrame) -> None:
    backtest(walk400)
    AlphaEngine().walkforward(SCRIPT, walk400, {"hold": "3,5"}, 2, 0.5)
    before = ledger_path().read_bytes()
    text = str(compare(1, 2))
    assert text.startswith("This run tried many settings.") and "Sharpe" not in text
    assert str(compare(1, 9)) == "There is no run 9. The newest run is 2."
    assert ledger_path().read_bytes() == before


def test_one_look_without_a_try_is_added(walk400: pd.DataFrame) -> None:
    backtest(walk400)
    backtest(walk400, params={"hold": 9})
    before = ledger_path().read_bytes()
    text = str(compare(1, 2))
    assert ledger_path().read_bytes().startswith(before)
    rows = read_rows()
    assert [(r["kind"], r["variants"]) for r in rows] == [("run", 1), ("run", 1), ("look", 0)]
    assert (rows[2]["look"], rows[2]["options"]) == ("compare", {"run": 2, "with": 1})
    assert "Recorded as run 3; it adds no try" in text
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "better", "worse", "winner"}


@pytest.mark.parametrize(
    ("checked", "flags", "labels", "said"),
    [
        (0, 0, ["costs-off"], [UNCHECKED]),
        (8, 0, [], []),
        (8, 6, ["lookahead-suspected"], [SUSPECTED]),
        (0, 0, ["fills-outside-bar"], [OUTSIDE]),  # a doubt that was found stands alone
        (None, None, [], []),  # an old run, or a look that makes no such check
        (None, 0, [], []),
    ],
)
def test_the_doubts_of_a_run(
    checked: int | None, flags: int | None, labels: list[str], said: list[str]
) -> None:
    counts = {"alphaLookaheadChecked": checked, "alphaLookaheadFlags": flags}
    readings = {name: count for name, count in counts.items() if count is not None}
    assert warnings_of({"labels": labels, "readings": readings}) == said


def test_only_the_run_that_was_not_checked_says_so(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as slow:
        slow.setattr("alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS", 0.0)
        first = backtest(walk400)
    second = backtest(walk400, params={"hold": 9})
    text = str(compare(first, second))
    assert text.splitlines()[0].endswith(UNCHECKED) and text.count(UNCHECKED) == 1
