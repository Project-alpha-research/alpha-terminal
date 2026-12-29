"""`all_versions`: every setting of a rule on one page, with the middle one and the equal average.

Each case makes a real run through our engine on seeded bars, then reads the printed text, the
figures behind it and the ledger. The expected figures come from separate engine runs.
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run, rerun
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.walkforward_window import on_bars
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.versions import all_versions

from alpha_validation.dsr import expected_max_sharpe

pytestmark = pytest.mark.usefixtures("state")

GRID = {"fast": "3,5,8", "slow": "20,40"}
CHECKED = {(3, 20): -1.88, (3, 40): -1.27, (5, 20): -1.21, (5, 40): -1.61, (8, 20): -1.44}
CHECKED[(8, 40)] = -1.28
VALUES = 'Give the values as "1,2,3" or [1, 2, 3].'
OPPOSITE = """side = params.get("side", 1)
way = "long" if side > 0 else "short"
trades = [{"entry_i": i, "exit_i": i + 10, "dir": way, "qty": 1.0}
          for i in range(20, len(df) - 10, 20)]"""


@pytest.fixture
def cross(lookahead_scripts: dict[str, str]) -> str:
    """The clean fixture script with its two averages as settings."""
    text = lookahead_scripts["CLEAN"].replace("rolling(5)", 'rolling(params.get("fast", 5))')
    return text.replace("rolling(20)", 'rolling(params.get("slow", 20))')


def backtest(frame: pd.DataFrame, script: str, **options: object) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", dict(options))
    return len(read_rows())


def spec(values: range) -> str:
    return ",".join(map(str, values))


def test_each_cell_is_the_sharpe_of_a_separate_run(walk400: pd.DataFrame, cross: str) -> None:
    found = all_versions(backtest(walk400, cross), GRID)
    text = str(found)
    cells = {(v["settings"]["fast"], v["settings"]["slow"]): v for v in found.data["versions"]}
    assert len(cells) == 6
    for (fast, slow), shown in CHECKED.items():
        params = {"fast": fast, "slow": slow}
        alone = AlphaEngine().run(cross, walk400, "ALONE", "1d", {"params": params})
        assert cells[fast, slow]["sharpe"] == pytest.approx(alone.stats["sharpeRatio"], abs=1e-9)
        assert round(cells[fast, slow]["sharpe"], 2) == shown
    assert "6 of 6 versions ran." in text
    assert "The versions differ only in: fast, slow." in text
    assert re.search(r"^3 +-1\.88 +-1\.27$", text, re.MULTILINE)
    assert re.search(r"^5 +-1\.21\* +-1\.61$", text, re.MULTILINE)
    assert re.search(r"^This run \(1 of 6 from the top\) +fast 5, slow 20 ", text, re.MULTILINE)
    assert "from low to high: -1.88, -1.61, -1.44, -1.28, -1.27, -1.21" in text
    # An even number of versions: the lower of the two in the middle is a version that ran.
    assert re.search(r"^Middle +fast 8, slow 20 .*-1\.44", text, re.MULTILINE)
    assert re.search(r"^Best +fast 5, slow 20 .*-1\.21", text, re.MULTILINE)
    assert "Gained after costs: 0 of 6 versions." in text
    assert "The best version was chosen after seeing all results." in text
    assert "commission 0.10% a side" in text and SURVIVORS in text


def test_luck_is_the_best_of_so_many_tries_with_this_spread(
    walk400: pd.DataFrame, cross: str
) -> None:
    found = all_versions(backtest(walk400, cross), GRID)
    per_bar = [v["per_bar_sharpe"] for v in found.data["versions"]]
    # Bailey and Lopez de Prado for six tries, with the two quantiles from a table of the normal.
    term = (1 - 0.5772156649) * 0.967422 + 0.5772156649 * 1.541982
    worked_out = np.std(per_bar, ddof=1) * term * np.sqrt(365.25)
    assert found.data["luck"] == pytest.approx(worked_out, abs=1e-3)
    assert (
        f"With this spread, the best of 6 tries without skill would show a Sharpe of "
        f"{worked_out:.2f}." in str(found)
    )


def test_two_opposite_versions_average_to_nothing(walk400: pd.DataFrame) -> None:
    free = backtest(walk400, OPPOSITE, commission_pct=0, capital=1000)
    found = all_versions(free, {"side": "1,-1"})
    assert found.data["average_equity"] == [1000.0] * 400
    text = str(found)
    assert re.search(r"^Equal average .* \+0\.0% +not defined +0\.0%$", text, re.MULTILINE)
    assert "not after costs" in text and "Gained, not after costs: 1 of 2 versions." in text
    paid = backtest(walk400, OPPOSITE, commission_pct=0.1, capital=1000)
    assert all_versions(paid, {"side": "1,-1"}).data["average_equity"][-1] < 1000


def test_a_setting_that_changes_nothing_gives_equal_rows(walk400: pd.DataFrame, cross: str) -> None:
    run = backtest(walk400, f'unused = params.get("unused", 1)\n{cross}')
    found = all_versions(run, {"unused": "1,2,3"})
    assert len({v["sharpe"] for v in found.data["versions"]}) == 1
    assert found.data["luck"] == 0
    assert "would show a Sharpe of 0.00." in str(found)
    assert "1* -1.21, 2 -1.21, 3 -1.21" in str(found)


def test_the_versions_count_as_tries_once(walk400: pd.DataFrame, cross: str) -> None:
    run = backtest(walk400, cross)
    text = str(all_versions(run, GRID))
    assert text.endswith("Recorded as run 2; it adds 6 tries on this market.")
    row = read_rows()[-1]
    assert (row["kind"], row["look"], row["variants"]) == ("look", "all_versions", 6)
    assert row["options"] == {"run": 1, "grid": GRID}
    assert len(row["variant_sharpes"]) == 6
    other = AlphaEngine().run("trades = []", walk400, "TEST", "1d", {})
    assert other.stats["alphaEarlierLooks"] == 7
    all_versions(run, GRID)
    again = AlphaEngine().run("trades = [ ]", walk400, "TEST", "1d", {})
    assert again.stats["alphaEarlierLooks"] == 8  # the other script is the one more


def test_a_script_that_prints_does_not_bury_the_page(
    walk400: pd.DataFrame, cross: str, capsys: pytest.CaptureFixture[str]
) -> None:
    run = backtest(walk400, f"print('a line of the script')\n{cross}")
    capsys.readouterr()
    assert "6 of 6 versions ran." in str(all_versions(run, GRID))
    assert capsys.readouterr().out == ""


def test_a_stepped_range_finds_the_settings_of_the_run(walk400: pd.DataFrame) -> None:
    script = """part = params.get("part", 0.3)
trades = [{"entry_i": 5, "exit_i": 5 + round(part * 100)}]"""
    # Steps of 0.1 add up to 0.30000000000000004, which is the 0.3 of the run.
    text = str(all_versions(backtest(walk400, script), {"part": "0.1:0.5:0.1"}))
    assert "0.3* " in text and "of 5 from the top" in text


def test_a_large_grid_runs_two_hundred_versions(walk400: pd.DataFrame) -> None:
    script = """hold = params.get("hold", 5)
start = params.get("start", 5)
trades = [{"entry_i": start, "exit_i": start + hold}]"""
    run = backtest(walk400, script)
    found = all_versions(run, {"hold": spec(range(1, 31)), "start": spec(range(1, 16))})
    text = str(found)
    assert "The grid holds 450 versions; 200 spread evenly over it were taken." in text
    assert "The map is too wide to print; use fewer values." in text
    assert read_rows()[-1]["variants"] == 200
    shown = [v["settings"] for v in found.data["versions"]]
    assert (shown[0], shown[-1]) == ({"hold": 1, "start": 1}, {"hold": 30, "start": 15})
    # Place 2 of 200 over 0 to 449 is 4.51: the sixth version, not the fifth.
    assert shown[2] == {"hold": 1, "start": 6}
    assert "Every tenth percentile from low to high:" in text
    assert len(text) < 2900
    # The grid holds the settings of the run, but the 200 do not.
    own = {"hold": 5, "start": 5}
    assert own not in shown
    assert re.search(r"^This run \(in the grid, not taken\) +hold 5, start 5 ", text, re.MULTILINE)
    assert "not in the grid" not in text


@pytest.mark.parametrize(
    ("rows", "columns", "drawn"), [(15, 2, True), (16, 2, False), (2, 14, True), (2, 15, False)]
)
def test_a_map_has_at_most_fifteen_rows_and_fourteen_columns(
    walk400: pd.DataFrame, rows: int, columns: int, drawn: bool
) -> None:
    script = """a, b = params.get("a", 1), params.get("b", 1)
trades = [{"entry_i": a, "exit_i": a + b}]"""
    grid = {"a": spec(range(1, rows + 1)), "b": spec(range(1, columns + 1))}
    text = str(all_versions(backtest(walk400, script), grid))
    assert ("The map is too wide to print; use fewer values." not in text) == drawn
    assert ("Sharpe a year: a down, b across" in text) == drawn


def test_one_setting_with_very_many_values_is_not_listed(walk400: pd.DataFrame) -> None:
    script = 'trades = [{"entry_i": 5, "exit_i": 5 + params.get("hold", 1)}]'
    text = str(all_versions(backtest(walk400, script), {"hold": "1:61:1"}))
    assert "61 of 61 versions ran." in text
    assert "The map is too wide to print; use fewer values." in text


def test_a_huge_grid_is_not_written_out_first(walk400: pd.DataFrame) -> None:
    names = [f"k{i}" for i in range(6)]
    reads = "\n".join(f'{name} = params.get("{name}", 1)' for name in names)
    run = backtest(walk400, f"{reads}\ntrades = []")
    text = str(all_versions(run, dict.fromkeys(names, "0:9999:1")))
    assert "200 spread evenly" in text


def test_what_does_not_fit_in_the_time_is_said(walk400: pd.DataFrame, cross: str) -> None:
    run = backtest(walk400, cross)
    ticks = itertools.count()
    found = all_versions(run, GRID, seconds=4, clock=lambda: next(ticks))
    text = str(found)
    assert "4 of 6 versions ran." in text
    assert "2 did not run: the time of 4 seconds was used up." in text
    assert re.search(r"^8 +- +-$", text, re.MULTILINE)
    row = read_rows()[-1]
    assert row["variants"] == 4
    # The rest, run later, is a new look: the four tries above must not hide them.
    all_versions(run, GRID)
    assert read_rows()[-1]["look_key"] != row["look_key"]


def test_a_whole_value_is_an_integer_unless_the_default_is_a_float(walk400: pd.DataFrame) -> None:
    run = backtest(
        walk400,
        """slow = params.get("slow", 20)
mult = params.get("mult", 2.0)
assert isinstance(slow, int) and isinstance(mult, float)
mean = df.close.rolling(slow).mean()
trades = [{"entry_i": slow, "exit_i": slow + int(mult)}]""",
    )
    found = all_versions(run, {"slow": "20", "mult": "2,3"})
    assert "2 of 2 versions ran." in str(found)
    assert found.data["versions"][0]["settings"] == {"slow": 20, "mult": 2.0}
    assert "Held at one value: slow 20." in str(found)


def test_a_version_that_raises_or_trades_nothing_is_named(walk400: pd.DataFrame) -> None:
    script = """n = params.get("n", 2)
if n == 3:
    raise ValueError("three is broken")
trades = [{"entry_i": i, "exit_i": i + 5} for i in range(10, 10 * n, 10)]"""
    run = backtest(walk400, script)
    found = all_versions(run, {"n": "1,2,3,4"})
    text = str(found)
    assert "3 of 4 versions ran." in text
    assert "Ended with an error: 1 (n 3). The first: The script did not finish:" in text
    assert "three is broken" in text
    assert "No defined Sharpe: 1 (n 1)." in text
    row = read_rows()[-1]
    assert (row["variants"], len(row["variant_sharpes"])) == (3, 2)
    assert "1 no Sharpe" in text and "3 error" in text
    # The money is split between the three that ran, and three is the number of tries.
    rec = load_run(run)
    ran = [rerun(rec, params={"n": n}) for n in (1, 2, 4)]
    np.testing.assert_allclose(
        found.data["average_equity"], sum(one.equity for one in ran) / 3, rtol=1e-12
    )
    spread = np.var([one.per_bar_sharpe for one in ran[1:]], ddof=1)
    assert found.data["luck"] == pytest.approx(
        expected_max_sharpe(spread, 3) * np.sqrt(rec.per_year)
    )


def test_the_settings_of_the_run_outside_the_grid(walk400: pd.DataFrame, cross: str) -> None:
    run = backtest(walk400, cross, params={"fast": 7, "slow": 25})
    text = str(all_versions(run, GRID))
    assert re.search(r"^This run \(not in the grid\) +fast 7, slow 25 ", text, re.MULTILINE)
    assert not re.search(r"\d\*", text)
    assert read_rows()[-1]["variants"] == 6


def test_a_setting_outside_the_grid_keeps_the_value_of_the_run(
    walk400: pd.DataFrame, cross: str
) -> None:
    run = backtest(walk400, cross, params={"fast": 7, "slow": 25})
    found = all_versions(run, {"fast": "3,7"}).data["versions"]
    for version, fast in zip(found, (3, 7), strict=True):
        params = {"fast": fast, "slow": 25}
        alone = AlphaEngine().run(cross, walk400, "ALONE", "1d", {"params": params})
        assert version["sharpe"] == pytest.approx(alone.stats["sharpeRatio"], abs=1e-9)


def test_a_value_named_twice_is_one_version(walk400: pd.DataFrame, cross: str) -> None:
    all_versions(backtest(walk400, cross), {"fast": "5,5,8"})
    assert read_rows()[-1]["variants"] == 2


def test_a_list_of_values_is_read_as_its_text_form(walk400: pd.DataFrame, cross: str) -> None:
    run = backtest(walk400, cross)
    as_text = all_versions(run, {"fast": "3,5", "slow": "20"})
    page = str(as_text).split("Recorded as")[0]
    for values in ([3, 5], (3, 5), list(np.array([3.0, 5.0]))):
        as_list = all_versions(run, {"fast": values, "slow": [20]})
        assert as_list.data == as_text.data
        assert str(as_list).startswith(page)  # then the line that names the repeat
    looks = read_rows()[1:]
    assert len({row["look_key"] for row in looks[:3]}) == 1  # one grid, so its tries count once


def test_a_run_that_was_not_checked_says_so_in_the_first_line(
    walk400: pd.DataFrame, cross: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS", 0.0)
    text = str(all_versions(backtest(walk400, cross), {"fast": "3,5"}))
    assert text.splitlines()[0].endswith("This run was not checked for look-ahead.")


def test_a_setting_that_is_off_until_it_gets_a_number(walk400: pd.DataFrame) -> None:
    script = """stop = params.get("stop")
trades = [{"entry_i": 5, "exit_i": 50 if stop is None else 5 + stop}]"""
    text = str(all_versions(backtest(walk400, script), {"stop": "3,9"}))
    assert "2 of 2 versions ran." in text
    assert "This run (not in the grid)" in text


@pytest.mark.parametrize(
    ("grid", "said"),
    [
        ({"speed": "1,2"}, "The script has no setting named speed. It reads: fast, slow."),
        ({"fast": "3,x"}, "bad param value 'x'"),
        ({"fast": "9:3:1"}, "needs step > 0 and hi >= lo"),
        *[({"fast": bad}, VALUES) for bad in ([], (), ["a"], [3, "5"], [True], [float("nan")])],
        ({}, 'all_versions(12, {"fast": "5,10,20", "slow": "50:200:50"})'),
    ],
)
def test_a_grid_that_cannot_be_used_runs_nothing(
    walk400: pd.DataFrame, cross: str, grid: dict, said: str
) -> None:
    run = backtest(walk400, cross)
    text = str(all_versions(run, grid))
    assert said in text and "\n" not in text
    assert len(read_rows()) == 1


def test_a_script_without_settings_says_so(walk400: pd.DataFrame) -> None:
    run = backtest(walk400, "trades = []")
    text = str(all_versions(run, {"fast": "1,2"}))
    assert text == "The script has no setting named fast. It reads no settings."


def test_a_run_that_cannot_be_opened_is_one_sentence(walk400: pd.DataFrame) -> None:
    assert "No run is recorded yet" in str(all_versions(1, GRID))
    AlphaEngine().walkforward("trades = []", walk400, {"fast": "3,5"}, folds=2, options={})
    assert "This run tried many settings" in str(all_versions(1, GRID))


def test_later_bars_do_not_move_the_average_before_them(walk400: pd.DataFrame, cross: str) -> None:
    before = all_versions(backtest(walk400, cross), GRID).data["average_equity"]
    changed = walk400.copy()
    changed.loc[300:, ["open", "high", "low", "close"]] *= 3
    after = all_versions(backtest(changed, cross), GRID).data["average_equity"]
    assert after[:300] == before[:300]
    assert after[300:] != before[300:]


def test_a_version_that_drops_rows_is_placed_on_the_runs_bars(walk400: pd.DataFrame) -> None:
    script = """n = params.get("n", 20)
df["m"] = df.close.rolling(n).mean()
df.dropna(inplace=True)
trades = [{"entry_i": 0, "exit_i": 30}]"""
    run = backtest(walk400, script, capital=1000)
    found = all_versions(run, {"n": "10,20"}).data["average_equity"]
    rec = load_run(run)
    late = rerun(rec, params={"n": 20}).equity
    early = rerun(rec, params={"n": 10}).equity
    assert (len(late), len(early), len(found)) == (381, 391, 400)
    assert found[:9] == [1000.0] * 9
    assert found[9] == (early[0] + 1000) / 2
    np.testing.assert_allclose(found[19:], (late + early[10:]) / 2, rtol=1e-15)


def test_a_curve_on_the_bars_of_the_run() -> None:
    bars = np.array([1, 2, 3, 4, 5])
    placed = on_bars(np.array([2, 4]), np.array([10.0, 20.0]), bars, 7.0)
    assert placed.tolist() == [7.0, 10.0, 10.0, 20.0, 20.0]
    assert on_bars(np.array([]), np.array([]), bars, 7.0).tolist() == [7.0] * 5


def test_the_largest_map_is_short_enough_and_grades_nothing(walk400: pd.DataFrame) -> None:
    script = """a = params.get("a_rather_long_setting", 1)
b = params.get("another_long_setting", 1)
trades = [{"entry_i": i, "exit_i": i + a, "dir": "short"} for i in range(5, 370, 14 + b)]"""
    run = backtest(walk400, script, commission_pct=1)
    grid = {"a_rather_long_setting": spec(range(1, 16)), "another_long_setting": spec(range(1, 15))}
    text = str(all_versions(run, grid))
    assert len(text) < 2900
    assert "another_long_setting" in text
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "robust", "plateau", "fragile", "overfitted"}
