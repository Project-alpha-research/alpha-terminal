"""`where_from(run)`: the market's own move, calm and wild markets, changes and years.

The maths is carried and has its own tests; here it is read on series planted for it. The cases
with a run make a real one through our engine, then read the printed text, the page and the ledger.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import return_source, setup_lab
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.words import FORBIDDEN_WORDS, day
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.stress import where_from

pytestmark = pytest.mark.usefixtures("state")

DAY = 86400
FIRST = 1262304000  # 2010-01-01
IN_AND_OUT = """trades = [{"entry_i": i, "exit_i": i + 5} for i in range(5, len(df) - 6, 10)]"""


@pytest.fixture(autouse=True)
def made_up_market(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(return_source, "lookup", lambda symbol: "stock")
    monkeypatch.setattr(setup_lab, "load_bars", lambda symbol: market(3))


def frame(moves: np.ndarray) -> pd.DataFrame:
    """Daily bars from 2010-01-01 with these moves; the first bar closes at 100."""
    close = 100 * np.cumprod(1 + np.r_[0.0, moves])
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": FIRST + np.arange(len(close)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1e3,
        }
    )


def market(seed: int, size: int = 1500) -> pd.DataFrame:
    return frame(np.random.default_rng(seed).normal(0.0005, 0.01, size))


def two_states(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """3,000 moves in blocks of 250 days, calm and wild in turn, and which of them are wild."""
    wild = (np.arange(3000) // 250) % 2 == 1
    return np.random.default_rng(seed).normal(0, np.where(wild, 0.03, 0.005)), wild


def result(returns: np.ndarray) -> dict:
    """A stored result of a daily market with a bar on every day of the year."""
    ts = [FIRST + (i + 1) * DAY for i in range(len(returns))]
    return {"ts": ts, "returns": list(returns), "bars_per_year": 365.25}


def backtest(script: str = IN_AND_OUT, bars: pd.DataFrame | None = None, **options: object) -> int:
    AlphaEngine().run(script, market(1) if bars is None else bars, "TEST", "1d", options)
    return len(read_rows())


def test_half_the_market_is_a_slope_of_one_half_and_nothing_left() -> None:
    from alpha_validation.attribution import market_attribution

    moves = market(1)["close"].pct_change().to_numpy()[1:]
    found = market_attribution(0.5 * moves, moves, periods_per_year=365.25)
    assert found["beta"] == pytest.approx(0.5, abs=1e-6)
    assert found["alpha_annual"] == pytest.approx(0, abs=1e-6)
    (line,) = return_source.work_out(result(0.5 * moves), market(1))["market"]
    assert "slope 0.50; 100% of the ups and downs explained; left over" in line
    assert "left over 0.0% a year" in line


def test_the_range_of_what_is_left_is_the_carried_error_times_the_bars_of_a_year() -> None:
    import statsmodels.api as sm

    rng = np.random.default_rng(2)
    moves = rng.normal(0, 0.01, 1000)
    returns = 0.0008 + 0.4 * moves + rng.normal(0, 0.005, 1000)
    lags = int(4 * (1000 / 100) ** (2 / 9))
    fit = sm.OLS(returns, sm.add_constant(moves)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    low, high = ((fit.params[0] + side * 1.96 * fit.bse[0]) * 252 * 100 for side in (-1, 1))
    (line,) = return_source.against(returns, moves, 252.0, "SPY")
    assert f"(95% range {low:.1f}% to {high:.1f}%)" in line


def test_a_planted_change_is_dated_and_a_steady_series_says_what_the_check_misses() -> None:
    # Both parts are longer than a year of 365.25 bars, so each shows its average a year.
    noise = np.random.default_rng(1).normal(0, 0.002, 900)
    planted = noise + np.where(np.arange(900) < 500, 0.002, -0.002)
    text = " ".join(return_source.work_out(result(planted), market(1, 900))["changes"])
    (found,) = re.findall(r"\d{4}-\d\d-\d\d", text)
    away = pd.Timestamp(found) - pd.Timestamp(FIRST + 501 * DAY, unit="s")
    assert abs(away.days) <= 10
    before, after = (float(v) for v in re.findall(r"(-?[\d.]+)%", text))
    around = [0.2 * 365.25, -0.2 * 365.25]  # 0.2% a day, over a year
    assert [before, after] == pytest.approx(around, abs=12)
    steady = return_source.work_out(result(noise), market(1, 900))["changes"]
    assert steady == [return_source.NO_CHANGE]
    assert "A wild stretch can look like a change too" in text


def test_a_constant_series_says_that_nothing_can_be_measured() -> None:
    parts = return_source.work_out(result(np.zeros(300)), market(1, 300))
    assert set(map(tuple, parts.values())) == {(return_source.FLAT,)}
    assert "Nothing can be measured" in return_source.FLAT


def test_a_strategy_of_the_wild_half_earns_in_the_wild_state() -> None:
    moves, wild = two_states()
    # It gains 0.4% on each wild day, beside a part of the market's own move.
    returns = np.where(wild, 0.004 + 0.1 * moves, 0.0)
    table = return_source.work_out(result(returns), frame(moves))["states"][0]
    calm_row, wild_row = table.split("\n")[1:]
    assert calm_row.startswith("calm") and wild_row.startswith("wild")
    assert int(wild_row.rsplit(None, 1)[1].rstrip("%")) > 90


def test_the_state_of_a_bar_is_read_before_it() -> None:
    """The first bar has no bar before it, so it is in no state; by hindsight it would be in one."""
    moves, _ = two_states()
    table = return_source.work_out(result(0.5 * moves), frame(moves))["states"][0]
    counts = [int(row.split()[1].replace(",", "")) for row in table.split("\n")[1:]]
    assert sum(counts) == len(moves) - 1


def test_a_change_of_the_ups_and_downs_alone_is_no_change_of_the_mean() -> None:
    wide = np.where(np.arange(800) < 400, 0.005, 0.01)
    moves = np.random.default_rng(1).normal(0, 1, 800) * wide
    assert return_source.work_out(result(moves), market(1, 800))["changes"] == [
        return_source.NO_CHANGE
    ]


def test_the_first_return_and_a_bar_that_is_not_there() -> None:
    bars = market(1)
    moves = bars["close"].pct_change().to_numpy()
    ts = bars["ts"].to_numpy()
    assert return_source.moves_on(ts[1:], return_source._start(ts[1:], bars), bars) == (
        pytest.approx(moves[1:])
    )
    (line,) = return_source.work_out(result(0.5 * moves[1:]), bars.drop(index=700))["market"]
    assert "slope 0.50" in line
    assert line.endswith("2 returns have no matching bar and are left out.")


def test_years_and_the_best_days_by_hand() -> None:
    returns = np.zeros(400)
    returns[[10, 20, 30, 40, 50]] = 0.02
    returns[60] = 0.01
    returns[380] = -0.05  # in 2011
    lines = return_source.work_out(result(returns), market(1, 400))["years"]
    first = 1.02**5 * 1.01 - 1
    assert lines[0].startswith(f"2010 {first:.1%}, 2011 -5.0%.")
    total = 5 * np.log(1.02) + np.log(1.01) + np.log(0.95)
    assert lines[1] == f"Best 5 days: {5 * np.log(1.02) / total:.0%} of the total."


def test_bars_of_one_day_count_as_one_day() -> None:
    returns = np.zeros(200)
    returns[:12] = 0.01  # the first 11 lie on the first day, the 12th on the second
    returns[100] = 0.02
    hours = {**result(returns), "ts": [FIRST + (i + 1) * 7200 for i in range(200)]}
    lines = return_source._year_lines(returns, np.array(hours["ts"]))
    assert lines[1] == "Best 5 days: 100% of the total."


def test_a_total_that_is_no_gain_has_no_shares() -> None:
    moves, _ = two_states()
    parts = return_source.work_out(result(-np.abs(moves) / 10), frame(moves))
    assert parts["years"][1] == "Best 5 days: no share, because the total is not a gain."
    assert "Shares: no share, because the total is not a gain." in parts["states"]


def test_a_day_that_one_side_lacks_never_joins_moves_of_other_lengths() -> None:
    bars = pd.DataFrame({"ts": [1, 2, 4, 5], "close": [100.0, 110.0, 121.0, 60.5]})
    found = return_source.moves_on(np.array([2, 3, 4, 5]), 1, bars)
    assert found == pytest.approx([0.1, np.nan, np.nan, -0.5], nan_ok=True)


def test_every_part_is_printed_with_the_runs_own_split_and_cost() -> None:
    number = backtest(bars=frame(two_states()[0]))
    text = str(where_from(number))
    for title in ("1. The market", "2. Calm and wild", "3. When it changed", "4. Years"):
        assert title in text
    assert "Against holding this market: slope " in text
    assert "Against holding SPY: slope " in text
    readings = read_rows()[0]["readings"]
    earlier, recent = (readings[f"alpha{p}ReturnPerYearPct"] for p in ("Earlier", "Recent"))
    assert f"{earlier:.1f}% in the earlier part, {recent:.1f}% in the recent part" in text
    assert "commission 0.10% a side" in text and SURVIVORS in text
    assert text.count("fitted on the whole period") == 1
    assert "not after costs" in str(where_from(backtest(commission_pct=0)))


def test_spy_is_named_when_it_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    def said() -> str:
        (line,) = re.findall(r"^(?:.*)(SPY is left out: .*)$", str(where_from(number)), re.M)
        return line

    number = backtest()
    monkeypatch.setattr(return_source, "lookup", lambda symbol: "crypto")
    assert said() == "SPY is left out: TEST is not a stock or a fund."
    monkeypatch.setattr(return_source, "lookup", lambda symbol: None)
    assert said() == "SPY is left out: the class of TEST is not known."

    def no_bars(symbol: str) -> pd.DataFrame:
        raise SetupLabError("LSE sent no daily bars for SPY.")

    monkeypatch.setattr(return_source, "lookup", lambda symbol: "etf")
    monkeypatch.setattr(setup_lab, "load_bars", no_bars)
    assert said() == "SPY is left out: its daily bars could not be loaded."
    hours = market(1).assign(ts=FIRST + np.arange(1501) * 3600)
    AlphaEngine().run(IN_AND_OUT, hours, "TEST", "1h", {})
    number = len(read_rows())
    assert said() == "SPY is left out: it is read for daily runs only."
    AlphaEngine().run(IN_AND_OUT, market(1), "TEST_LONG", "1d", {})
    number = len(read_rows())
    assert said().startswith("SPY is left out: this run is on a long file")
    AlphaEngine().run(IN_AND_OUT, market(1), "SPY", "1d", {})
    text = str(where_from(len(read_rows())))
    assert "left out" not in text and "holding SPY" not in text
    # The bars are those of the call, whatever market the script's first line names.
    number = backtest(f"# run: SPY_LONG 1d\n{IN_AND_OUT}")
    assert said() == "SPY is left out: its daily bars could not be loaded."


def drawn(rows: list[dict]) -> list[str]:
    (named,) = group_ideas(rows).values()
    texts = [b["text"] for b in idea_document("i", named) if b["type"] == "text"]
    return [" ".join(line.split()) for text in texts for line in text.split("\n")]


def test_the_page_holds_the_same_lines_without_spy_and_fits_once(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    number = backtest()
    printed = " ".join(str(where_from(number)).split())
    rows = read_rows()[:1]

    def refuse(*args: object) -> None:
        raise AssertionError("the page fetches nothing and fits nothing a second time")

    for module, name in (
        (return_source, "work_out"),
        (return_source, "lookup"),
        (setup_lab, "load_bars"),
    ):
        monkeypatch.setattr(module, name, refuse)
    first = drawn(rows)
    at = first.index("Where the return comes from")
    end = first.index(f"All readings of run {number}")
    section = first[at + 1 : end]
    assert [t for t in section if t[0].isdigit() and t[1:3] == ". "] == [
        title for _, title in return_source.TITLES
    ]
    assert all(line in printed for line in section)
    assert not [line for line in section if "SPY" in line]
    assert drawn(rows) == first
    (kept,) = (state / return_source.FOLDER).iterdir()
    row = rows[0]
    assert kept.name == f"{row['result_sha256']}-{row['data'][0]['sha256']}.json"


def test_the_page_of_a_walk_forward_says_that_its_settings_were_chosen_with_hindsight() -> None:
    backtest()
    (title,) = [
        line
        for line in drawn([{**read_rows()[0], "kind": "walkforward"}])
        if line.startswith("Where the return comes from")
    ]
    assert title.endswith("(best variant over all bars, chosen with hindsight)")


def test_a_damaged_kept_file_is_made_again(state: Path) -> None:
    backtest()
    rows = read_rows()
    first = drawn(rows)
    (kept,) = (state / return_source.FOLDER).iterdir()
    good = kept.read_bytes()
    for damage in (b"{", b"[]", b'{"schema": "older"}'):
        kept.write_bytes(damage)
        assert drawn(rows) == first
        assert kept.read_bytes() == good


def test_lines_that_cannot_be_kept_are_still_shown(state: Path) -> None:
    backtest()
    (state / return_source.FOLDER).write_text("a file where the folder should be")
    assert any(line.startswith("Against holding this market") for line in drawn(read_rows()))


def test_a_run_too_short_for_a_part_says_which_and_why() -> None:
    backtest(bars=market(1, 40))
    shown = drawn(read_rows())
    few = "Not measured: this part needs at least 60 returns, and there are 40."
    for title, reason in (
        ("1. The market's own move", "Against holding this market: " + few),
        ("2. Calm and wild markets", few),
        ("3. When it changed", few),
    ):
        assert shown[shown.index(title) + 1] == reason
    assert shown[shown.index("4. Years") + 1].startswith("2010 ")


def test_too_many_returns_are_named_and_not_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(return_source, "MAX_BARS", 1000)
    text = str(where_from(backtest()))
    assert text.count("Not worked out: more than ") == 2


def test_missing_files_and_other_kinds_are_one_sentence(state: Path) -> None:
    assert "\n" not in str(where_from(1))
    number = backtest()
    where_from(number)
    looked = str(where_from(2))
    assert looked == (
        "Run 2 is not a backtest, so it cannot be run again here. "
        "Use the number of a plain backtest."
    )
    for copy in (state / "data").iterdir():
        copy.unlink()
    assert "\n" not in str(where_from(number))
    assert return_source.MISSING in drawn(read_rows()[:1])
    assert len(read_rows()) == 2


def test_one_row_is_written_and_no_try_is_added() -> None:
    number = backtest()
    before = ledger_path().read_bytes()
    text = str(where_from(number))
    assert ledger_path().read_bytes().startswith(before)
    look = read_rows()[-1]
    assert (look["kind"], look["look"], look["variants"]) == ("look", "where_from", 0)
    assert "Recorded as run 2; it adds no try" in text


def test_later_bars_change_no_earlier_figure_of_the_years() -> None:
    returns = np.random.default_rng(4).normal(0, 0.01, 1000)
    ts = np.array(result(returns)["ts"])
    whole, cut = (return_source._year_lines(returns[:n], ts[:n])[0] for n in (1000, 731))
    assert day(int(ts[729])) == "2012-01-01"
    assert whole.split(", 2012")[0] == cut.split(", 2012")[0]


@pytest.mark.parametrize("bars", [market(1), market(1, 40), frame(two_states()[0])])
def test_the_text_is_short_and_grades_nothing(bars: pd.DataFrame) -> None:
    text = str(where_from(backtest(bars=bars)))
    assert len(text) < 2500
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "good", "bad", "certified"}


def test_the_longest_text_stays_under_the_limit() -> None:
    """36 years with eight changes of the mean, on a market that SPY is set beside."""
    size = 36 * 365
    side = np.where((np.arange(size) // (size // 9)) % 2 == 0, 1, -1)
    moves = np.random.default_rng(1).normal(0, 0.004, size) + 0.003 * side
    bars = frame(moves).assign(ts=np.arange(size + 1) * DAY + 631152000)
    text = str(where_from(backtest('trades = [{"entry_i": 0, "exit_i": len(df) - 1}]', bars)))
    assert text.count(" to ") >= 8
    assert len(text) < 2500


def test_starting_the_terminal_does_not_load_the_heavy_packages() -> None:
    code = (
        "import sys, alpha_terminal.launcher, alpha_terminal.reports.page, alpha_terminal.stress\n"
        "print([n for n in ('statsmodels', 'ruptures') if n in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_a_ledger_that_cannot_be_written_still_gives_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    number = backtest()
    ledger_path().chmod(0o444)
    text = str(where_from(number))
    ledger_path().chmod(0o644)
    assert "Not recorded" in text and "4. Years" in text
