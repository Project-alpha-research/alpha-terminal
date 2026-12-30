"""The breadth of the stocks in the bars library, on made-up markets worked out by hand."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.daily_scan import scan
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home import breadth as breadth_module
from alpha_terminal.home.breadth import (
    LOSERS_LINE,
    TABLE_NAME,
    breadth,
    breadth_table,
    is_it_broad,
    place,
    write_breadth,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import MIN_BARS, Pacer, clean_daily_bars
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research import bars_store
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

FIGURES = ["above_50", "above_200", "new_highs", "new_lows", "highs_less_lows"]
COUNTS = ["counted_50", "counted_200", "counted_252"]
PLACES = ["above_50_place", "above_200_place", "highs_less_lows_place"]


def days(count: int) -> pd.DatetimeIndex:
    return sessions("2020-01-01", "2026-12-07")[-count:]


def ten_markets(count: int = 260) -> pd.DataFrame:
    """Six rise by 1 a day from 100, four fall by 0.1 a day from 200."""
    steps = np.arange(count)
    up = {f"UP{i}": 100.0 + steps for i in range(6)}
    down = {f"DOWN{i}": 200.0 - 0.1 * steps for i in range(4)}
    return pd.DataFrame(up | down, index=days(count))


def walk(count: int, markets: int, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.02, (count, markets))
    columns = [f"M{i:02}" for i in range(markets)]
    return pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=days(count), columns=columns)


def test_ten_markets_by_hand() -> None:
    last = breadth(ten_markets(), smallest=1).iloc[-1]
    assert last[FIGURES].tolist() == [60.0, 60.0, 6.0, 4.0, 20.0]
    assert last[COUNTS].tolist() == [10.0, 10.0, 10.0]


def test_a_market_that_stands_still_is_no_high_no_low_and_not_above_its_average() -> None:
    close = ten_markets()
    close["STILL"] = 100.0
    last = breadth(close, smallest=1).iloc[-1]
    assert (last["new_highs"], last["new_lows"], last["counted_252"]) == (6.0, 4.0, 10.0)
    assert last["counted_50"] == 11.0
    assert last["above_50"] == pytest.approx(100 * 6 / 11)
    # Standing still for 252 bars takes a stock out of the count at once, not after the hold.
    halted = ten_markets(520)
    halted.iloc[260:, 0] = halted.iloc[259, 0]
    counted = breadth(halted, smallest=1)["counted_252"]
    assert counted.iloc[259 + 250] == 10.0
    assert counted.iloc[259 + 251] == 9.0


@pytest.mark.parametrize(("last", "above"), [(2.85, 0.0), (2.86, 100.0)])
def test_a_close_equal_to_its_average_is_not_above_it(last: float, above: float) -> None:
    # The older, higher closes leave a rounding error in a rolling mean; the newest 50 add up to
    # 142.50, so their average is 2.85. With 2.86 as the last one it is 2.8502.
    closes = [41.07] * 30 + [2.82, 2.88] * 24 + [2.85, last]
    table = breadth(pd.DataFrame({"A": closes}, index=days(80)), smallest=1)
    assert table["above_50"].iloc[-1] == above


def test_a_day_with_too_few_counted_stocks_has_no_value_but_keeps_its_count() -> None:
    table = breadth(ten_markets())
    assert table[FIGURES].isna().all().all()
    assert table["counted_50"].iloc[-1] == 10.0
    enough = breadth(pd.concat([ten_markets(), ten_markets().add_suffix("B")], axis=1)).iloc[-1]
    assert (enough["counted_50"], enough["above_50"]) == (20.0, 60.0)
    assert (enough["counted_252"], enough["new_highs"], enough["new_lows"]) == (20.0, 12.0, 8.0)


def test_a_stock_counts_from_its_fiftieth_bar_on() -> None:
    close = pd.DataFrame({"A": 100.0 + np.arange(50)}, index=days(50))
    counted = breadth(close, smallest=1)["counted_50"]
    assert (counted.iloc[48], counted.iloc[49]) == (0.0, 1.0)
    assert breadth(close, smallest=1)["counted_200"].iloc[-1] == 0.0


def test_a_missing_bar_keeps_the_state_and_an_ended_stock_leaves() -> None:
    close = ten_markets()
    close.iloc[-3:-1, 0] = float("nan")  # misses two days
    table = breadth(close, smallest=1)
    assert table["counted_50"].iloc[-3:].tolist() == [10.0, 10.0, 10.0]
    assert table["above_50"].iloc[-3:].tolist() == [60.0, 60.0, 60.0]
    ended = ten_markets()
    ended.iloc[-5:, 0] = float("nan")
    table = breadth(ended, smallest=1)
    assert table["counted_50"].iloc[-6:].tolist() == [10.0] * 5 + [9.0]
    assert table["above_50"].iloc[-1] == pytest.approx(100 * 5 / 9)


def test_a_stock_is_read_on_its_own_bars() -> None:
    # A gap of two rows in the middle does not make the average of 50 closes one of 48.
    close = pd.DataFrame({"A": 100.0 + np.arange(60)}, index=days(60))
    close.iloc[20:22, 0] = float("nan")
    counted = breadth(close, smallest=1)["counted_50"]
    assert (counted.iloc[50], counted.iloc[51]) == (0.0, 1.0)


def test_the_place_counts_lower_days_and_half_of_the_equal_ones() -> None:
    values = pd.Series([40.0, 60, 60, 80, 60], index=days(5))
    got = place(values, needed=4)
    assert got.iloc[-1] == 50.0
    assert got.iloc[:-1].isna().all()
    flat = place(pd.Series(30.0, index=days(300)))
    assert flat.iloc[:250].isna().all()
    assert (flat.iloc[250:] == 50.0).all()


def test_the_place_looks_at_a_thousand_earlier_days_with_a_value() -> None:
    values = pd.Series([5000.0, *range(1, 1002)], index=days(1002))
    values.iloc[500] = float("nan")
    got = place(values)
    assert np.isnan(got.iloc[500])
    # The last day has 1,000 earlier days with a value: the first one, 5000, and 999 lower ones.
    assert got.iloc[-1] == pytest.approx(99.9)
    assert got.iloc[-2] == pytest.approx(100 * 998 / 999)
    day_before = pd.Series([5000.0], index=[values.index[0] - pd.Timedelta(days=1)])
    longer = place(pd.concat([day_before, values]))
    assert longer.iloc[-1] == pytest.approx(99.9)  # the day 1,001 before is not looked at


def test_later_bars_change_no_earlier_row_in_any_column() -> None:
    close = walk(700, 24)
    close.iloc[300:340, 3] = float("nan")
    whole = breadth_table(close)
    assert list(whole.columns) == [*FIGURES, *COUNTS, *PLACES]
    assert whole.iloc[-1].notna().all()
    changed = close.copy()
    changed.iloc[600:] *= np.linspace(0.2, 5, 24)
    pd.testing.assert_frame_equal(breadth_table(changed).iloc[:600], whole.iloc[:600])
    pd.testing.assert_frame_equal(breadth_table(close.iloc[:600]), whole.iloc[:600])


# --- the library, the table and the call --------------------------------------------------------


def stored(close: pd.DataFrame, classes: Mapping[str, str]) -> None:
    """Put made-up closes into the bars library, as a refresh leaves them."""

    class Bars(TerminalApi):
        def __init__(self) -> None:
            super().__init__(client=httpx.Client())

        def get(self, path: str, params=None, *, window=None):
            own = close[params["symbol"]].dropna()
            rows = [[d.timestamp(), v, v, v, v, 1.0] for d, v in own.items()]
            return {"candles": rows}

    markets = [Market(symbol, classes.get(symbol, "stock")) for symbol in close.columns]
    today = (close.index[-1] + pd.Timedelta(days=1)).date()
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    summary = bars_store.refresh(Bars(), markets, pacer, today=today)
    assert not summary.failed


@pytest.fixture()
def library() -> pd.DataFrame:
    # With this seed the share is another one on the days beside those the answer names.
    close = walk(620, 25, seed=12)
    close["SPY"] = 100.0 + np.arange(620)
    stored(close, {"SPY": "etf"})
    return close


@pytest.fixture()
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def test_the_table_holds_the_newest_rows_of_the_stocks_alone(
    library: pd.DataFrame, api: TerminalApi
) -> None:
    assert write_breadth(api, 500) == []
    answer = api.get(f"/api/data/{TABLE_NAME}/rows")
    assert answer["nrows"] == 500
    expected = breadth_table(library.drop(columns="SPY"))
    last = answer["rows"][-1]
    for name in [*FIGURES, *COUNTS, *PLACES]:
        assert last[name] == pytest.approx(expected[name].iloc[-1]), name


def test_a_library_that_cannot_give_a_table_is_a_note(api: TerminalApi, tmp_path: Path) -> None:
    (note,) = write_breadth(api, 500)
    assert note.startswith("Market breadth: table not written. ")
    stored(ten_markets(), {})
    index = bars_store.state_dir() / "bars" / "UP0.csv.gz"
    index.write_bytes(b"no gzip")
    (note,) = write_breadth(api, 500)
    assert "UP0" in note


def test_the_answer_gives_each_figure_on_three_days_with_its_place(library: pd.DataFrame) -> None:
    answer = is_it_broad()
    text = str(answer)
    table = breadth_table(library.drop(columns="SPY"))
    assert answer.data["last_day"] == "2026-12-07"
    assert answer.data["days"]["5 trading days ago"] == table.iloc[-6].to_dict()
    parts = {"above_50": "Above the 50-day average:", "above_200": "Above the 200-day average:"}
    days_back = (("today", 1), ("5 trading days ago", 6), ("20 trading days ago", 21))
    for name, heading in parts.items():
        lines = [heading]
        for words, back in days_back:
            row = table.iloc[-back]
            lines.append(f"- {words}: {row[name]:.0f}%, place {row[f'{name}_place']:.0f}")
        assert "\n".join(lines) in text
    now = table.iloc[-1]
    assert (
        f"- today: {now['highs_less_lows']:+z.0f}% ({now['new_highs']:.0f} highs, "
        f"{now['new_lows']:.0f} lows), place {now['highs_less_lows_place']:.0f}"
    ) in text
    assert "Last day 2026-12-07, a UTC day." in text
    change = 100 * (library["SPY"].iloc[-1] / library["SPY"].iloc[-21] - 1)
    assert f"SPY over the same 20 trading days: {change:+.1f}%." in text
    assert "25 stocks" in text
    assert LOSERS_LINE in text
    assert text.endswith("These are counts. They do not say what comes next.")
    assert len(text) < 1500
    assert not ledger_path().exists()


def test_the_answer_with_a_short_library_or_none() -> None:
    assert str(is_it_broad()) == (
        "The bars library holds no stocks yet. Run alpha-terminal scan to fill it."
    )
    stored(ten_markets(), {})
    text = str(is_it_broad())
    assert "no value: fewer than 20 stocks counted" in text
    assert "SPY is not in the bars library." in text


def test_an_index_that_stops_before_the_stocks_gives_no_change() -> None:
    close = walk(320, 22)
    close["SPY"] = 100.0 + np.arange(320)
    close.loc[close.index[-1], "SPY"] = float("nan")
    stored(close, {"SPY": "etf"})
    text = str(is_it_broad())
    assert "SPY has no bar of 2026-12-07 in the bars library, so its change is not given." in text
    assert "SPY over the same" not in text


def test_the_longest_answer_stays_short_and_a_small_minus_is_no_minus_zero() -> None:
    # 201 stocks: 100 at a new high and 101 at a new low, too new for any place.
    steps = np.arange(275.0)
    up = {f"UP{i}": 100 + steps for i in range(100)}
    down = {f"DOWN{i}": 900 - steps for i in range(101)}
    stored(pd.DataFrame({**up, **down, "SPY": 100 + steps}, index=days(275)), {"SPY": "etf"})
    text = str(is_it_broad())
    assert "- today: +0% (100 highs, 101 lows), no place yet" in text
    assert len(text) < 1500


def test_a_place_that_is_not_there_yet_is_said() -> None:
    stored(walk(320, 22), {})
    text = str(is_it_broad())
    assert "no place yet: it needs 250 earlier days" in text


# --- the scan -----------------------------------------------------------------------------------


@pytest.fixture()
def scan_with(monkeypatch: pytest.MonkeyPatch, api: TerminalApi):
    """One scan over a single made-up market, with the library step replaced."""
    closes = pd.Series(100.0 + np.arange(MIN_BARS + 20), index=days(MIN_BARS + 20))
    raw = pd.DataFrame({name: closes for name in ("open", "high", "low", "close")})
    raw["volume"] = 1.0
    now = pd.Timestamp("2026-12-08 00:30", tz="UTC").to_pydatetime()
    cleaned = {Market("AAA", "stock"): clean_daily_bars(raw, "stock", now)}
    monkeypatch.setattr(scan_module, "_read_bars", lambda *a: (cleaned, []))

    def run(summary: object, *, library: bool = True):
        monkeypatch.setattr(scan_module, "_fill_library", lambda *a: (summary, []))
        return scan(api, now=now, brief=False, library=library)

    return run


def names(api: TerminalApi) -> set[str]:
    return {row["symbol"] for row in api.get("/api/data")}


def test_a_scan_writes_the_table_only_after_the_library_ran(scan_with, api: TerminalApi) -> None:
    done = bars_store.RefreshSummary((), (), {})
    for summary, library in ((done, False), (None, True)):
        report = scan_with(summary, library=library)
        assert TABLE_NAME not in names(api)
        assert not [note for note in report.unwritten if "breadth" in note]
    stored(walk(320, 22), {})
    report = scan_with(done)
    assert TABLE_NAME in names(api)
    assert not [note for note in report.unwritten if "breadth" in note]


def test_a_failure_of_the_table_is_a_note_of_the_scan(scan_with, api: TerminalApi) -> None:
    report = scan_with(bars_store.RefreshSummary((), (), {}))
    assert [note for note in report.unwritten if note.startswith("Market breadth: ")]
    assert "alpha_trend" in report.tables


def test_the_names_of_the_columns_are_the_ones_the_widget_reads() -> None:
    code = (Path(breadth_module.__file__).parents[3] / "widgets" / "breadth.js").read_text()
    for name in ("above_50", "above_200", "highs_less_lows", "counted_50"):
        assert f'"{name}"' in code
