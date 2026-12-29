"""The 1,000 smaller US stocks: which they are, when each is read, and what a panel of them says.

A recorder stands in for the terminal and the state folder is temporary, so no test uses the
network or the real home folder. The bars are made up.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.kept.store import rows_to_keep
from alpha_terminal.notes.market import last_bar
from alpha_terminal.research import panel_stats
from alpha_terminal.research.bars_store import index, list_on, listed, load_panel, refresh
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.universe import research_markets
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.setup_lab import SetupLabError, scan_setup, setup_many
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FRIDAY, TUESDAY = date(2026, 12, 11), date(2026, 12, 8)
SCAN_DAY = date(2026, 12, 12)
BIG = Market("BIG", "stock")


def small(symbol: str) -> Market:
    return Market(symbol, "stock", "small")


def screen_row(rank: int, price: float = 10.0) -> dict:
    """The stock of this rank: the traded value falls with each rank."""
    volume = (2000 - rank) * 1e6 / price
    names = {"symbol": f"S{rank:04}", "asset_class": "stock", "exchange": "NYSE"}
    return {**names, "price": price, "avg_volume_20d": volume}


SCREENER = [screen_row(rank) for rank in range(1, 1501)]


def daily(last: date, count: int = 300, price: float = 10.0) -> list[list[float]]:
    days = sessions("2020-01-01", f"{last}")[-count:]
    return [[d.timestamp(), price, price, price, price, 1.0] for d in days]


class Recorder(TerminalApi):
    """Answers the screener, a catalogue of one currency and the candles; keeps what was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.screener: list[dict] | TerminalApiError = SCREENER
        self.candles: Callable[[str], object] = lambda _symbol: daily(FRIDAY)
        self.asked: list[tuple[str, dict]] = []

    def get(self, path: str, params=None, **_more):
        self.asked.append((path, params))
        if path == "/api/candles":
            return {"candles": self.candles(params["symbol"])[-params["limit"] :]}
        if path == "/api/screener":
            if isinstance(self.screener, TerminalApiError):
                raise self.screener
            return {"data": self.screener}
        return [{"symbol": "EUR/USD", "category": "Forex"}]

    def read(self) -> list[str]:
        """The markets whose bars were asked since the last call."""
        symbols = [params["symbol"] for path, params in self.asked if path == "/api/candles"]
        self.asked.clear()
        return symbols

    def refresh(self, markets: list[Market], today: date = SCAN_DAY):
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        return refresh(self, markets, pacer, today=today)

    def week(self, markets: list[Market], first: date = SCAN_DAY) -> list[str]:
        """Seven scans on seven days; the bars asked."""
        for n in range(7):
            self.refresh(markets, first + timedelta(days=n))
        return self.read()


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture()
def terminal() -> Recorder:
    return Recorder()


def test_the_ranks_301_to_1300_are_the_small_group(terminal: Recorder) -> None:
    cheap = screen_row(1, 4.99) | {"symbol": "CHEAP"}
    terminal.screener = [*reversed(SCREENER), cheap]

    markets, notes = research_markets(terminal, [Market("S0400", "stock")])

    assert notes == []
    stocks = {m.symbol: m.group for m in markets if m.asset_class == "stock"}
    daily_ones = {f"S{rank:04}" for rank in [*range(1, 301), 400]}  # 400 is on Home
    assert {s for s, group in stocks.items() if group == "daily"} == daily_ones
    small_ones = {f"S{rank:04}" for rank in range(301, 1301)} - {"S0400"}
    assert {s for s, group in stocks.items() if group == "small"} == small_ones
    assert {m.group for m in markets[-999:]} == {"small"}  # last: a scan that stops loses them
    assert [path for path, _ in terminal.asked].count("/api/screener") == 1


def test_a_refused_screener_keeps_both_groups_and_a_short_answer_empties_one(
    terminal: Recorder,
) -> None:
    terminal.week([BIG, small("TINY")])
    terminal.screener = TerminalApiError("no key", 409)
    markets, _ = research_markets(terminal, [])
    assert [m for m in markets if m.asset_class == "stock"] == [BIG, small("TINY")]

    terminal.screener = SCREENER[:2]
    markets, _ = research_markets(terminal, [])
    assert [m.symbol for m in markets if m.asset_class == "stock"] == ["S0001", "S0002"]


def test_seven_scans_read_each_small_stock_once(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(FRIDAY, 30)
    markets, _ = research_markets(terminal, [])
    tiny = [m for m in markets if m.group == "small"]
    terminal.asked.clear()

    first = terminal.refresh(tiny)
    once = terminal.read()
    assert 100 < len(once) < 190
    assert first.notes()[-1] == (
        f"Small stocks: {len(once)} of the 1000 on the list are held; each is read once a week."
    )
    terminal.refresh(tiny)
    assert terminal.read() == []

    rest = terminal.week(tiny)
    assert Counter(once + rest) == {m.symbol: 1 for m in tiny}
    assert len(index(group="small")) == 1000


def test_a_held_small_stock_needs_its_newest_bars_only(terminal: Recorder) -> None:
    today = SCAN_DAY
    terminal.week([small("LEAN")])
    terminal.candles = lambda _symbol: daily(FRIDAY + timedelta(days=7))
    for n in range(7, 14):
        terminal.refresh([small("LEAN")], today + timedelta(days=n))
    (asked,) = [params for path, params in terminal.asked if path == "/api/candles"]
    assert asked["limit"] == 40


def test_a_stock_that_changes_group_keeps_its_file(terminal: Recorder, state: Path) -> None:
    names = [small(f"T{n}") for n in range(3)]
    terminal.week([BIG, *names])
    file = state / "bars" / "T1.csv.gz"
    before = file.read_bytes()
    assert list(load_panel("small").close.columns) == ["T0", "T1", "T2"]
    assert load_panel("small").markets == tuple(names)

    later = SCAN_DAY + timedelta(days=7)
    terminal.refresh([BIG, Market("T1", "stock"), names[0], names[2]], later)

    assert list(load_panel("stock").close.columns) == ["BIG", "T1"]
    assert list(load_panel("small").close.columns) == ["T0", "T2"]
    assert file.read_bytes() == before

    # Back again: the field changes at once, also on a day on which the stock is not read.
    terminal.read()
    for n in range(1, 3):
        terminal.refresh([BIG, *names], later + timedelta(days=n))
        assert list(load_panel("stock").close.columns) == ["BIG"]
    assert terminal.read().count("T1") < 2


def test_a_small_stock_that_left_the_list_stays_small_and_is_read_weekly(
    terminal: Recorder,
) -> None:
    terminal.week([BIG, small("TINY")])
    asked = terminal.week([BIG], SCAN_DAY + timedelta(days=7))
    assert Counter(asked) == {"BIG": 7, "TINY": 1}
    assert [(row["symbol"], row["asset_class"]) for row in index(group="small")] == [
        ("TINY", "stock")
    ]


def test_the_other_calls_do_not_see_a_small_stock(terminal: Recorder) -> None:
    terminal.week([BIG])
    alone = load_panel("stock"), load_panel(), index(), listed(), scan_setup(always).data["matches"]
    assert [match["symbol"] for match in alone[-1]] == ["BIG"]
    terminal.week([BIG, small("TINY")])

    assert index(group="small")
    for panel, was in ((load_panel("stock"), alone[0]), (load_panel(), alone[1])):
        assert panel.markets == was.markets == (BIG,)
        pd.testing.assert_frame_equal(panel.close, was.close)
    assert index() == listed() == alone[2] == alone[3]
    assert scan_setup(always).data["matches"] == alone[-1]
    assert load_panel(symbols=["TINY"]).missing == ("TINY",)
    # The screener's copy of the day, and the newest bar of a note.
    rows = [{"symbol": "BIG"}, {"symbol": "TINY"}]
    assert rows_to_keep({"data": rows}, [BIG, small("TINY")]) == rows[:1]
    terminal.candles = refused
    assert last_bar("BIG", "stock", terminal) == ("2026-12-11", "")
    assert last_bar("TINY", "stock", terminal) == ("", "no answer")


def test_a_setup_on_many_markets_sends_the_small_group_to_the_panel_test(
    terminal: Recorder,
) -> None:
    said = r'does not read the small stocks.*panel_test with asset_class="small"'
    terminal.week([small("TINY")])
    with pytest.raises(SetupLabError, match=said):
        setup_many(always, group="small")
    terminal.week([BIG, small("TINY")])
    with pytest.raises(SetupLabError, match=said):
        setup_many(always, group="Small")


def always(df: pd.DataFrame) -> pd.Series:
    return df.close > 0


def refused(_symbol: str) -> list:
    raise TerminalApiError("no answer", 502)


def test_the_list_of_a_day_names_the_group(terminal: Recorder) -> None:
    terminal.refresh([BIG, small("TINY")])
    kept = list_on(SCAN_DAY)
    assert kept["text"].endswith("2 markets (1 stock, 1 stock (small)).")
    assert kept["markets"] == [
        {"symbol": "BIG", "asset_class": "stock"},
        {"symbol": "TINY", "asset_class": "stock", "group": "small"},
    ]


def store(terminal: Recorder, last_days: list[date], today: date = SCAN_DAY) -> None:
    """One small stock for each last day, as seven scans up to `today` leave them."""
    ends = {f"T{n:02}": last for n, last in enumerate(last_days)}
    terminal.candles = lambda symbol: daily(ends[symbol], price=10.0 + int(symbol[1:]))
    terminal.week([small(symbol) for symbol in ends], today - timedelta(days=6))


@pytest.mark.parametrize(
    ("fridays", "tuesdays", "end"),
    [(28, 2, FRIDAY), (27, 3, FRIDAY), (26, 4, TUESDAY), (10, 20, TUESDAY)],
)
def test_the_panel_ends_on_a_day_that_most_markets_have(
    terminal: Recorder, fridays: int, tuesdays: int, end: date
) -> None:
    store(terminal, [FRIDAY] * fridays + [TUESDAY] * tuesdays, date(2026, 12, 18))
    panel = load_panel("small")
    for frame in (panel.open, panel.high, panel.low, panel.close, panel.volume):
        assert frame.index[-1].date() == end
        assert frame.shape[1] == 30


def test_ended_markets_stay_and_do_not_move_the_end(terminal: Recorder) -> None:
    ended = date(2026, 10, 1)
    store(terminal, [FRIDAY] * 20 + [ended] * 10, date(2026, 12, 18))
    close = load_panel("small").close
    assert close.index[-1].date() == FRIDAY
    assert close["T25"].last_valid_index().date() == ended


def test_later_bars_move_no_earlier_row_and_prices_do_not_choose_the_end(
    terminal: Recorder,
) -> None:
    store(terminal, [TUESDAY] * 30, date(2026, 12, 18))
    first = load_panel("small").close

    def wild(symbol: str) -> list[list[float]]:
        added = [[pd.Timestamp(d).timestamp(), 900.0, 950.0, 5.0, 90.0, 1.0] for d in more]
        return daily(TUESDAY, price=10.0 + int(symbol[1:])) + added

    more = pd.bdate_range("2026-12-09", "2026-12-18")
    terminal.candles = wild
    terminal.week([small(f"T{n:02}") for n in range(30)], date(2026, 12, 19))
    second = load_panel("small").close

    assert second.index[-1] == more[-1]
    pd.testing.assert_frame_equal(second.loc[: first.index[-1]], first)


def test_a_whole_turnover_costs_twice_the_commission() -> None:
    table = pd.DataFrame({"top": [0.01], "all": [0.0], "turnover": [1.0]})
    assert panel_stats.with_costs(table, 0.10)["top_net"].iloc[0] == pytest.approx(0.008)
    assert panel_stats.with_costs(table, 0.50)["top_net"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def growing(terminal: Recorder, group: str) -> None:
    """24 stocks that rise 1% on each bar; an older list of daily stocks came first."""
    terminal.refresh([BIG], date(2026, 12, 1))
    prices = 10 * 1.01 ** np.arange(300)
    days = sessions("2020-01-01", f"{FRIDAY}")[-300:]
    bars = [[d.timestamp(), p, p, p, p, 1.0] for d, p in zip(days, prices, strict=True)]
    terminal.candles = lambda _symbol: bars
    terminal.week([Market(f"T{n:02}", "stock", group) for n in range(24)])


def swapping(panel) -> pd.DataFrame:
    """The top third is made of other names on each day."""
    shape = panel.close.shape
    values = np.add.outer(np.arange(shape[0]) * 8, np.arange(shape[1])) % 24
    return pd.DataFrame(values, index=panel.close.index, columns=panel.close.columns)


def test_the_text_of_the_small_group(terminal: Recorder) -> None:
    growing(terminal, "small")

    result = panel_test(swapping, name="swap", horizon=1, asset_class="small")

    lines = result["text"].splitlines()
    assert lines[0].startswith("Panel test: swap. 24 small markets, ")
    assert (
        "1,000 smaller US stocks, ranks 301 to 1,300 by today's traded value: today's list, "
        "chosen with hindsight. Stocks that failed before 2026-12-12 are missing, and that "
        "flatters small stocks most. A smaller stock can cost more than 0.10% a side, because the "
        "gap between buyer and seller is wider. Prices leave dividends out." in lines[0]
    )
    # Each period: +1.00% before costs, so +0.80% and 0.00% after the two commissions.
    r = result["readings"]
    per_year = r["alphaPanelPeriodsPerYear"]
    every = (1.01**per_year - 1) * 100
    assert r["alphaPanelTopReturnPerYearPct"] == pytest.approx((1.008**per_year - 1) * 100)
    assert r["alphaPanelSecondCostPct"] == 0.5
    assert r["alphaPanelSecondTopReturnPerYearPct"] == pytest.approx(0.0, abs=1e-6)
    assert r["alphaPanelSecondTopMinusAllPerYearPct"] == pytest.approx(-every)
    (second,) = [line for line in lines if "0.50% a side" in line]
    assert second.endswith(
        f"a year; top third minus all markets {-every:+.1f}% a year. "
        "It is the same try, so it adds none."
    )
    (row,) = read_rows()
    assert (row["market"], row["variants"], row["costs"]["pct"]) == ("PANEL:small|1d", 1, 0.1)
    assert json.dumps(row["readings"], allow_nan=False)


def test_the_text_of_the_daily_stocks_has_no_second_cost(terminal: Recorder) -> None:
    growing(terminal, "daily")
    result = panel_test(swapping, name="swap", horizon=1)
    assert "smaller" not in result["text"]
    assert "0.50%" not in result["text"]
    assert "alphaPanelSecondCostPct" not in result["readings"]
    assert "lists since 2026-12-01" in result["readings"]["alphaNotes"]
