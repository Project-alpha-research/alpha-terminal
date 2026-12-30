"""The wider bars library: more groups, markets that left the list, and the list of an old day.

A recorder stands in for the terminal and the state folder is temporary, so no test uses the
network or the real home folder.
"""

from __future__ import annotations

import json
import math
import zlib
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research import panel_stats
from alpha_terminal.research.bars_store import index, list_on, listed, load_panel, refresh
from alpha_terminal.research.market_lists import MarketListError
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from alpha_terminal.research.universe import research_markets
from alpha_terminal.setup_lab import scan_setup
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

pytestmark = pytest.mark.usefixtures("state")

DAY_1 = date(2026, 12, 1)
STAY, GONE = Market("STAY", "stock"), Market("GONE", "stock")
FUNDS = [
    "XLI",
    "XLP",
    "XLU",
    "XLY",
    "XLB",
    "XLRE",
    "XLC",
    "RSP",
    "SHY",
    "BIL",
    "AGG",
    "TIP",
    "DBC",
    "UUP",
    "VNQ",
    "MTUM",
    "USMV",
    "QUAL",
    "VLUE",
    "EWJ",
    "EWG",
]
LEFT_OUT = ("USDC/USD", "FDUSD/USD", "MICRONASDAQ100.F", "MICROSP500.F")


def named(symbol: str, category: str) -> dict:
    return {"symbol": symbol, "name": symbol, "category": category, "live": True}


CATALOGUE = [
    named("AAPL", "Stocks"),
    named("SPY", "ETFs"),
    named("DAX", "Indices"),
    named("BTC/USD", "Crypto"),
    named("ADA/USD", "Crypto"),
    named("USDC/USD", "Crypto"),
    named("FDUSD/USD", "Crypto"),
    named("EUR/USD", "Forex"),
    named("GOLD.F", "Futures"),
    named("MICRONASDAQ100.F", "Futures"),
    named("MICROSP500.F", "Futures"),
    named("XAU/USD", "Commodities"),
]


def daily(last: date, count: int = 320) -> list[list[float]]:
    days = pd.date_range(end=last, periods=count)
    return [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


class Recorder:
    """Answers the catalogue, the screener and the candles, and keeps what was asked."""

    def __init__(self) -> None:
        self.catalogue: object = CATALOGUE
        self.screener: object = []
        self.candles: Callable[[str], object] = lambda _symbol: []
        self.asked: list[tuple[str, dict]] = []
        client = httpx.Client(transport=httpx.MockTransport(self.answer), base_url="http://x")
        self.api = TerminalApi(client=client)

    def answer(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, dict(request.url.params)
        self.asked.append((path, params))
        found = {
            "/api/instruments": lambda: self.catalogue,
            "/api/screener": lambda: self.screener,
            "/api/candles": lambda: self.candles(params["symbol"]),
        }[path]()
        if isinstance(found, Exception):
            raise found
        if isinstance(found, int):
            return httpx.Response(found, json={"detail": "not now"})
        key = {"/api/candles": "candles", "/api/screener": "data"}.get(path)
        return httpx.Response(200, json={key: found} if key else found)

    def read(self) -> list[str]:
        """The markets whose bars were asked since the last call."""
        symbols = [params["symbol"] for path, params in self.asked if path == "/api/candles"]
        self.asked.clear()
        return symbols

    def refresh(self, markets: list[Market], today: date):
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        return refresh(self.api, markets, pacer, today=today)


@pytest.fixture()
def terminal() -> Recorder:
    return Recorder()


def test_the_list_holds_the_funds_and_four_groups_of_the_catalogue(terminal: Recorder) -> None:
    home = [Market("BTC/USD", "crypto"), Market("XLI", "etf")]
    terminal.screener = [
        {
            "symbol": "BIG",
            "asset_class": "stock",
            "exchange": "NYSE",
            "price": 10.0,
            "avg_volume_20d": 1e6,
        }
    ]

    markets, notes = research_markets(terminal.api, home)

    assert notes == []
    assert markets == [
        *home,
        Market("BIG", "stock"),
        *(Market(symbol, "etf") for symbol in FUNDS if symbol != "XLI"),
        Market("ADA/USD", "crypto"),
        Market("EUR/USD", "forex"),
        Market("GOLD.F", "futures"),
        Market("XAU/USD", "commodity"),
    ]
    assert not {market.symbol for market in markets} & set(LEFT_OUT)
    asked = [params for path, params in terminal.asked if path == "/api/instruments"]
    assert asked == [{"provider": "lse", "query": "", "all_current": "true"}]


@pytest.mark.parametrize("answer", [502, [], httpx.ReadTimeout("slow")])
def test_a_failed_catalogue_keeps_the_markets_already_held(terminal: Recorder, answer) -> None:
    held = [Market("ADA/USD", "crypto"), Market("GOLD.F", "futures")]
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([*held, STAY], DAY_1)
    terminal.catalogue = answer

    markets, notes = research_markets(terminal.api, [STAY], {"data": []})

    assert markets[-2:] == held
    (note,) = notes
    assert note.startswith("LSE's catalogue gave no ")
    assert "the ones already held stay" in note


def test_a_failed_screener_does_not_take_the_stocks_off_the_list(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.screener = 502

    markets, notes = research_markets(terminal.api, [STAY])

    assert markets[:2] == [STAY, GONE]
    assert len(notes) == 1
    terminal.screener = httpx.ConnectError("refused")
    with pytest.raises(TerminalApiError, match="does not answer"):
        research_markets(terminal.api, [STAY])


def row_of(symbol: str) -> dict:
    return next(row for row in index() if row["symbol"] == symbol)


def due_day(symbol: str, after: date, every: int) -> date:
    """The first day after `after` on which a market off the list is read."""
    days = (after + timedelta(days=n) for n in range(1, every + 1))
    return next(d for d in days if d.toordinal() % every == zlib.crc32(symbol.encode()) % every)


def test_a_market_that_left_the_list_is_read_once_in_seven_days(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.read()
    asked = []
    for n in range(1, 8):
        today = DAY_1 + timedelta(days=n)
        terminal.candles = lambda _symbol, today=today: daily(today)
        terminal.refresh([STAY], today)
        asked += terminal.read()

    assert Counter(asked) == {"STAY": 7, "GONE": 1}
    assert (row_of("GONE")["listed"], row_of("GONE")["ended"]) == ("2026-12-01", "")
    assert row_of("STAY")["listed"] == "2026-12-08"
    assert [row["symbol"] for row in listed()] == ["STAY"]


def test_a_damaged_index_loses_no_market_that_left_the_list(
    terminal: Recorder, state: Path
) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    today = due_day("GONE", DAY_1, 7) + timedelta(days=1)  # not the day on which GONE is asked
    terminal.refresh([STAY], today - timedelta(days=1))
    before = row_of("GONE")
    (state / "bars" / "index.json").write_text("{")
    terminal.read()

    summary = terminal.refresh([STAY], today)

    assert summary.index_damaged
    assert terminal.read() == ["STAY"]
    assert row_of("GONE") == before | {"refreshed_at": ""}
    assert [row["symbol"] for row in listed()] == ["STAY"]
    assert {market.symbol for market in load_panel(min_days=1).markets} == {"STAY", "GONE"}


def test_a_damaged_index_and_copy_do_not_stop_the_refresh(terminal: Recorder, state: Path) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY], DAY_1)
    for name in ("index.json", "index-copy.json"):
        (state / "bars" / name).write_text("{")

    assert terminal.refresh([STAY], DAY_1).written == ("STAY",)
    assert [row["symbol"] for row in index()] == ["STAY"]


def test_a_failed_screener_with_a_damaged_index_keeps_the_newest_list(
    terminal: Recorder, state: Path
) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.refresh([STAY], DAY_1 + timedelta(days=1))
    (state / "bars" / "index.json").write_text("{")
    terminal.screener = 502

    markets, _ = research_markets(terminal.api, [])

    assert [m for m in markets if m.asset_class == "stock"] == [STAY]


@pytest.mark.parametrize(("age", "ended"), [(9, False), (10, False), (11, True)])
def test_a_newest_bar_more_than_ten_days_old_ends_a_market(
    terminal: Recorder, state: Path, age: int, ended: bool
) -> None:
    # A coin: it has a bar on each day of the week, so any age can be made.
    coin = Market("OLD/USD", "crypto")
    today = due_day(coin.symbol, DAY_1 + timedelta(days=20), 7)
    last = today - timedelta(days=age)
    terminal.candles = lambda _symbol: daily(last)
    terminal.refresh([STAY, coin], last + timedelta(days=1))
    terminal.read()
    terminal.refresh([STAY], today)

    assert coin.symbol in terminal.read()
    assert row_of(coin.symbol)["ended"] == (last.isoformat() if ended else "")
    assert row_of(coin.symbol)["last"] == last.isoformat()
    assert (state / "bars" / "OLD%2FUSD.csv.gz").is_file()


def test_an_ended_market_is_kept_and_asked_again_every_thirty_days(
    terminal: Recorder, state: Path
) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1 + timedelta(days=1))
    file = state / "bars" / "GONE.csv.gz"
    before = file.read_bytes()
    bars: dict[str, object] = {"STAY": daily(DAY_1), "GONE": 502}
    terminal.candles = bars.__getitem__

    # An error says nothing about the market.
    today = due_day("GONE", DAY_1 + timedelta(days=1), 7)
    terminal.refresh([STAY], today)
    assert "GONE" in terminal.read()
    assert row_of("GONE")["ended"] == ""

    # An answer without bars ends it on the last day of its file, once that is over ten days ago.
    bars["GONE"] = []
    # It needs a second one: the first is a week before.
    today = due_day("GONE", max(today, DAY_1 + timedelta(days=10)), 7)
    terminal.refresh([STAY], today)
    assert row_of("GONE")["ended"] == ""
    today += timedelta(days=7)
    terminal.refresh([STAY], today)
    assert row_of("GONE")["ended"] == "2026-12-01"
    assert file.read_bytes() == before

    # From now on it is asked once in 30 days, and an error does not clear the field.
    bars["GONE"] = 502
    terminal.read()
    asked = []
    for n in range(1, 31):
        terminal.refresh([STAY], today + timedelta(days=n))
        asked += terminal.read()
    assert asked.count("GONE") == 1
    assert row_of("GONE")["ended"] == "2026-12-01"

    # It trades again.
    today = due_day("GONE", today + timedelta(days=30), 30)
    bars["GONE"] = daily(today)
    terminal.refresh([STAY], today)
    assert row_of("GONE")["ended"] == ""
    assert row_of("GONE")["listed"] == "2026-12-02"


def test_a_market_on_the_list_that_stops_trading_is_still_read_daily(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY], DAY_1)
    terminal.candles = lambda _symbol: []
    terminal.refresh([STAY], date(2026, 12, 6))
    terminal.refresh([STAY], date(2026, 12, 11))
    assert row_of("STAY")["ended"] == "2026-11-30"

    terminal.candles = lambda _symbol: daily(date(2026, 12, 12))
    terminal.refresh([STAY], date(2026, 12, 12))
    assert row_of("STAY")["ended"] == ""


def test_index_rows_of_before_the_two_fields_count_as_listed(
    terminal: Recorder, state: Path
) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    old = [{k: v for k, v in row.items() if k not in ("listed", "ended")} for row in index()]
    (state / "bars" / "index.json").write_text(json.dumps({"markets": old}))
    assert listed() == index() == old

    terminal.refresh([STAY], date(2026, 12, 2))

    assert [row["symbol"] for row in listed()] == ["STAY"]
    assert row_of("GONE")["listed"] == "2026-12-01"


def test_a_setup_scan_reads_the_newest_list_and_a_panel_reads_all(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1, 420)
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.refresh([STAY], date(2026, 12, 2))

    found = scan_setup(lambda df: df.close > 0)

    assert [match["symbol"] for match in found.data["matches"]] == ["STAY"]
    assert list(load_panel("stock").close.columns) == ["GONE", "STAY"]


def test_the_list_of_an_old_day_is_read_back(terminal: Recorder, state: Path) -> None:
    assert list_on("2026-12-01")["markets"] == []
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.refresh([STAY], DAY_1)  # the first list of a day stays
    terminal.refresh([STAY], date(2026, 12, 3))
    both = [{"symbol": s, "asset_class": "stock"} for s in ("STAY", "GONE")]
    written = json.loads((state / "lists" / "2026-12-01.json").read_text())
    assert written == {"day": "2026-12-01", "markets": both}

    second = list_on("2026-12-02")
    assert (second["day"], second["markets"]) == ("2026-12-01", both)
    assert "2026-12-02" in second["text"]
    assert "2026-12-01" in second["text"]
    third = list_on(date(2026, 12, 3))
    assert (third["day"], third["markets"]) == ("2026-12-03", both[:1])
    early = list_on("2026-11-15")
    assert (early["day"], early["markets"]) == (None, [])
    assert early["text"] == (
        "No market list was kept on or before 2026-11-15; the first one is of 2026-12-01."
    )

    with pytest.raises(MarketListError, match="Write the day as 2026-12-31"):
        list_on("last week")
    (state / "lists" / "2026-12-03.json").write_text("{")
    with pytest.raises(MarketListError, match="2026-12-03.json"):
        list_on("2026-12-03")


def test_the_newest_list_counts_its_markets_without_bars(terminal: Recorder, state: Path) -> None:
    assert list_on() == {
        "text": "No market list was kept yet. Run alpha-terminal scan to make the first one.",
        "day": None,
        "markets": [],
    }
    terminal.candles = lambda symbol: daily(DAY_1) if symbol == "STAY" else []
    fund = Market("FUND", "etf")
    terminal.refresh([STAY, GONE], DAY_1)
    terminal.refresh([STAY, GONE, fund], date(2026, 12, 2))

    newest = list_on()

    assert newest["text"] == (
        "The market list of 2026-12-02: 3 markets (2 stock, 1 etf). "
        "2 of them have no bars in the library."
    )
    assert [row["symbol"] for row in newest["markets"]] == ["STAY", "GONE", "FUND"]
    assert "no bars" not in list_on("2026-12-02")["text"]
    assert [row["symbol"] for row in listed()] == ["STAY"]

    for name in ("index.json", "index-copy.json"):
        (state / "bars" / name).write_text("{")
    assert "How many of them have bars is not known" in list_on()["text"]


def test_a_newest_list_with_all_its_bars_says_no_more(terminal: Recorder) -> None:
    terminal.candles = lambda _symbol: daily(DAY_1)
    terminal.refresh([STAY], DAY_1)
    assert list_on()["text"] == "The market list of 2026-12-01: 1 markets (1 stock)."


CONTRACTS = (
    "How LSE joins one contract to the next is not known; a jump at a change of contract can be "
    "in these returns."
)
PAIRS = (
    "Interest between the two currencies is left out. The pairs are made of about 20 currencies, "
    "so many of them rise and fall together."
)
DIVIDENDS = "Prices leave dividends out."


def walks(asset_class: str, count: int = 20) -> dict[Market, list[list[float]]]:
    """Made-up markets of one class with their own random walks to 1 December."""
    rng = np.random.default_rng(5)
    days = pd.date_range(end=DAY_1, periods=700)
    made = {}
    for n in range(count):
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        made[Market(f"{asset_class}{n:02}", asset_class)] = [
            [d.timestamp(), p, p * 1.01, p * 0.99, p, 1.0] for d, p in zip(days, price, strict=True)
        ]
    return made


def fill(terminal: Recorder, made: dict[Market, list[list[float]]], today: date) -> None:
    terminal.candles = {market.symbol: bars for market, bars in made.items()}.__getitem__
    terminal.refresh(list(made), today)


def momentum(panel) -> pd.DataFrame:
    return panel.close.pct_change(20)


@pytest.mark.parametrize(
    ("asset_class", "said", "not_said"),
    [
        ("stock", ("Stock lists hold survivors only", DIVIDENDS), (CONTRACTS, PAIRS)),
        ("etf", ("Fund lists hold survivors only", DIVIDENDS), (CONTRACTS, PAIRS)),
        ("crypto", ("Coin lists hold survivors only",), (DIVIDENDS, CONTRACTS, PAIRS)),
        ("forex", (PAIRS,), ("survivors", DIVIDENDS, CONTRACTS)),
        ("futures", (CONTRACTS,), ("survivors", DIVIDENDS, PAIRS)),
    ],
)
def test_a_panel_says_what_holds_for_its_class(
    terminal: Recorder, asset_class: str, said: tuple, not_said: tuple
) -> None:
    fill(terminal, walks(asset_class), DAY_1)

    result = panel_test(momentum, name="momentum", asset_class=asset_class)

    first = result["text"].splitlines()[0]
    assert f"20 {asset_class} markets" in first
    for sentence in said:
        assert sentence in first
        assert sentence in result["readings"]["alphaNotes"]
    for words in not_said:
        assert words not in result["text"]
        assert words not in result["readings"]["alphaNotes"]
    assert (
        "The markets are those on ALPHA's lists since 2026-12-01, chosen with hindsight, not the "
        "list that existed on each past day." in result["readings"]["alphaNotes"]
    )
    assert read_rows()[-1]["market"] == f"PANEL:{asset_class}|1d"


def test_the_same_markets_held_equally_are_one_more_figure(terminal: Recorder) -> None:
    fill(terminal, walks("crypto"), DAY_1)
    result = panel_test(momentum, name="momentum", asset_class="crypto")

    # Worked out from the stored opens alone: rank days from the first with a factor, 5 days apart.
    opens = load_panel("crypto").open.to_numpy()
    periods = [(opens[t + 6] / opens[t + 1] - 1).mean() for t in range(20, len(opens) - 1 - 5, 5)]
    growth = math.prod(1 + period for period in periods)
    expected = (growth ** (365.25 / 5 / len(periods)) - 1) * 100
    found = result["readings"]["alphaPanelAllPerYearPct"]
    assert found == pytest.approx(expected, rel=1e-9)
    assert f"the same markets held equally {expected:+.1f}% a year, without costs" in result["text"]


def test_eleven_commodities_are_too_few_to_rank(terminal: Recorder) -> None:
    fill(terminal, walks("commodity", 11), DAY_1)
    with pytest.raises(PanelTestError, match="holds 11 markets; a rank needs at least 20"):
        panel_test(momentum, name="momentum", asset_class="commodity")


def test_later_bars_and_a_later_list_change_no_earlier_period(terminal: Recorder) -> None:
    def periods() -> pd.DataFrame:
        panel = load_panel("crypto")
        factor = momentum(panel)
        rows = panel_stats.rebalance_rows(factor, 5)
        return panel_stats.period_table(factor, panel_stats.forward_returns(panel.open, 5), rows)[0]

    made = walks("crypto", 21)
    fill(terminal, made, DAY_1)
    first = periods()

    # A month later one coin has left the list, one is new, and the others moved wildly.
    later = DAY_1 + timedelta(days=30)
    days = pd.date_range(DAY_1, later)
    grown = {
        m: [*bars[:-1], *([d.timestamp(), 900.0, 950.0, 5.0, 9.0 + n, 1.0] for d in days)]
        for n, (m, bars) in enumerate(made.items())
    }
    gone = next(iter(grown))
    grown.pop(gone)
    grown[Market("NEW/USD", "crypto")] = daily(later, 25)
    fill(terminal, grown, later)

    second = periods()
    assert gone.symbol in load_panel("crypto").close.columns
    assert len(second) > len(first) > 50
    pd.testing.assert_frame_equal(second.iloc[: len(first)], first)
