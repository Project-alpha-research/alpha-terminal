"""The bars library: the research list, the files on disk, and the `scan` step that fills them.

A recorder stands in for the terminal and the state folder is temporary, so no test uses the
network or the real home folder.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.cli import main
from alpha_terminal.daily_scan import scan
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer, clean_daily_bars, fetch_daily_bars
from alpha_terminal.markets.universe import Market, shipped_markets
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research import universe as research_universe
from alpha_terminal.research.bars_store import (
    BarsStoreError,
    RefreshSummary,
    index,
    library_frame,
    load_panel,
    refresh,
)
from alpha_terminal.research.universe import UNIVERSE_NOTE, research_markets
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

TODAY = date(2026, 12, 8)
NEXT_DAY = date(2026, 12, 9)
NOW = datetime(2026, 12, 8, 0, 30, tzinfo=UTC)
A, B, C = Market("A", "stock"), Market("B", "stock"), Market("C", "crypto")
STOCK_DAYS = sessions("2025-01-01", "2026-12-07")[-320:]
COIN_DAYS = pd.date_range(end="2026-12-07", periods=330)


def rows_on(days) -> list[list[float]]:
    return [[pd.Timestamp(d).timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


# A Saturday stub and the still-forming bar ride along, for the cleaner to drop.
STOCK = rows_on([*STOCK_DAYS, "2026-12-05", "2026-12-08"])
COIN = rows_on([*COIN_DAYS, "2026-12-08"])
BARS = {"A": STOCK, "B": STOCK, "C": COIN}
# The funds we ship come after the stocks on every list, then these two of LSE's catalogue.
FUNDS = shipped_markets(Path(research_universe.__file__).with_name("funds.csv"))
CATALOGUE = [
    {"symbol": "EUR/USD", "name": "Euro", "category": "Forex", "live": True},
    {"symbol": "GOLD.F", "name": "Gold", "category": "Futures", "live": True},
]
NEW_GROUPS = [*FUNDS, Market("EUR/USD", "forex"), Market("GOLD.F", "futures")]


def terminal(
    candles: dict,
    screener: object = None,
    real: TestClient | None = None,
) -> tuple[TerminalApi, list[str]]:
    """Answers candles, the whole catalogue (and the screener, when given) itself; the rest goes
    to the real app."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/candles":
            symbol = request.url.params["symbol"]
            asked.append(symbol)
            answer = candles[symbol]
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, int):
                return httpx.Response(answer, json={"detail": "no bars"})
            return httpx.Response(200, json={"candles": answer})
        if request.url.path == "/api/screener" and screener is not None:
            if isinstance(screener, Exception):
                raise screener
            if isinstance(screener, int):
                return httpx.Response(screener, json={"detail": "no key"})
            return httpx.Response(200, content=json.dumps({"data": screener}))
        if request.url.params.get("all_current"):
            return httpx.Response(200, json=CATALOGUE)
        assert real is not None
        passed = real.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content,
            headers={
                k: v for k, v in request.headers.items() if k not in ("host", "content-length")
            },
        )
        return httpx.Response(passed.status_code, content=passed.content, headers=passed.headers)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=client), asked


def quiet() -> Pacer:
    return Pacer(clock=lambda: 0.0, sleep=lambda _s: None)


@pytest.fixture()
def new_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    def use(name: str) -> Path:
        path = tmp_path / name
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(path))
        return path

    return use


@pytest.fixture()
def state(new_state: Callable[[str], Path]) -> Path:
    return new_state("state")


def stored(state: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(state / "bars" / f"{name}.csv.gz")


def fill(markets=(A, B, C), candles=BARS, today=TODAY) -> tuple[RefreshSummary, list[str]]:
    api, asked = terminal(candles)
    return refresh(api, list(markets), quiet(), today=today), asked


def screen_row(symbol: str, value: float, **fields: object) -> dict:
    row = {"symbol": symbol, "asset_class": "stock", "exchange": "NASDAQ", "price": 10.0}
    return {**row, "avg_volume_20d": value / 10.0, **fields}


def test_the_research_list_is_home_then_the_most_traded_us_stocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(research_universe, "RESEARCH_STOCKS", 3)
    screener = [
        screen_row("Z", 4e8),
        screen_row("Y", 4e8),
        screen_row("H", 6e8),
        screen_row("X", 9e8, exchange="NYSE"),
        screen_row("FUND", 9e9, asset_class="etf"),
        screen_row("LON.UK", 9e9, exchange="LSE"),
        screen_row("CHEAP", 9e9, price=4.99),
        screen_row("NOVOL", 9e9, avg_volume_20d=None),
        screen_row("BOOL", 9e9, price=True),
        screen_row("NAN", 9e9, price=float("nan")),
        screen_row("", 9e9),
    ]
    api, _ = terminal({}, screener)
    home = [Market("H", "stock"), C]

    markets, notes = research_markets(api, home)

    daily = [*home, Market("X", "stock"), Market("Y", "stock"), *NEW_GROUPS]
    assert markets == [*daily, Market("Z", "stock", "small")]
    assert notes == []


def test_a_refused_screener_leaves_the_other_groups_and_a_dead_terminal_stops() -> None:
    api, _ = terminal({}, 409)
    markets, notes = research_markets(api, (A, C))
    assert markets == [A, C, *NEW_GROUPS]
    (sentence,) = notes
    assert sentence.startswith("The screener gave no list (")

    api, _ = terminal({}, httpx.ConnectError("refused"))
    with pytest.raises(TerminalApiError) as error:
        research_markets(api, (A,))
    assert error.value.status is None


def test_refresh_stores_the_cleaned_bars_and_their_index(state: Path) -> None:
    summary, _ = fill()

    assert summary.written == ("A", "B", "C")
    for name, rows in (("A", 320), ("B", 320), ("C", 330)):
        table = stored(state, name)
        assert list(table.columns) == ["ts", "open", "high", "low", "close", "volume"]
        assert len(table) == rows
        assert table["ts"].iloc[-1] == pd.Timestamp("2026-12-07").timestamp()
    listed = index()
    assert [row["symbol"] for row in listed] == ["A", "B", "C"]
    assert listed[0] == {
        "symbol": "A",
        "asset_class": "stock",
        "rows": 320,
        "first": f"{STOCK_DAYS[0]:%Y-%m-%d}",
        "last": "2026-12-07",
        "refreshed_at": "2026-12-08",
        "findings": 0,
        "listed": "2026-12-08",
        "ended": "",
        "refused": "",
    }
    assert listed[2]["rows"] == 330


def test_a_symbol_with_a_slash_is_one_file(state: Path) -> None:
    fill([Market("BTC/USD", "crypto")], {"BTC/USD": COIN})
    assert (state / "bars" / "BTC%2FUSD.csv.gz").is_file()
    assert list(load_panel().close.columns) == ["BTC/USD"]


def test_a_write_that_fails_leaves_the_old_files(state: Path, monkeypatch) -> None:
    fill()
    folder = state / "bars"
    before = {name: (folder / name).read_bytes() for name in ("A.csv.gz", "index.json")}

    def full(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", full)
    with pytest.raises(OSError, match="disk full"):
        fill(today=NEXT_DAY)

    assert {name: (folder / name).read_bytes() for name in before} == before
    assert not list(folder.glob("*.tmp"))


def test_a_market_refreshed_today_is_not_fetched_again(state: Path) -> None:
    fill()
    again, asked = fill()
    assert (again.written, again.skipped, asked) == ((), ("A", "B", "C"), [])

    later, asked = fill(today=NEXT_DAY)
    assert (later.written, asked) == (("A", "B", "C"), ["A", "B", "C"])


def test_a_market_without_bars_is_reported_and_the_rest_are_stored(state: Path) -> None:
    summary, _ = fill(candles={"A": STOCK, "B": 404, "C": []})

    assert summary.written == ("A",)
    assert "404" in summary.failed["B"]
    assert summary.failed["C"] == "LSE sent no daily bars"
    assert [row["symbol"] for row in index()] == ["A"]


def test_a_dead_terminal_stops_and_keeps_what_was_written(state: Path) -> None:
    with pytest.raises(TerminalApiError, match="does not answer") as error:
        fill(candles={"A": STOCK, "B": httpx.ConnectError("refused"), "C": COIN})

    assert error.value.status is None
    assert len(stored(state, "A")) == 320
    assert [row["symbol"] for row in index()] == ["A"]


def test_a_slow_market_is_reported_and_the_rest_are_stored(state: Path) -> None:
    summary, asked = fill(candles={"A": STOCK, "B": httpx.ReadTimeout("slow"), "C": COIN})

    assert asked == ["A", "B", "C"]
    assert summary.written == ("A", "C")
    assert "did not answer /api/candles in time" in summary.failed["B"]


def test_the_third_slow_market_in_a_row_stops_and_keeps_what_was_written(state: Path) -> None:
    slow = httpx.ReadTimeout("slow")
    markets = [Market(name, "stock") for name in "ABCDEFG"]
    # B is slow and C answers, so the row of three starts at D; G is never asked.
    candles = dict.fromkeys("BDEFG", slow) | dict.fromkeys("AC", STOCK)
    api, asked = terminal(candles)
    with pytest.raises(TerminalApiError, match="did not answer /api/candles in time"):
        refresh(api, markets, quiet(), today=TODAY)

    assert asked == list("ABCDEF")
    assert [row["symbol"] for row in index()] == ["A", "C"]


def test_bars_the_caller_has_are_written_without_a_second_call(new_state) -> None:
    fetched = new_state("fetched")
    fill()
    expected = (fetched / "bars" / "A.csv.gz").read_bytes()
    api, asked = terminal(BARS)
    raw = fetch_daily_bars(api, "A", quiet())
    known = {A: clean_daily_bars(raw, "stock", datetime(2026, 12, 8, tzinfo=UTC))}
    asked.clear()
    state = new_state("known")

    refresh(api, [A, B], quiet(), today=TODAY, known=known)

    assert asked == ["B"]
    assert (state / "bars" / "A.csv.gz").read_bytes() == expected


def test_the_panel_lines_markets_up_and_fills_nothing(state: Path) -> None:
    fill()
    panel = load_panel()

    days = len(set(STOCK_DAYS) | set(COIN_DAYS))
    for frame in (panel.open, panel.high, panel.low, panel.close, panel.volume):
        assert frame.shape == (days, 3)
        assert list(frame.columns) == ["A", "B", "C"]
        assert frame.index.is_monotonic_increasing
    saturday = panel.close.loc["2026-12-05"]
    assert saturday[["A", "B"]].isna().all()
    assert saturday["C"] == 10.0
    assert panel.markets == (A, B, C)
    assert panel.missing == ()


def test_the_panel_filters_markets_and_names_what_it_leaves_out(state: Path) -> None:
    short = {"D": rows_on(STOCK_DAYS[-100:])}
    fill([A, B, C, Market("D", "stock")], BARS | short)

    assert list(load_panel("crypto").close.columns) == ["C"]
    some = load_panel(symbols=["B", "ZZZ"])
    assert (list(some.close.columns), some.missing) == (["B"], ("ZZZ",))
    usual = load_panel()
    assert (list(usual.close.columns), usual.short) == (["A", "B", "C"], ("D",))
    all_of_it = load_panel(min_days=100)
    assert (list(all_of_it.close.columns), all_of_it.short) == (["A", "B", "C", "D"], ())


def test_later_bars_do_not_move_earlier_stored_rows(new_state) -> None:
    cut = pd.Timestamp("2026-11-20")
    changed = [[*r[:4], r[4] * 3, r[5]] if r[0] > cut.timestamp() else r for r in COIN[:-1]]
    changed += rows_on(pd.date_range("2026-12-08", periods=5))
    new_state("first")
    fill([C])
    first = load_panel().close
    new_state("second")
    fill([C], {"C": changed}, today=date(2026, 12, 14))

    second = load_panel().close

    assert len(second) == len(first) + 5
    pd.testing.assert_frame_equal(first.loc[:cut], second.loc[:cut])


def test_old_rows_stay_and_damage_is_said_plainly(state: Path) -> None:
    assert library_frame() is None
    assert load_panel().close.empty
    fill([A])
    old_file, (old_row,) = (state / "bars" / "A.csv.gz").read_bytes(), index()

    summary, _ = fill([A], {"A": 404}, today=NEXT_DAY)

    assert list(summary.failed) == ["A"]
    assert (state / "bars" / "A.csv.gz").read_bytes() == old_file
    assert index() == [{**old_row, "listed": "2026-12-09", "refused": "2026-12-09"}]
    (state / "bars" / "A.csv.gz").write_bytes(b"not gzip")
    with pytest.raises(BarsStoreError, match="bars file for A cannot be read"):
        load_panel()
    (state / "bars" / "A.csv.gz").unlink()
    assert load_panel().missing == ("A",)
    (state / "bars" / "index.json").write_text("{}")
    with pytest.raises(BarsStoreError, match="Run alpha-terminal scan"):
        index()


def test_the_notes_name_ten_failed_markets_and_count_the_rest() -> None:
    failed = {f"S{i:02}": "no bars" for i in range(12)}
    notes = RefreshSummary(("A",), ("B", "C"), failed).notes()

    assert len(notes) == 12
    assert notes[0] == "Bars library: wrote 1 markets, 2 already current, 12 failed."
    assert notes[1] == "S00: not stored (no bars)."
    assert notes[-1] == "2 more markets failed."


@pytest.fixture()
def http() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


class Everything(dict):
    """The same stock bars for any symbol."""

    def __missing__(self, _symbol: str) -> list[list[float]]:
        return STOCK


def test_a_scan_fills_the_library_and_leaves_home_as_it_was(http: TestClient, state: Path) -> None:
    screener = [screen_row("ZZA", 9e8), screen_row("ZZB", 8e8)]
    api, asked = terminal(Everything(), screener, http)
    without = scan(api, now=NOW, state=state, pacer=quiet(), library=False)
    assert without.library is None
    assert not (state / "bars").exists()
    asked.clear()

    report = scan(api, now=NOW, state=state, pacer=quiet(), library=True)

    def home(tables: dict) -> list[tuple]:
        return [(t.name, t.rows, t.columns, t.last) for t in tables.values()]

    assert home(report.tables) == home(without.tables)
    # 40 Home markets, 2 stocks of the screener, 21 funds and 2 markets of the catalogue.
    assert len(asked) == 65
    assert len(set(asked)) == 65
    assert len(report.library.written) == 65
    (row,) = api.get("/api/data/alpha_bars_library/rows")["rows"]
    assert (row["markets"], row["time"][:10]) == (65, "2026-12-07")


@pytest.fixture()
def in_process(http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api, _ = terminal(Everything(), real=http)
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: api)
    monkeypatch.setattr(api, "close", lambda: None)  # one test runs the command twice

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(scan_module, "datetime", Frozen)
    monkeypatch.setattr(scan_module, "Pacer", quiet)  # the real one waits minutes here


def test_the_command_says_what_the_library_holds(in_process: None, capsys) -> None:
    assert main(["scan"]) == 0
    out = capsys.readouterr().out
    assert out.count(UNIVERSE_NOTE) == 1
    assert out.count("Bars library: wrote 63 markets") == 1
    assert "The screener gave no list (" in out


def test_the_command_writes_a_damaged_index_again_and_says_so(
    in_process: None, state: Path, capsys
) -> None:
    note = "The bars index was damaged and was written again."
    assert main(["scan"]) == 0
    assert note not in capsys.readouterr().out
    whole = (state / "bars" / "index.json").read_bytes()
    (state / "bars" / "index.json").write_bytes(whole[: len(whole) // 2])
    with pytest.raises(BarsStoreError, match="The bars library index cannot be read"):
        load_panel()

    assert main(["scan"]) == 0

    assert capsys.readouterr().out.count(note) == 1
    assert (state / "bars" / "index.json").read_bytes() == whole


def test_the_command_says_one_sentence_when_the_state_folder_cannot_be_written(
    in_process: None, state: Path, capsys
) -> None:
    state.mkdir()
    state.chmod(0o500)
    try:
        assert main(["scan"]) == 1
    finally:
        state.chmod(0o700)

    err = capsys.readouterr().err
    assert err.startswith("ALPHA could not read or write a file: [Errno 13] Permission denied")
    assert err.endswith("Check the free disk space, then run the command again.\n")
    assert err.count("\n") == 1
