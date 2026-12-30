"""A market the terminal no longer knows: when it is marked as ended, and what stays as it is.

A recorder stands in for the terminal and the state folder is temporary. The error of LSE itself
goes through the real app, because its route gives that error another status.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import index, load_panel, refresh
from alpha_terminal.research.panel_test import panel_test
from alpha_terminal.research.refresh_summary import RefreshSummary
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient
from lse import LSEError

# Off the list this coin is read on Thursdays: 26 November and 3 December 2026 are two of them.
COIN, OTHER = Market("COIN3/USD", "crypto"), Market("OTHER/USD", "crypto")
LAST = date(2026, 11, 21)
FIVE_DAYS, TWELVE_DAYS = date(2026, 11, 26), date(2026, 12, 3)


def daily(last: date) -> list[list[float]]:
    days = pd.date_range(end=last, periods=320)
    return [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


class Terminal:
    """Gives the bars of a symbol, or the status it is set to; keeps what was asked."""

    def __init__(self) -> None:
        self.gives: dict[str, list | int] = {}
        self.asked: list[str] = []
        client = httpx.Client(transport=httpx.MockTransport(self.answer), base_url="http://x")
        self.api = TerminalApi(client=client)

    def answer(self, request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        self.asked.append(symbol)
        found = self.gives[symbol]
        if isinstance(found, int):
            return httpx.Response(found, json={"detail": "no"})
        return httpx.Response(200, json={"candles": found})

    def refresh(self, today: date, *markets: Market) -> RefreshSummary:
        self.gives[OTHER.symbol] = daily(today)
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        return refresh(self.api, [OTHER, *markets], pacer, today=today)


def row() -> dict:
    return next(one for one in index() if one["symbol"] == COIN.symbol)


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture()
def terminal(state: Path) -> Terminal:
    """The coin was on the list to 22 November and has daily bars to the 21st."""
    made = Terminal()
    made.gives[COIN.symbol] = daily(LAST)
    made.refresh(LAST + timedelta(days=1), COIN)
    made.asked.clear()
    return made


def test_a_market_the_terminal_no_longer_knows_ends_after_ten_days(
    terminal: Terminal, state: Path
) -> None:
    before, file = row(), state / "bars" / "COIN3%2FUSD.csv.gz"
    stored = file.read_bytes()
    terminal.gives[COIN.symbol] = 404

    summary = terminal.refresh(FIVE_DAYS)
    assert COIN.symbol in terminal.asked and COIN.symbol in summary.failed
    assert row() == before | {"ended": "", "refused": "2026-11-26"}

    summary = terminal.refresh(TWELVE_DAYS)
    assert COIN.symbol in summary.failed
    assert row() == before | {"ended": "2026-11-21", "refused": "2026-11-26"}
    assert file.read_bytes() == stored


@pytest.mark.parametrize("status", [400, 429, 502])
def test_another_error_ends_no_market(terminal: Terminal, status: int) -> None:
    terminal.gives[COIN.symbol] = status
    terminal.refresh(TWELVE_DAYS)
    assert COIN.symbol in terminal.asked
    assert row()["ended"] == ""


def test_bars_that_come_again_clear_the_mark(terminal: Terminal) -> None:
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(FIVE_DAYS)
    terminal.refresh(TWELVE_DAYS)
    assert row()["ended"] == "2026-11-21"
    terminal.asked.clear()
    # Back on the list, so it is read that day.
    terminal.gives[COIN.symbol] = daily(TWELVE_DAYS)
    terminal.refresh(TWELVE_DAYS + timedelta(days=1), COIN)
    assert (row()["ended"], row()["last"]) == ("", "2026-12-03")


def test_a_market_marked_by_an_empty_answer_keeps_its_mark(terminal: Terminal) -> None:
    terminal.gives[COIN.symbol] = []
    terminal.refresh(LAST + timedelta(days=6), COIN)
    terminal.refresh(LAST + timedelta(days=11), COIN)
    assert row()["ended"] == "2026-11-21"
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(LAST + timedelta(days=12), COIN)
    assert row()["ended"] == "2026-11-21"


def test_an_index_row_of_before_the_field_is_no_error(terminal: Terminal, state: Path) -> None:
    file = state / "bars" / "index.json"
    old = [{k: v for k, v in one.items() if k != "ended"} for one in index()]
    file.write_text(json.dumps({"markets": old}))
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(FIVE_DAYS)
    assert not row().get("ended")
    terminal.refresh(TWELVE_DAYS)
    assert row()["ended"] == "2026-11-21"


def test_a_market_that_was_never_held_gets_no_row(state: Path) -> None:
    terminal = Terminal()
    terminal.gives[COIN.symbol] = 404
    summary = terminal.refresh(TWELVE_DAYS, COIN)
    assert list(summary.failed) == [COIN.symbol]
    assert [one["symbol"] for one in index()] == [OTHER.symbol]


@pytest.mark.parametrize(
    ("last", "refused", "today", "ended"),
    [
        (date(2026, 12, 18), None, date(2026, 12, 20), ""),
        (date(2026, 12, 1), date(2026, 12, 6), date(2026, 12, 11), ""),
        (date(2026, 12, 1), date(2026, 12, 7), date(2026, 12, 12), "2026-12-01"),
    ],
)
def test_an_empty_answer_ends_a_market_after_ten_days_only(
    state: Path, last: date, refused: date | None, today: date, ended: str
) -> None:
    terminal = Terminal()
    terminal.gives[COIN.symbol] = daily(last)
    terminal.refresh(last + timedelta(days=1), COIN)
    before = row()
    terminal.gives[COIN.symbol] = []
    if refused:
        terminal.refresh(refused, COIN)
    summary = terminal.refresh(today, COIN)
    assert summary.failed == {COIN.symbol: "LSE sent no daily bars"}
    first = (refused or today).isoformat()
    assert row() == before | {"ended": ended, "listed": today.isoformat(), "refused": first}


# --- one refusal is not enough ---------------------------------------------------------------

CHRISTMAS_EVE = date(2026, 12, 24)


def january(day: int) -> date:
    return date(2027, 1, day)


def marks() -> tuple[str, str]:
    return row()["ended"], row()["refused"]


@pytest.fixture()
def holiday(state: Path) -> Terminal:
    """The coin has bars to 24 December 2026 and is on the list."""
    made = Terminal()
    made.gives[COIN.symbol] = daily(CHRISTMAS_EVE)
    made.refresh(CHRISTMAS_EVE + timedelta(days=1), COIN)
    assert marks() == ("", "")
    return made


@pytest.mark.parametrize("refusal", [[], 404])
def test_one_refusal_after_a_holiday_ends_no_market(holiday: Terminal, refusal: list | int) -> None:
    holiday.gives[COIN.symbol] = refusal
    holiday.refresh(january(4), COIN)
    assert marks() == ("", "2027-01-04")
    holiday.gives[COIN.symbol] = daily(january(10))
    holiday.refresh(january(11), COIN)
    assert marks() == ("", "")


@pytest.mark.parametrize(("second", "ended"), [(8, ""), (9, "2026-12-24"), (11, "2026-12-24")])
def test_a_second_refusal_ends_a_market_from_five_days_on(
    holiday: Terminal, second: int, ended: str
) -> None:
    holiday.gives[COIN.symbol] = []
    holiday.refresh(january(4), COIN)
    holiday.refresh(january(second), COIN)
    assert marks() == (ended, "2027-01-04")


def test_good_bars_between_two_refusals_start_the_count_again(holiday: Terminal) -> None:
    holiday.gives[COIN.symbol] = []
    holiday.refresh(january(4), COIN)
    holiday.gives[COIN.symbol] = daily(january(4))
    holiday.refresh(january(5), COIN)
    holiday.gives[COIN.symbol] = []
    holiday.refresh(january(16), COIN)
    assert marks() == ("", "2027-01-16")


def test_an_error_that_is_no_refusal_neither_sets_nor_empties_the_day(holiday: Terminal) -> None:
    holiday.gives[COIN.symbol] = 500
    holiday.refresh(january(3), COIN)
    assert marks() == ("", "")
    holiday.gives[COIN.symbol] = []
    holiday.refresh(january(4), COIN)
    holiday.gives[COIN.symbol] = 500
    holiday.refresh(january(11), COIN)
    assert marks() == ("", "2027-01-04")
    holiday.gives[COIN.symbol] = 404
    holiday.refresh(january(12), COIN)
    assert marks() == ("2026-12-24", "2027-01-04")


def test_a_market_read_each_day_ends_on_the_day_it_did_before(state: Path) -> None:
    terminal = Terminal()
    terminal.gives[COIN.symbol] = daily(date(2026, 12, 1))
    terminal.refresh(date(2026, 12, 2), COIN)
    terminal.gives[COIN.symbol] = []
    found = {}
    for day in range(3, 13):
        terminal.refresh(date(2026, 12, day), COIN)
        found[day] = row()["ended"]
    assert found == dict.fromkeys(range(3, 12), "") | {12: "2026-12-01"}


def test_a_stock_off_the_list_is_asked_again_a_week_after_one_empty_answer(state: Path) -> None:
    stock = Market("WEEK11", "stock")  # off the list it is read on Mondays
    terminal = Terminal()
    terminal.gives[stock.symbol] = weekdays(CHRISTMAS_EVE)
    terminal.refresh(date(2026, 12, 28), stock)
    terminal.gives[stock.symbol] = []
    terminal.refresh(january(4))
    terminal.asked.clear()
    terminal.gives[stock.symbol] = weekdays(january(8))
    for day in range(5, 12):
        assert stock.symbol not in terminal.asked
        terminal.refresh(january(day))
    assert stock.symbol in terminal.asked
    found = next(one for one in index() if one["symbol"] == stock.symbol)
    assert (found["last"], found["ended"], found["refused"]) == ("2027-01-08", "", "")


def test_a_row_of_before_the_day_of_refusal_is_no_error(holiday: Terminal, state: Path) -> None:
    file = state / "bars" / "index.json"
    old = [{k: v for k, v in one.items() if k != "refused"} for one in index()]
    file.write_text(json.dumps({"markets": old}))
    holiday.gives[COIN.symbol] = []
    holiday.refresh(january(4), COIN)
    assert marks() == ("", "2027-01-04")


# --- through the real app --------------------------------------------------------------------


class Lse:
    """LSE's provider: the bars of a symbol, or the error it raises."""

    name = "lse"

    def __init__(self) -> None:
        self.gives: dict[str, list | Exception] = {}

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **_: object) -> pd.DataFrame:
        found = self.gives[symbol]
        if isinstance(found, Exception):
            raise found
        return pd.DataFrame(found, columns=["ts", "open", "high", "low", "close", "volume"])


@pytest.fixture()
def lse(state: Path) -> Lse:
    return Lse()


@pytest.fixture()
def api(lse: Lse) -> TerminalApi:
    app = build_app()
    app.state.registry.register(lse)
    return TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))


def read(api: TerminalApi, markets: list[Market], today: date) -> RefreshSummary:
    return refresh(api, markets, Pacer(clock=lambda: 0.0, sleep=lambda _s: None), today=today)


@pytest.mark.parametrize(
    ("raised", "status", "source_status"),
    [
        (LSEError(404, "unknown symbol X"), 502, 404),
        (LSEError(500, "try later"), 502, 500),
        (LSEError(429, "too many calls"), 502, 429),
        (LSEError(0, "no answer"), 502, 0),
        (ValueError("unknown symbol X"), 404, None),
        (RuntimeError("the server said [404] today"), 502, None),
        (RuntimeError("[404 unknown"), 502, None),
    ],
)
def test_the_error_of_lse_keeps_its_own_status(
    lse: Lse, api: TerminalApi, raised: Exception, status: int, source_status: int | None
) -> None:
    lse.gives["X"] = raised
    with pytest.raises(TerminalApiError) as error:
        api.get("/api/candles", {"provider": "lse", "symbol": "X", "timeframe": "1d"})
    assert (error.value.status, error.value.source_status) == (status, source_status)


def test_a_market_that_lse_no_longer_knows_ends_after_ten_days(
    lse: Lse, api: TerminalApi, state: Path
) -> None:
    lse.gives[COIN.symbol] = daily(LAST)
    read(api, [COIN], LAST + timedelta(days=1))
    before, file = row(), state / "bars" / "COIN3%2FUSD.csv.gz"
    stored = file.read_bytes()

    lse.gives[COIN.symbol] = LSEError(404, "unknown symbol")
    read(api, [COIN], FIVE_DAYS)
    before |= {"refused": "2026-11-26"}
    assert COIN.symbol in read(api, [COIN], date(2026, 12, 1)).failed
    assert row() == before | {"ended": "", "listed": "2026-12-01"}
    lse.gives[COIN.symbol] = LSEError(500, "try later")
    read(api, [COIN], date(2026, 12, 2))
    assert row() == before | {"ended": "", "listed": "2026-12-02"}
    lse.gives[COIN.symbol] = LSEError(404, "unknown symbol")
    read(api, [COIN], date(2026, 12, 2))
    assert row() == before | {"ended": "2026-11-21", "listed": "2026-12-02"}
    assert file.read_bytes() == stored

    lse.gives[COIN.symbol] = daily(date(2026, 12, 2))
    read(api, [COIN], date(2026, 12, 3))
    assert (row()["ended"], row()["last"]) == ("", "2026-12-02")


def test_a_market_never_held_that_lse_does_not_know_gets_no_row(lse: Lse, api: TerminalApi) -> None:
    lse.gives[COIN.symbol] = LSEError(404, "unknown symbol")
    assert list(read(api, [COIN], TWELVE_DAYS).failed) == [COIN.symbol]
    assert index() == []


def weekdays(last: date) -> list[list[float]]:
    days = pd.bdate_range(end=last, periods=320)
    return [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


def test_four_of_thirty_small_stocks_that_ended_do_not_cut_the_others(
    lse: Lse, api: TerminalApi
) -> None:
    stocks = [Market(f"T{n:02}", "stock", "small") for n in range(30)]
    gone = {market.symbol for market in stocks[:4]}

    def week(last: date) -> None:
        """Seven scans, so that each small stock is read once; the last is on the day after."""
        for n in range(6, -1, -1):
            read(api, stocks, last + timedelta(days=1 - n))

    ends = {m.symbol: date(2026, 12, 1) for m in stocks}
    lse.gives = {symbol: weekdays(last) for symbol, last in ends.items()}
    week(date(2026, 12, 7))
    lse.gives = {
        m.symbol: LSEError(404, "unknown symbol")
        if m.symbol in gone
        else weekdays(date(2026, 12, 24))
        for m in stocks
    }
    week(date(2026, 12, 24))
    week(date(2026, 12, 31))

    ended = {one["symbol"]: one["ended"] for one in index("small")}
    assert ended == {m.symbol: "2026-12-01" if m.symbol in gone else "" for m in stocks}
    assert f"{load_panel('small').close.index[-1]:%Y-%m-%d}" == "2026-12-24"


# --- a ranking of markets that stopped -------------------------------------------------------

ABSENT = "Coin lists hold survivors only: delisted names are absent."


def coins(state: Path, stopped: int, *, marked: bool = True) -> dict:
    """`panel_test` on 24 coins; the first `stopped` have no bar in the last 30 days."""
    rng = np.random.default_rng(5)
    days, known = pd.date_range(end="2026-12-01", periods=500), {}
    for n in range(24):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        frame = pd.DataFrame(dict.fromkeys(("open", "high", "low", "close"), close), index=days)
        kept = frame.assign(volume=1.0).iloc[: -30 if n < stopped else None]
        known[Market(f"C{n:02}/USD", "crypto")] = CleanBars(kept, 0, {})
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    refresh(TerminalApi(), list(known), pacer, today=date(2026, 12, 2), known=known)
    if not marked:
        file = state / "bars" / "index.json"
        rows = [one | {"ended": ""} for one in json.loads(file.read_text())["markets"]]
        file.write_text(json.dumps({"markets": rows}))
    return panel_test(lambda panel: panel.close.pct_change(20), name="m", asset_class="crypto")


@pytest.mark.parametrize(
    ("stopped", "said"),
    [
        (3, "3 of these 24 markets stopped trading and are in it to their last day."),
        (1, "1 of these 24 markets stopped trading and is in it to its last day."),
    ],
)
def test_a_ranking_names_the_stopped_markets_that_are_in_it(
    state: Path, stopped: int, said: str
) -> None:
    sentence = f"{said} Names that left before the library began are absent."
    result = coins(state, stopped)
    assert sentence in result["text"].splitlines()[0]
    assert result["text"].count(sentence) == 1
    assert sentence in result["readings"]["alphaNotes"]
    assert ABSENT not in result["text"] + result["readings"]["alphaNotes"]


def test_the_sentence_on_stopped_markets_moves_no_figure(state: Path) -> None:
    said = coins(state, 3)["readings"]
    silent_result = coins(state, 3, marked=False)
    silent = silent_result["readings"]
    assert ABSENT in silent_result["text"].splitlines()[0]
    assert "stopped trading" not in silent_result["text"]
    names = ("IcMean", "TopReturnPerYearPct", "TopMinusAllPerYearPct", "AllPerYearPct", "Periods")
    for name in names:
        assert said[f"alphaPanel{name}"] == silent[f"alphaPanel{name}"]


def test_a_panel_that_ends_before_a_market_stopped_does_not_call_it_stopped(state: Path) -> None:
    coins(state, 3)
    panel = load_panel("crypto")
    early = replace(panel, open=panel.open[:300], close=panel.close[:300])
    result = panel_test(
        lambda part: part.close.pct_change(20), name="m", asset_class="crypto", panel=early
    )
    assert ABSENT in result["text"]
