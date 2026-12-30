"""The saved setups on the newest bar: rules worked out by hand on made-up bars."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.daily_scan import scan
from alpha_terminal.engine import state as engine_state
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.home import matches as module
from alpha_terminal.home import notify
from alpha_terminal.home.matches import SetupToday, read_matches
from alpha_terminal.home.matches_table import TABLE, matches_frame, write_matches_table
from alpha_terminal.home.tomorrow import tomorrow_lines
from alpha_terminal.ideas.saved import SavedIdeaError
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer, clean_daily_bars
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.notes import market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import load
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

FRIDAY = pd.Timestamp("2026-12-04")
SATURDAY, SUNDAY, MONDAY = (FRIDAY + pd.Timedelta(days=n) for n in (1, 2, 3))
UP = "def rule(df):\n    return df.close > df.close.shift(1)"
DOWN = "def rule(df):\n    return df.close < df.close.shift(1)"
BROKEN = "def rule(df):\n    raise ValueError('no such column')"


def bars_until(day: pd.Timestamp, count: int = 40, *, weekend: bool = False) -> pd.DataFrame:
    """Bars that rise by 1 a day; the last one is `day`."""
    held = sessions("2025-01-01", f"{day:%Y-%m-%d}")
    index = pd.date_range(end=day, periods=count) if weekend else held[-count:]
    close = 100.0 + np.arange(count)
    columns = {"open": close - 1, "high": close + 1, "low": close - 2, "close": close}
    return pd.DataFrame({**columns, "volume": 1.0}, index=index)


class Bars(TerminalApi):
    """The real app, with the bars and the class of a market answered here."""

    def __init__(self, bars: dict[str, pd.DataFrame | Exception]) -> None:
        super().__init__(client=TestClient(build_app(), base_url="http://127.0.0.1"))
        self.bars = bars

    def get(self, path: str, params=None, *, window: str | None = None):
        if path == "/api/candles":
            frame = self.bars[params["symbol"]]
            if isinstance(frame, Exception):
                raise frame
            rows = zip(frame.index, frame.to_numpy().tolist(), strict=True)
            return {"candles": [[day.timestamp(), *values] for day, values in rows]}
        return super().get(path, params, window=window)


@pytest.fixture(autouse=True)
def classes_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    known = {"BTC/USD": "crypto", "EUR/USD": "forex", "VIX": "volatility"}
    known |= dict.fromkeys(("SPX", "NDX", "NDX.IDX", "UK100"), "index")
    classes = lambda _api, symbol: known.get(symbol, "etf")  # noqa: E731
    monkeypatch.setattr(market, "classify", classes)
    monkeypatch.setattr(load, "classify", classes)


@pytest.fixture()
def save(state: Path) -> Callable[..., None]:
    """Put ideas in the owner's list as `save_idea` stores them, each newer than the last."""

    def put(*ideas: tuple[str, str, str], kind: str = "setup_lab") -> None:
        path = state / "saved-ideas.json"
        old = json.loads(path.read_text()) if path.exists() else []
        for name, symbol, code in ideas:
            number = len(old) + 1
            old.append(
                {
                    "id": f"saved-{number}",
                    "name": name,
                    "why": "",
                    "run": number,
                    "kind": kind,
                    "symbol": symbol,
                    "timeframe": "1d",
                    "code": code,
                    "saved_at": f"2026-11-{number:02}T00:00:00+00:00",
                }
            )
        state.mkdir(exist_ok=True)
        path.write_text(json.dumps(old))

    return put


def after(day: pd.Timestamp) -> datetime:
    """Half an hour into the day after `day`, when the daily scan of `day` runs."""
    return (day + pd.Timedelta(days=1, minutes=30)).to_pydatetime().replace(tzinfo=UTC)


def read(api: TerminalApi, day: pd.Timestamp = FRIDAY) -> list[SetupToday]:
    return read_matches(api, day, after(day))[0]


def count_calls(api: TerminalApi) -> list[str]:
    """The path of each call that is made from now on."""
    asked: list[str] = []
    real = api.get

    def counting(path: str, params=None, **more):
        asked.append(path)
        return real(path, params, **more)

    api.get = counting
    return asked


def test_a_match_no_match_and_an_error_are_plain_data(save) -> None:
    save(("Pullback", "SPY", UP), ("Falling", "SPY", DOWN), ("Broken", "BTC/USD", BROKEN))
    api = Bars({"SPY": bars_until(FRIDAY), "BTC/USD": bars_until(FRIDAY, weekend=True)})
    broken, falling, pullback = read(api)  # the newest idea first
    assert (pullback.id, pullback.name, pullback.symbol, pullback.run) == (
        "saved-1",
        "Pullback",
        "SPY",
        1,
    )
    assert (pullback.match, pullback.bar_day, pullback.stale, pullback.error) == (
        True,
        "2026-12-04",
        False,
        "",
    )
    assert (falling.match, falling.error) == (False, "")
    assert "no such column" in broken.error
    assert broken.match is False
    assert not ledger_path().exists()


def test_the_rule_sees_every_completed_bar_and_never_the_added_one(save) -> None:
    looks = (
        "def rule(df):\n"
        "    if len(df) != 40 or df.volume.iloc[-1] != 1.0:\n"
        "        raise ValueError(f'{len(df)} bars')\n"
        "    return pd.Series([False] * 39 + [True])"
    )
    save(("Looks", "SPY", looks))
    (one,) = read(Bars({"SPY": bars_until(FRIDAY)}))
    assert (one.match, one.error) == (True, "")


def test_a_later_bar_changes_nothing(save) -> None:
    save(("Up", "BTC/USD", UP), ("Down", "BTC/USD", DOWN))
    rising = bars_until(FRIDAY, weekend=True)
    longer = bars_until(SUNDAY, 42, weekend=True)
    assert longer.iloc[:40].equals(rising)
    longer.iloc[40:] = 1.0  # two days of a crash
    before = matches_frame(read(Bars({"BTC/USD": rising})))
    # The scan of Friday, run again on Monday, when the source has the later bars.
    again, _ = read_matches(Bars({"BTC/USD": longer}), FRIDAY, after(SUNDAY))
    pd.testing.assert_frame_equal(matches_frame(again), before)


@pytest.mark.parametrize(
    ("symbol", "day", "stale"),
    [
        ("SPY", FRIDAY, False),
        ("SPY", SATURDAY, False),
        ("SPY", SUNDAY, False),
        ("SPY", MONDAY, True),
        ("BTC/USD", FRIDAY, False),
        ("BTC/USD", SATURDAY, True),
    ],
)
def test_a_friday_bar_is_old_only_when_its_market_traded_since(
    save, symbol: str, day: pd.Timestamp, stale: bool
) -> None:
    save(("Up", symbol, UP))
    (one,) = read(Bars({symbol: bars_until(FRIDAY)}), day)
    assert (one.match, one.stale, one.bar_day) == (True, stale, "2026-12-04")


@pytest.mark.parametrize(
    ("symbol", "newest", "day", "stale"),
    [
        ("SPY", "2026-11-12", "2026-11-28", True),
        ("SPY", "2026-11-12", "2026-11-29", True),
        ("SPY", "2026-11-27", "2026-11-28", False),
        ("SPY", "2026-11-27", "2026-11-29", False),
        ("SPY", "2026-11-27", "2026-11-30", True),
        ("SPY", "2026-11-25", "2026-11-26", False),  # Thanksgiving
        ("SPY", "2026-11-25", "2026-11-27", True),  # a short day is a session
        ("SPY", "2026-12-24", "2026-12-25", False),
        ("SPY", "2026-12-24", "2026-12-26", False),
        ("SPY", "2026-12-24", "2026-12-27", False),
        ("SPY", "2035-12-31", "2036-01-01", True),  # after the calendar, each weekday counts
        ("EUR/USD", "2026-11-26", "2026-11-28", True),
        ("EUR/USD", "2026-11-27", "2026-11-29", False),
        ("BTC/USD", "2026-11-27", "2026-11-28", True),
        ("EUR/USD", "2026-12-24", "2026-12-25", False),
        ("EUR/USD", "2026-12-24", "2026-12-26", False),
        ("EUR/USD", "2026-12-24", "2026-12-27", False),
        ("EUR/USD", "2026-12-31", "2027-01-01", False),
        ("EUR/USD", "2026-12-31", "2027-01-04", True),
        ("EUR/USD", "2026-12-30", "2027-01-01", True),
        ("EUR/USD", "2027-01-01", "2027-01-01", False),  # it has a bar on the holiday
        ("BTC/USD", "2026-12-31", "2027-01-01", True),
    ],
)
def test_a_bar_is_old_when_it_is_from_before_the_last_day_its_market_traded(
    save, symbol: str, newest: str, day: str, stale: bool
) -> None:
    save(("Up", symbol, UP))
    bars = bars_until(pd.Timestamp(newest), weekend=symbol != "SPY")
    (one,) = read(Bars({symbol: bars}), pd.Timestamp(day))
    assert (one.match, one.stale, one.bar_day, one.error) == (True, stale, newest, "")


@pytest.mark.parametrize(
    ("symbol", "newest", "enter"),
    [
        ("SPY", "2026-11-25", "2026-11-27"),
        ("SPY", "2026-11-27", "2026-11-30"),
        ("SPY", "2026-12-24", "2026-12-28"),
        ("SPY", "2025-01-08", "2025-01-09"),  # closed at short notice: not known the day before
        ("SPY", "2035-12-31", "2036-01-01"),  # after the calendar, only the weekend is known
        ("BTC/USD", "2026-11-25", "2026-11-26"),
        ("BTC/USD", "2026-12-18", "2026-12-19"),
        ("EUR/USD", "2026-12-18", "2026-12-20"),  # a pair has a Sunday bar, an index has none
        ("EUR/USD", "2026-12-24", "2026-12-27"),
        ("EUR/USD", "2026-12-31", "2027-01-03"),
        ("SPX", "2026-12-18", "2026-12-21"),
        ("SPX", "2026-12-24", "2026-12-28"),
        ("SPX", "2026-12-31", "2027-01-04"),
    ],
)
def test_the_rule_enters_on_the_next_day_its_market_is_planned_to_trade(
    save, symbol: str, newest: str, enter: str
) -> None:
    save(("Up", symbol, UP))
    day = pd.Timestamp(newest)
    (one,) = read(Bars({symbol: bars_until(day, 5, weekend=symbol != "SPY")}), day)
    assert (one.bar_day, one.enter_day, one.error) == (newest, enter, "")


@pytest.mark.parametrize(
    ("symbol", "newest", "day", "stale", "enter"),
    [
        ("NDX", "2026-09-04", "2026-09-07", False, "2026-09-08"),  # Labor Day
        ("NDX", "2026-09-04", "2026-09-08", True, None),
        ("NDX.IDX", "2026-09-04", "2026-09-07", False, "2026-09-08"),
        ("VIX", "2026-09-04", "2026-09-07", False, "2026-09-08"),
        ("SPX", "2026-11-25", "2026-11-26", False, "2026-11-27"),  # Thanksgiving
        ("SPX", "2026-11-25", "2026-11-27", True, None),
        ("UK100", "2026-09-04", "2026-09-04", False, "2026-09-07"),  # London trades that day
        ("UK100", "2026-09-07", "2026-09-07", False, "2026-09-08"),
        ("EUR/USD", "2026-09-04", "2026-09-07", True, None),
    ],
)
def test_an_index_rests_when_the_us_exchanges_are_closed(
    save, symbol: str, newest: str, day: str, stale: bool, enter: str | None
) -> None:
    save(("Up", symbol, UP))
    bars = bars_until(pd.Timestamp(newest), weekend=True)
    (one,) = read(Bars({symbol: bars}), pd.Timestamp(day))
    assert (one.match, one.stale, one.bar_day, one.error) == (True, stale, newest, "")
    if enter is not None:
        assert one.enter_day == enter


def test_the_library_is_read_before_the_terminal_is_asked(
    save, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(("Up", "SPY", UP))
    frame = bars_until(FRIDAY).reset_index(names="ts")
    frame["ts"] = frame["ts"].astype("datetime64[s]").astype("int64")
    monkeypatch.setattr(module, "stored_bars", lambda _symbol: frame)
    held = [{"symbol": "SPY", "asset_class": "etf"}]
    for reader in (module, market):
        monkeypatch.setattr(reader, "rows_or_copy", lambda: (held, False))
    monkeypatch.setattr(market, "classify", lambda *_a: pytest.fail("asked for a known class"))
    (one,) = read(Bars({}))
    assert (one.match, one.error) == (True, "")


TUESDAY, WEDNESDAY = pd.Timestamp("2026-09-08"), pd.Timestamp("2026-09-09")


@pytest.fixture()
def one_behind(state: Path) -> Bars:
    """A bars library whose stock AAA ends on Tuesday, because Wednesday's refresh was refused."""
    api = Bars({"AAA": bars_until(TUESDAY)})
    refresh(api, [Market("AAA", "stock")], Pacer(), today=WEDNESDAY.date())
    return api


def test_a_market_the_refresh_missed_is_asked_once_more(save, one_behind: Bars) -> None:
    save(("Up", "AAA", UP), ("Also up", "AAA", UP), ("Down", "AAA", DOWN))
    fall = bars_until(WEDNESDAY)
    fall.loc[WEDNESDAY, "close"] = 1.0  # only the bar the library lacks makes `Down` true
    one_behind.bars["AAA"] = fall
    asked = count_calls(one_behind)
    found = read(one_behind, WEDNESDAY)
    assert [(one.name, one.match) for one in found] == [
        ("Down", True),
        ("Also up", False),
        ("Up", False),
    ]
    assert {(one.bar_day, one.stale, one.error) for one in found} == {("2026-09-09", False, "")}
    assert asked.count("/api/candles") == 1


def test_a_market_that_is_refused_again_could_not_be_read(save, one_behind: Bars) -> None:
    save(("Up", "AAA", UP), ("Down", "AAA", DOWN))
    one_behind.bars["AAA"] = TerminalApiError("The source refused.", 502)
    asked = count_calls(one_behind)
    found = read(one_behind, WEDNESDAY)
    assert ["The source refused" in one.error for one in found] == [True, True]
    assert matches_frame(found)["matches"].tolist() == [-1.0, -1.0]
    assert asked.count("/api/candles") == 1


def test_a_market_that_has_no_newer_bar_is_old_and_no_error(save, one_behind: Bars) -> None:
    save(("Up", "AAA", UP))
    (one,) = read(one_behind, WEDNESDAY)
    assert (one.match, one.stale, one.bar_day, one.error) == (True, True, "2026-09-08", "")


def test_what_cannot_be_read_is_one_line_and_the_others_go_on(save) -> None:
    save(
        ("Good", "SPY", UP),
        ("Not a rule", "SPY", "x = 1"),
        ("Wrong size", "SPY", "rule = lambda df: [True]"),
        ("Stops", "SPY", "def rule(df):\n    raise SystemExit"),
        ("No bars", "QQQ", UP),
    )
    api = Bars({"SPY": bars_until(FRIDAY), "QQQ": bars_until(FRIDAY).iloc[:0]})
    errors = {one.name: one.error for one in read(api)}
    assert errors["Good"] == ""
    assert errors["Not a rule"] == "NameError: name 'rule' is not defined (line 4)"
    assert errors["Wrong size"] == "IndexError: list index out of range (line 5)"
    assert errors["Stops"]
    assert "QQQ" in errors["No bars"]
    assert all("\n" not in text for text in errors.values())


def test_every_setup_with_a_rule_is_run_and_the_oldest_can_match(save) -> None:
    save(("Script", "SPY", "trades = []"), kind="run")
    save(("Empty", "SPY", ""))
    save(*[(f"Idea {n}", "SPY", UP if n < 3 else DOWN) for n in range(22)])
    found, left_out = read_matches(Bars({"SPY": bars_until(FRIDAY)}), FRIDAY, after(FRIDAY))
    assert (len(found), left_out) == (22, 0)
    assert [one.name for one in found if one.match] == ["Idea 2", "Idea 1", "Idea 0"]
    assert matches_frame(found)["ideas"].tolist() == [22] * 22


@pytest.mark.parametrize("held", [True, False], ids=["with bars", "without bars"])
def test_setups_on_one_market_cost_one_call_for_its_bars(save, held: bool) -> None:
    save(*[(f"Idea {n}", "SPY", UP) for n in range(5)])
    frame = bars_until(FRIDAY)
    api = Bars({"SPY": frame if held else frame.iloc[:0]})
    asked = count_calls(api)
    found = read(api)
    assert asked.count("/api/candles") == 1
    assert [(one.match, one.error == "") for one in found] == [(held, held)] * 5


def test_a_rule_that_changes_its_bars_changes_nothing_for_the_next_one(save) -> None:
    crash = "df.loc[:, 'close'] = -df['close']\n"
    save(("Second", "SPY", UP), ("First", "SPY", crash + DOWN))
    assert [one.match for one in read(Bars({"SPY": bars_until(FRIDAY)}))] == [True, True]


def test_a_scan_that_runs_out_of_time_counts_the_setups_it_did_not_reach(
    save, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(*[(f"Idea {n}", "SPY", UP) for n in range(5)])
    ticks = itertools.count()  # each look at the clock is one second later
    monkeypatch.setattr(module, "monotonic", lambda: next(ticks))
    api = Bars({"SPY": bars_until(FRIDAY)})
    found, left_out = read_matches(api, FRIDAY, after(FRIDAY), seconds=3)
    assert ([one.name for one in found], left_out) == (["Idea 4", "Idea 3"], 3)


def test_a_damaged_list_of_ideas_is_said(state: Path) -> None:
    state.mkdir()
    (state / "saved-ideas.json").write_text("not json")
    with pytest.raises(SavedIdeaError):
        read(Bars({}))


# --- the table ----------------------------------------------------------------------------------


def marked(row: dict) -> set[str]:
    return {name for name, value in row.items() if name[:2] in ("n_", "m_") and value == 1}


def test_the_table_keeps_names_and_markets_as_columns_matches_first() -> None:
    one = SetupToday("a", "Broken", "SPY", 1, error="no")
    two = SetupToday("b", "Quiet", "BTC/USD", 2, "2026-12-04")
    three = SetupToday("c", "Pullback", "SPY", 3, "2026-12-01", match=True, stale=True)
    four = SetupToday("d", "pull-back", "SPY", 4, "2026-12-04", match=True)
    api = Bars({})
    receipt = write_matches_table(api, [one, two, three, four])
    assert receipt.name == TABLE == "alpha_matches"
    rows = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert [row["ideas"] for row in rows] == [4] * 4
    assert [row["matches"] for row in rows] == [1, 1, 0, -1]
    assert [row["stale"] for row in rows] == [0, 1, 0, 0]
    assert rows[0]["bar_day"] == pd.Timestamp("2026-12-04").timestamp()
    assert rows[3]["bar_day"] is None
    assert [marked(row) for row in rows] == [
        {"n_1_pull_back", "m_spy"},
        {"n_2_pullback", "m_spy"},
        {"n_3_quiet", "m_btc_usd"},
        {"n_4_broken", "m_spy"},
    ]


def test_a_name_the_library_cannot_spell_keeps_its_number() -> None:
    api = Bars({})
    write_matches_table(api, [SetupToday("a", "突破", "SPY", 1, "2026-12-04", match=True)])
    (row,) = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert marked(row) == {"n_1", "m_spy"}


def test_no_saved_setup_is_one_row_that_takes_the_place_of_the_old_one() -> None:
    api = Bars({})
    write_matches_table(api, [SetupToday("a", "Up", "SPY", 1, "2026-12-04", match=True)])
    write_matches_table(api, [])
    (row,) = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert {name: value for name, value in row.items() if name != "time"} == {"ideas": 0}


def test_the_table_says_how_many_setups_were_not_looked_at() -> None:
    api = Bars({})
    up = SetupToday("a", "Up", "SPY", 1, "2026-12-04", match=True)
    for left_out, stored in ((2, 2), (0, None)):
        write_matches_table(api, [up], left_out)
        (row,) = api.get(f"/api/data/{TABLE}/rows")["rows"]
        assert (row["ideas"], row.get("left_out")) == (1, stored)


# --- the scan -----------------------------------------------------------------------------------


@pytest.fixture()
def run_scan(monkeypatch: pytest.MonkeyPatch) -> Callable:
    raw = bars_until(FRIDAY, 320)
    cleaned = {Market("SPY", "etf"): clean_daily_bars(raw, "etf", after(FRIDAY))}
    monkeypatch.setattr(scan_module, "_read_bars", lambda *_a: (cleaned, []))
    return lambda api, **more: scan(api, now=after(FRIDAY), **more)


def test_a_scan_runs_each_rule_once_and_leaves_the_ledger_as_it_was(
    save, run_scan, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(("Pullback", "SPY", UP), ("Falling", "SPY", DOWN), ("Broken", "SPY", BROKEN))
    inner: list[str] = []
    real = AlphaEngine.run

    def counting(self, script, *args, **options):
        inner.append(engine_state.current().kind)
        return real(self, script, *args, **options)

    monkeypatch.setattr(AlphaEngine, "run", counting)
    api = Bars({"SPY": bars_until(FRIDAY, 320)})
    report = run_scan(api)
    # The first scan also runs the lessons, on made-up prices; they are no rule of the owner's.
    assert [kind for kind in inner if kind != "lesson"] == ["brief"] * 3
    assert not ledger_path().exists()
    assert not [note for note in report.unwritten if "atches" in note]
    rows = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert [(row["matches"], marked(row)) for row in rows] == [
        (1, {"n_1_pullback", "m_spy"}),
        (0, {"n_2_falling", "m_spy"}),
        (-1, {"n_3_broken", "m_spy"}),
    ]
    # The brief words the same answers, as it does when it runs the rules itself.
    lines = tomorrow_lines(api, after(FRIDAY))
    said = [b["text"] for b in api.get(f"/api/notebooks/{report.brief_id}")["blocks"]]
    assert lines[1].startswith("Pullback matches on SPY on the bar of ")
    assert said[-len(lines) - 1 : -1] == lines


def test_home_and_the_notification_get_the_count_of_a_scan_that_stopped(
    run_scan, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = SetupToday("a", "Up", "SPY", 1, "2026-12-04", match=True)
    monkeypatch.setattr(scan_module, "read_matches", lambda *_a: ([up], 2))
    sent: list[str] = []
    monkeypatch.setattr(notify, "_send", lambda text: sent.append(text) or "")
    api = Bars({})
    run_scan(api, notify=True)
    (row,) = api.get(f"/api/data/{TABLE}/rows")["rows"]
    assert row["left_out"] == 2
    assert sent == ["Up matches on SPY. 2 saved setups were not looked at."]


def test_a_scan_goes_on_when_the_ideas_cannot_be_read(state: Path, run_scan) -> None:
    state.mkdir()
    (state / "saved-ideas.json").write_text("not json")
    report = run_scan(Bars({}))
    (note,) = [note for note in report.unwritten if note.startswith("Saved setups: ")]
    assert "saved-ideas.json" in note
    assert report.brief_id
