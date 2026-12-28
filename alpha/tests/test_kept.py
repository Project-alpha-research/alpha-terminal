"""The daily copy of LSE's screener: what a scan keeps, and what two calls read back.

The real app answers the scan, except for the bars and the screener, so nothing uses the network.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.daily_scan import ScanReport, scan
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.kept import kept_on, kept_since
from alpha_terminal.kept.store import keep_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

STARTED = datetime(2026, 12, 9, 0, 25, tzinfo=UTC)
RECEIVED = datetime(2026, 12, 9, 0, 30, tzinfo=UTC)
COLUMNS = [
    {"col": "symbol", "label": "Symbol", "group": "id", "fmt": "text"},
    {"col": "opt_atm_iv", "label": "ATM volatility", "group": "options", "fmt": "num"},
    {"col": "opt_iv_rank", "label": "Volatility rank", "group": "options", "fmt": "num"},
]
BARS = [
    [day.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0]
    for day in pd.bdate_range(end="2026-12-08", periods=300)
]


def row(symbol: str, **fields: object) -> dict:
    empty = {"asset_class": "etf", "exchange": "LSE", "price": 10.0, "avg_volume_20d": 1e6}
    return {"symbol": symbol, **empty, "opt_atm_iv": None, "opt_volume": None, **fields}


def answer(*rows: dict) -> dict:
    return {"as_of": "2026-12-09T00:29:00Z", "columns": COLUMNS, "count": len(rows), "data": rows}


US = {"asset_class": "stock", "exchange": "NASDAQ"}
NINE_ROWS = answer(
    row("SPY"),
    row("ZZA", **US),
    row("ZZB", **US),
    row("OPT1", opt_atm_iv=0.4),
    row("OPT2", opt_volume=12),
    row("NO1"),
    row("NO2", opt_atm_iv=float("nan")),
    row("NO3", opt_volume="many"),
    row("NO4", opt_volume=True),
)


class Recorder(TerminalApi):
    """The real app, with the bars and the screener answered here."""

    def __init__(self, screener: dict | TerminalApiError) -> None:
        super().__init__(client=TestClient(build_app(), base_url="http://127.0.0.1"))
        self.screener = screener
        self.asked: list[str] = []

    def get(self, path: str, params=None, **more):
        self.asked.append(path)
        if path == "/api/candles":
            return {"candles": BARS}
        if path != "/api/screener":
            return super().get(path, params, **more)
        if isinstance(self.screener, TerminalApiError):
            raise self.screener
        return json.loads(json.dumps(self.screener))


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(path))
    return path


@pytest.fixture()
def run_scan(state: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., ScanReport]:
    """One scan whose screener answer comes at `received`, minutes after the scan started."""

    def run(api: TerminalApi, received: datetime = RECEIVED) -> ScanReport:
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return received

        monkeypatch.setattr(scan_module, "datetime", Clock)
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        return scan(api, now=STARTED, state=state, pacer=pacer, library=True)

    return run


def keep(day: int, *rows: dict) -> list[str]:
    """Keep these rows at 00:30 UTC on a day of December 2026."""
    return keep_rows(answer(*rows), [Market("NVDA", "stock")], RECEIVED.replace(day=day))


def day_file(state: Path, day: str = "2026-12-09") -> Path:
    return state / "kept" / "screener" / f"{day}.parquet"


def test_a_scan_keeps_the_research_list_and_the_names_with_options(run_scan, state: Path) -> None:
    api = Recorder(NINE_ROWS)

    report = run_scan(api)

    kept = pd.read_parquet(day_file(state))
    assert list(kept["symbol"]) == ["SPY", "ZZA", "ZZB", "OPT1", "OPT2"]
    assert set(kept["received_at"]) == {pd.Timestamp(RECEIVED)}
    assert set(kept["as_of"]) == {"2026-12-09T00:29:00Z"}
    assert api.asked.count("/api/screener") == 1
    assert {"ZZA", "ZZB"} <= set(report.library.written)
    assert json.loads((day_file(state).parent / "columns.json").read_text()) == COLUMNS

    before = day_file(state).read_bytes()
    api.screener = answer(row("SPY", opt_atm_iv=0.9))
    run_scan(api, RECEIVED + timedelta(hours=9))
    assert day_file(state).read_bytes() == before


def test_a_failed_screener_is_one_note_and_the_library_is_filled(run_scan, state: Path) -> None:
    report = run_scan(Recorder(TerminalApiError("no key", 409)))

    (note,) = [n for n in report.unwritten if "screener" in n.lower()]
    assert "the stocks are those already held" in note
    assert "Nothing was kept" in note
    assert len(report.library.written) == report.markets + 21 + 144  # funds, LSE's catalogue
    assert not (state / "kept").exists()


def test_a_failed_catalogue_is_one_note_and_the_rest_is_filled(run_scan, state: Path) -> None:
    class NoCatalogue(Recorder):
        def get(self, path: str, params=None, **more):
            if (params or {}).get("all_current"):
                raise TerminalApiError("search failed", 502)
            return super().get(path, params, **more)

    report = run_scan(NoCatalogue(NINE_ROWS))

    (note,) = [n for n in report.unwritten if "catalogue" in n]
    assert "search failed" in note
    assert "XLI" in report.library.written
    assert "EUR/USD" not in report.library.written
    assert day_file(state).exists()


def test_a_copy_that_cannot_be_written_is_one_note(run_scan, state: Path) -> None:
    state.mkdir()
    (state / "kept").write_text("a file where the folder belongs")

    report = run_scan(Recorder(NINE_ROWS))

    (note,) = [n for n in report.unwritten if "screener" in n.lower()]
    assert "2026-12-09" in note and "could not be written" in note
    assert "ZZA" in report.library.written


def test_texts_are_cut_and_the_columns_of_two_days_are_the_same(state: Path) -> None:
    keep(9, row("NVDA", sector="x" * 200, mixed=1.5, latest_headline="h"), row("O", opt_volume=1))
    keep(
        10,
        row("NVDA", sector="Chips", mixed="n/a", latest_headline="h"),
        row("O", opt_volume=1, mixed=2),
        row("NVDA", sector="second"),
    )

    first, second = (pd.read_parquet(day_file(state, f"2026-12-{d}")) for d in ("09", "10"))
    assert first["sector"][0] == "x" * 80
    assert list(first.columns) == list(second.columns)
    assert "latest_headline" not in first
    assert list(second["symbol"]) == ["NVDA", "O"]
    assert second["sector"][0] == "Chips"
    assert list(second["mixed"]) == ["n/a", "2"]


def test_an_empty_answer_and_a_large_day_are_said(state: Path, monkeypatch) -> None:
    (note,) = keep(9)
    assert "nothing was kept" in note
    assert not day_file(state).exists()

    monkeypatch.setattr("alpha_terminal.kept.store.LARGE_DAY_BYTES", 100)
    (note,) = keep(9, row("NVDA"))
    assert "MB" in note
    assert day_file(state).exists()


def test_the_reading_gives_first_newest_lowest_highest_and_change(state: Path) -> None:
    assert "No screener copy is kept yet" in kept_since("NVDA")
    # The 9th is a Wednesday, so Friday the 11th has no row.
    for day, value in ((9, 0.40), (10, 0.50), (14, 0.44)):
        keep(day, row("NVDA", opt_atm_iv=value, sector="Chips"))

    text = kept_since("NVDA", ["opt_atm_iv", "sector"])

    assert "2026-12-09 to 2026-12-14, 3 days" in text
    assert "1 weekday between them has no row" in text
    assert (
        "ATM volatility (opt_atm_iv): first 0.40 on 2026-12-09, newest 0.44 on 2026-12-14, "
        "lowest 0.40, highest 0.50, change +0.04." in text
    )
    assert "sector: first Chips on 2026-12-09, newest Chips on 2026-12-14." in text
    assert text.endswith(
        "Kept since 2026-12-09. Nothing exists before it, "
        "so a test on this data can only begin there."
    )
    assert "opt_atm_iv" in kept_since("NVDA")


def test_an_unknown_name_is_one_sentence_with_the_nearest_names(state: Path) -> None:
    keep(9, row("NVDA", opt_iv_rank=50.0))

    assert kept_since("NVDAA") == "No row is kept for NVDAA. The nearest names: NVDA."
    assert "opt_iv_rank" in kept_since("NVDA", ["opt_iv_rnk"])
    with pytest.raises(ValueError, match="The nearest names: NVDA"):
        kept_on(pd.DataFrame({"ts": [0]}), "NVDAA", ["opt_iv_rank"])


def test_a_long_reading_stays_short(state: Path) -> None:
    wide = {f"a_column_with_quite_a_long_name_{i:02}": "w" * 200 for i in range(40)}
    for day in range(1, 31):
        keep(day, row("NVDA", **wide))

    text = kept_since("NVDA", list(wide))

    assert len(text) < 3000
    assert "34 more columns are not shown" in text
    assert "2026-12-19: " in text and "2026-12-18: " not in text


def test_a_damaged_day_is_named_and_the_others_are_read(state: Path) -> None:
    keep(9, row("NVDA", opt_atm_iv=0.4))
    keep(10, row("NVDA", opt_atm_iv=0.5))
    day_file(state, "2026-12-10").write_bytes(b"not parquet")

    text = kept_since("NVDA", "opt_atm_iv")

    assert "newest 0.40" in text
    assert "1 day file cannot be read (2026-12-10)" in text
    bars = kept_on(pd.DataFrame({"ts": daily("2026-12-08", 4)}), "NVDA", "opt_atm_iv")
    assert "2026-12-10" in bars.attrs["note"]


def daily(first: str, count: int) -> list[int]:
    return [int(day.timestamp()) for day in pd.date_range(first, periods=count)]


def test_a_value_is_on_a_bar_only_when_the_bar_ended_after_it_came(state: Path) -> None:
    keep(9, row("NVDA", opt_atm_iv=0.4))
    bars = pd.DataFrame({"ts": daily("2026-12-07", 11), "close": 1.0})

    values = kept_on(bars, "NVDA", ["opt_atm_iv"])["opt_atm_iv"]

    # Bars of 7 and 8 December, then 9 to 14, then 15 to 17.
    assert values.isna().tolist() == [True] * 2 + [False] * 6 + [True] * 3
    assert set(values.dropna()) == {0.4}
    assert list(bars.columns) == ["ts", "close"]


def test_a_day_added_later_changes_no_earlier_bar(state: Path) -> None:
    bars = pd.DataFrame({"ts": daily("2026-12-07", 11)})
    keep(9, row("NVDA", opt_atm_iv=0.4))
    before = kept_on(bars, "NVDA", ["opt_atm_iv"])["opt_atm_iv"]
    keep(12, row("NVDA", opt_atm_iv=0.9))

    after = kept_on(bars, "NVDA", ["opt_atm_iv"])["opt_atm_iv"]

    # The 12th at 00:30 is first known at the close of the bar of the 12th, the sixth here.
    pd.testing.assert_series_equal(before[:5], after[:5])
    assert after[5:].tolist() == [0.9] * 6
    # Bars added later do not move the earlier ones, also over a weekend gap.
    cut = kept_on(bars[:6], "NVDA", ["opt_atm_iv"])["opt_atm_iv"]
    pd.testing.assert_series_equal(cut, after[:6])


def test_a_kept_column_does_not_replace_a_price_column(state: Path) -> None:
    keep(9, row("NVDA", volume=5.0))
    with pytest.raises(ValueError, match="already have a column volume"):
        kept_on(pd.DataFrame({"ts": [0], "volume": [1.0]}), "NVDA", ["volume"])


def keep_on(day: datetime, value: float) -> None:
    keep_rows(answer(row("NVDA", opt_atm_iv=value)), [Market("NVDA", "stock")], day)


def test_a_month_ends_where_the_next_one_starts(state: Path) -> None:
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    bars = pd.DataFrame({"ts": [int(day.timestamp()) for day in months]})
    keep_on(datetime(2024, 2, 20, tzinfo=UTC), 0.4)
    before = kept_on(bars, "NVDA", "opt_atm_iv")["opt_atm_iv"]
    keep_on(datetime(2024, 3, 2, tzinfo=UTC), 0.9)
    after = kept_on(bars, "NVDA", "opt_atm_iv")["opt_atm_iv"]
    assert after[1:3].tolist() == [0.4, 0.9]
    assert after[1] == before[1]


def test_one_bar_alone_holds_only_what_came_before_its_start(state: Path) -> None:
    keep(9, row("NVDA", opt_atm_iv=0.4))
    for first, value in (("2026-12-09", None), ("2026-12-10", 0.4)):
        got = kept_on(pd.DataFrame({"ts": daily(first, 1)}), "NVDA", "opt_atm_iv")["opt_atm_iv"]
        assert got.dropna().tolist() == ([] if value is None else [value])
