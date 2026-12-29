"""Outside data on bars, only from the moment it was known. Every file here is made up."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.context import known_names, known_on
from alpha_terminal.context.sources import find_series, read_series
from alpha_terminal.local_data import LocalDataError


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "main" / "context"


def store(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))


def fred(folder: Path, name: str, rows: list[tuple[str, float | None, str]]) -> None:
    table = pd.DataFrame(rows, columns=["obs_date", "value", "known_from"])
    for column in ("obs_date", "known_from"):
        table[column] = pd.to_datetime(table[column]).dt.date
    store(folder / "fred" / f"{name}.parquet", table.assign(series_id=name, known_until=None))


def bars(first: str, last: str, freq: str = "B") -> pd.DataFrame:
    days = pd.date_range(first, last, freq=freq)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, "close": 100.0})


def by_day(df: pd.DataFrame, name: str) -> dict[str, float]:
    days = pd.to_datetime(df["ts"], unit="s").dt.strftime("%Y-%m-%d")
    return dict(zip(days, df[name], strict=True))


JOBS = [
    ("2020-01-01", 100.0, "2020-02-07"),
    ("2020-01-01", 90.0, "2020-03-06"),
    ("2020-02-01", 110.0, "2020-03-06"),
    ("2020-02-01", 112.0, "2020-03-20"),
]


def test_a_corrected_number_is_not_seen_before_its_day(folder: Path) -> None:
    fred(folder, "PAYEMS", JOBS)
    got = known_on(bars("2020-02-03", "2020-03-31"), ["PAYEMS", "PAYEMS_change"])
    jobs, change = by_day(got, "PAYEMS"), by_day(got, "PAYEMS_change")
    assert np.isnan(jobs["2020-02-06"])
    assert [jobs[d] for d in ("2020-02-07", "2020-03-05", "2020-03-06")] == [100.0, 100.0, 110.0]
    assert [jobs[d] for d in ("2020-03-19", "2020-03-20")] == [110.0, 112.0]
    # Against the corrected January (90), as it stood that day, and not against the first 100.
    assert [change[d] for d in ("2020-03-06", "2020-03-20")] == [20.0, 22.0]
    assert np.isnan(change["2020-03-05"])


def test_later_rows_change_nothing_earlier(folder: Path) -> None:
    fred(folder, "PAYEMS", JOBS[:1])
    df = bars("2020-02-03", "2020-03-05")
    before = known_on(df, ["PAYEMS"])
    fred(folder, "PAYEMS", JOBS)
    pd.testing.assert_frame_equal(known_on(df, ["PAYEMS"]), before)


def test_an_old_value_is_empty_and_never_carried_on(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-02", 14.0, "2024-01-03"), ("2024-01-03", None, "2024-01-04")])
    vix = by_day(known_on(bars("2024-01-02", "2024-01-15"), ["VIXCLS"]), "VIXCLS")
    assert np.isnan(vix["2024-01-02"])
    assert vix["2024-01-03"] == vix["2024-01-12"] == 14.0  # 10 days old on the 12th
    assert np.isnan(vix["2024-01-15"])


def test_a_daily_number_is_never_there_on_its_own_day(folder: Path) -> None:
    rows = [("2024-01-02", 3.4, "2024-01-02"), ("2024-01-03", 3.5, "2024-01-02")]
    fred(folder, "BAMLH0A0HYM2", rows)
    spread = by_day(known_on(bars("2024-01-02", "2024-01-04"), ["BAMLH0A0HYM2"]), "BAMLH0A0HYM2")
    assert np.isnan(spread["2024-01-02"])
    assert [spread[d] for d in ("2024-01-03", "2024-01-04")] == [3.4, 3.5]


def test_a_recession_counts_from_the_day_it_was_announced(folder: Path) -> None:
    got = by_day(known_on(bars("2020-02-03", "2021-07-30"), ["recession"]), "recession")
    days = ("2020-06-05", "2020-06-08", "2021-07-16", "2021-07-19")
    assert [got[d] for d in days] == [0.0, 1.0, 1.0, 0.0]


def settle(folder: Path, rates: list[float]) -> None:
    at = pd.date_range("2024-01-01 08:00", periods=len(rates), freq="8h", tz="UTC")
    table = pd.DataFrame({"symbol": "BTCUSDT", "funding_time": at, "funding_rate": rates})
    table = table.assign(interval_hours=8, known_from=at)
    store(folder / "bybit" / "linear" / "funding" / "BTCUSDT.parquet", table)


def test_funding_is_there_from_the_second_it_settles(folder: Path) -> None:
    settle(folder, [0.0001, 0.0002, 0.0003, 0.0004, 0.0005])  # the last on 2 January, 16:00
    minutes = bars("2024-01-02 15:57", "2024-01-02 16:00", "min")
    got = known_on(minutes, ["funding"], symbol="BTC/USD")["funding"]
    # Bars that end at 15:58, 15:59, 16:00 and 16:01: 0.02 + 0.03 + 0.04, then 0.03 + 0.04 + 0.05.
    assert got.tolist() == pytest.approx([0.09, 0.09, 0.12, 0.12])


def test_a_days_funding_is_its_three_settlements(folder: Path) -> None:
    settle(folder, [0.0001, 0.0002, 0.0003])
    day = known_on(bars("2023-12-31", "2024-01-04", "D"), ["funding"], symbol="BTC/USD")["funding"]
    assert np.isnan(day[0])
    # The last settlement is at 00:00 on 2 January, the end of the bar of 1 January.
    assert day[1] == pytest.approx(0.06)
    assert day[3] == day[1]  # one day old when the bar of 3 January starts: the limit
    assert np.isnan(day[4])


def test_a_day_with_a_missing_settlement_is_empty(folder: Path) -> None:
    settle(folder, [0.0001, 0.0002])
    got = known_on(bars("2024-01-01", "2024-01-01"), ["funding"], symbol="BTC/USD")["funding"]
    assert got.isna().all()


def positions(folder: Path, basis: str, count: int = 1) -> None:
    tuesday = pd.date_range("2024-01-02", periods=count, freq="7D")
    known = (tuesday + pd.Timedelta(days=3, hours=20, minutes=30)).tz_localize("UTC")
    table = pd.DataFrame({"report_date": tuesday.date, "known_from": known, "known_basis": basis})
    table["open_interest"] = 200
    table["noncomm_long"] = [100 + i for i in range(count)]
    table["noncomm_short"] = 50
    store(folder / "cftc" / "cot" / "088691.parquet", table)


@pytest.mark.parametrize(("basis", "first"), [("stamp", "2024-01-05"), ("rule", "2024-01-08")])
def test_tuesdays_report_comes_with_its_release(folder: Path, basis: str, first: str) -> None:
    positions(folder, basis)
    got = known_on(bars("2024-01-02", "2024-01-31"), ["gold_speculators"])
    have = {day: value for day, value in by_day(got, "gold_speculators").items() if value == value}
    assert min(have) == first
    assert max(have) == "2024-01-19"  # 17 days after the Tuesday it speaks of
    assert set(have.values()) == {25.0}


def test_crowding_needs_three_years_of_reports(folder: Path) -> None:
    positions(folder, "stamp", count=156)
    got = known_on(bars("2024-01-02", "2026-12-31"), ["gold_crowding"])["gold_crowding"].dropna()
    assert got.unique().tolist() == [100.0]  # each report is higher than all before it
    assert len(got) <= 13  # the 156th report only, until it is too old


def test_the_frame_and_the_sentences(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-02", 14.0, "2024-01-03")])
    df = bars("2024-01-02", "2024-01-04")
    df.attrs["note"] = "kept"
    got = known_on(df, ["VIXCLS"])
    assert list(df) == ["ts", "close"]
    assert got.attrs["note"] == "kept"
    assert got.attrs["known"] == [
        "VIXCLS: VIX; on 2 of 3 bars, 2024-01-03 to 2024-01-04. The number on a bar is usually of "
        "1 day earlier. The newest number is of 2024-01-02; 1 later bar repeats it."
    ]
    with pytest.raises(LocalDataError, match=r"^No outside series named vixen\. Near it: "):
        known_on(df, ["vixen"])
    with pytest.raises(LocalDataError, match="^funding needs the coin"):
        known_on(df, ["funding"])
    with pytest.raises(LocalDataError, match="This computer has no file"):
        known_on(df, ["DFF"])
    assert len(known_names()) == 44


def test_a_month_ends_where_the_next_one_starts(folder: Path) -> None:
    months = bars("2024-01-01", "2024-12-01", "MS")
    rows = [("2024-01-31", 1.0, "2024-02-20"), ("2024-02-29", 2.0, "2024-03-02")]
    fred(folder, "PAYEMS", rows[:1])
    before = by_day(known_on(months, ["PAYEMS"]), "PAYEMS")
    fred(folder, "PAYEMS", rows)
    after = by_day(known_on(months, ["PAYEMS"]), "PAYEMS")
    assert (after["2024-02-01"], after["2024-03-01"]) == (1.0, 2.0)
    assert after["2024-02-01"] == before["2024-02-01"]


def test_one_bar_alone_is_read_as_a_day(folder: Path) -> None:
    rows = [("2024-01-02", 14.0, "2024-01-03"), ("2024-01-03", 15.0, "2024-01-04")]
    fred(folder, "VIXCLS", rows)
    alone = known_on(bars("2024-01-03", "2024-01-03"), ["VIXCLS"])["VIXCLS"]
    assert alone.tolist() == [14.0]  # it came during that day, after the bar's start


def test_a_symbol_cannot_leave_the_data_folder(folder: Path, tmp_path: Path) -> None:
    day = pd.Timestamp("2024-01-02")
    row = {"trade_date": day, "known_from": day, "short_volume": 1.0, "total_volume": 2.0}
    store(tmp_path / "X.parquet", pd.DataFrame([row]))
    (folder / "finra" / "short_volume").mkdir(parents=True)
    # Two steps up is still inside the data folder, where no such file is.
    with pytest.raises(LocalDataError, match=r"^There is no short_volume of \.\./\.\./x on this"):
        read_series("short_volume", "../../x")
    with pytest.raises(LocalDataError, match=r"is outside the data folder .*, so it is not opened"):
        read_series("short_volume", "../../../../../x")


def told(df: pd.DataFrame, name: str, symbol: str | None = None) -> str:
    return known_on(df, [name], symbol).attrs["known"][0]


def test_the_sentence_says_where_the_numbers_end(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-02", 14.0, "2024-01-03")])
    df = bars("2024-01-02", "2024-01-15", "D")
    have = known_on(df, ["VIXCLS"])["VIXCLS"].notna()
    assert have.tolist() == [False] + [True] * 10 + [False] * 3
    assert told(df, "VIXCLS") == (
        "VIXCLS: VIX; on 10 of 14 bars, 2024-01-03 to 2024-01-12. The number on a bar is usually "
        "of 5 days earlier. The newest number is of 2024-01-02; 9 later bars repeat it and the "
        "last 3 bars have none."
    )
    assert told(df[:12], "VIXCLS").endswith("repeat it and the last bar has none.")
    assert told(df[:2], "VIXCLS").endswith("The newest number is of 2024-01-02.")
    assert told(df[:1], "VIXCLS") == "VIXCLS: VIX; no value on these bars."


def test_a_number_for_each_day_is_of_one_day_earlier(folder: Path) -> None:
    days = pd.date_range("2024-01-01", "2024-01-14").strftime("%Y-%m-%d").tolist()
    rows = list(zip(days[:-1], np.arange(13.0), days[1:], strict=True))
    fred(folder, "VIXCLS", rows)
    text = told(bars(days[0], days[-1], "D"), "VIXCLS")
    assert "The number on a bar is usually of 1 day earlier." in text
    assert text.endswith("The newest number is of 2024-01-13.")
    # One bar holds a number of 1 day before and one a number of 2 days before: the lower counts.
    assert "usually of 1 day earlier" in told(bars("2024-01-14", "2024-01-15", "D"), "VIXCLS")


def test_a_corrected_number_is_not_counted_as_repeated(folder: Path) -> None:
    fred(folder, "PAYEMS", JOBS)
    text = told(bars("2020-03-19", "2020-03-23"), "PAYEMS")
    assert text.endswith("The newest number is of 2020-02-01; 1 later bar repeats it.")


def test_numbers_of_the_bars_own_day_are_not_called_earlier(folder: Path) -> None:
    settle(folder, [0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006])
    for df in (bars("2024-01-01", "2024-01-02", "D"), bars("2024-01-02", "2024-01-02 09:00", "h")):
        text = told(df, "funding", "BTC/USD")
        assert "earlier" not in text and "The newest number is of 2024-01-0" in text
    assert told(bars("2020-06-08", "2020-06-09"), "recession").endswith("2020-06-09.")


def test_a_series_is_found_by_the_names_people_type(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-02", 14.0, "2024-01-03")])
    df = bars("2024-01-02", "2024-01-04")
    got = known_on(df, ["VIXCLS", "vixcls", "VIX"])
    assert list(got) == ["ts", "close", "VIXCLS", "vixcls", "VIX"]
    pd.testing.assert_series_equal(got["VIX"], got["VIXCLS"], check_names=False)
    pd.testing.assert_series_equal(got["vixcls"], got["VIXCLS"], check_names=False)
    assert got.attrs["known"][2].startswith("VIX: VIX; on 2 of 3 bars")
    pd.testing.assert_frame_equal(known_on(df, "VIXCLS"), known_on(df, ["VIXCLS"]))


@pytest.mark.parametrize(
    "name", ["crowding", "speculators", "treasury yield", "qqqq", "", "x" * 999]
)
def test_an_unknown_name_gets_a_few_near_ones(name: str) -> None:
    with pytest.raises(LocalDataError) as error:
        read_series(name, None)
    text = str(error.value)
    assert len(text) < 700
    assert text.endswith("print(outside()) from alpha_terminal.context.overview lists all.")
    if name == "crowding":
        assert text.startswith(
            "No outside series named crowding. Near it: sp500_crowding (place of large "
            "speculators in sp500 futures in their last 3 years, 0 to 100), "
        )
        assert text.count("_crowding (") == 5
    assert ("Near it" in text) == (name in ("crowding", "speculators", "treasury yield"))


@pytest.mark.parametrize(
    ("name", "codes"),
    [
        ("inflation", ["CPIAUCSL_yoy", "CPILFESL_yoy"]),
        ("Yield curve", ["T10Y2Y", "T10Y3M"]),
        ("treasury yield", ["T10Y2Y", "T10Y3M", "DGS2", "DGS10"]),
        ("crowding", [f"{m}_crowding" for m in ("sp500", "nasdaq", "gold", "oil", "treasury10y")]),
        ("gold", ["gold_speculators", "gold_crowding"]),
    ],
)
def test_the_words_of_a_series_lead_to_its_code(name: str, codes: list[str]) -> None:
    with pytest.raises(LocalDataError) as error:
        find_series(name)
    near = str(error.value).partition("Near it: ")[2]
    assert [code for code in known_names() if f"{code} (" in near] == codes


def test_what_is_missing_is_said_with_the_name_that_was_asked(folder: Path) -> None:
    for name in ("funding", "funding_binance", "open_interest"):
        with pytest.raises(LocalDataError) as error:
            read_series(name, None)
        assert str(error.value) == f'{name} needs the coin: add symbol="BTC/USD".'
        with pytest.raises(LocalDataError) as error:
            read_series(name, "NOPE/USD")
        assert str(error.value) == f"There is no {name} of NOPE/USD on this computer."
    with pytest.raises(LocalDataError) as error:
        read_series("short_volume", None)
    assert str(error.value) == 'short_volume needs the stock: add symbol="SPY".'
    with pytest.raises(LocalDataError) as error:
        known_on("SPY", ["VIXCLS"])
    assert str(error.value) == (
        'known_on needs the bars, not a name: known_on(load_bars("SPY"), ["VIXCLS"]).'
    )
