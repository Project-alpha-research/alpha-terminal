"""Do stocks do better in the month they are expected to report: made-up filings and bars."""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import many
from alpha_terminal.company.report_month import report_month
from alpha_terminal.engine import ledger
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApi
from sec_companies import Companies
from sec_wire import CONTACT

A, B = (1, 4, 7, 10), (2, 5, 8, 11)
# 36 whole months, and some days of a month that is not over.
DAYS = pd.bdate_range("2018-01-01", "2021-01-20")


def bars(months: tuple[int, ...], days: pd.DatetimeIndex = DAYS, gain: float = 0.03):
    """Each month opens at 100 and ends 3% higher in `months` and 1% higher in the others."""
    rises = np.where(days.month.isin(months), gain, 0.01)
    close = np.where(days.day >= 20, 100 * (1 + rises), 100.0)
    opened = np.full(len(days), 100.0)
    prices = {"open": opened, "high": close, "low": opened, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=days)


def filed(day: str, number: int, time: str = "21:05", shown: str = "") -> tuple:
    return (number, "8-K", shown or day, f"{day}T{time}:00.000Z", "2.02,9.01", "a.htm")


def filings(months: tuple[int, ...], years: range = range(2017, 2021)) -> list[tuple]:
    days = [f"{year}-{month:02d}-15" for year in years for month in months]
    return [filed(day, number) for number, day in enumerate(days, 1)]


def fill(frames: dict[str, pd.DataFrame], asset_class: str = "stock") -> None:
    known = {Market(symbol, asset_class): CleanBars(f, 0, {}) for symbol, f in frames.items()}
    today = max(f.index[-1] for f in frames.values()).date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch):
    owner_settings.save_sec_contact(CONTACT)

    def make(lists: dict[str, list[tuple]]) -> Companies:
        wire = Companies(lists)
        monkeypatch.setattr(many, "SecClient", wire.client)
        return wire

    return make


@pytest.fixture
def two(sec) -> Companies:
    fill({"AAA": bars(A), "BBB": bars(B)})
    return sec({"AAA": filings(A), "BBB": filings(B)})


def groups(result, symbol: str) -> dict[str, bool]:
    """Whether a report was expected, by month, for one stock."""
    rows = result.data["stock_months"]
    rows = rows[rows["symbol"] == symbol]
    names = [f"{m // 12}-{m % 12 + 1:02d}" for m in rows["month"]]
    return dict(zip(names, rows["expected"].tolist(), strict=True))


def test_the_two_groups_hold_what_was_worked_out_by_hand(two) -> None:
    got = report_month()
    whole = got.data["all"]
    assert whole["expected"] == {"n": 24, "mean": pytest.approx(0.01, abs=1e-9)}
    assert whole["other"] == {"n": 48, "mean": pytest.approx(-0.005, abs=1e-9)}
    assert whole["diff"] == pytest.approx(0.015, abs=1e-9)
    assert (got.data["months"], got.data["stocks"]) == (36, 2)
    low, high = got.data["range"]
    assert low < 0.015 < high
    # A reports in the first month of a quarter, B in the second, nobody in the third.
    first, second, third = got.data["quarter_months"]
    assert first["diff"] == second["diff"] == pytest.approx(0.02, abs=1e-9)
    assert (third["expected"]["n"], third["other"]["n"], third["diff"]) == (0, 24, None)
    # The last third of 36 months is one year.
    assert (got.data["earlier"]["expected"]["n"], got.data["recent"]["expected"]["n"]) == (16, 8)


def test_the_text_says_what_the_owner_must_know(two) -> None:
    text = str(report_month())
    for said in (
        "2 of 2 companies read.",
        "36 months (2018-01 to 2020-12), 2 stocks, 72 stock-months",
        "Expected months that did bring a report: 24 of 24.",
        "The difference is 1.50% a month. Holding a stock for such a month alone costs 0.20%, "
        "about four times a year.",
        "0.10% a side",
        "the difference holds none",
        "Frazzini and Lamont 2007",
        "13090",
        "survivors only",
        "earlier, to 2019-12",
        "recent, from 2020-01",
    ):
        assert said in text
    assert len(text) < 3000


def test_the_commission_leaves_the_month_and_not_the_difference(two) -> None:
    free = report_month(commission_pct=0)
    assert free.data["all"]["diff"] == pytest.approx(0.015, abs=1e-9)
    assert "not after costs" in str(free)
    paid = report_month(commission_pct=0.25)
    assert "alone costs 0.50%" in str(paid)
    returned = paid.data["stock_months"].query("symbol == 'AAA'")["return"]
    # January 2018: 3% less twice 0.25%.
    assert returned.iloc[0] == pytest.approx(0.025, abs=1e-9)
    assert "The option commission_pct was -1" in str(report_month(commission_pct=-1))


def test_a_late_report_moves_the_group_only_one_year_later(sec) -> None:
    fill({"AAA": bars(A), "BBB": bars(B)})
    late = [filed("2019-05-15", 90) if r[2] == "2019-04-15" else r for r in filings(A)]
    sec({"AAA": late, "BBB": filings(B)})
    got = report_month()
    found = groups(got, "AAA")
    assert (found["2019-04"], found["2019-05"]) == (True, False)
    assert (found["2020-04"], found["2020-05"]) == (False, True)
    # April 2019 and May 2020 were expected and brought none.
    assert "did bring a report: 22 of 24." in str(got)


def test_later_bars_and_filings_change_no_earlier_month(sec) -> None:
    short = DAYS[DAYS < "2020-03-20"]
    fill({"AAA": bars(A, short), "BBB": bars(B, short)})
    until = [[r for r in filings(m) if r[2] < "2020-03-20"] for m in (A, B)]
    sec(dict(zip(("AAA", "BBB"), until, strict=True)))
    before = report_month().data["stock_months"]
    last = 2020 * 12 + 1
    assert before["month"].max() == last  # March 2020 is not over
    for path in (state_dir() / "company").rglob("filings.*"):
        path.unlink()
    fill({"AAA": bars(A), "BBB": bars(B)})
    sec({"AAA": filings(A), "BBB": filings(B)})
    after = report_month().data["stock_months"]
    assert after["month"].max() == 2020 * 12 + 11
    kept = after[after["month"] <= last].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, before.reset_index(drop=True))


def test_a_first_report_changes_no_month_before_it(sec) -> None:
    fill({"AAA": bars(A), "BBB": bars(B)})
    sec({"AAA": filings(A), "BBB": [filed("2019-06-14", 1)]})
    found = groups(report_month(), "BBB")
    # Until then nothing said in which months this company reports.
    assert min(found) == "2019-07"
    assert [month for month, expected in found.items() if expected] == ["2020-06"]


def test_the_first_year_of_the_list_is_no_plan(sec) -> None:
    days = pd.bdate_range("2016-01-01", "2018-01-20")
    fill({"AAA": bars(A, days)})
    sec({"AAA": filings(A, range(2016, 2018))})
    # The list begins on 1 January 2016.
    assert min(groups(report_month(), "AAA")) == "2017-01"


def test_a_month_needs_its_first_and_its_last_days(sec) -> None:
    def without(first: str, last: str) -> pd.DatetimeIndex:
        days = DAYS
        return days[(days < first) | (days > last)]

    fill(
        {
            "AAA": bars(A, without("2019-03-01", "2019-03-11")),  # begins on the 12th
            "BBB": bars(B, without("2019-07-25", "2019-07-31")),  # ends on the 24th
            "CCC": bars(A, DAYS[DAYS >= "2018-06-12"]),
        }
    )
    sec({"AAA": filings(A), "BBB": filings(B), "CCC": filings(A)})
    got = report_month()
    assert set(groups(got, "BBB")) - set(groups(got, "AAA")) == {"2019-03"}
    assert set(groups(got, "AAA")) - set(groups(got, "BBB")) == {"2019-07"}
    assert min(groups(got, "CCC")) == "2018-07"


def test_a_month_without_an_opening_price_is_left_out_and_counted(sec) -> None:
    broken = bars(A)
    broken.loc[broken.index[broken.index.to_period("M") == "2019-03"], "open"] = 0.0
    fill({"AAA": broken, "BBB": bars(B)})
    sec({"AAA": filings(A), "BBB": filings(B)})
    got = report_month()
    assert "2019-03" not in groups(got, "AAA")
    assert "1 month of a stock has no opening price and is left out." in str(got)


def test_copies_of_the_same_stocks_do_not_narrow_the_range(sec) -> None:
    fill({"AAA": bars(A), "BBB": bars(B)})
    sec({"AAA": filings(A), "BBB": filings(B)})
    one = report_month().data["range"]
    copies = {f"{name}{n}": m for n in range(50) for name, m in (("AAA", A), ("BBB", B))}
    many_frames = {symbol: bars(months) for symbol, months in copies.items()}
    fill(many_frames)
    sec({name: filings(m) for name, m in ({"AAA": A, "BBB": B} | copies).items()})
    for path in (state_dir() / "company").glob("tickers.json"):
        path.unlink()
    got = report_month()
    assert got.data["stocks"] == 102
    assert got.data["range"] == pytest.approx(one, abs=1e-9)


def test_a_report_in_the_middle_of_a_month_is_not_opened(two) -> None:
    report_month()
    assert two.opened() == []


@pytest.mark.parametrize(
    ("time", "shown", "header", "month"),
    [
        ("21:05", "2024-01-31", True, "2025-01"),  # 16:05 in New York
        ("23:10", "2024-02-01", True, "2025-02"),  # 18:10
        ("23:10", "2024-01-31", True, "2025-02"),
        ("21:05", "2024-01-31", False, "2025-02"),
    ],
)
def test_a_report_at_the_end_of_a_month_is_opened(sec, time, shown, header, month) -> None:
    days = pd.bdate_range("2023-01-02", "2025-06-10")
    fill({"AAA": bars(A, days), "BBB": bars(B, days)})
    rows = [filed("2023-06-15", 1), filed("2024-01-31", 2, time, shown)]
    wire = sec({"AAA": rows, "BBB": filings(B, range(2022, 2025))})
    wire.headers = {} if header else {2: None}
    got = report_month()
    assert 2 in wire.opened()
    found = groups(got, "AAA")
    assert [m for m, expected in found.items() if expected and m > "2025"] == [month]
    assert ("The SEC gave no time for 1 report." in str(got)) is not header


def test_a_company_whose_report_waits_is_not_in_the_figures(sec, monkeypatch) -> None:
    fill({"AAA": bars(A), "BBB": bars(B)})
    ends = [filed("2019-01-31", 90)]
    wire = sec({"AAA": filings(A), "BBB": [*filings(B), *ends]})
    monkeypatch.setattr(many, "monotonic", lambda: wire.now)
    # The tickers and the two lists use the time.
    got = report_month(seconds=0.4)
    assert got.data["waiting"] == {"BBB": 1}
    assert set(got.data["stock_months"]["symbol"]) == {"AAA"}
    # Its return still counts in the mean of all stocks.
    assert got.data["all"]["expected"]["mean"] == pytest.approx(0.01, abs=1e-9)
    text = str(got)
    assert "1 company waits and is not in the figures yet: 1 report must still be opened" in text
    assert report_month().data["waiting"] == {}


def test_a_month_after_the_reading_of_the_list_is_not_in_the_line_of_reports(
    two, monkeypatch
) -> None:
    report_month()
    monkeypatch.setattr(many, "YOUNG", timedelta(days=36500))
    for path in (state_dir() / "company").rglob("filings.json"):
        about = json.loads(path.read_text()) | {"read_at": "2020-11-10T00:00:00+00:00"}
        path.write_text(json.dumps(about))
    # November 2020 was not over when the list was read.
    assert "did bring a report: 23 of 23." in str(report_month())


def test_unknown_companies_and_those_without_results_are_counted(sec) -> None:
    fill({"AAA": bars(A), "BBB": bars(B), "ZZZ": bars(B)})
    sec({"AAA": filings(A), "BBB": []})
    got = report_month()
    text = str(got)
    assert "2 of 3 companies read, 1 unknown to the SEC or not readable." in text
    assert "1 company files no results as an 8-K with item 2.02" in text
    assert got.data["stocks"] == 1


def test_one_look_is_one_row_and_the_same_look_counts_once(two) -> None:
    before = len(read_rows())
    got = report_month()
    rows = read_rows()
    assert len(rows) == before + 1
    assert (rows[-1]["kind"], rows[-1]["variants"]) == ("report_month", 1)
    assert rows[-1]["costs"]["pct"] == 0.1
    assert f"Recorded as run {got.data['run_id']}, 1 try." in str(got)
    report_month()
    assert earlier_looks(read_rows(), "LIBRARY|1d", "")[0] == 1
    report_month(commission_pct=0.2)
    assert earlier_looks(read_rows(), "LIBRARY|1d", "")[0] == 2


def test_new_bars_name_the_first_run(two) -> None:
    run = report_month().data["run_id"]
    longer = DAYS.append(pd.date_range(DAYS[-1] + pd.Timedelta(days=1), periods=1))
    fill({"AAA": bars(A, longer), "BBB": bars(B, longer)})
    said = f"The same test was made before on older bars: run {run} on"
    assert said in str(report_month())
    assert said not in str(report_month(commission_pct=0.2))


def test_a_ledger_that_fails_withholds_nothing(two) -> None:
    ledger.ledger_path().mkdir(parents=True)
    got = report_month()
    assert got.data["all"]["diff"] == pytest.approx(0.015, abs=1e-9)
    assert "Not recorded" in str(got)


def test_without_a_library_or_a_contact_there_is_one_sentence_and_no_row(sec) -> None:
    before = read_rows()
    wire = sec({"AAA": filings(A)})
    assert str(report_month()).startswith("The bars library is empty")
    fill({"AAA": bars(A)}, "etf")
    assert "holds no stocks" in str(report_month())
    fill({"AAA": bars(A)})
    fill({"BBB": bars(B)})
    owner_settings.save_sec_contact("")
    assert str(report_month()) == owner_settings.SEC_CONTACT_MISSING
    assert wire.calls == [] and read_rows() == before


def test_a_long_text_stays_short_enough_to_quote(sec, monkeypatch) -> None:
    broken, holed = bars(A), bars(B)
    broken.iloc[300:, :4] *= 3
    broken.loc["2019-03-01":"2019-03-29", "open"] = 0.0
    names = [f"LONGNAME{n}" for n in range(8)]
    fill({n: broken for n in names} | {f"H{n}": holed.drop(DAYS[100:130]) for n in names})
    ends = [filed("2018-01-31", 90), filed("2018-08-31", 91)]
    lists = {n: [*filings(A), *ends] for n in names} | {f"H{n}": [] for n in names[1:]}
    wire = sec(lists)
    wire.headers = {90: None}
    monkeypatch.setattr(many, "monotonic", lambda: wire.now)
    text = str(report_month(seconds=4.5, commission_pct=-1))
    assert "wait" in text and "gave no time" in text and "unknown" in text
    assert "a one-day move" in text and "Recorded as run" in text
    assert len(text) < 3000
