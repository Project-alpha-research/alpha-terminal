"""A made-up company: two full years, two quarters, one correction and one 4-for-1 split."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import facts as fc
from alpha_terminal.company import numbers as nb
from alpha_terminal.company.filings import known_from
from alpha_terminal.company.sec import CompanyError, SecClient

Y21, Y22, Y23 = (
    ("2021-01-01", "2021-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2023-01-01", "2023-12-31"),
)
Q1_22, Q1_23, Q1_24 = (
    ("2022-01-01", "2022-03-31"),
    ("2023-01-01", "2023-03-31"),
    ("2024-01-01", "2024-03-31"),
)
K22, K23, FIX, Q24 = "2023-02-10", "2024-02-09", "2024-04-01", "2024-05-03"
# The business days after them, from which the figures count. Three of the four are Mondays.
K22_ON, K23_ON, FIX_ON, Q24_ON = "2023-02-13", "2024-02-12", "2024-04-02", "2024-05-06"


def year(filed: str, form: str, period: tuple, **figures: float) -> list[tuple]:
    rows = []
    for name, value in figures.items():
        flat = name in ("assets", "equity", "current_assets", "current_debts", "long_debt")
        rows.append((name, 0, "" if flat else period[0], period[1], float(value), filed, form))
    return rows


def made_up() -> pd.DataFrame:
    rows = year("2022-02-11", "10-K", Y21, income=5, assets=100, equity=50, shares=10)
    rows += year("2022-05-06", "10-Q", Q1_22, revenue=20, income=1, shares=10)
    rows += year(
        K22, "10-K", Y22, revenue=100, income=10, cash_flow=8, cost=60, assets=100, equity=55,
        current_assets=30, current_debts=20, long_debt=20, shares=10,
    )  # fmt: skip
    rows += year("2023-05-05", "10-Q", Q1_23, revenue=25, income=2, cash_flow=2, shares=10)
    rows += year(
        K23, "10-K", Y23, revenue=120, income=12, cash_flow=15, cost=66, assets=110, equity=60,
        current_assets=40, current_debts=20, long_debt=10, shares=10,
    )  # fmt: skip
    rows += year(K23, "10-K", Y22, revenue=100, income=10, shares=10)
    rows += year(FIX, "10-K/A", Y23, revenue=90, income=-3)
    # The split: the quarter tells last year's count again, four times as large.
    rows += year(Q24, "10-Q", Q1_24, revenue=40, income=4, cash_flow=1, equity=66, shares=40)
    rows += year(Q24, "10-Q", Q1_23, revenue=25, income=2, cash_flow=2, shares=40)
    return pd.DataFrame(rows, columns=fc.COLUMNS)


def test_twelve_months_value_and_shares_by_hand() -> None:
    table = nb.history(made_up())
    assert table.loc[K23_ON:, "filed"].tolist() == [K23, FIX, Q24]
    first = table.loc[K23_ON]
    assert (first["revenue"], first["revenue_before"], first["income"]) == (120, 100, 12)
    assert (first["equity"], first["shares"]) == (60, 40)
    quarter = table.loc[Q24_ON]
    # 90 for the corrected year, plus 40, less the 25 of the same quarter a year before.
    assert quarter["revenue"] == 90 + 40 - 25
    assert quarter["income"] == -3 + 4 - 2
    # A year earlier: 100 + 25 - 20.
    assert quarter["revenue_before"] == 105
    assert (quarter["equity"], quarter["shares"], quarter["period_end"]) == (66, 40, "2024-03-31")


def test_nine_parts_by_hand() -> None:
    table = nb.history(made_up())
    parts = table.loc[K23_ON, list(nb.PARTS)]
    # Profit 12, cash 15, 12/100 against 10/100, 15 above 12, debt 10/105 against 20/100,
    # 40/20 against 30/20, ten shares each, margin 54/120 against 40/100, sales 120/100 and 100/100.
    assert parts.tolist() == [1.0] * 9
    assert (table.loc[K23_ON, "f_score"], table.loc[K23_ON, "f_known"]) == (9, 9)
    # The correction to a loss of 3 and sales of 90 changes four parts, from that day on.
    fixed = table.loc[FIX_ON, list(nb.PARTS)]
    assert fixed[fixed.eq(0)].index.tolist() == ["f_profit", "f_better", "f_margin", "f_turnover"]
    assert (table.loc[FIX_ON, "f_score"], table.loc[FIX_ON, "f_known"]) == (5, 9)
    # In the first year most parts have no year to compare with: unknown, not 0.
    early = table.loc["2022-02-14"]
    assert (early["f_score"], early["f_known"]) == (1, 1)
    assert np.isnan(early["f_liquid"])


def test_a_later_filing_changes_no_earlier_row() -> None:
    facts = made_up()
    whole = nb.history(facts)
    for day in facts["filed"].unique():
        cut = nb.history(facts[facts["filed"] <= day])
        same = whole[whole["filed"] <= day].drop(columns="shares")
        pd.testing.assert_frame_equal(cut.drop(columns="shares"), same)
    # Shares are on today's basis, as the price is: value on a day is the same in both.
    before = nb.history(facts[facts["filed"] < Q24]).loc[K23_ON, "shares"]
    assert (before, whole.loc[K23_ON, "shares"]) == (10, 40)
    assert before * 200.0 == whole.loc[K23_ON, "shares"] * 50.0


def test_one_split_told_in_many_reports_is_one_split() -> None:
    def told(period: tuple, *values: tuple[str, float]) -> list[tuple]:
        return [("shares", 0, *period, v, day, "10-Q") for day, v in values]

    rows = told(Q1_23, ("2023-05-05", 10.0), ("2024-05-03", 40.1))
    rows += told(Y22, ("2023-02-10", 11.0), ("2025-02-10", 44.0))
    rows += told(Y23, ("2024-02-09", 12.0), ("2025-02-10", 48.0), ("2026-02-10", 480.0))
    rows += told(Q1_24, ("2024-05-03", 41.0), ("2025-05-03", 41.4), ("2026-05-03", 4.14 * 100))
    table = pd.DataFrame(rows, columns=fc.COLUMNS)
    assert nb.splits(table) == [("2024-05-03", 4.0), ("2026-02-10", 10.0)]
    # A reverse split, and a buyback that is no split.
    rows = told(Y22, ("2023-02-10", 100.0), ("2024-02-10", 5.0))
    rows += told(Y23, ("2024-02-10", 5.0), ("2025-02-10", 4.8))
    assert nb.splits(pd.DataFrame(rows, columns=fc.COLUMNS)) == [("2024-02-10", 1 / 20)]


Y24, Y25 = ("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31")
K24, FIX_24, K25 = "2025-02-12", "2025-06-17", "2026-02-11"


def count(filed: str, form: str, cover: float | None = None, **years: float) -> list[tuple]:
    """The share counts of one filing, in millions; `cover` is the count on its first page."""
    periods = {"y23": Y23, "y24": Y24, "y25": Y25}
    rows = [("shares", 0, *periods[y], v * 1e6, filed, form) for y, v in years.items()]
    if cover is not None:
        rows.append(("cover", 0, "", filed, cover * 1e6, filed, form))
    return rows


def counts(*later: list[tuple], cover: float | None = None) -> pd.DataFrame:
    """The 10-K of 2023 and of 2024, then `later`; the cover count is told from 2024 on."""
    rows = count("2024-02-14", "10-K", y23=120) + count(K24, "10-K", cover, y23=120, y24=122)
    return pd.DataFrame(rows + [row for one in later for row in one], columns=fc.COLUMNS)


@pytest.mark.parametrize("cover", [None, 122])
@pytest.mark.parametrize("fixed", [244, 61, 183, 366])
def test_a_corrected_share_count_is_no_split_and_moves_no_earlier_row(fixed, cover) -> None:
    for also in ({"y23": 120}, {}):
        facts = counts(count(FIX_24, "10-K/A", cover, y24=fixed, **also), cover=cover)
        assert nb.splits(facts) == []
        shares = nb.history(facts)["shares"]
        assert (shares / 1e6).tolist() == [120, 122, fixed]
        assert shares.index[-1] == pd.Timestamp("2025-06-18")


def test_a_correction_in_the_next_report_is_no_split_when_the_cover_count_stays() -> None:
    facts = counts(count(K25, "10-K", 122, y24=61, y25=61), cover=122)
    assert nb.splits(facts) == []


@pytest.mark.parametrize(
    ("before", "report", "factor"),
    [
        (None, count(K25, "10-K", y23=480, y24=488), 4.0),
        (122, count(K25, "10-K", 473, y23=480, y24=488), 4.0),  # and a buyback of 3%
        (122, count(K25, "10-K", 488, y23=120, y24=488), 4.0),  # 2023 is told as before
        (122, count(K25, "10-K", 12.3, y23=12.0, y24=12.2), 0.1),
        (122, count(K25, "10-K/A", 183, y24=183), 1.5),
    ],
)
def test_a_real_split_is_found_once(before, report, factor) -> None:
    assert nb.splits(counts(report, cover=before)) == [(K25, factor)]


def test_two_changes_on_one_day_are_one_split_and_the_cover_count_chooses() -> None:
    # The split of 4, in a report that also corrects 2023 to one half.
    facts = counts(count(K25, "10-K", 488, y23=240, y24=488), cover=122)
    assert nb.splits(facts) == [(K25, 4.0)]
    # Without a cover count the two changes do not agree, so nothing is guessed.
    assert nb.splits(counts(count(K25, "10-K", y23=240, y24=488))) == []


def test_an_old_cover_count_does_not_stand_for_a_report_without_one() -> None:
    # A company that got a second kind of shares has no cover count in the file any more.
    assert nb.splits(counts(count(K25, "10-K", y23=480, y24=488), cover=122)) == [(K25, 4.0)]


def test_a_split_already_found_is_divided_out_of_the_cover_count() -> None:
    quarter = [("shares", 0, *Q1_24, value, day, "10-Q") for day, value in
               (("2024-05-03", 121e6), ("2025-05-02", 484e6))]  # fmt: skip
    quarter.append(("cover", 0, "", "2025-05-02", 488e6, "2025-05-02", "10-Q"))
    # The next yearly report corrects 2024 from 122, now 488, to twice that.
    facts = counts(quarter, count(K25, "10-K", 488, y24=976), cover=122)
    assert nb.splits(facts) == [("2025-05-02", 4.0)]


def test_the_cover_count_is_in_no_row_of_the_history() -> None:
    facts = made_up()
    cover = [("cover", 0, "", "2024-03-01", 10.0, "2024-03-04", "10-K/A")]
    more = pd.concat([facts, pd.DataFrame(cover, columns=fc.COLUMNS)], ignore_index=True)
    pd.testing.assert_frame_equal(nb.history(more), nb.history(facts))


def test_a_figure_counts_from_the_business_morning_after_its_filing_day() -> None:
    days = pd.Series(["2024-02-08", K23, "2024-03-28", "2024-01-12", "2024-07-03"])
    counted = fc.known_days(days)
    assert counted.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-02-09",
        K23_ON,
        "2024-03-29",  # Good Friday: the SEC works, only the exchange is closed
        "2024-01-16",  # over Martin Luther King's day
        "2024-07-05",
    ]
    # A 10-K taken at 18:10 in New York whose filing day the SEC set back to the same day.
    taken = (pd.to_datetime(days) + pd.Timedelta(hours=18, minutes=10)).dt.tz_localize(
        "America/New_York"
    )
    shown = known_from(taken.dt.tz_convert("UTC"), days, pd.Series(["10-K"] * len(days)))
    assert shown.dt.tz_localize(None).dt.normalize().tolist() == counted.tolist()


def test_figures_of_two_filing_days_that_count_from_one_day_are_one_row() -> None:
    rows = year("2024-02-09", "10-K", Y23, revenue=120, income=12)
    rows += year("2024-02-11", "10-K/A", Y23, revenue=90, income=-3)  # a Sunday
    table = nb.history(pd.DataFrame(rows, columns=fc.COLUMNS))
    assert table.index.tolist() == [pd.Timestamp(K23_ON)]
    assert table[["filed", "revenue", "income"]].iloc[0].tolist() == ["2024-02-11", 90, -3]


def test_a_figure_is_on_no_bar_before_it_counts_and_grows_too_old() -> None:
    table = nb.history(made_up())
    days = pd.date_range("2024-02-07", "2025-03-01", freq="B")
    seen = nb.on_days(table, days)
    assert seen.loc[K23, "revenue"] != 120
    assert seen.loc[K23_ON, "revenue"] == 120
    assert (seen.loc[FIX, "income"], seen.loc[FIX_ON, "income"]) == (12, -3)
    assert seen.loc["2024-11-22", "revenue"] == 105
    assert np.isnan(seen.loc["2024-11-25", "revenue"])


def test_facts_are_read_once_a_week_and_never_replaced() -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    held = {"val": 100, "start": "2023-01-01", "end": "2023-12-31", "filed": K23, "form": "10-K"}
    body = {
        "facts": {"us-gaap": {"Revenues": {"units": {"USD": [held, {**held, "frame": "CY2023"}]}}}}
    }
    calls: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "tickers" in calls[-1]:
            two = {"0": {"cik_str": 1, "ticker": "AAA", "title": "Made up"}}
            return httpx.Response(200, json=two)
        return httpx.Response(200, json=body)

    client = SecClient(httpx.MockTransport(answer), sleep=lambda s: None)
    now = datetime(2024, 3, 1, tzinfo=UTC)
    table = fc.load_facts("AAA", client, now)
    assert (len(table), table.attrs["company"], table.attrs["read_on"]) == (
        1,
        "Made up",
        "2024-03-01",
    )
    fc.load_facts("AAA", client, now + timedelta(days=6))
    assert len(calls) == 2
    held["val"] = 999  # the server tells another figure for the same filing
    body["facts"]["us-gaap"]["Assets"] = {"units": {"USD": [{**held, "start": None}]}}
    later = fc.load_facts("AAA", client, now + timedelta(days=8))
    assert len(calls) == 3
    assert sorted(later["value"]) == [100, 999]
    assert later.loc[later["name"].eq("revenue"), "value"].tolist() == [100]


def test_a_company_without_dollar_figures_is_unknown() -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    euro = {"val": 1, "end": "2023-12-31", "filed": K23, "form": "20-F"}

    def answer(request: httpx.Request) -> httpx.Response:
        if "tickers" in str(request.url):
            return httpx.Response(200, json={"0": {"cik_str": 1, "ticker": "AAA", "title": "A"}})
        return httpx.Response(
            200, json={"facts": {"us-gaap": {"Assets": {"units": {"EUR": [euro]}}}}}
        )

    with pytest.raises(CompanyError, match="unknown"):
        fc.load_facts("AAA", SecClient(httpx.MockTransport(answer), sleep=lambda s: None))


def sec(answers: dict[str, httpx.Response], calls: list[str]) -> SecClient:
    """An SEC that gives `answers["list"]` for the companies and `answers["facts"]` for figures."""

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return answers["list" if "tickers" in calls[-1] else "facts"]

    return SecClient(httpx.MockTransport(answer), sleep=lambda s: None)


def figures(unit: str = "USD") -> httpx.Response:
    fact = {"val": 7, "end": "2023-12-31", "filed": K23, "form": "10-K"}
    return httpx.Response(200, json={"facts": {"us-gaap": {"Assets": {"units": {unit: [fact]}}}}})


EMPTY = [
    httpx.Response(200, content=b""),
    httpx.Response(200, content=b"{}"),
    httpx.Response(200, content=b"[]"),
    httpx.Response(200, content=b'{"facts": {"us-gaap": {}}}'),
    httpx.Response(404),
]
COMPANIES = {"0": {"cik_str": 1, "ticker": "AAA", "title": "A"}}


@pytest.mark.parametrize("empty", EMPTY)
def test_an_empty_answer_leaves_the_older_figures_and_their_day(empty) -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    calls: list[str] = []
    answers = {"list": httpx.Response(200, json=COMPANIES), "facts": figures()}
    client, now = sec(answers, calls), datetime(2024, 3, 1, tzinfo=UTC)
    first = fc.load_facts("AAA", client, now)
    answers["facts"] = empty
    late = now + timedelta(days=8)
    for asked in (3, 4):  # each question asks the SEC again
        held = fc.load_facts("AAA", client, late)
        pd.testing.assert_frame_equal(held, first)
        assert held.attrs["read_on"] == "2024-03-01"
        assert len(calls) == asked
    # A server that fails, or an answer cut short, is no empty answer: it is told.
    for broken in (httpx.Response(500), httpx.Response(200, content=b'{"facts": {"us')):
        answers["facts"] = broken
        with pytest.raises(CompanyError, match="so the numbers of AAA are unknown"):
            fc.load_facts("AAA", client, late)


def test_figures_in_euro_alone_are_kept_for_a_week() -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    calls: list[str] = []
    answers = {"list": httpx.Response(200, json=COMPANIES), "facts": figures("EUR")}
    client, now = sec(answers, calls), datetime(2024, 3, 1, tzinfo=UTC)
    for days in (0, 6):
        with pytest.raises(CompanyError, match="files no figures in US dollars"):
            fc.load_facts("AAA", client, now + timedelta(days=days))
    assert len([url for url in calls if "companyfacts" in url]) == 1


def test_the_cover_count_is_read_from_its_own_part() -> None:
    fact = {"val": 122, "end": "2024-01-31", "filed": K23, "form": "10-K"}
    body = {"facts": {"dei": {fc.COVER_TAG: {"units": {"shares": [fact]}}}}}
    assert fc.rows_of(body).to_numpy().tolist() == [
        ["cover", 0, "", "2024-01-31", 122.0, K23, "10-K"]
    ]
