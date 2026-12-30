"""`company_numbers`: what a company earned and what was known on a day, on a made-up company.

Two full years, two quarters, one correction and one 4-for-1 split, sent as the SEC sends them.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import numbers_report
from alpha_terminal.company.facts import COLUMNS, TAGS
from alpha_terminal.company.report import company_numbers
from alpha_terminal.company.sec import SecClient
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import MAX_TEXT

NOW = datetime(2024, 5, 10, 12, tzinfo=UTC)
YEAR = timedelta(days=365)
K22, K23, FIX, Q24 = "2023-02-10", "2024-02-09", "2024-04-01", "2024-05-03"
K23_ON = "2024-02-12"  # the Monday after K23, from which its figures count
Y22, Y23 = ("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31")
Q23, Q24P = ("2023-01-01", "2023-03-31"), ("2024-01-01", "2024-03-31")
FLAT = ("assets", "equity", "current_assets", "current_debts", "long_debt")


def told(filed: str, form: str, period: tuple, **figures: float) -> list[tuple]:
    return [(name, period, value, filed, form) for name, value in figures.items()]


def made_up() -> list[tuple]:
    rows = told("2022-02-11", "10-K", ("2021-01-01", "2021-12-31"), income=5, assets=100, shares=10)
    rows += told(
        K22, "10-K", Y22, revenue=100, income=10, cash_flow=8, cost=60, assets=100, equity=55,
        current_assets=30, current_debts=20, long_debt=20, shares=10,
    )  # fmt: skip
    rows += told("2023-05-05", "10-Q", Q23, revenue=25, income=2, cash_flow=2, shares=10)
    rows += told(
        K23, "10-K", Y23, revenue=120, income=12, cash_flow=15, cost=66, assets=110, equity=60,
        current_assets=40, current_debts=20, long_debt=10, shares=10,
    )  # fmt: skip
    rows += told(FIX, "10-K/A", Y23, revenue=90, income=-3)
    rows += told(Q24, "10-Q", Q24P, revenue=40, income=4, cash_flow=1, equity=66, shares=40)
    rows += told(Q24, "10-Q", Q23, revenue=25, income=2, cash_flow=2, shares=40)
    return rows


def body(rows: list[tuple]) -> dict:
    tags: dict = {}
    covers: list[dict] = []
    for name, (start, end), value, filed, form in rows:
        fact = {"end": end, "val": value, "filed": filed, "form": form}
        if name == "cover":
            covers.append(fact)
            continue
        if name not in FLAT:
            fact["start"] = start
        unit = "shares" if name == "shares" else "USD"
        tags.setdefault(TAGS[name][0], {"units": {unit: []}})["units"][unit].append(fact)
    first_page = {"EntityCommonStockSharesOutstanding": {"units": {"shares": covers}}}
    return {"facts": {"us-gaap": tags, "dei": first_page}}


def client(rows: list[tuple], name: str = "Made up") -> SecClient:
    def answer(request: httpx.Request) -> httpx.Response:
        if "tickers" in str(request.url):
            one = {"0": {"cik_str": 1, "ticker": "AAA", "title": name}}
            return httpx.Response(200, json=one)
        return httpx.Response(200, content=json.dumps(body(rows)))

    return SecClient(httpx.MockTransport(answer), sleep=lambda s: None)


class Terminal:
    """A terminal without bars; `cap` is the screener's market value of AAA in the US."""

    cap: float | None = None

    def get(self, path: str, params: dict | None = None):
        assert (path, params) == ("/api/screener", {"provider": "lse"})
        if self.cap is None:
            raise TerminalApiError("ALPHA Terminal does not answer.")
        rows = [("BBB", "stock", "NYSE", 1), ("AAA", "stock", "LSE", 7), ("AAA", "etf", "NYSE", 8)]
        rows.append(("AAA", "stock", "NASDAQ", self.cap))
        names = ("symbol", "asset_class", "exchange", "market_cap")
        return {"data": [dict(zip(names, row, strict=True)) for row in rows]}


@pytest.fixture(autouse=True)
def terminal(monkeypatch: pytest.MonkeyPatch) -> type[Terminal]:
    owner_settings.save_sec_contact("Test Person test@example.invalid")

    def no_bars(symbol: str):
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr(Terminal, "cap", None)
    monkeypatch.setattr(numbers_report, "TerminalApi", Terminal)
    monkeypatch.setattr(numbers_report, "load_bars", no_bars)
    return Terminal


def bar(day: str, close: float) -> None:
    prices = {"open": close, "high": close, "low": close, "close": close, "volume": 1.0}
    frame = pd.DataFrame(prices, index=pd.DatetimeIndex([day]))
    known = {Market("AAA", "stock"): CleanBars(frame, 0, {})}
    today = date.fromisoformat(day) + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def ask(on: str | None = None, rows: list[tuple] | None = None, symbol: str = "AAA") -> str:
    return company_numbers(symbol, on=on, client=client(rows or made_up()), now=NOW)


def test_a_day_shows_what_was_known_then_and_its_value() -> None:
    bar(K23_ON, 50.0)
    before = read_rows()
    text = ask(K23_ON)
    assert text.startswith("Made up (AAA)\nKnown on 2024-02-12. Later corrections are not in it.")
    assert (
        "Filed 2024-02-09, counted from 2024-02-12. The last twelve months to 2023-12-31, in US "
        "dollars." in text
    )
    assert "A figure counts from the US business morning after its filing day" in text
    assert "mostly one trading day late. It is too early only when the SEC set a filing day" in text
    for words in (
        "Sales: 120 (+20.0% against the year before)",
        "Profit: 12",
        "Cash made: 15",
        "Assets: 110",
        "Own capital: 60",
        "Shares: 40",
        "Market value: 2,000 (close 50 on 2024-02-12)",
        "Own capital over market value: 3.0%",
        "Profit over market value: 0.6%",
        "9 of 9 known, 9 yes",
        "Piotroski 2000",
    ):
        assert words in text, words
    assert len(text) < 3000
    assert read_rows() == before


def test_on_the_filing_day_itself_the_figures_do_not_count_yet() -> None:
    # The SEC can set the filing day of a report back that it showed only the next morning.
    text = ask(K23)
    assert "Sales: 120 " not in text
    assert "Filed 2023-05-05, counted from 2023-05-08." in text
    assert "A report filed 2024-02-09 counts from 2024-02-12." in text
    # On the days before it, nothing tells of it, and after it nothing waits.
    assert "2024-02-12" not in ask("2024-02-08")
    assert "counts from 20" not in ask(K23_ON)


def test_a_correction_counts_from_the_morning_after_its_own_day() -> None:
    early, late = ask("2024-04-01"), ask("2024-04-02")
    assert "Sales: 120 " in early and "Profit: 12\n" in early
    assert "Sales: 90 " in late and "Profit: -3\n" in late
    for text in (early, late):
        assert "Sales, 2023-01-01 to 2023-12-31: 120 (2024-02-09), then 90 (2024-04-01)" in text
        assert "Profit, 2023-01-01 to 2023-12-31: 12 (2024-02-09), then -3 (2024-04-01)" in text
        assert "A test sees the first value until the second one counts." in text
    assert "no: makes a profit" in late and "yes: makes a profit" in early


def test_later_filings_change_nothing_on_an_earlier_day() -> None:
    bar(K23_ON, 50.0)
    # Up to the split: after it the same day's shares and price are both told on the new basis.
    until = {last: [row for row in made_up() if row[3] <= last] for last in (K23, FIX)}
    alone = ask(K23_ON, until[K23]).split("Corrections")[0]
    facts = numbers_report.load_facts("AAA", client(until[FIX]), NOW + timedelta(days=9))
    assert facts["filed"].max() == FIX
    assert ask(K23_ON).split("Corrections")[0] == alone


def test_only_the_five_newest_corrections_are_told() -> None:
    rows = made_up()
    for n in range(8):
        year = (f"{2010 + n}-01-01", f"{2010 + n}-12-31")
        rows += told(f"{2011 + n}-02-01", "10-K", year, revenue=100)
        rows += told(f"{2012 + n}-02-01", "10-K", year, revenue=101 + n)
    text = ask(rows=rows)
    assert text.count(", then ") == 5
    assert "5 more are not shown." in text
    told_on = [line.split("(")[-1][:10] for line in text.splitlines() if ", then " in line]
    assert told_on == [FIX, FIX, "2019-02-01", "2018-02-01", "2017-02-01"]


def test_the_longest_text_stays_short_and_keeps_its_end(terminal) -> None:
    # Large figures, a long name, the check line with its reasons and many corrections.
    bar("2024-05-09", 50.0)
    terminal.cap = 8e12
    rows = [(name, period, value * 1.234e11, *rest) for name, period, value, *rest in made_up()]
    for n in range(8):
        year = (f"{2010 + n}-01-01", f"{2010 + n}-12-31")
        rows += told(f"{2011 + n}-02-01", "10-K", year, revenue=1e11)
        rows += told(f"{2012 + n}-02-01", "10-K", year, revenue=1.01e11 + n)
    text = company_numbers("AAA", client=client(rows, "Made up " * 130), now=NOW)
    assert len(text) < MAX_TEXT
    shown = text.count(", then ")
    assert 0 < shown < 5
    assert f"{10 - shown} more are not shown." in text
    assert text.endswith("The SEC's figures were read on 2024-05-10.")


def test_another_tag_for_the_same_sales_is_no_correction() -> None:
    # The first report used the second tag; the later one gives both, and the first tag counts.
    rows = [("revenue", 1, *Y22, 100.0, K22, "10-K"), ("revenue", 0, *Y22, 100.0, K23, "10-K")]
    rows.append(("revenue", 1, *Y22, 150.0, K23, "10-K"))
    assert numbers_report._corrections(pd.DataFrame(rows, columns=COLUMNS), []) == []


def test_a_difference_of_rounding_is_no_correction() -> None:
    rows = told(K22, "10-K", Y22, revenue=100_000, income=9_000, shares=10)
    rows += told(K23, "10-K", Y22, revenue=100_010, income=9_000, shares=10)
    text = ask(rows=rows)
    assert "Corrections: no period was told with another value later" in text


def test_a_day_before_the_first_filing_and_a_date_that_is_none() -> None:
    assert ask("2021-01-01") == (
        "Nothing is known of AAA on 2021-01-01: its first filing with figures is from 2022-02-11 "
        "and counts from 2022-02-14."
    )
    assert ask("March") == "The day 'March' cannot be read. Write it as 2022-03-01."
    assert ask("2031-01-01") == "2031-01-01 has not come yet in UTC, so nothing is known on it."


def test_an_old_close_gives_no_market_value() -> None:
    bar("2024-02-06", 50.0)
    text = ask(K23_ON)
    assert "Market value: unknown." in text
    assert "over market value" not in text
    bar("2024-02-07", 50.0)
    assert "Market value: 2,000 (close 50 on 2024-02-07)" in ask(K23_ON)


def test_the_bars_of_the_terminal_are_used_when_the_library_has_none(monkeypatch) -> None:
    def load(symbol: str) -> pd.DataFrame:
        days = pd.DatetimeIndex([K23, "2024-02-13"]).as_unit("s").asi8
        return pd.DataFrame({"ts": days, "close": [25.0, 99.0]})

    monkeypatch.setattr(numbers_report, "load_bars", load)
    assert "Market value: 1,000 (close 25 on 2024-02-09)" in ask(K23_ON)


def test_the_screener_is_a_check_for_today_only(terminal) -> None:
    bar("2024-05-09", 50.0)
    assert "screener" not in ask()
    terminal.cap = 2_100
    text = ask()
    assert "Market value: 2,000" in text
    assert "LSE's screener says 2,100." in text
    assert "two kinds of shares" not in text
    terminal.cap = 8_000
    text = ask()
    assert "the company has two kinds of shares, or it split its shares after" in text
    # The screener holds no past, so a day that is asked for by name gets no check.
    text = ask("2024-05-10")
    assert "Market value: 2,000" in text and "screener" not in text


def test_a_missing_figure_is_unknown_and_not_zero() -> None:
    rows = [row for row in made_up() if row[0] not in ("current_assets", "cost", "equity")]
    bar(K23_ON, 50.0)
    text = ask(K23_ON, rows)
    assert "Own capital: unknown" in text
    assert "Own capital over market value: unknown" in text
    assert "unknown: has a higher gross margin" in text
    assert "7 of 9 known, 7 yes" in text


def test_a_ticker_in_small_letters_finds_its_bars() -> None:
    bar(K23_ON, 50.0)
    assert ask(K23_ON, symbol="aaa") == ask(K23_ON)


Y24 = ("2024-01-01", "2024-12-31")
LATE = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.mark.parametrize("cover", [True, False])
def test_a_corrected_share_count_changes_no_earlier_value(cover) -> None:
    first = told("2025-02-07", "10-K", Y24, income=9e6, shares=50e6)
    fixed = told("2025-06-10", "10-K/A", Y24, shares=100e6)
    if cover:
        first += told("2025-02-07", "10-K", ("", "2025-01-31"), cover=50e6)
        fixed += told("2025-06-10", "10-K/A", ("", "2025-05-31"), cover=50e6)
    bar("2025-03-03", 20.0)
    before = company_numbers("AAA", "2025-03-03", client=client(first), now=NOW + YEAR)
    after = company_numbers("AAA", "2025-03-03", client=client(first + fixed), now=LATE)
    for text in (before, after):
        assert "Market value: 1.0 billion (close 20 on 2025-03-03)" in text
    assert before.split("Corrections")[0] == after.split("Corrections")[0]
    line = "Shares, 2024-01-01 to 2024-12-31: 50.0 million (2025-02-07), then 100.0 million "
    assert line + "(2025-06-10)" in after
    assert "Read as a split" not in after


@pytest.mark.parametrize(
    ("factor", "words"), [(4, "each share counts as 4."), (0.1, "each 10 shares count as 1.")]
)
def test_a_split_changes_no_earlier_value_and_is_told(monkeypatch, factor, words) -> None:
    def bars_at(close: float) -> None:
        held = pd.DataFrame({"ts": pd.DatetimeIndex(["2025-03-03"]).as_unit("s").asi8})
        monkeypatch.setattr(numbers_report, "load_bars", lambda symbol: held.assign(close=close))

    first = told("2025-02-07", "10-K", Y24, income=9e6, shares=50e6)
    # Counts are rounded, so the split is not exact.
    split = told("2025-08-01", "10-Q", Y24, shares=50e6 * factor * 1.004)
    bars_at(20.0)
    before = company_numbers("AAA", "2025-03-03", client=client(first), now=NOW + YEAR)
    bars_at(20.0 / factor)
    after = company_numbers("AAA", "2025-03-03", client=client(first + split), now=LATE)
    for text in (before, after):
        assert "Market value: 1.0 billion" in text
    assert "Read as a split" not in before
    assert f"Read as a split: from the report of 2025-08-01 on, {words}" in after
    assert "Corrections: no period was told with another value later" in after


def test_a_correction_beside_a_split_is_told_on_one_basis() -> None:
    rows = told("2025-02-07", "10-K", Y24, shares=50e6)
    rows += told("2025-06-10", "10-K/A", Y24, shares=100e6)
    rows += told("2025-08-01", "10-Q", Y24, shares=400e6)
    text = company_numbers("AAA", client=client(rows), now=LATE)
    assert (
        "Shares, 2024-01-01 to 2024-12-31: 200.0 million (2025-02-07), then 400.0 million "
        "(2025-06-10), counted as after every later split" in text
    )


SPLIT_ON = [("2025-02-07", "10-K", 50), ("2025-08-01", "10-Q", 200)]


@pytest.mark.parametrize(
    ("counts", "lines"),
    [
        # A count told again after a split is compared on the new basis, to the usual 0.1%.
        (
            [*SPLIT_ON, ("2025-12-01", "10-K/A", 203)],
            ["200.0 million (2025-08-01), then 203.0 million (2025-12-01)"],
        ),
        # Rounded at the split, then corrected to what the first count gives.
        (
            [SPLIT_ON[0], ("2025-08-01", "10-Q", 201), ("2025-12-01", "10-K/A", 200)],
            ["201.0 million (2025-08-01), then 200.0 million (2025-12-01)"],
        ),
        # A correction on each side of the split: both are told, the newest first.
        (
            [
                SPLIT_ON[0],
                ("2025-06-10", "10-K/A", 50.5),
                ("2025-08-01", "10-Q", 201.5),
                ("2025-12-01", "10-K/A", 203),
            ],
            [
                "201.5 million (2025-08-01), then 203.0 million (2025-12-01)",
                "200.0 million (2025-02-07), then 202.0 million (2025-06-10), counted as after "
                "every later split",
            ],
        ),
        # Rounding at the split and again after it is no correction.
        ([SPLIT_ON[0], ("2025-08-01", "10-Q", 203), ("2025-12-01", "10-K/A", 203.1)], []),
    ],
)
def test_a_small_correction_after_a_split_is_told(counts, lines) -> None:
    rows = [row for day, form, n in counts for row in told(day, form, Y24, shares=n * 1e6)]
    text = company_numbers("AAA", client=client(rows), now=LATE)
    said = [line for line in text.splitlines() if ", then " in line]
    assert said == [f"Shares, 2024-01-01 to 2024-12-31: {line}" for line in lines]
    assert ("Corrections: no period was told with another value later" in text) == (not lines)
    assert text.count("Read as a split") == 1
    assert "A share count told across a split may differ by up to 2%" in text


def test_a_company_with_a_cover_count_alone_is_unknown() -> None:
    text = ask(rows=told(K23, "10-K", ("", "2024-01-31"), cover=10))
    assert "so its numbers are unknown" in text


@pytest.mark.parametrize(
    ("status", "content", "words"),
    [
        (200, b"", "The SEC's answer could not be read, so the numbers of AAA are unknown."),
        (200, b"[]", "The SEC's answer could not be read, so the numbers of AAA are unknown."),
        (200, b"{}", "so its numbers are unknown here."),
        (200, b'{"facts": {}}', "so its numbers are unknown here."),
        (
            404,
            b"",
            "The SEC holds no figures for AAA, so its numbers are unknown. A fund has none.",
        ),
    ],
)
def test_an_empty_answer_is_unknown_and_is_asked_again(status, content, words) -> None:
    good, before = client(made_up()), read_rows()

    def answer(request: httpx.Request) -> httpx.Response:
        if "companyfacts" in str(request.url):
            return httpx.Response(status, content=content)
        return httpx.Response(200, content=good.get(str(request.url)))

    empty = SecClient(httpx.MockTransport(answer), sleep=lambda s: None)
    assert company_numbers("AAA", client=empty, now=NOW).endswith(words)
    # At the same moment the SEC is well again.
    assert "Sales: " in ask()
    assert read_rows() == before


def test_a_company_that_stopped_filing_is_told() -> None:
    text = company_numbers("AAA", client=client(made_up()), now=NOW + timedelta(days=300))
    assert "Its newest figures are 307 days old." in text


def test_what_cannot_be_answered_is_one_sentence() -> None:
    assert ask(symbol="SPY") == (
        "The SEC has no company with the ticker SPY, so its filings are unknown."
    )


def test_a_missing_contact_is_one_sentence_and_no_request() -> None:
    owner_settings.save_sec_contact("")
    alone = SecClient(httpx.MockTransport(lambda r: pytest.fail("a request was made")))
    assert company_numbers("AAA", client=alone, now=NOW) == owner_settings.SEC_CONTACT_MISSING


def test_short_numbers() -> None:
    said = [numbers_report.short(v) for v in (391.035e9, 3.412e12, -2.5e6, 2000, np.nan)]
    assert said == ["391.0 billion", "3.41 trillion", "-2.5 million", "2,000", "unknown"]
