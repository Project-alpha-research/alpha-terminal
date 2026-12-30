"""Ranks of made-up companies by their filed numbers: by hand, no look-ahead, one ledger row."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import many, numbers_report
from alpha_terminal.company.facts import COLUMNS, load_facts
from alpha_terminal.company.numbers import PARTS, history
from alpha_terminal.company.ranks import rank_companies, ranking
from alpha_terminal.company.sec import SecClient
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import DAY_DEFINITION, CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.panel_test import panel_test, part_of
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from pandas.testing import assert_frame_equal

pytestmark = pytest.mark.usefixtures("state")

DAY = pd.Timestamp("2024-03-01")
COMPANY_IDEAS = (
    "value", "quality", "growth", "strength", "value and quality", "growth and strength",
    "all four",
)  # fmt: skip
FLAT = ("assets", "equity", "current_assets", "current_debts", "long_debt")
VERDICTS = ("passed", "failed", "supported", "rejected", "significant", "proven", "validated")


# The numbers of many companies: copies on disk first, then the SEC until the time is used.
class Sec:
    """An SEC with a figure for each company; `NONE` files nothing."""

    def __init__(self, symbols: list[str]) -> None:
        self.symbols, self.asked = symbols, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            listed = {
                str(n): {"cik_str": n, "ticker": s, "title": s} for n, s in enumerate(self.symbols)
            }
            return httpx.Response(200, json=listed)
        symbol = self.symbols[int(url[-15:-5])]
        self.asked.append(symbol)
        if symbol == "NONE":
            return httpx.Response(404)
        fact = {"val": 7, "end": "2023-12-31", "filed": "2024-02-09", "form": "10-K"}
        facts = {"us-gaap": {"Assets": {"units": {"USD": [fact]}}}}
        return httpx.Response(200, json={"facts": facts})

    def client(self) -> SecClient:
        return SecClient(httpx.MockTransport(self), sleep=lambda s: None)


def test_a_copy_of_a_month_is_used_and_an_older_one_is_read_again() -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    sec = Sec(["AAA", "BBB", "CCC", "NONE"])
    now = datetime.now(UTC)
    load_facts("AAA", sec.client(), now - timedelta(days=29))
    load_facts("BBB", sec.client(), now - timedelta(days=31))
    sec.asked.clear()
    symbols = ["CCC", "BBB", "NONE", "AAA"]
    found, unknown, left = many.facts_of(symbols, 0, sec.client())
    assert (list(found), unknown, left, sec.asked) == (["AAA"], [], 3, [])
    found, unknown, left = many.facts_of(symbols, 100, sec.client())
    assert (sorted(found), unknown, left) == (["AAA", "BBB", "CCC"], ["NONE"], 0)
    assert sec.asked == ["CCC", "BBB", "NONE"]
    # Alone, the numbers of one company are still asked for again after a week.
    load_facts("AAA", sec.client(), now)
    assert sec.asked[-1] == "AAA"


# The rankings by hand: a panel of a few days and what was known on them.
def panel_of(close: pd.DataFrame) -> SimpleNamespace:
    volume = close * 0 + 1000
    return SimpleNamespace(open=close, high=close, low=close, close=close, volume=volume)


def flat(symbols: str, days: int = 3, price: float = 10.0) -> SimpleNamespace:
    index = pd.date_range(DAY, periods=days, freq="B")
    return panel_of(pd.DataFrame(price, index, list(symbols)))


def known(**figures: float) -> pd.DataFrame:
    """One row of `history`, known the day before the panel begins."""
    row = {"equity": 100.0, "shares": 10.0, "f_score": 7.0, "f_known": 9.0}
    row |= {"revenue": 120.0, "revenue_before": 100.0} | figures
    return pd.DataFrame([row], index=[DAY - pd.Timedelta(days=1)])


def last(idea: str, rows: dict[str, pd.DataFrame], panel: SimpleNamespace) -> list[float]:
    return ranking(idea, rows)(panel).iloc[-1].tolist()


def test_value_is_own_capital_over_market_value() -> None:
    rows = {s: known(equity=e) for s, e in zip("ABCD", (50, 100, 20, -5), strict=True)}
    found = last("value", rows, flat("ABCD"))
    assert found == pytest.approx([0.5, 1.0, 0.2, np.nan], nan_ok=True)
    assert np.isnan(last("value", {"A": known(shares=np.nan)}, flat("A")))


def test_among_equal_scores_the_cheaper_company_stands_first() -> None:
    # The day's ranks of value are 0.25, 0.5, 0.75 and 1; E has no value and F too few parts.
    rows = {s: known(equity=e) for s, e in zip("ABCD", (10, 20, 30, 40), strict=True)}
    rows |= {"E": known(equity=-5), "F": known(equity=-5, f_score=5, f_known=5)}
    a, _, c, _, e, f = last("quality", rows, flat("ABCDEF"))
    assert (a, c, e) == pytest.approx((0.77803, 0.77853, 0.77778), abs=5e-6)
    assert np.isnan(f)


def test_growth_needs_sales_a_year_before() -> None:
    rows = {"A": known(), "B": known(revenue_before=0.0), "C": known(revenue_before=np.nan)}
    assert last("growth", rows, flat("ABC")) == pytest.approx([0.2, np.nan, np.nan], nan_ok=True)


def test_strength_leaves_the_last_month_out() -> None:
    panel = flat("A", days=253)
    panel.close["A"] = 1.01 ** np.arange(253.0)
    assert last("strength", {"A": known()}, panel) == [pytest.approx(8.959, abs=0.01)]
    short = part_of(panel, panel.close.index[1:])
    assert np.isnan(last("strength", {"A": known()}, short))


def test_two_ideas_together_are_the_mean_of_their_ranks() -> None:
    # A is the cheapest of four and third best by quality; D has no quality.
    scores = {"A": 7.0, "B": 9.0, "C": 8.0, "D": 6.0}
    rows = {s: known(equity=90 - 10 * i, f_score=scores[s]) for i, s in enumerate("ABCD")}
    assert last("value and quality", rows, flat("ABCD"))[0] == 0.75
    rows["D"] = known(f_known=5.0)
    assert np.isnan(last("value and quality", rows, flat("ABCD"))[3])


def test_a_close_fills_a_gap_of_five_days_and_no_more() -> None:
    panel = flat("A", days=9)
    panel.close.iloc[1:8] = np.nan
    found = ranking("value", {"A": known()})(panel)["A"]
    assert found.notna().tolist() == [True] * 6 + [False] * 2 + [True]


# Made-up companies with four yearly reports and a balance in each August.
DAYS = pd.date_range("2022-01-03", periods=600, freq="B")


def filed_by(kind: str, equity: float) -> pd.DataFrame:
    """The reports of a company: `good` has all nine parts, `bad` none, a `bank` seven of seven."""
    rows = []

    def add(filed: str, form: str, start: str, end: str, figures: dict[str, float]) -> None:
        for name, value in figures.items():
            rows.append((name, 0, "" if name in FLAT else start, end, value, filed, form))

    for k, year in enumerate((2019, 2020, 2021, 2022, 2023)):
        sign = -1.0 if kind == "bad" else 1.0
        sales, income = 200 + sign * (20 * k + equity / 100), sign * (5 + 2 * k)
        figures = {
            "revenue": sales, "income": income, "cash_flow": income + 3 * sign,
            "cost": sales * (0.6 - sign * 0.04 * k), "assets": 300.0, "equity": equity,
            "current_assets": 60 + sign * 5 * k, "current_debts": 40.0,
            "long_debt": 60 - sign * 5 * k, "shares": 100 - sign * k,
        }  # fmt: skip
        if kind == "bank":
            del figures["current_assets"], figures["cost"]
        add(f"{year + 1}-02-10", "10-K", f"{year}-01-01", f"{year}-12-31", figures)
        balance = {"assets": 300.0, "equity": equity}
        add(f"{year + 1}-08-05", "10-Q", "", f"{year + 1}-06-30", balance)
    return pd.DataFrame(rows, columns=COLUMNS)


def names(count: int) -> list[str]:
    return [f"C{i:02d}" for i in range(count)]


def companies(count: int) -> dict[str, pd.DataFrame]:
    """The first third is the cheapest by far; good and bad ones take turns."""
    return {
        s: filed_by("good" if i % 2 else "bad", (9000.0 if i < count // 3 else 1000.0) - 10 * i)
        for i, s in enumerate(names(count))
    }


def noisy(count: int) -> SimpleNamespace:
    """Every company rises 0.05% a day, the first third 0.1% more, with a little noise."""
    noise = np.random.default_rng(3).normal(0, 0.002, (len(DAYS), count))
    rise = 0.0005 + 0.001 * (np.arange(count) < count // 3)
    return panel_of(pd.DataFrame(100 * np.cumprod(1 + rise + noise, axis=0), DAYS, names(count)))


@pytest.mark.parametrize("idea", COMPANY_IDEAS)
def test_a_correction_counts_from_the_next_business_day_only(idea: str) -> None:
    facts, panel, day = companies(24), noisy(24), DAYS[300]
    rows = {s: history(table) for s, table in facts.items()}
    plain = ranking(idea, rows)
    fixed = facts["C05"].query("filed == '2023-02-10'").copy()
    fixed["filed"], fixed["form"] = f"{day:%Y-%m-%d}", "10-K/A"
    fixed.loc[fixed["name"].isin(["equity", "revenue", "income"]), "value"] *= -0.5
    fixed.loc[fixed["name"].eq("revenue"), "value"] *= -1
    corrected = pd.concat([facts["C05"], fixed], ignore_index=True)
    with_it = ranking(idea, rows | {"C05": history(corrected)})
    before, after = plain(panel), with_it(panel)
    assert before.loc[day].notna().any()
    assert_frame_equal(before.loc[:day], after.loc[:day])
    assert (idea == "strength") == before.loc[DAYS[301]].equals(after.loc[DAYS[301]])
    # The same factor from the filings of that day alone, as the owner had it then.
    until = {s: history(table[table["filed"] <= f"{day:%Y-%m-%d}"]) for s, table in facts.items()}
    then = ranking(idea, until)(part_of(panel, slice(None, day)))
    assert_frame_equal(before.loc[:day], then, check_freq=False)
    found = panel_test(with_it, name=idea, horizon=20, panel=panel)["readings"]
    assert found["alphaPanelLookaheadChecked"] > 0
    assert (found["alphaPanelLookaheadFlags"], found["alphaPanelLookaheadErrors"]) == (0, 0)


def test_the_newest_figures_on_every_day_are_flagged() -> None:
    right = ranking("value", {s: history(table) for s, table in companies(24).items()})

    def wrong(panel: SimpleNamespace) -> pd.DataFrame:
        made = right(panel)
        return made * 0 + made.iloc[-1]

    found = panel_test(wrong, name="wrong", horizon=20, panel=noisy(24))["readings"]
    assert found["alphaPanelLookaheadFlags"] > 0


def test_a_top_third_that_gains_more_is_seen() -> None:
    factor = ranking("value", {s: history(table) for s, table in companies(24).items()})
    found = panel_test(factor, name="value", horizon=20, panel=noisy(24))
    assert found["readings"]["alphaPanelTopMeanPct"] > found["readings"]["alphaPanelBottomMeanPct"]
    assert "top third minus all markets +" in found["text"]
    (row,) = read_rows()
    assert (row["kind"], row["variants"]) == ("panel", 1)


# The whole call: the bars library and the copies of the filings on disk.
class Screener:
    """A terminal whose screener has the market value of each company; `caps` None: no answer."""

    caps: dict[str, float] | None = None
    asked = 0

    def get(self, path: str, params: dict) -> dict:
        assert (path, params) == ("/api/screener", {"provider": "lse"})
        Screener.asked += 1
        if self.caps is None:
            raise TerminalApiError("ALPHA Terminal does not answer.")
        row = {"asset_class": "stock", "exchange": "NYSE"}
        return {"data": [{**row, "symbol": s, "market_cap": cap} for s, cap in self.caps.items()]}


@pytest.fixture(autouse=True)
def screener(monkeypatch: pytest.MonkeyPatch) -> type[Screener]:
    monkeypatch.setattr(Screener, "caps", None)
    monkeypatch.setattr(Screener, "asked", 0)
    monkeypatch.setattr(numbers_report, "TerminalApi", Screener)
    return Screener


def said_verdicts(text: str) -> list[str]:
    """The verdict words of a text; the company that failed is no verdict on a result."""
    plain = text.lower().replace("a cheap company that failed is not in it", "")
    return [word for word in VERDICTS if word in plain]


def store(panel: SimpleNamespace, facts: dict[str, pd.DataFrame]) -> None:
    known_bars = {}
    for symbol in panel.close:
        frame = pd.DataFrame({f: getattr(panel, f)[symbol] for f in vars(panel)})
        known_bars[Market(symbol, "stock")] = CleanBars(frame, 0, {})
    today = panel.close.index[-1].date() + timedelta(days=1)
    refresh(TerminalApi(), list(known_bars), Pacer(), today=today, known=known_bars)
    folder = state_dir() / "company"
    folder.mkdir(parents=True)
    listed = {s: {"cik_str": n, "ticker": s, "title": s} for n, s in enumerate(panel.close, 1)}
    (folder / "tickers.json").write_text(json.dumps(listed))
    for symbol, table in facts.items():
        own = folder / str(listed[symbol]["cik_str"]).zfill(10)
        own.mkdir()
        table.to_parquet(own / "facts.parquet", index=False)
        read_at = datetime.now(UTC).isoformat()
        (own / "facts.json").write_text(json.dumps({"read_at": read_at}))


@pytest.mark.parametrize("idea", COMPANY_IDEAS)
def test_the_whole_answer_is_short_and_one_try(idea: str, screener: type[Screener]) -> None:
    facts, panel = companies(42), noisy(42)
    facts["C41"] = facts["C41"].query("name != 'equity' and name != 'revenue'")
    store(panel, facts)
    # Shares told in the report of 2023: 100 less 4 for a good company, plus 4 for a bad one.
    newest = panel.close.iloc[-1]
    screener.caps = {s: newest[s] * (96 if i % 2 else 104) for i, s in enumerate(names(42))}
    for symbol, times in zip(names(8), (4, 1.4, 5, 1 / 6, 7, 8, 9, 1 / 1.4), strict=True):
        screener.caps[symbol] /= times
    got = rank_companies(idea)
    text = str(got)
    assert len(text) < 3000
    assert "42 of 42 companies read, 0 unknown." in text and "Ask again" not in text
    missing = 0 if idea in ("quality", "strength") else 1
    assert f"{42 - missing} of the 42 companies read have a value" in text
    assert f"{missing} left out" in text
    assert "few of the nine parts" in text
    assert text.count("a cheap company that failed is not in it") == 1
    assert text.count("survivors only") == 1
    assert (
        "Ranks use each figure from the US business morning after its filing day. "
        "Corrections count in the same way." in text
    )
    checked = idea not in ("growth", "strength", "growth and strength")
    assert screener.asked == checked
    assert ("C06, C05, C04, C03, C02. Check these: a split" in text) == checked
    assert got.data["readings"]["alphaPanelLookaheadFlags"] == 0
    assert not said_verdicts(text)
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["options"]["name"]) == ("panel", 1, idea)


def test_a_silent_screener_leaves_its_line_out() -> None:
    store(noisy(42), companies(42))
    assert "Check these" not in str(rank_companies("Value"))


def test_ten_companies_are_too_few_and_nothing_is_tested() -> None:
    owner_settings.save_sec_contact("Test Person test@example.invalid")
    facts = companies(42)
    store(noisy(42), {s: facts[s] for s in names(10)})
    for idea in ("value", "nine parts"):
        text = str(rank_companies(idea, seconds=0))
        assert text.startswith("10 of 42 companies read, 0 unknown. Ask again for the rest.")
        assert "40" in text
    assert read_rows() == []


def test_without_a_contact_the_text_says_what_to_do() -> None:
    store(noisy(42), {})
    assert owner_settings.SEC_CONTACT_MISSING in str(rank_companies("value"))


def test_an_unknown_idea_and_a_wrong_horizon_are_one_sentence() -> None:
    text = str(rank_companies("size"))
    assert all(name in text for name in (*COMPANY_IDEAS, "nine parts"))
    assert "whole number of days" in str(rank_companies("value", horizon=0))
    assert "bars library" in str(rank_companies("value"))
    assert read_rows() == []


def test_nine_parts_by_hand() -> None:
    kinds = {s: ("good", "bad", "bank")[i % 3] for i, s in enumerate(names(42))}
    rise = np.array([{"good": 1.002, "bad": 1.001, "bank": 1.004}[k] for k in kinds.values()])
    close = pd.DataFrame(100 * rise ** np.arange(len(DAYS))[:, None], DAYS, list(kinds))
    store(panel_of(close), {s: filed_by(kind, 1000.0) for s, kind in kinds.items()})
    got = rank_companies("nine parts")
    # 1.002^20 is 1.040770, 1.001^20 is 1.020191 and 1.004^20 is 1.083114.
    margin, profit = got.data["parts"]["f_margin"], got.data["parts"]["f_profit"]
    assert margin["diff"] == pytest.approx(0.020579, abs=1e-6)
    assert (margin["yes"], margin["no"], margin["above"]) == (14, 14, 1.0)
    assert profit["diff"] == pytest.approx((0.040770 + 0.083114) / 2 - 0.020191, abs=1e-6)
    assert (profit["yes"], profit["no"]) == (28, 14)
    assert margin["range"] == pytest.approx((0.020579, 0.020579), abs=1e-6)
    assert margin["earlier"] == pytest.approx(margin["recent"])
    # A bank has seven known parts, so it is not among the companies with all nine.
    score = got.data["parts"]["score"]
    assert (score["yes"], score["no"], score["diff"]) == (14, 14, pytest.approx(margin["diff"]))
    # Every 20th day from the first with figures, while the exit is still in the bars.
    first = DAYS.get_loc(pd.Timestamp(got.data["first_day"]))
    assert margin["days"] == len(range(first, len(DAYS) - 21, 20))
    text = str(got)
    assert "Ten looks at once: the best of ten is high by luck alone." in text
    assert "not after costs" in text and "survivors only" in text and DAY_DEFINITION in text
    assert all(words in text for words in PARTS.values())
    assert len(text) < 3000
    assert not said_verdicts(text)
    (row,) = read_rows()
    assert (row["kind"], row["variants"], len(row["variant_sharpes"])) == ("panel", 10, 0)
    assert (row["market"], row["costs"]["pct"]) == ("PANEL:stock|1d", 0.0)
    assert (row["options"]["name"], row["options"]["horizon"]) == ("nine parts", 20)


def test_nine_parts_on_a_day_read_nothing_filed_later() -> None:
    facts, panel, day = companies(42), noisy(42), f"{DAYS[300]:%Y-%m-%d}"
    store(panel, facts)
    whole = rank_companies("nine parts").data["table"]
    for symbol, table in facts.items():
        fixed = table[table["filed"] == "2023-02-10"].assign(filed=day, form="10-K/A")
        fixed.loc[fixed["name"].isin(["income", "cash_flow"]), "value"] *= -1
        own = state_dir() / "company" / str(int(symbol[1:]) + 1).zfill(10)
        pd.concat([table, fixed]).to_parquet(own / "facts.parquet", index=False)
    again = rank_companies("nine parts").data["table"]
    assert_frame_equal(whole.loc[:day], again.loc[:day])
    assert not whole.loc[day:].equals(again.loc[day:])
    assert [row["variants"] for row in read_rows()] == [10, 10]
    assert len(read_rows()[0]["variant_sharpes"]) == 10
