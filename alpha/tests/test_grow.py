"""What a monthly deposit would have become, on a made-up name, worked out by hand."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.kinds import KIND_WORDS
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.grow import grow
from alpha_terminal.grow_text import _rate
from alpha_terminal.reports.words import FORBIDDEN_WORDS, NOT_DEFINED

Store = Callable[..., pd.DatetimeIndex]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    """Weekday bars of AAA; 100 on every bar unless `price` gives them. No outside data at first."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "main"

    def outside(name: str, rows: dict[str, float]) -> None:
        path = root / "context" / "fred" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = {"obs_date": list(rows), "value": list(rows.values()), "known_from": list(rows)}
        pd.DataFrame(table).to_parquet(path, index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))

    def write(
        first: str = "2020-01-01",
        last: str = "2021-12-31",
        price: Callable[[np.ndarray], np.ndarray] | None = None,
        paid: dict[str, float] | None = None,
        rate: dict[str, float] | None = None,
        prices: dict[str, float] | None = None,
        lift: float = 1.0,
    ) -> pd.DatetimeIndex:
        days = pd.bdate_range(first, last)
        since = (days - days[0]).days.to_numpy()
        path = np.full(len(days), 100.0) if price is None else price(since)
        for folder in ("bars", "actions"):
            (root / "store" / folder).mkdir(parents=True, exist_ok=True)
        table = {"ts": days.tz_localize("UTC"), "volume": 1.0}
        table |= dict.fromkeys(("open", "high", "low", "close"), path)
        table["close"] = path * lift
        pd.DataFrame(table).to_parquet(root / "store/bars/AAA.parquet", index=False)
        actions = [
            {"action_type": "dividend", "ex_date": day, "amount": cash}
            for day, cash in (paid or {}).items()
        ]
        (root / "store/actions/AAA.json").write_text(json.dumps(actions))
        if rate:
            outside("DFF", rate)
        if prices:
            outside("CPIAUCSL", prices)
        return days

    return write


def test_flat_prices_give_the_money_back(store: Store) -> None:
    store()
    grown = grow("AAA", monthly=100, commission_pct=0)
    now = grown.data["reading"]
    assert (now["payments"], now["paid_in"], now["value"]) == (24, 2400.0, 2400.0)
    assert now["per_year_pct"] == pytest.approx(0.0, abs=1e-9)
    assert now["worst_fall_pct"] == 0.0
    assert "100 dollars a month, 2,400.00 dollars paid in." in grown.text
    assert "2,400.00  0.00%" in grown.text
    assert "Commission 0: not after costs." in grown.text


def test_the_default_commission_is_taken_off_each_purchase(store: Store) -> None:
    store()
    now = grow("AAA", monthly=100).data["reading"]
    assert now["value"] == pytest.approx(2400 / 1.001)
    assert round(now["value"], 2) == 2397.60
    assert round(now["per_year_pct"], 3) == -0.096
    assert now["commission"] == pytest.approx(2400 - 2400 / 1.001)


def test_a_dividend_buys_more_shares_on_its_ex_date(store: Store) -> None:
    store(paid={"2020-02-05": 1.0})
    now = grow("AAA", monthly=100, commission_pct=0).data["reading"]
    assert now["value"] == pytest.approx(2402.0)
    assert now["dividends"] == pytest.approx(2.0)
    assert round(now["per_year_pct"], 3) == 0.080
    assert now["without_dividends"]["value"] == pytest.approx(2400.0)
    without = grow("AAA", monthly=100, commission_pct=0, dividends=False)
    assert without.data["reading"]["value"] == pytest.approx(2400.0)
    assert without.text.count("Without dividends") == 1
    assert "each dividend buys more shares" not in without.text
    assert "Dividends received: left out." in without.text


def test_shares_bought_on_the_ex_date_get_no_dividend(store: Store) -> None:
    store(paid={"2020-01-01": 5.0, "2020-02-03": 1.0})  # both are days of a payment
    assert grow("AAA", monthly=100).data["reading"]["dividends"] == pytest.approx(1 / 1.001)


def test_it_buys_at_the_open_and_is_worth_the_last_close(store: Store) -> None:
    store(lift=1.10)  # each open 100, each close 110: 24 shares at 110
    now = grow("AAA", monthly=100, commission_pct=0).data["reading"]
    assert now["value"] == pytest.approx(2640.0)


def test_ten_percent_a_year_is_read_as_ten_percent(store: Store) -> None:
    store(price=lambda days: 100 * 1.10 ** (days / 365.25))
    grown = grow("AAA", monthly=100, commission_pct=0)
    now = grown.data["reading"]
    assert round(now["value"], 2) == 2653.98
    assert now["per_year_pct"] == pytest.approx(10.0, abs=1e-6)
    assert "2,653.98  10.00%" in grown.text


def test_a_payment_in_the_dollars_of_the_last_day(store: Store) -> None:
    store(prices={"2019-12-01": 200.0, "2021-12-01": 220.0})
    grown = grow("AAA", start_with=100, commission_pct=0)
    real = grown.data["reading"]["after_inflation"]
    assert real["paid_in"] == pytest.approx(110.0)
    assert real["value"] == pytest.approx(100.0)
    years = (pd.Timestamp("2021-12-31") - pd.Timestamp("2020-01-01")).days / 365.25
    assert real["per_year_pct"] == pytest.approx(((100 / 110) ** (1 / years) - 1) * 100)
    assert "(consumer prices as published by then): paid in 110.00, value 100.00" in grown.text
    assert "100 dollars at the start" in grown.text
    assert "After inflation" not in grow("AAA", start_with=1, after_inflation=False).text


def test_a_rate_just_under_zero_reads_as_zero() -> None:
    assert [_rate(value) for value in (-1e-9, 1.234, None)] == ["0.00%", "1.23%", NOT_DEFINED]


def test_without_consumer_prices_on_the_first_day_it_says_from_when(store: Store) -> None:
    store(last="2020-06-30", prices={"2020-03-10": 200.0, "2020-06-01": 201.0})
    # Known from the day itself, so usable from the end of the next day: the bar of 11 March.
    text = grow("AAA", monthly=100).text
    assert "After inflation is left out: consumer prices are not known on each payment; " in text
    assert "it works from 2020-03-11." in text
    assert grow("AAA", monthly=100, start="2020-03-11").data["reading"]["after_inflation"]


def test_cash_earns_the_rate_of_the_bar_before(store: Store) -> None:
    store(last="2020-01-06", rate={"2019-12-30": 3.6, "2020-01-02": 7.2})
    # 3.6% is known on the bars of 1 and 2 January, 7.2% on the bar of 3 January. So 1 day, 1 day,
    # then 3 days over the weekend at the new rate.
    kept = grow("AAA", start_with=10_000).data["reading"]["cash"]
    assert kept["value"] == pytest.approx(10_000 * 1.0001 * 1.0001 * 1.0006)


def test_bars_without_a_known_rate_are_counted(store: Store) -> None:
    store(last="2020-01-10", rate={"2020-01-02": 3.6})  # known from the bar of 3 January on
    said = "The Fed funds rate is known on 5 of 7 bars; cash earns nothing on the others."
    assert said in grow("AAA", start_with=10_000).text


def test_the_worst_fall_is_of_one_share_with_its_dividends(store: Store) -> None:
    def price(days: np.ndarray) -> np.ndarray:
        return np.where(days < 400, 100.0, 79.0)

    fell = pd.Timestamp("2020-01-01") + pd.Timedelta(days=400)
    store(price=price, paid={f"{fell:%Y-%m-%d}": 1.0})
    now = grow("AAA", monthly=100).data["reading"]
    assert now["worst_fall_pct"] == pytest.approx(20.0)
    assert now["without_dividends"]["worst_fall_pct"] == pytest.approx(21.0)


def test_bars_after_the_end_change_nothing(store: Store, without_repeat) -> None:
    store(paid={"2020-02-05": 1.0, "2021-08-02": 1.0}, prices={"2019-12-01": 200.0})
    first = grow("AAA", monthly=100, end="2020-12-31")
    store(
        price=lambda days: np.where(days <= 365, 100.0, 7.0),
        paid={"2020-02-05": 1.0, "2021-08-02": 9.0},
        prices={"2019-12-01": 200.0, "2021-02-01": 999.0},
    )
    second = grow("AAA", monthly=100, end="2020-12-31")
    assert first.data["reading"] == second.data["reading"]
    assert first.text.replace("run 1,", "") == without_repeat(second.text).replace("run 2,", "")
    assert first.data["reading"]["to"] == "2020-12-31"


def test_later_starts_stand_beside_the_first_when_the_bars_allow(store: Store) -> None:
    store(first="2004-01-01", last="2020-12-31", price=lambda days: 100 + days / 100)
    grown = grow("AAA", monthly=100)
    assert [one["from"] for one in grown.data["later"]] == ["2009-01-01", "2014-01-01"]
    alone = grow("AAA", monthly=100, start="2009-01-01").data["reading"]
    assert grown.data["later"][0] == alone
    assert "The start day matters:\nStart " in grown.text
    assert len(grown.text) < 2000
    store()
    assert "too short for a later start" in grow("AAA", monthly=100).text


def test_new_bars_name_the_first_run_of_the_same_plan(store: Store) -> None:
    said = "The same test was made before on older bars: run 1 on"
    store()
    assert said not in grow("AAA", monthly=100).text
    store(last="2022-01-03")
    assert said in grow("AAA", monthly=100).text
    assert said not in grow("AAA", monthly=200).text
    assert said not in grow("AAA", monthly=100, start="2020-02-03").text


def test_one_row_and_no_try(store: Store) -> None:
    store()
    grown = grow("aaa_long", monthly=100)
    [row] = read_rows()
    assert (row["source"], row["kind"], row["variants"]) == ("grow", "grow", 0)
    assert (row["market"], row["bar_count"]) == ("AAA|1d", 523)
    assert (row["costs"]["pct"], row["costs"]["from"]) == (0.1, "default")
    assert row["options"]["monthly"] == 100
    assert earlier_looks([row], "AAA|1d", "")[0] == 0
    assert "Recorded as run 1, not counted as a try." in grown.text
    assert KIND_WORDS["grow"] == "Savings plan"
    assert list(runs_frame([row])["k_grow"]) == [1.0]


def test_the_whole_text_is_short_with_every_part_in_it(store: Store) -> None:
    months = [f"{month:%Y-%m-%d}" for month in pd.date_range("1992-12-01", "2020-12-01", freq="MS")]
    store(
        first="1993-01-29",
        last="2020-12-31",
        paid={"2000-02-01": 1.0},
        rate={"1993-02-10": 3.0, "2020-12-01": 1.0},  # most bars have no rate, which is a note
        prices={month: 100.0 + at for at, month in enumerate(months)},
    )
    grown = grow("AAA", start_with=1_234_567.5, monthly=123_456.75)
    assert "1,234,567.50 dollars at the start and 123,456.75 dollars a month" in grown.text
    assert len(grown.data["later"]) == 2
    for part in ("Kept in cash", "return a year after inflation", "After inflation", "Recorded"):
        assert part in grown.text
    assert len(grown.text) < 2000


def test_a_damaged_ledger_keeps_the_answer(store: Store) -> None:
    store()
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("{\n")
    text = grow("AAA", monthly=100).text
    assert "Not recorded; not in the try count. The run ledger" in text
    assert "2,397.60" in text


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        ({}, "Nothing is paid in."),
        ({"monthly": -5}, "monthly is -5, not an amount"),
        ({"monthly": 5, "start": "soon"}, "start is 'soon', not a day"),
        ({"monthly": 5, "end": ["x"]}, "end is ['x'], not a day"),
        ({"monthly": 5, "start": "2030-01-01"}, "No bars between these days. The files of AAA go"),
    ],
)
def test_what_cannot_be_worked_out_is_one_sentence(store: Store, asked: dict, said: str) -> None:
    store()
    assert grow("AAA", **asked).text.startswith(said)
    assert read_rows() == []


def test_words_and_the_entry(store: Store) -> None:
    store()
    text = grow("AAA", monthly=100).text
    assert "The same money in cash is left out: This computer has no file" in text
    assert "After inflation is left out: This computer has no file" in text
    assert "chosen with hindsight. Taxes are left out." in text
    assert "$" not in text
    assert not set(text.lower().split()) & set(FORBIDDEN_WORDS)
    assert grow("ZZZ", monthly=1).text.startswith("No long history of ZZZ on this computer.")
    [tool] = [t for t in load_tools() if t.call == "alpha_terminal.grow:grow"]
    assert "grow from alpha_terminal.grow" in tool.prompt
