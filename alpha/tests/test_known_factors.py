"""`known_factors`: how much of a run anyone could buy. Every market and file here is made up.

Each case makes a real run through our engine on made-up library bars, long files and a made-up
screener. The split and the basket by hand are in `test_known_factors_parts.py`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.known_factors import known_factors, parts, report
from alpha_terminal.long_test import long_test
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import bars_store

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
SURVIVORS_ONLY = "The momentum basket holds survivors only, so it looks better than life."
BEFORE_COSTS = "The published months are before costs and need short selling."
OTHER_MOMENTUM = (
    "This table has the published momentum effect in place of our basket, so what is left can "
    "differ from the daily table."
)
SIZE = 960  # to 2023-09-05: 43 whole months
NAMES = ["SPY", "Mom12m", "BM", "Size", "STreversal"]
SCREENER = [
    {"symbol": "AAA", "exchange": "XETRA", "asset_class": "stock", "sector": "Utilities"},
    {"symbol": "AAA", "exchange": "NASDAQ", "asset_class": "stock", "sector": "Technology"},
    {"symbol": "XLK", "exchange": "NYSE", "asset_class": "etf", "sector": None},
]


class Screener:
    """The terminal, which here answers the screener alone."""

    def get(self, path: str, params: dict) -> dict:
        assert (path, params) == ("/api/screener", {"provider": "lse"})
        return {"data": SCREENER}


def days(size: int = SIZE, first: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(first, periods=size)


def frame(moves: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Bars whose close moves by `moves` (all but the first); each open is the close before."""
    close = 100 * np.cumprod(1 + np.r_[0.0, moves[1:]])
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    table = {"open": opened, "high": high, "low": low, "close": close, "volume": 1e3}
    return pd.DataFrame(table, index=index)


def with_ts(bars: pd.DataFrame) -> pd.DataFrame:
    out = bars.reset_index(drop=True)
    out.insert(0, "ts", bars.index.as_unit("s").asi8)
    return out


def noise(seed: int, spread: float = 0.01, mean: float = 0.0003, size: int = SIZE) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, spread, size)


def put_library(markets: dict[tuple[str, str], pd.DataFrame]) -> None:
    rows = {}
    for (symbol, asset_class), bars in markets.items():
        bars_store._write_bars(symbol, bars)
        rows[symbol] = {
            "symbol": symbol,
            "asset_class": asset_class,
            "rows": len(bars),
            "first": f"{bars.index[0]:%Y-%m-%d}",
            "last": f"{bars.index[-1]:%Y-%m-%d}",
            "refreshed_at": "2026-12-01",
            "findings": 0,
        }
    bars_store._write_index(rows)


def put_long(folder: Path, symbol: str, bars: pd.DataFrame) -> None:
    root = folder / "main" / "store"
    for name in ("bars", "actions"):
        (root / name).mkdir(parents=True, exist_ok=True)
    table = bars.reset_index(drop=True)
    table.insert(0, "ts", bars.index.tz_localize("UTC"))
    table.to_parquet(root / "bars" / f"{symbol}.parquet", index=False)
    (root / "actions" / f"{symbol}.json").write_text("[]")


def put_published(folder: Path, months: pd.PeriodIndex, names: tuple[str, ...] = ()) -> None:
    root = folder / "main" / "context" / "osap" / "portfolios"
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9)
    table = pd.concat(
        pd.DataFrame(
            {
                "signal": name,
                "month": months.to_timestamp("M").date,
                "long_short_return": rng.normal(0.004, 0.03, len(months)),
                "published_year": 1993,
                "release": "2026.10",
                "known_from": pd.Timestamp("2026-11-20").date(),
                "known_basis": "download",
            }
        )
        for name in names or NAMES[1:]
    )
    path = root / "2026.10.parquet"
    table.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    )


@pytest.fixture(autouse=True)
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """24 stocks, SPY and two sector funds in the library; other bars in the long files."""
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(parts, "TerminalApi", Screener)
    monkeypatch.setattr(parts, "lookup", lambda symbol: "stock")

    def no_bars(symbol: str, **_: object) -> pd.DataFrame:
        raise parts.SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr(parts, "load_bars", no_bars)
    index, spy = days(), noise(1)
    markets = {("SPY", "etf"): frame(spy, index), ("XLK", "etf"): frame(spy + noise(2), index)}
    for k in range(24):
        own = noise(100 + k, 0.012, 0.0002 + 0.00003 * k)
        markets["AAA" if k == 0 else f"S{k:02d}", "stock"] = frame(0.9 * spy + own, index)
    put_library(markets)
    put_long(tmp_path / "data", "SPY", frame(noise(50), index))
    put_long(tmp_path / "data", "XLK", frame(noise(50) + noise(51), index))
    put_published(tmp_path / "data", pd.period_range("2015-01", "2022-10", freq="M"))
    return tmp_path / "data"


def backtest(
    bars: pd.DataFrame, symbol: str = "AAA", script: str = HOLD, frame: str = "1d", pct: float = 0
) -> int:
    AlphaEngine().run(script, with_ts(bars), symbol, frame, {"commission_pct": pct})
    return len(read_rows())


def held(symbol: str) -> pd.DataFrame:
    return bars_store._read_bars(symbol)


# --- through a run ---------------------------------------------------------------------------


def amounts(found: object) -> float:
    day = found.data["day"]
    return sum(p["earned"] for p in day["parts"]) + day["left"]


def test_the_amounts_add_up_to_the_runs_own_mean_day() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 6} for i in range(2, len(df) - 8, 9)]'
    found = known_factors(backtest(held("AAA"), script=script, pct=0.1))
    assert [p["name"] for p in found.data["day"]["parts"]] == ["SPY", "XLK less SPY", "momentum"]
    from alpha_terminal.engine.run_store import load_result

    result = load_result(read_rows()[0]["result_sha256"])
    kept = pd.Series(result["returns"], index=pd.to_datetime(result["ts"], unit="s"))
    kept = kept[found.data["first"] : found.data["last"]]
    assert found.data["day"]["n"] == len(kept)
    assert amounts(found) == pytest.approx(kept.mean() * 252, abs=1e-9)
    assert f"no value: {SIZE - 1 - len(kept)}." in found.text
    assert "commission 0.10% a side" in found.text and SURVIVORS_ONLY in found.text


def test_all_days_are_used_when_the_basket_is_not_there() -> None:
    market = held("SPY") * 1.0
    found = known_factors(backtest(market, "SPY"), sector="")
    # It leaves at the open of the last bar, which is the close before: that day adds nothing.
    whole = 252 * market["close"].pct_change().iloc[1:-1].sum() / (SIZE - 1)
    assert found.data["day"]["n"] < SIZE - 1  # the basket needs a first year
    bars_store._write_index(
        {"SPY": bars_store.index()[0] | {"symbol": "SPY", "asset_class": "etf"}}
    )
    alone = known_factors(1)
    assert alone.data["day"]["n"] == SIZE - 1
    assert amounts(alone) == pytest.approx(whole, abs=1e-9)
    assert "Momentum basket: left out" in alone.text


def test_holding_spy_is_a_slope_of_one_on_its_own_source(data: Path) -> None:
    here = known_factors(backtest(held("SPY"), "SPY"))
    assert here.data["day"]["parts"][0]["slope"] == pytest.approx(1, abs=0.01)
    assert "LSE" in here.text and SURVIVORS_ONLY in here.text
    long = known_factors(backtest(frame(noise(50), days()), "SPY_LONG"))
    assert [p["name"] for p in long.data["day"]["parts"]] == ["SPY"]
    assert long.data["day"]["parts"][0]["slope"] == pytest.approx(1, abs=0.01)
    assert "long files" in long.text
    assert "the library covers other years and another clock" in long.text
    # The two sources hold other series, so the wrong one would show no slope at all.
    mixed = known_factors(backtest(frame(noise(50), days()), "SPY"))
    assert abs(mixed.data["day"]["parts"][0]["slope"]) < 0.2
    # The call names the bars, so a script's line cannot send the run to the other source.
    lined = known_factors(backtest(held("SPY"), "SPY", f"# run: SPY_LONG 1d\n{HOLD}"))
    assert lined.data["day"]["parts"][0]["slope"] == pytest.approx(1, abs=0.01)


def test_a_long_test_run_is_read_on_the_long_files_and_says_where_its_dividends_went(
    data: Path,
) -> None:
    """`long_test` records the plain name, so only the source on the row tells the long files."""
    paid = {"action_type": "dividend", "ex_date": f"{days()[500]:%Y-%m-%d}", "amount": 2.0}
    (data / "main" / "store" / "actions" / "SPY.json").write_text(json.dumps([paid]))
    number = long_test(HOLD, "SPY", cash=False, commission_pct=0).data["run"]
    row = read_rows()[-1]
    assert row["market"] == "SPY|1d" and row["readings"]["alphaDividends"] > 0
    found = known_factors(number)
    assert [p["name"] for p in found.data["day"]["parts"]] == ["SPY"]
    assert found.data["day"]["parts"][0]["slope"] == pytest.approx(1, abs=0.01)
    assert "the long files on this computer, session hours alone" in found.text
    assert "LSE's daily bars" not in found.text
    assert "the library covers other years and another clock" in found.text
    assert "left out on both sides" not in found.text
    assert report.INCOME_INSIDE in found.text
    assert len(found.text) < 3000
    # On the ex-date the run gains the dividend and its market does not.
    table = found.data["table"].loc[days()[500]]
    before = frame(noise(50), days())["close"].iloc[499]
    assert table["run"] - table["SPY"] == pytest.approx(2 / before)
    prices = long_test(HOLD, "SPY", cash=False, dividends=False).data["run"]
    assert "dividends are left out on both sides" in known_factors(prices).text


def test_interest_in_a_run_is_said_too() -> None:
    text = known_factors(backtest(held("AAA").assign(cash_rate=3.0))).text
    assert "alphaCashInterest" in read_rows()[0]["readings"]
    assert "LSE's daily bars" in text and report.INCOME_INSIDE in text
    assert "left out on both sides" not in text


def test_a_long_stock_takes_its_fund_from_the_long_files(data: Path) -> None:
    number = backtest(frame(noise(50) + noise(60, 0.004), days()), "AAA_LONG")
    found = known_factors(number)
    assert [p["name"] for p in found.data["day"]["parts"]] == ["SPY", "XLK less SPY"]
    assert "no long file for XLY" in known_factors(number, sector="XLY").text


def test_the_sector_is_that_of_the_us_row_and_can_be_named_or_left_out() -> None:
    number = backtest(held("AAA"))
    assert "XLK" in known_factors(number).text
    table = known_factors(number).data["table"]
    fund, spy = (held(name)["close"].pct_change()[table.index] for name in ("XLK", "SPY"))
    assert table["XLK less SPY"].to_numpy() == pytest.approx((fund - spy).to_numpy())
    assert "today's sector" in known_factors(number).text
    without = known_factors(number, sector="")
    assert [p["name"] for p in without.data["day"]["parts"]] == ["SPY", "momentum"]
    named = known_factors(backtest(held("S05"), "S05"), sector="xlk")
    assert "XLK less SPY" in [p["name"] for p in named.data["day"]["parts"]]


def test_a_stock_without_a_sector_and_markets_that_have_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = known_factors(backtest(held("S05"), "S05"))
    assert "no sector on record" in found.text
    assert len(found.data["day"]["parts"]) == 2
    assert (
        "a fund, a coin or a currency has none" in known_factors(backtest(held("XLK"), "XLK")).text
    )
    monkeypatch.setattr(parts, "lookup", lambda symbol: "etf")
    assert (
        "a fund, a coin or a currency has none" in known_factors(backtest(held("S05"), "QQQ")).text
    )


def test_a_coin_has_no_sector_and_keeps_its_weekends() -> None:
    index = pd.date_range("2020-01-01", periods=1200)
    coin = frame(noise(7, 0.03, 0.001, 1200), index)
    found = known_factors(backtest(coin, "BTC/USD"))
    assert "a fund, a coin or a currency has none" in found.text
    first, last = (pd.Timestamp(found.data[key]) for key in ("first", "last"))
    before = held("SPY").index[held("SPY").index.get_loc(first) - 1]
    # The last coin bar is the last day here, and the run leaves at its open, the close before.
    assert last == index[-1]
    grown = coin["close"].iloc[-2] / coin["close"][before]
    assert np.prod(1 + found.data["table"]["run"]) == pytest.approx(grown)
    assert re.search(
        r"Days that only one side traded: \d+; each is in the next day both traded", found.text
    )


def test_a_first_weekend_is_in_the_split_and_not_left_out() -> None:
    index = pd.date_range("2020-01-03", periods=600)  # its first bar is a Friday
    coin = frame(noise(7, 0.03, 0.001, 600), index)
    bars_store._write_index({"SPY": next(r for r in bars_store.index() if r["symbol"] == "SPY")})
    found = known_factors(backtest(coin, "BTC/USD"))
    assert found.data["first"] == pd.Timestamp("2020-01-06")
    before = coin["close"].iloc[3] / coin["close"].iloc[0] - 1
    # The run enters at the open of its first bar, which is the close of that bar's day before.
    assert found.data["table"]["run"].iloc[0] == pytest.approx(before)
    # Its last bar is a Tuesday, so no day at the end is outside either.
    assert index[-1].dayofweek < 5 and "Days left out" not in found.text


def test_a_part_that_does_not_fit_is_named_with_its_reason() -> None:
    found = known_factors(backtest(held("AAA").iloc[-39:]))
    assert [p["name"] for p in found.data["day"]["parts"]] == ["SPY", "XLK less SPY"]
    assert "momentum: left out (3 factors need at least 40 observations, got 38)." in found.text
    assert report.TOO_ALIKE in found.text
    assert report.TOO_ALIKE not in known_factors(backtest(held("AAA"))).text


def test_a_short_run_and_other_runs_are_one_sentence_and_no_row() -> None:
    number = backtest(held("AAA").iloc[:31])
    before = ledger_path().read_bytes()
    text = str(known_factors(number))
    assert "need at least 36" in text
    assert "\n" not in text and "%" not in text
    assert "\n" not in str(known_factors(9))
    assert ledger_path().read_bytes() == before
    flat = str(known_factors(backtest(held("AAA"), script="trades = []")))
    assert "do not vary" in flat and "\n" not in flat
    hours = held("AAA").set_axis(pd.date_range("2020-01-01", periods=SIZE, freq="h"))
    hourly = str(known_factors(backtest(hours, frame="1h")))
    assert "daily" in hourly and "\n" not in hourly


def test_spy_that_cannot_be_read_is_one_sentence() -> None:
    bars = held("AAA")
    bars_store._file("SPY").unlink()
    text = str(known_factors(backtest(bars)))
    assert "SPY" in text and "\n" not in text


def test_a_loss_has_amounts_and_no_share() -> None:
    losing = held("AAA")["close"].pct_change().fillna(0).to_numpy() - 0.004
    found = known_factors(backtest(frame(losing, days())))
    assert found.data["day"]["total"] < 0
    assert "No share, because the run lost money." in found.text
    assert "of this return is owning the market" not in found.text
    assert "Share" not in found.text


def test_a_gain_has_the_share_of_the_market_as_it_is() -> None:
    found = known_factors(backtest(held("AAA")))
    day = found.data["day"]
    share = day["parts"][0]["earned"] / day["total"]
    assert day["total"] > 0
    assert f"About {share:.0%} of this return is owning the market." in found.text


# --- the months ------------------------------------------------------------------------------


def monthly_text(found: object) -> str:
    return found.text.split("By month")[1]


def test_forty_one_shared_months_hold_three_parts(data: Path) -> None:
    whole = days().to_period("M").unique()[1:-1]
    put_published(data, whole[:41])
    found = known_factors(backtest(held("AAA")))
    assert found.data["month"]["n"] == 41
    assert [p["name"] for p in found.data["month"]["parts"]] == NAMES[:3]
    assert "Left out to fit: Size, STreversal" in monthly_text(found)
    assert f"{whole[40]}" in monthly_text(found)
    # Twelve months are a year: the total is 12 x the mean of the run's own months.
    close = held("AAA")["close"]
    ends = close.groupby(close.index.to_period("M")).last().pct_change()[whole[:41]]
    assert found.data["month"]["total"] == pytest.approx(12 * ends.mean())


def test_thirty_shared_months_are_a_sentence(data: Path) -> None:
    put_published(data, days().to_period("M").unique()[1:31])
    text = known_factors(backtest(held("AAA"))).text
    assert "The run and the published file share 30 months; this part needs at least 36." in text


LONG_ENOUGH = pd.period_range("2015-01", "2024-12", freq="M")


def test_each_sentence_on_a_part_stands_only_where_the_part_is(data: Path) -> None:
    put_published(data, LONG_ENOUGH)
    number = backtest(held("AAA"))
    both = known_factors(number)
    assert "month" in both.data
    table, _, after = monthly_text(both).partition(OTHER_MOMENTUM)
    assert table.splitlines()[-1].startswith("the run")
    assert SURVIVORS_ONLY in after and BEFORE_COSTS in after
    assert len(both.text) < 3000

    put_published(data, days().to_period("M").unique()[1:36])
    few = known_factors(number)
    assert "share 35 months" in few.text
    assert OTHER_MOMENTUM not in few.text and BEFORE_COSTS not in few.text
    assert SURVIVORS_ONLY in few.text
    assert few.data["day"] == both.data["day"]


def test_the_long_files_have_no_sentence_on_the_basket(data: Path) -> None:
    put_published(data, LONG_ENOUGH)
    found = known_factors(backtest(frame(noise(50), days()), "SPY_LONG"))
    assert "month" in found.data and BEFORE_COSTS in found.text
    assert "Momentum basket: left out" in found.text
    assert SURVIVORS_ONLY not in found.text and OTHER_MOMENTUM not in found.text


def test_a_file_without_the_momentum_effect_is_not_said_to_have_it(data: Path) -> None:
    put_published(data, LONG_ENOUGH, ("BM", "Size"))
    found = known_factors(backtest(held("AAA")))
    assert "month" in found.data and "Not in the file: Mom12m" in found.text
    assert OTHER_MOMENTUM not in found.text


def test_a_slope_that_rounds_to_zero_has_no_minus() -> None:
    part = {"name": "SPY", "slope": -0.004, "range": (-0.004, 0.004), "earned": 0.0}
    text = report._table({"parts": [part], "left": 0.1, "range": (0.0, 0.2), "total": 0.1})
    assert "0.00 (0.00 to 0.00)" in text and "-0.00" not in text


def test_all_five_parts_need_sixty_months(data: Path) -> None:
    index = days(1400)
    long = frame(noise(50, size=1400), index)
    put_long(data, "SPY", long)
    put_published(data, pd.period_range("2015-01", "2030-12", freq="M"))
    found = known_factors(backtest(long, "SPY_LONG"))
    assert found.data["month"]["n"] >= 60
    assert [p["name"] for p in found.data["month"]["parts"]] == NAMES
    assert found.data["month"]["parts"][0]["slope"] == pytest.approx(1, abs=0.02)


def test_a_missing_or_changed_file_leaves_the_daily_part(data: Path) -> None:
    number = backtest(held("AAA"))
    folder = data / "main" / "context" / "osap" / "portfolios"
    (folder / "2026.10.json").write_text(json.dumps({"sha256": "0" * 64}))
    found = known_factors(number)
    assert "changed since it was stored" in found.text and "month" not in found.data
    (folder / "2026.10.parquet").unlink()
    assert "no file of published returns" in known_factors(number).text


# --- the words and the ledger ----------------------------------------------------------------


def test_the_words_and_the_length() -> None:
    texts = [
        str(known_factors(backtest(held("AAA"), pct=0.1))),
        str(known_factors(backtest(held("SPY"), "SPY"))),
        str(known_factors(backtest(frame(noise(50), days()), "SPY_LONG"))),
    ]
    for text in texts:
        for sentence in report.ALWAYS:
            assert sentence in text
        assert len(text) < 3000
        words = set(re.findall(r"[a-z]+", text.lower()))
        assert not words & {*FORBIDDEN_WORDS, "certified", "edge", "alpha"}
        assert "dividends are left out on both sides" in text


def test_one_row_and_no_try() -> None:
    number = backtest(held("AAA"))
    before = ledger_path().read_bytes()
    text = known_factors(number, sector="XLK").text
    assert ledger_path().read_bytes().startswith(before)
    look = read_rows()[-1]
    assert (look["kind"], look["look"], look["variants"]) == ("look", "known_factors", 0)
    assert look["options"]["sector"] == "XLK"
    assert "it adds no try" in text
